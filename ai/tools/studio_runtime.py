"""Tk-free operation ownership, state and bounded progress mailboxes."""
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from threading import Event, Lock


class Phase(str, Enum):
    IDLE = "Готов"
    STARTING = "Запуск игр"
    READY = "Пауза / готов к шагу"
    RUNNING = "Агент работает"
    PAUSING = "Пауза после текущего батча"
    PPO = "Обучение PPO"
    EVALUATION = "Оценка поколения"
    STOPPING = "Остановка"
    FAULT = "Требуется восстановление"
    OFFLINE = "Фоновая операция"
    CLOSING = "Закрытие Studio"


class Latest:
    """Single immutable-by-convention value; replace stale progress, never queue it."""
    def __init__(self):
        self._lock = Lock()
        self._value = None

    def put(self, value):
        with self._lock:
            self._value = value

    def take(self):
        with self._lock:
            value, self._value = self._value, None
            return value


def start_with_snapshot(session, config, start_options, snapshot_options):
    """Start a session and return its first authoritative UI snapshot.

    The first readiness check is part of startup, so the GUI never reports
    success while its controls are still waiting for an initial sample.
    """
    options = dict(start_options)
    progress = options.get("progress")
    if progress is not None:
        # AgentSession emits "ready" at the end of start(); hold that event
        # until the first GUI snapshot has independently confirmed readiness.
        def report_progress(event):
            if event.get("phase") != "ready":
                progress(event)
        options["progress"] = report_progress

    session.start(config, **options)
    try:
        snapshot = session.snapshot(**snapshot_options)
    except BaseException:
        # A failed initial snapshot must not leave the just-started games alive.
        try:
            session.close()
        except Exception:
            pass
        raise

    if progress is not None:
        progress({"phase": "ready" if snapshot.get("ready") else "fault"})
    return snapshot


class Controller:
    """All state transitions are on the Tk thread. Worker owns the session."""
    def __init__(self):
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent-controller")
        self.pending = None
        self.kind = ""
        self.active = self.running = self.stopping = self.closing = False
        self.run_cancel = Event()
        self.stop_event = Event()
        self.progress = Latest()

    @property
    def busy(self):
        return self.pending is not None

    def submit(self, name, fn, *args, **kwargs):
        if self.busy or (self.closing and name != "close"):
            return False
        offline = name.startswith(('demo_','model_','resource_','bc_')) or name in ('bc','queue','performance')
        if offline and (self.active or self.stopping):
            return False
        if name == "start":
            if self.active or self.stopping:
                return False
            self.stop_event.clear()
            self.run_cancel.clear()
            self.progress.take()
        self.kind = name
        self.pending = self.worker.submit(fn,*args,**kwargs)
        return True

    def completed(self):
        if not self.busy or not self.pending.done():
            return None
        future, self.pending = self.pending, None
        return future

    def pause(self):
        self.running = False
        self.run_cancel.set()

    def resume(self):
        if self.active and not self.stopping and not self.closing:
            self.running = True
            self.run_cancel.clear()

    def stop(self):
        self.pause()
        self.stop_event.set()
        self.stopping = self.active or self.busy

    def phase(self, ready, activity=None):
        if self.closing:
            return Phase.CLOSING
        if self.stopping:
            return Phase.STOPPING
        if self.busy and self.kind=="start":
            return Phase.STARTING
        if not self.active:
            return Phase.OFFLINE if self.busy else Phase.IDLE
        if self.busy and activity=="ppo":
            return Phase.PPO
        if self.running and activity=="evaluation":
            return Phase.EVALUATION
        if self.busy and self.kind in ("run_slice","step") and not self.running:
            return Phase.PAUSING if self.kind=="run_slice" else Phase.RUNNING
        if not ready:
            return Phase.FAULT
        return Phase.RUNNING if self.running else Phase.READY

    def permissions(self, ready, manual, fault=False):
        idle = not (self.busy or self.stopping or self.closing)
        paused = self.active and idle and not self.running
        # Always permit pausing a continuous batch; never start while a
        # destructive operator command or startup/stop is pending.
        run = self.active and not manual and not self.stopping and not self.closing and (
            self.running or (ready and (not self.busy or self.kind in ("sample","run_slice"))))
        return dict(start=idle and not self.active,stop=(self.active or self.busy) and not self.stopping,
                    run=run,step=paused and ready and not manual,
                    reset=paused and ready and not fault,recover=paused and fault,
                    restart=paused,show=paused and not fault,hide=paused and not fault)

    def shutdown(self):
        self.worker.shutdown(wait=False,cancel_futures=True)


class ReadTasks:
    """Bounded, coalescing read-only worker. Callbacks run only in poll() on Tk."""
    def __init__(self, limit=8):
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="studio-read")
        self.limit=limit
        self.pending={}
        self.latest={}
        self.closed=False

    def request(self,key,fn,done,failed):
        if self.closed:
            return False
        if key in self.pending:
            self.latest[key]=(fn,done,failed)
            return True
        if len(self.pending)>=self.limit:
            failed(RuntimeError("Слишком много операций чтения"))
            return False
        self.pending[key]=(self.pool.submit(fn),done,failed)
        return True

    def poll(self):
        for key,(f,done,failed) in list(self.pending.items()):
            if not f.done():
                continue
            del self.pending[key]
            again=self.latest.pop(key,None)
            if again is not None:
                self.request(key,*again)
                continue
            try:
                done(f.result())
            except Exception as exc:
                failed(exc)

    def close(self):
        self.closed=True
        self.latest.clear()
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.pending.clear()
