"""Parallel independent CDDA environments, each socket owned by one worker."""
from concurrent.futures import ThreadPoolExecutor, wait
import time
import numpy as np

from .env import CDDAEnv


class VectorError(RuntimeError):
    def __init__(self, results, errors):
        super().__init__("Vector operation failed at indices " + str(sorted(errors)))
        self.results = results
        self.errors = errors


class VectorCDDAEnv:
    def __init__(self, endpoints, *, env_factory=CDDAEnv, idle_keepalive_sec=None, **kwargs):
        self._idle_keepalive_sec = idle_keepalive_sec
        self._env_factory = env_factory
        self._env_kwargs = kwargs
        endpoints = list(endpoints)
        if not endpoints or len({p for p, _ in endpoints}) != len(endpoints):
            raise ValueError("Provide unique (port, token) endpoints")
        self.num_envs = len(endpoints)
        self._workers = [ThreadPoolExecutor(max_workers=1) for _ in endpoints]
        self._envs = [None] * self.num_envs
        self._closed = False
        self._failed = set()
        futures = [w.submit(env_factory, port=p, token=t, **kwargs)
                   for w, (p, t) in zip(self._workers, endpoints)]
        errors = {}
        for i, future in enumerate(futures):
            try:
                self._envs[i] = future.result()
            except Exception as exc:
                errors[i] = exc
        if errors:
            self.close()
            raise VectorError({}, errors)
        self.action_space = self._envs[0].action_space
        self.observation_space = self._envs[0].observation_space

    def _batch(self, method, args):
        if self._closed:
            raise RuntimeError("Vector environment is closed")
        started = time.monotonic()
        futures = {i: self._workers[i].submit(getattr(self._envs[i], method), *a)
                   for i, a in args.items()}
        # While a long action is running in one instance, renew the lease
        # of completed peers on their own workers. Never touch an active socket.
        if self._idle_keepalive_sec is not None and method in ("step", "reset") and futures:
            while True:
                _, pending = wait(futures.values(), timeout=self._idle_keepalive_sec)
                if not pending:
                    break
                callback=getattr(self,'wait_callback',None)
                if callback is not None:
                    callback(method,[i for i,f in futures.items() if f in pending],time.monotonic()-started)
                # A single-slot reset/recovery also holds the manager lock.
                # Renew leases of healthy slots outside this operation as well.
                pulses = [self._workers[i].submit(self._envs[i].idle_heartbeat)
                          for i in range(self.num_envs)
                          if self._envs[i] is not None and i not in self._failed
                          and (i not in futures or
                               (futures[i].done() and futures[i].exception() is None))]
                for pulse in pulses:
                    try:
                        pulse.result()
                    except Exception:
                        # The manager will diagnose heartbeat errors. Never
                        # replace a valid completed RL transition with a pulse error.
                        pass
        results, errors = {}, {}
        for i, future in futures.items():
            try:
                results[i] = future.result()
            except Exception as exc:
                errors[i] = exc
        if method in ("reset", "step"):
            self._failed.difference_update(results)
            self._failed.update(errors)
        if errors:
            # Successful transitions remain available; never replay whole batch.
            raise VectorError(results, errors)
        return results

    def _check_batch(self):
        if self._failed:
            raise RuntimeError("Recover failed indices individually: " + str(sorted(self._failed)))

    def reset_rows(self):
        """Return independent slot observations without copying into a batch."""
        self._check_batch()
        return self._batch("reset", {i: () for i in range(self.num_envs)})

    def reset(self):
        rows = self.reset_rows()
        return np.stack([r[0] for r in rows.values()]), [r[1] for r in rows.values()]

    def _index(self, index):
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        return index

    def reset_many(self, indices):
        ids = [self._index(i) for i in indices]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate reset slot')
        return self._batch('reset', {i: () for i in ids})

    def reset_at(self, index):
        i = self._index(index)
        return self._batch("reset", {i: ()})[i]

    def step_at(self, index, action):
        i = self._index(index)
        return self._batch("step", {i: (action,)})[i]

    def step_rows(self, actions):
        """Return slot transitions directly; retain VectorError partial results."""
        self._check_batch()
        actions = list(actions)
        if len(actions) != self.num_envs:
            raise ValueError("One action per environment required")
        if not all(self.action_space.contains(a) for a in actions):
            raise ValueError("Action outside manifest")
        return self._batch("step", {i: (a,) for i, a in enumerate(actions)})

    def step(self, actions):
        rows = list(self.step_rows(actions).values())
        return (np.stack([r[0] for r in rows]),
                np.asarray([r[1] for r in rows], dtype=np.float32),
                np.asarray([r[2] for r in rows], dtype=bool),
                np.asarray([r[3] for r in rows], dtype=bool),
                [r[4] for r in rows])

    def heartbeat(self):
        return self._batch("heartbeat", {i: () for i in range(self.num_envs)})

    def call_at(self, index, command):
        if command not in ("heartbeat", "status", "reconnect", "pause", "resume", "render", "show_window", "hide_window", "verify_last_step", "verify_disconnect"):
            raise ValueError("Unsupported operator command")
        i = self._index(index)
        return self._batch(command, {i: ()})[i]

    def mark_failed(self, index):
        self._failed.add(self._index(index))

    def replace_at(self, index, port, token):
        """Replace only one connection, on its existing socket-owner thread."""
        i = self._index(index)
        self.mark_failed(i)
        old = self._envs[i]

        def replace():
            if old is not None:
                old.close()
            return self._env_factory(port=port, token=token, **self._env_kwargs)

        self._envs[i] = None
        self._envs[i] = self._workers[i].submit(replace).result()
        # Remains failed until a new initial observation is explicitly accepted.

    def append_at(self, port, token):
        """Add a socket-owner worker without replacing existing environments."""
        if self._closed:
            raise RuntimeError("Vector environment is closed")
        worker = ThreadPoolExecutor(max_workers=1)
        try:
            env = worker.submit(self._env_factory, port=port, token=token,
                                **self._env_kwargs).result()
        except BaseException:
            worker.shutdown(wait=True)
            raise
        self._workers.append(worker)
        self._envs.append(env)
        self.num_envs += 1

    def trim(self, count):
        """Detach tail workers; callers must serialize with every vector operation."""
        if not 1 <= count <= self.num_envs:
            raise ValueError("Invalid vector size")
        errors = []
        for i in range(self.num_envs - 1, count - 1, -1):
            worker, env = self._workers.pop(), self._envs.pop()
            try:
                if env is not None:
                    worker.submit(env.close).result()
            except Exception as exc:
                errors.append(str(exc))
            finally:
                worker.shutdown(wait=True)
        self.num_envs = count
        self._failed.intersection_update(range(count))
        return errors

    def close(self):
        if self._closed:
            return
        self._closed = True
        futures = [w.submit(e.close) for w, e in zip(self._workers, self._envs) if e is not None]
        try:
            for future in futures:
                future.result()
        finally:
            for worker in self._workers:
                worker.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
