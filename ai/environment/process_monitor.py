"""Best-effort process resource telemetry; never acts on unrelated PIDs."""
import time

try:
    import psutil
except ImportError:
    psutil = None


class ProcessMonitor:
    def __init__(self):
        self._procs = {}

    def sample(self, slot):
        if slot.process is None or slot.process.poll() is not None or psutil is None:
            self._procs.pop(slot.index, None)
            return {"cpu_percent": None, "rss_bytes": None}
        try:
            old = self._procs.get(slot.index)
            if old is None or old[0] != slot.generation_id:
                proc = psutil.Process(slot.process.pid)
                proc.cpu_percent(None)
                self._procs[slot.index] = (slot.generation_id, proc)
                cpu = None
            else:
                proc = old[1]
                cpu = proc.cpu_percent(None)
            return {"cpu_percent": cpu, "rss_bytes": proc.memory_info().rss}
        except (psutil.Error, OSError):
            return {"cpu_percent": None, "rss_bytes": None}
