"""Bounded unattended operation; does not change policy hyperparameters."""
from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import time


class StopRequested(RuntimeError):
    """Stop on a safe batch boundary and save the last consistent policy."""


@dataclass(frozen=True)
class AutonomyConfig:
    enabled: bool = True
    retries: int = 3
    max_steps: int = 0
    max_updates: int = 0
    max_hours: float = 0.0
    min_disk_mib: int = 2048
    min_ram_mib: int = 512
    max_vram_mib: int = 0
    autoscale: bool = False
    scale_min: int = 1
    scale_max: int = 4
    scale_every_updates: int = 3
    scale_ram_margin_mib: int = 1024
    scale_vram_margin_mib: int = 512

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.autoscale) is not bool:
            raise ValueError("Invalid autonomy switch")
        for key in ("retries","max_steps","max_updates","min_disk_mib","min_ram_mib","max_vram_mib"):
            val = getattr(self,key)
            if type(val) is not int or val < 0:
                raise ValueError(f"Invalid {key}")
        for key in ("scale_min", "scale_max", "scale_every_updates",
                    "scale_ram_margin_mib", "scale_vram_margin_mib"):
            val = getattr(self,key)
            if type(val) is not int or val < 1:
                raise ValueError(f"Invalid autoscaling {key}")
        if not 1 <= self.scale_min <= self.scale_max <= 128:
            raise ValueError("Invalid autoscaling slot range")
        if type(self.max_hours) not in (int,float) or not math.isfinite(self.max_hours) or self.max_hours < 0:
            raise ValueError("Invalid max_hours")


def scale_target(config, count, available_ram, current_buffer, next_buffer,
                 peer_rss, gpu_headroom=None):
    """One-slot recommendation, at an empty rollout, with hysteresis.

    Inputs are bytes. Missing measurements prohibit growth. Existing hard
    resource limits remain authoritative; these are conservative estimates.
    """
    mib = 1048576
    if not config.autoscale or available_ram is None:
        return count
    reserve = config.min_ram_mib * mib
    margin = config.scale_ram_margin_mib * mib
    gpu_margin = config.scale_vram_margin_mib * mib
    if count > config.scale_min and (count > config.scale_max
            or available_ram < current_buffer + reserve + margin
            or (gpu_headroom is not None and gpu_headroom < gpu_margin)):
        return count - 1
    if (count < config.scale_max and peer_rss is not None and peer_rss > 0
            and available_ram >= next_buffer + reserve + 2 * margin + int(peer_rss * 1.25)
            and (gpu_headroom is None or gpu_headroom >= 2 * gpu_margin)):
        return count + 1
    return count


class Autonomy:
    def __init__(self, config, steps, updates):
        self.config = config
        self.start_steps, self.start_updates = steps, updates
        self.started = time.monotonic()
        self.failures = 0
        self.last_good_update = updates
        self.next_check = 0.0
        self.last_scale_update = updates

    def note_update(self, updates):
        if updates > self.last_good_update:
            self.last_good_update = updates
            self.failures = 0

    def attempt(self):
        if not self.config.enabled or self.failures >= self.config.retries:
            return False
        self.failures += 1
        return True

    def guard(self, session, force=False):
        c = self.config
        if c.max_steps and session.total_steps-self.start_steps >= c.max_steps:
            raise StopRequested("Достигнут лимит действий")
        if c.max_updates and session.trainer.updates-self.start_updates >= c.max_updates:
            raise StopRequested("Достигнут лимит обновлений")
        if c.max_hours and time.monotonic()-self.started >= c.max_hours*3600:
            raise StopRequested("Достигнут лимит времени")
        if not force and time.monotonic() < self.next_check:
            return
        self.next_check = time.monotonic()+5
        paths = [session.checkpoints.directory]
        cfg = getattr(session.manager, "config", {})
        if cfg.get("instances_directory"):
            paths.append(Path(cfg["instances_directory"]))
        for path in paths:
            path = Path(path).resolve()
            while not path.exists():
                path = path.parent
            if c.min_disk_mib and shutil.disk_usage(path).free < c.min_disk_mib*1048576:
                raise StopRequested(f"Недостаточно места: {path}")
        try:
            import psutil
        except ImportError:
            psutil = None
        if psutil is not None and c.min_ram_mib and psutil.virtual_memory().available < c.min_ram_mib*1048576:
            raise StopRequested("Недостаточно свободной RAM")
        if c.max_vram_mib and session.model.device.type == "cuda":
            free,total = session.model.torch.cuda.mem_get_info(session.model.device)
            if total-free > c.max_vram_mib*1048576:
                raise StopRequested("Превышен лимит VRAM устройства")
