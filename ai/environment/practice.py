"""Per-slot curriculum. The policy sees only the usual frames and action history."""
from dataclasses import dataclass

from .safe_io import atomic_json, read_json

SKILLS = ("drink", "medicine", "eat", "sleep")
LABELS = dict(zip(SKILLS, ("Питьё", "Перевязка", "Еда", "Сон")))


@dataclass(frozen=True)
class Practice:
    enabled: bool = False
    normal_slots: int = 3
    successes: int = 3
    steps: int = 4096
    attempts: int = 5
    replay_coef: float = 0.0
    replay_mib: int = 96

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("Invalid practice switch")
        for key, low, high in (("normal_slots", 0, 128), ("successes", 1, 100),
                               ("steps", 32, 1000000), ("attempts", 1, 100),
                               ("replay_mib", 16, 512)):
            x = getattr(self, key)
            if type(x) is not int or not low <= x <= high:
                raise ValueError(f"{key} должен быть от {low} до {high}")
        if type(self.replay_coef) not in (int, float) or not 0 <= self.replay_coef <= 0.2:
            raise ValueError("Вес повторов должен быть от 0 до 0,2")


def achievements(info, previous):
    if info.get("synthetic_terminal"):
        return set()
    result = set()
    for e in info.get("reward_events", ()):
        key = e.get("type", "").removeprefix("gameplay.useful_")
        if (key in SKILLS and e["type"].startswith("gameplay.useful_")
                and float(e.get("amount", 0)) >= 0.2):
            result.add(key)
    return result


class Curriculum:
    def __init__(self, config, saved=None):
        self.config = config
        self.slots = {}
        if saved and saved.get("normal_slots") == config.normal_slots:
            for index, state in saved.get("slots", {}).items():
                i = int(index)
                if not config.normal_slots <= i < 128 or state["skill"] not in SKILLS:
                    raise ValueError("Invalid practice slot")
                for key in ("misses", *SKILLS):
                    if type(state[key]) is not int or not 0 <= state[key] <= 10**12:
                        raise ValueError("Invalid practice progress")
                self.slots[i] = dict(state)

    def state(self):
        return dict(normal_slots=self.config.normal_slots,
                    slots={str(i): dict(v) for i, v in self.slots.items()})

    def assignment(self, i):
        if not self.config.enabled or i < self.config.normal_slots:
            return None
        if i not in self.slots:
            first = SKILLS[(i - self.config.normal_slots) % len(SKILLS)]
            self.slots[i] = dict.fromkeys(SKILLS, 0)
            self.slots[i].update(skill=first, misses=0)
        s = self.slots[i]
        key = s["skill"]
        return dict(skill=key, level=min(3, s[key] // self.config.successes))

    def publish(self, i, directory):
        task = self.assignment(i)
        if task:
            atomic_json(directory / "practice.json", task)
        return bool(task)

    def confirm(self, i, directory):
        task = self.assignment(i)
        if task:
            try:
                ack = read_json(directory / "practice-ready.json", limit=1024)
            except FileNotFoundError as e:
                raise RuntimeError("Игра не подтвердила учебный мир. Обновите EXE CDDA AI.") from e
            if any(ack.get(k) != v for k, v in task.items()) or ack.get("placed") not in range(4):
                raise ValueError("Не совпадают задание и подтверждение игры")
            task["placed"] = ack["placed"]
        return task

    def finish(self, i, success, placed):
        state = self.slots[i]
        key = state["skill"]
        expected = self.assignment(i)["level"]
        if success and placed == expected:
            state[key] += 1
            state["misses"] = 0
            rotate = state[key] % self.config.successes == 0
        else:
            state["misses"] += 1
            rotate = state["misses"] >= self.config.attempts
        if rotate:
            state["skill"] = SKILLS[(SKILLS.index(key) + 1) % len(SKILLS)]
            state["misses"] = 0

    def summary(self, count):
        rows = []
        for i in range(count):
            task = self.assignment(i)
            if task:
                key = task["skill"]
                rows.append(f"№{i+1} {LABELS[key]} · ур. {task['level']+1} · "
                            f"{self.slots[i][key] % self.config.successes}/{self.config.successes}")
        return rows
