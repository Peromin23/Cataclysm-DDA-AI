"""Small, in-memory, supervised replay. No off-policy rows enter PPO or GAE."""
from collections import Counter, deque
from dataclasses import dataclass

from .practice import achievements


@dataclass
class Step:
    frame: object
    hidden: object
    bank: object
    previous: int
    action: int
    next_key: tuple
    valid: bool

    @property
    def size(self):
        return self.frame.nbytes + self.hidden.nbytes + (self.bank.nbytes if self.bank is not None else 0)


class SuccessReplay:
    def __init__(self, config):
        self.coef = config.replay_coef
        self.limit = config.replay_mib * 1024**2
        self.recent = {}
        self.idle = Counter()
        self.clips = deque()
        self.pending_bytes = self.clip_bytes = self.consumed = 0
        self.hits = Counter()

    def reset(self, slot):
        self.pending_bytes -= sum(x.size for x in self.recent.pop(slot, ()))
        self.idle.pop(slot, None)

    def observe(self, buffer, previous, info):
        r = buffer.rows[-1]
        slot = r.slot
        q = self.recent.get(slot)
        if q and q[-1].next_key != r.key:
            self.reset(slot)
        if info.get("synthetic_terminal") or (r.terminated and info.get("reason") != "practice_success"):
            self.reset(slot)
            return
        q = self.recent.setdefault(slot, deque())
        frame = buffer.frames[r.window[-1]]
        # Retain immutable CPU rollout frames, never GPU tails or the entire rollout.
        details = info.get("reward_details", {})
        valid = not any(details.get(k, 0) < 0 for k in ("event.blocked", "event.damage"))
        changed = not r.next_window or r.next_window[-1] != r.window[-1]
        step = Step(frame, r.hidden_before, r.bank_before, r.previous_action, r.action, r.next_key,
                    valid and (changed or r.game_seconds > 0))
        q.append(step)
        self.pending_bytes += step.size
        while len(q) > 64:
            self.pending_bytes -= q.popleft().size
        # A long run in one slot must not evict every other slot's most recent step.
        while self.pending_bytes > self.limit // 2:
            longest = max(self.recent.values(), key=len)
            self.pending_bytes -= longest.popleft().size
        events = achievements(info, previous)
        if not events and self.idle[slot] >= 100 and r.game_seconds > 0:
            events.add("resume")
        self.idle[slot] = 0 if r.game_seconds > 0 else self.idle[slot] + 1
        if events and q and valid and not r.truncated:
            kind = sorted(events)[0]
            clip = tuple(q)
            size = sum(x.size for x in clip)
            while self.clips and (self.clip_bytes + size > self.limit // 2 or len(self.clips) >= 64):
                self.clip_bytes -= self.clips.popleft()[2]
            # Bounded lifetime and a low share for generic recoveries.
            self.clips.append((kind, clip, size, 1 if kind == "resume" else 8))
            self.clip_bytes += size
            self.hits[kind] += 1
            self.reset(slot)
        if r.terminated or r.truncated:
            self.reset(slot)

    def loss(self, trainer):
        if not self.clips:
            return None
        kind, clip, size, uses = self.clips.popleft()
        self.clip_bytes -= size
        width = min(len(clip), trainer.config.sequence_length, trainer.config.minibatch)
        segment = clip[-width:]
        if trainer.bank_enabled:
            first = next((i for i, x in enumerate(segment) if x.bank is not None), None)
            if first is None:
                return None
            segment = segment[first:]
        if uses > 1:
            self.clips.append((kind, clip, size, uses - 1))
            self.clip_bytes += size
        # Context is contiguous. Ignore ineffective actions and supervise only the
        # last useful decisions. For an idle exit, never imitate the preceding loop.
        labels = [i for i, x in enumerate(segment) if x.valid and
                  (i == len(segment)-1 or (kind != "resume" and i >= len(segment)-4))]
        if not labels:
            return None
        from .ppo import RolloutBuffer
        source = RolloutBuffer()
        source.frames = [x.frame for x in segment]
        logits, _ = trainer._recurrent_forward([(i,) for i in range(len(segment))],
                                               segment[0].hidden, segment[0].bank,
                                               [x.previous for x in segment], source=source)
        torch = trainer.torch
        targets = torch.tensor([segment[i].action for i in labels], device=logits.device)
        self.consumed += 1
        return torch.nn.functional.cross_entropy(logits[labels], targets)

    def status(self):
        return dict(clips=len(self.clips), hits=dict(self.hits), trained=self.consumed,
                    bytes=self.clip_bytes+self.pending_bytes, limit=self.limit)
