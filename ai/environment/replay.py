"""Bounded event replay recorder; records accepted agent pixels, not human video."""
from collections import defaultdict, deque
from pathlib import Path
import json
import os
import tempfile
import uuid

import numpy as np
from .frame_archive import write_delta_npz,decode_delta_frames
from .frame_buffer import retain_frame


class ReplayRecorder:
    def __init__(self, directory, frames=32, keep=50, reward_threshold=25.0):
        if type(frames) is not int or not 1 <= frames <= 256:
            raise ValueError("Invalid replay frame count")
        if type(keep) is not int or keep < 1:
            raise ValueError("Invalid replay retention")
        if not np.isfinite(reward_threshold) or reward_threshold < 0:
            raise ValueError("Invalid replay reward threshold")
        self.directory = Path(directory)
        self.frames, self.keep, self.reward_threshold = frames, keep, reward_threshold
        self.windows = defaultdict(lambda: deque(maxlen=frames))
        self.best_seconds = 0.0
        self.last_path = None

    def reset(self, slot):
        self.windows.pop(slot, None)

    def record(self, slot, before, row, action, name, seconds):
        obs, reward, terminated, truncated, info = row
        ring = self.windows[slot]
        # Each stored frame is the observation used to choose the labelled action.
        ring.append((retain_frame(before[-1]), dict(step=info["step_id"], action=int(action),
            action_name=name, reward=float(reward), game_seconds=float(seconds),
            synthetic_terminal=bool(info.get("synthetic_terminal",False)))))
        reason = info.get("reason") or ("terminated" if terminated else "truncated" if truncated else "")
        tags = []
        if terminated or truncated:
            tags.append(str(reason))
            if seconds > self.best_seconds:
                tags.append("survival_record")
                self.best_seconds = seconds
        elif seconds >= max(86400.0, self.best_seconds*2):
            tags.append("survival_record")
            self.best_seconds = seconds
        if self.reward_threshold and reward >= self.reward_threshold:
            tags.append("high_reward")
        if not tags:
            return None
        frames = [f for f,_ in ring]
        events = [e for _,e in ring]
        if not info.get("synthetic_terminal"):
            frames.append(retain_frame(obs[-1]))
            events.append(dict(step=info["step_id"], observation_after_action=True))
        meta = dict(format="cdda-replay-v2",slot=slot+1, episode=info["episode_id"],
                    generation=info["generation_id"], capture_profile=info["capture_profile_id"],
                    tags=tags, events=events)
        self.directory.mkdir(parents=True,exist_ok=True)
        path=self.directory / f"replay-{uuid.uuid4().hex}.npz"
        fd,tmp=tempfile.mkstemp(prefix=".replay-",suffix=".tmp",dir=self.directory)
        try:
            with os.fdopen(fd,"wb") as stream:
                write_delta_npz(stream, frames, metadata=np.asarray(json.dumps(meta,ensure_ascii=False)))
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        self.last_path=str(path)
        files=sorted(self.directory.glob("replay-*.npz"),key=lambda x:(x.stat().st_mtime_ns,x.name),reverse=True)
        for old in files[self.keep:]:
            if old != path:
                old.unlink()
        return str(path)


def load_replay(path):
    from .safe_io import load_npz
    data=load_npz(path,dict(frames=lambda s,d:len(s)==4 and 1<=s[0]<=257 and s[1]==3 and 1<=s[2]<=480 and 1<=s[3]<=640 and d==np.dtype(np.uint8),
                            metadata=lambda s,d:s==() and d.kind=="U" and d.itemsize<=2*1024**2),
                  257*3*480*640+3*1024**2)
    metadata=json.loads(str(data["metadata"].item()))
    frames=data["frames"]
    if (metadata.get("format") not in ("cdda-replay-v1","cdda-replay-v2") or frames.dtype!=np.uint8
            or frames.ndim!=4 or frames.shape[1]!=3 or not 1<=len(frames)<=257
            or len(metadata["events"])!=len(frames)):
        raise ValueError("Invalid replay")
    if metadata["format"]=="cdda-replay-v2":
        decode_delta_frames(frames)
    return frames,metadata
