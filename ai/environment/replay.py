"""Bounded, identity-aligned event highlights; legacy agent replays remain readable."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import tempfile
import uuid
import time
import zipfile
import zlib

import numpy as np
from .frame_archive import write_delta_npz, decode_delta_frames
from .frame_buffer import retain_frame
from .safe_io import require_plain, linked, load_npz

MIB = 1024**2
HIGHLIGHT_RING_BYTES = 64*MIB
HIGHLIGHT_DECODE_BYTES = 128*MIB
HIGHLIGHT_DISK_BYTES = 1024*MIB
MAX_FRAME_BYTES = 2560*1440*3


class ReplayRecorder:
    def __init__(self, directory, frames=32, keep=50, reward_threshold=25.0, background=False):
        if type(frames) is not int or not 1 <= frames <= 256:
            raise ValueError("Invalid replay frame count")
        if type(keep) is not int or keep < 1:
            raise ValueError("Invalid replay retention")
        if not np.isfinite(reward_threshold) or reward_threshold < 0:
            raise ValueError("Invalid replay reward threshold")
        self.directory = Path(directory)
        self.frames, self.keep, self.reward_threshold = frames, keep, reward_threshold
        self.windows = defaultdict(lambda: deque(maxlen=frames))
        self.highlight_windows = {}
        self.highlight_bytes = 0
        self.highlight_sequence = 0
        self.best_seconds = 0.0
        self.last_path = None
        self.writer = ThreadPoolExecutor(max_workers=1,thread_name_prefix='replay-writer') if background else None
        self.pending = None
        self.dropped = 0

    def reset(self, slot):
        self.windows.pop(slot, None)
        ring = self.highlight_windows.pop(slot, ())
        self.highlight_bytes -= sum(len(entry[0][3]) for entry in ring)

    def transfer_from(self, previous):
        self.best_seconds = previous.best_seconds
        self.last_path = previous.last_path
        for i, ring in previous.windows.items():
            self.windows[i] = deque(ring, maxlen=self.frames)
        for i, ring in previous.highlight_windows.items():
            self.highlight_windows[i] = deque(list(ring)[-self.frames:])
        self.highlight_bytes = sum(len(e[0][3]) for ring in self.highlight_windows.values() for e in ring)
        self.highlight_sequence = previous.highlight_sequence
        self._trim_highlights()

    def _trim_highlights(self):
        while self.highlight_bytes > HIGHLIGHT_RING_BYTES:
            candidates = [(ring[0][2], slot) for slot, ring in self.highlight_windows.items() if ring]
            if not candidates:
                break
            _, slot = min(candidates)
            self.highlight_bytes -= len(self.highlight_windows[slot].popleft()[0][3])

    def _tags(self, reward, terminated, truncated, info, seconds):
        reason = info.get("reason") or ("terminated" if terminated else "truncated" if truncated else "")
        tags = []
        if terminated or truncated:
            tags.append(str(reason))
            if not info.get("practice") and seconds > self.best_seconds:
                tags.append("survival_record")
                self.best_seconds = seconds
        elif not info.get("practice") and seconds >= max(86400.0, self.best_seconds*2):
            tags.append("survival_record")
            self.best_seconds = seconds
        for event in info.get("reward_events", ()):
            kind = str(event.get("type", ""))
            if kind.startswith(("event.practical.", "event.theoretical.", "achievement.", "gameplay.")):
                tags.append(kind)
        if self.reward_threshold and reward >= self.reward_threshold:
            tags.append("high_reward")
        return list(dict.fromkeys(tags))

    def poll(self):
        if self.pending is not None and self.pending.done():
            future,self.pending=self.pending,None
            return future.result()
        return None

    def close(self):
        try:
            if self.pending is not None:
                self.pending.result()
                self.pending=None
        finally:
            if self.writer is not None:
                self.writer.shutdown(wait=True,cancel_futures=False)
                self.writer=None

    def _save(self, write):
        if self.writer is None:
            return self._save_sync(write)
        self.poll()
        if self.pending is not None:
            self.dropped+=1
            return None
        self.pending=self.writer.submit(self._save_sync,write)
        return None

    def _save_sync(self, write):
        self.directory.mkdir(parents=True, exist_ok=True)
        require_plain(self.directory)
        path = self.directory / f"replay-{uuid.uuid4().hex}.npz"
        fd, tmp = tempfile.mkstemp(prefix=".replay-", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                write(stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        self.last_path = str(path)
        # Only generated names, no linked files or unrelated user content.
        files = []
        for p in self.directory.glob("replay-*.npz"):
            stem = p.stem.removeprefix("replay-")
            if len(stem) == 32 and all(c in "0123456789abcdef" for c in stem) and not linked(p) and p.is_file():
                stat = p.stat()
                files.append((stat.st_mtime_ns, p.name, stat.st_size, p))
        total = path.stat().st_size
        retained = 1
        for _, _, size, p in sorted(files, reverse=True):
            if p == path:
                continue
            if retained < self.keep and total + size <= HIGHLIGHT_DISK_BYTES:
                total += size
                retained += 1
            else:
                p.unlink()
        return str(path)

    def _record_highlight(self, slot, row, action, name, seconds, highlight):
        _, reward, terminated, truncated, info = row
        ring = self.highlight_windows.setdefault(slot, deque())
        synthetic = bool(info.get("synthetic_terminal"))
        captured = False
        if highlight is not None and not synthetic:
            source, w, h, packed = highlight
            if (source in ("ascii", "human") and type(w) is int and type(h) is int
                    and 1 <= w <= 2560 and 1 <= h <= 1440
                    and (source != "ascii" or (w, h) == (640, 480))
                    and isinstance(packed, bytes) and 0 < len(packed) <= MAX_FRAME_BYTES+65536):
                if ring and ring[-1][0][:3] != (source,w,h):
                    self.reset(slot)
                    ring = self.highlight_windows.setdefault(slot, deque())
                # Exact repeat: keep the immutable compressed buffer only once.
                if ring and ring[-1][0][3] == packed:
                    highlight = (source,w,h,ring[-1][0][3])
                self.highlight_sequence += 1
                event = dict(step=info["step_id"], action=int(action), action_name=name,
                             reward=float(reward), game_seconds=float(seconds),
                             observation_after_action=True)
                ring.append((highlight, event, self.highlight_sequence))
                self.highlight_bytes += len(packed)
                cap = min(self.frames, HIGHLIGHT_DECODE_BYTES // (w*h*3))
                while len(ring) > cap:
                    self.highlight_bytes -= len(ring.popleft()[0][3])
                self._trim_highlights()
                captured = True
        tags = self._tags(reward, terminated, truncated, info, seconds)
        if not tags or not ring:
            return None
        source, w, h, _ = ring[-1][0]
        meta = dict(format="cdda-replay-v3", slot=slot+1, episode=info["episode_id"],
                    generation=info["generation_id"], capture_profile=info["capture_profile_id"],
                    highlight_source=source, resolution=[w,h], tags=tags,
                    trigger_step=info["step_id"], trigger_frame_missing=not captured,
                    recorded_at=time.time(), run_id=info.get("replay_run_id"), global_step=info.get("replay_global_step"), reason=info.get("reason"),
                    death_cause=info.get("death_cause"), death_detail=info.get("death_detail"),
                    trigger_reward=float(reward), game_seconds=float(seconds),
                    synthetic_terminal=synthetic, events=[e[1] for e in ring])
        chunks=tuple(e[0][3] for e in ring)
        return self._save(lambda stream: write_highlight_npz(stream, chunks, meta))

    def record(self, slot, before, row, action, name, seconds, highlight=None):
        if highlight is not None or slot in self.highlight_windows:
            self.windows.pop(slot, None)
            return self._record_highlight(slot, row, action, name, seconds, highlight)
        obs, reward, terminated, truncated, info = row
        ring = self.windows[slot]
        if ring and ring[-1][0].shape != before[-1].shape:
            ring.clear()
        ring.append((retain_frame(before[-1]), dict(step=info["step_id"], action=int(action),
            action_name=name, reward=float(reward), game_seconds=float(seconds),
            synthetic_terminal=bool(info.get("synthetic_terminal",False)))))
        # Keep legacy fallback clips within a bounded decoded size as well.
        limit=max(1,HIGHLIGHT_DECODE_BYTES//before[-1].nbytes-1)
        while len(ring)>limit:
            ring.popleft()
        tags = self._tags(reward, terminated, truncated, info, seconds)
        if not tags:
            return None
        frames = [f for f,_ in ring]
        events = [e for _,e in ring]
        if not info.get("synthetic_terminal"):
            frames.append(retain_frame(obs[-1]))
            events.append(dict(step=info["step_id"], observation_after_action=True))
        meta = dict(format="cdda-replay-v2",slot=slot+1, episode=info["episode_id"],
                    generation=info["generation_id"], capture_profile=info["capture_profile_id"],
                    highlight_source="agent_legacy", tags=tags, events=events,
                     resolution=[int(before[-1].shape[-1]),int(before[-1].shape[-2])],
                     recorded_at=time.time(), run_id=info.get("replay_run_id"), global_step=info.get("replay_global_step"), trigger_step=info["step_id"], reason=info.get("reason"),
                     death_cause=info.get("death_cause"), death_detail=info.get("death_detail"),
                     trigger_reward=float(reward), game_seconds=float(seconds))
        return self._save(lambda stream: write_delta_npz(stream, frames, metadata=np.asarray(json.dumps(meta,ensure_ascii=False))))


def write_highlight_npz(stream, chunks, meta):
    """Write already-compressed frames once. No extra full clip allocation."""
    offsets = np.zeros(len(chunks)+1, dtype=np.int64)
    for i, chunk in enumerate(chunks):
        offsets[i+1] = offsets[i]+len(chunk)
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        with archive.open("packed.npy", "w", force_zip64=True) as out:
            np.lib.format.write_array_header_1_0(out, dict(
                descr=np.lib.format.dtype_to_descr(np.dtype(np.uint8)),
                fortran_order=False, shape=(int(offsets[-1]),)))
            for chunk in chunks:
                out.write(chunk)
        for key, array in (("offsets", offsets), ("metadata", np.asarray(json.dumps(meta,ensure_ascii=False,allow_nan=False)))):
            with archive.open(key+".npy", "w", force_zip64=True) as out:
                np.lib.format.write_array(out, array, allow_pickle=False)


def _load_highlight(path):
    data = load_npz(path, dict(
        packed=lambda s,d: len(s)==1 and 0<s[0]<=HIGHLIGHT_RING_BYTES and d==np.dtype(np.uint8),
        offsets=lambda s,d: len(s)==1 and 2<=s[0]<=257 and d==np.dtype(np.int64),
        metadata=lambda s,d: s==() and d.kind=="U" and d.itemsize<=2*MIB),
        HIGHLIGHT_RING_BYTES+3*MIB)
    meta = json.loads(str(data["metadata"].item()))
    offsets = data["offsets"]
    if not isinstance(meta,dict) or meta.get("format") != "cdda-replay-v3":
        raise ValueError("Invalid highlight metadata")
    resolution = meta.get("resolution")
    if not isinstance(resolution,list) or len(resolution)!=2:
        raise ValueError("Invalid highlight resolution")
    w,h = resolution
    n = len(offsets)-1
    if (type(w) is not int or type(h) is not int or not 1<=w<=2560 or not 1<=h<=1440
            or meta.get("highlight_source") not in ("ascii","human")
            or (meta["highlight_source"]=="ascii" and (w,h)!=(640,480))
            or not isinstance(meta.get("events"),list) or len(meta["events"])!=n
            or not all(isinstance(e,dict) for e in meta["events"])
            or n*w*h*3>HIGHLIGHT_DECODE_BYTES
            or offsets[0]!=0 or offsets[-1]!=len(data["packed"])
            or any(not 0<=int(a)<int(b)<=len(data["packed"]) or int(b)-int(a)>MAX_FRAME_BYTES+65536
                   for a,b in zip(offsets[:-1],offsets[1:]))):
        raise ValueError("Invalid highlight dimensions, offsets or metadata")
    frames=np.empty((n,3,h,w),np.uint8)
    size=w*h*3
    for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:])):
        codec=zlib.decompressobj()
        raw=codec.decompress(memoryview(data["packed"])[int(a):int(b)],size+1)
        if len(raw)!=size or not codec.eof or codec.unused_data or codec.unconsumed_tail:
            raise ValueError("Invalid compressed highlight frame")
        frames[i]=np.frombuffer(raw,np.uint8).reshape(h,w,3).transpose(2,0,1)
    return frames,meta


def load_replay(path):
    path = require_plain(path)
    with zipfile.ZipFile(path) as archive:
        modern = "packed.npy" in archive.namelist()
    if modern:
        return _load_highlight(path)
    data=load_npz(path,dict(frames=lambda s,d:len(s)==4 and 1<=s[0]<=257 and s[1]==3 and 1<=s[2]<=1080 and 1<=s[3]<=1920 and s[0]*s[1]*s[2]*s[3]<=max(HIGHLIGHT_DECODE_BYTES,257*3*480*640) and d==np.dtype(np.uint8),
                            metadata=lambda s,d:s==() and d.kind=="U" and d.itemsize<=2*MIB),
                  max(HIGHLIGHT_DECODE_BYTES,257*3*480*640)+3*MIB)
    metadata=json.loads(str(data["metadata"].item()))
    frames=data["frames"]
    if (metadata.get("format") not in ("cdda-replay-v1","cdda-replay-v2") or frames.dtype!=np.uint8
            or frames.ndim!=4 or frames.shape[1]!=3 or not 1<=len(frames)<=257
            or len(metadata["events"])!=len(frames)):
        raise ValueError("Invalid replay")
    if metadata["format"]=="cdda-replay-v2":
        decode_delta_frames(frames)
    return frames,metadata


def session_replays(checkpoints, experiments=None):
    """Include older flat layouts and each session, without walking game saves."""
    def runs(root):
        yield root / "replays"
        if root.is_dir():
            require_plain(root)
            for child in root.iterdir():
                if not linked(child) and child.is_dir():
                    yield child / "replays"

    def folders():
        yield from runs(Path(checkpoints))
        if experiments is not None and Path(experiments).is_dir():
            for job in require_plain(experiments).iterdir():
                if not linked(job) and job.is_dir():
                    yield from runs(job / "checkpoints")

    rows = {}
    for folder in folders():
        try:
            for row in replay_catalog(folder):
                rows[row["path"]] = row
        except (OSError,ValueError):
            # A retired or linked session should not hide other recordings.
            continue
    return sorted(rows.values(),key=lambda row: row["stamp"],reverse=True)


def replay_catalog(directory):
    """Read only bounded metadata, never decompress the image arrays."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    require_plain(directory)
    rows = []
    for path in directory.glob("replay-*.npz"):
        try:
            if linked(path) or not path.is_file():
                continue
            with zipfile.ZipFile(require_plain(path)) as archive:
                entry = archive.getinfo("metadata.npy")
                if entry.file_size > 2*MIB+10000:
                    raise ValueError("Oversized metadata")
                with archive.open(entry) as stream:
                    version = np.lib.format.read_magic(stream)
                    reader = { (1,0): np.lib.format.read_array_header_1_0,
                               (2,0): np.lib.format.read_array_header_2_0 }[version]
                    shape, _, dtype = reader(stream, max_header_size=10000)
                    if shape != () or dtype.kind != "U" or dtype.itemsize > 2*MIB:
                        raise ValueError("Invalid metadata")
                    raw = stream.read(dtype.itemsize+1)
                    if len(raw) != dtype.itemsize:
                        raise ValueError("Invalid metadata size")
                    meta = json.loads(str(np.frombuffer(raw, dtype=dtype)[0]))
            if not isinstance(meta, dict):
                raise ValueError("Invalid metadata")
            tags = meta.get("tags", [])
            if not isinstance(tags, list):
                raise ValueError("Invalid tags")
            rows.append(dict(path=str(path), stamp=path.stat().st_mtime,
                             tags=[str(t) for t in tags], slot=meta.get("slot"),
                             episode=meta.get("episode"), source=meta.get("highlight_source","agent_legacy"),
                             resolution=meta.get("resolution"), cause=meta.get("death_cause"),
                             step=meta.get("trigger_step"), seconds=meta.get("game_seconds"), generation=meta.get("generation"), run_id=meta.get("run_id"), global_step=meta.get("global_step")))
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
            continue
    return sorted(rows, key=lambda row: row["stamp"], reverse=True)
