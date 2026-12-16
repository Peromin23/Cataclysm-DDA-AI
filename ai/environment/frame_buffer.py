"""Fixed-size chronological RGB history. No image-quality heuristics."""
from dataclasses import dataclass
import numpy as np

WIDTH, HEIGHT, HISTORY = 640, 480, 10
FRAME_BYTES = WIDTH * HEIGHT * 3
SHAPE = (HISTORY, 3, HEIGHT, WIDTH)


RESOLUTIONS = {480: (640, 480), 720: (1280, 720), 1080: (1920, 1080)}
FRAME_SHAPES = frozenset((3,h,w) for w,h in RESOLUTIONS.values())
OBSERVATION_SHAPES = frozenset((HISTORY,)+shape for shape in FRAME_SHAPES)

def observation_shape(height=480):
    if type(height) is not int or height not in RESOLUTIONS:
        raise ValueError("Unsupported observation resolution")
    w,h = RESOLUTIONS[height]
    return (HISTORY,3,h,w)

def rgb_array(pixels, shape=SHAPE):
    _,_,h,w = shape
    if len(pixels) != h*w*3:
        raise ValueError("Invalid RGB24 byte count")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(h,w,3)


@dataclass(frozen=True)
class FrameSnapshot:
    """Immutable chronological references. Materialize only for window consumers."""
    frames: tuple
    @property
    def shape(self):
        return (HISTORY,)+self.frames[0].shape

    dtype = np.dtype(np.uint8)

    def __len__(self):
        return HISTORY

    def __iter__(self):
        return iter(self.frames)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            return self.frames[index]
        return np.asarray(self)[index]

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("A full frame window requires a copy")
        return np.stack(self.frames).astype(dtype or np.uint8, copy=False)

    def initial(self):
        return all(f is self.frames[0] for f in self.frames)

    def follows(self, old):
        return all(a is b for a,b in zip(old.frames[1:], self.frames[:-1]))


def initial_history(obs):
    if isinstance(obs, FrameSnapshot):
        return obs.initial()
    return all(np.array_equal(obs[0], frame) for frame in obs[1:])


def consecutive_history(old, new):
    if isinstance(old, FrameSnapshot) and isinstance(new, FrameSnapshot):
        return new.follows(old)
    return np.array_equal(old[1:], new[:-1])


def immutable_bytes(frame):
    """Return exact backing bytes only for a complete, contiguous immutable view."""
    if not isinstance(frame,np.ndarray) or frame.flags.writeable or not frame.flags.c_contiguous:
        return None
    root=frame
    while isinstance(root,np.ndarray):
        root=root.base
    return root if isinstance(root,bytes) and len(root)==frame.nbytes else None


def retain_frame(frame):
    return frame if immutable_bytes(frame) is not None else frame.copy()


class FrameBuffer:
    def __init__(self, shape=SHAPE):
        if shape not in OBSERVATION_SHAPES:
            raise ValueError('Unsupported observation shape')
        self.shape = shape
        self._data = [None]*HISTORY
        self._next = 0
        self.initialized = False

    def _frame(self, pixels):
        # Bytes owns the pixels; even setflags(write=True) cannot mutate them.
        raw = rgb_array(pixels, self.shape).transpose(2, 0, 1).tobytes()
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.shape[1:])

    def reset(self, pixels):
        self._data[:] = [self._frame(pixels)]*HISTORY
        self._next = 0
        self.initialized = True

    def append(self, pixels):
        if not self.initialized:
            raise RuntimeError("Reset history first")
        self._data[self._next] = self._frame(pixels)
        self._next = (self._next + 1) % HISTORY

    def snapshot(self):
        if not self.initialized:
            raise RuntimeError("Reset history first")
        return FrameSnapshot(tuple(self._data[self._next:]+self._data[:self._next]))

    def observation(self):
        # Public API remains a separate writable contiguous ndarray.
        return np.asarray(self.snapshot())
