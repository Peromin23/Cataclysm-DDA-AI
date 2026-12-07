"""Fixed-size chronological RGB history. No image-quality heuristics."""
import numpy as np

WIDTH, HEIGHT, HISTORY = 640, 480, 10
FRAME_BYTES = WIDTH * HEIGHT * 3
SHAPE = (HISTORY, 3, HEIGHT, WIDTH)


def rgb_array(pixels):
    if len(pixels) != FRAME_BYTES:
        raise ValueError("Invalid RGB24 byte count")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)


class FrameBuffer:
    def __init__(self):
        self._data = np.empty(SHAPE, dtype=np.uint8)
        self._next = 0
        self.initialized = False

    def reset(self, pixels):
        self._data[:] = rgb_array(pixels).transpose(2, 0, 1)
        self._next = 0
        self.initialized = True

    def append(self, pixels):
        if not self.initialized:
            raise RuntimeError("Reset history first")
        self._data[self._next] = rgb_array(pixels).transpose(2, 0, 1)
        self._next = (self._next + 1) % HISTORY

    def observation(self):
        if not self.initialized:
            raise RuntimeError("Reset history first")
        # Independent contiguous snapshot: later steps cannot mutate rollouts.
        out = np.empty_like(self._data)
        n = HISTORY - self._next
        out[:n] = self._data[self._next:]
        out[n:] = self._data[:self._next]
        return out
