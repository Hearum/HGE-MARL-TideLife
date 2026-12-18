import ctypes as c
from pathlib import Path
import numpy as np

_lib = c.CDLL(str(Path(__file__).resolve().parent / "sts2_real.so"))
_I = c.c_int; _P = c.c_void_p
_lib.sts2r_bytes.argtypes = []; _lib.sts2r_bytes.restype = _I
_lib.sts2r_set_threads.argtypes = [_I]; _lib.sts2r_set_threads.restype = None
_lib.sts2r_reset.argtypes = [_P, _I, _I, _P, _P, _P, _P, _P]; _lib.sts2r_reset.restype = None
_lib.sts2r_step.argtypes = [_P, _I, _P, _P, _P, _P, _P, _P, _P]; _lib.sts2r_step.restype = _I
_lib.sts2r_heuristic.argtypes = [_P, _I, _I, _P]; _lib.sts2r_heuristic.restype = None
_lib.sts2r_stats.argtypes = [_P, _I, _P]; _lib.sts2r_stats.restype = None

def set_threads(n: int): _lib.sts2r_set_threads(int(n))

class StS2RealBatch:
    def __init__(self, n: int):
        self.n = int(n)
        self._buf = np.empty((self.n, _lib.sts2r_bytes()), dtype=np.uint8)
        self._ptr = self._buf.ctypes.data

    def reset(self, first: int, ctrl_mask=15):
        # Native reset does not initialize every seat energy or the pending relic.
        self._buf.fill(0)
        cm = np.broadcast_to(np.asarray(ctrl_mask, dtype=np.int32), (self.n,)).copy()
        obs = np.empty((self.n, 320), dtype=np.float32)
        priv = np.empty((self.n, 80), dtype=np.float32)
        seat = np.empty((self.n,), dtype=np.int32)
        fl = np.empty((self.n,), dtype=np.int32)
        _lib.sts2r_reset(self._ptr, self.n, int(first), cm.ctypes.data,
                         obs.ctypes.data, priv.ctypes.data, seat.ctypes.data, fl.ctypes.data)
        return obs, priv, seat, fl

    def step(self, acts):
        a = np.ascontiguousarray(acts, dtype=np.int32)
        obs = np.empty((self.n, 320), dtype=np.float32)
        priv = np.empty((self.n, 80), dtype=np.float32)
        seat = np.empty((self.n,), dtype=np.int32)
        fl = np.empty((self.n,), dtype=np.int32)
        rew4 = np.empty((self.n, 4), dtype=np.float32)
        done = np.empty((self.n,), dtype=np.uint8)
        bad = _lib.sts2r_step(self._ptr, self.n, a.ctypes.data, obs.ctypes.data, priv.ctypes.data,
                              seat.ctypes.data, fl.ctypes.data, rew4.ctypes.data, done.ctypes.data)
        if bad: raise ValueError(f"Illegal action {a[bad-1]} in slot {bad-1}")
        return obs, priv, seat, fl, rew4, done.astype(bool)

    def heuristic_actions(self, hmode: int):
        a = np.empty((self.n,), dtype=np.int32)
        _lib.sts2r_heuristic(self._ptr, self.n, int(hmode), a.ctypes.data)
        return a

    def stats(self):
        out = np.empty((self.n, 12), dtype=np.float32)
        _lib.sts2r_stats(self._ptr, self.n, out.ctypes.data)
        return out
