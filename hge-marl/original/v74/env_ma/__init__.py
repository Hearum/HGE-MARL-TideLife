"""Multi-agent vectorized C++/OpenMP environment for Tidewatch V72 rules."""
import ctypes as c
from pathlib import Path
import numpy as np

_DIR = Path(__file__).resolve().parent
_lib = c.CDLL(str(_DIR / "vector_ma.so"))
_I = c.c_int
_P = c.c_void_p

_lib.bytes74.argtypes = []
_lib.bytes74.restype = _I
_lib.set74.argtypes = [_I]
_lib.set74.restype = None
_lib.weights74.argtypes = [_P]
_lib.weights74.restype = None
_lib.reset74.argtypes = [_P, _I, _I, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P]
_lib.reset74.restype = None
_lib.step74.argtypes = [_P, _I, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P]
_lib.step74.restype = _I

_BANK_LOADED = False

def load_v72_bank(v72_models_dir=None):
    global _BANK_LOADED
    if _BANK_LOADED:
        return
    if v72_models_dir is None:
        v72_models_dir = _DIR.parents[1] / "v72" / "models"
    v72_models_dir = Path(v72_models_dir)
    bank = np.zeros((2, 5, 6, 36), dtype=np.float32)
    for same in (0, 1):
        for seed in range(5):
            data = np.load(v72_models_dir / f"{seed}-{same}.npz")
            bank[same, seed] = data["w"].astype(np.float32)
    bank = np.ascontiguousarray(bank, dtype=np.float32)
    _lib.weights74(bank.ctypes.data)
    _BANK_LOADED = True

def set_threads(n):
    if int(n) < 1:
        raise ValueError(n)
    _lib.set74(int(n))

class WorldMA:
    """Unified single-seat / multi-seat / mixed-partner vectorized Tidewatch world."""
    def __init__(self, n):
        self.n = int(n)
        if self.n <= 0:
            raise ValueError(n)
        self._state = np.empty((self.n, _lib.bytes74()), dtype=np.uint8)
        self._ptr = self._state.ctypes.data
        self._ready = False

    def reset(self, first, ctrl_mask=15, npc_type=0, group=0):
        n = self.n
        cm = np.broadcast_to(np.asarray(ctrl_mask, dtype=np.int32), (n,)).copy()
        nt = np.broadcast_to(np.asarray(npc_type, dtype=np.int32), (n,)).copy()
        gp = np.broadcast_to(np.asarray(group, dtype=np.int32), (n,)).copy()
        if (nt == 1).any():
            load_v72_bank()
        self._x = np.zeros((n, 10, 20), dtype=np.float32)
        self._phys = np.zeros((n, 10, 4), dtype=np.float32)
        self._log = np.zeros((n, 10, 168), dtype=np.uint8)
        self._result = self._x.ctypes.data
        self._phys_ptr = self._phys.ctypes.data
        self._trace = self._log.ctypes.data

        obs = np.empty((n, 192), dtype=np.float32)
        priv = np.empty((n, 56), dtype=np.float32)
        seat = np.empty((n,), dtype=np.int32)
        ep = np.empty((n,), dtype=np.int32)
        _lib.reset74(
            self._ptr, n, int(first),
            cm.ctypes.data, nt.ctypes.data, gp.ctypes.data,
            obs.ctypes.data, priv.ctypes.data, seat.ctypes.data, ep.ctypes.data,
            self._result, self._phys_ptr, self._trace
        )
        self._ready = True
        return obs, priv, seat, ep

    def reset_single(self, first, group=0, transfer=False):
        cm = (1 << (np.arange(self.n, dtype=np.int32) % 4)).astype(np.int32)
        return self.reset(first, ctrl_mask=cm, npc_type=1 if transfer else 0, group=group)

    def step(self, action_int32):
        if not self._ready:
            raise RuntimeError("reset required")
        n = self.n
        a = np.ascontiguousarray(action_int32, dtype=np.int32)
        if a.shape != (n,):
            raise ValueError(a.shape)
        obs = np.empty((n, 192), dtype=np.float32)
        priv = np.empty((n, 56), dtype=np.float32)
        seat = np.empty((n,), dtype=np.int32)
        ep = np.empty((n,), dtype=np.int32)
        rew4 = np.empty((n, 4), dtype=np.float32)
        done = np.empty((n,), dtype=bool)
        bad = _lib.step74(
            self._ptr, n, a.ctypes.data,
            obs.ctypes.data, priv.ctypes.data, seat.ctypes.data, ep.ctypes.data,
            rew4.ctypes.data, done.ctypes.data,
            self._result, self._phys_ptr, self._trace
        )
        if bad:
            self._ready = False
            raise ValueError(f"Illegal action {a[bad-1]} in active slot {bad-1}, reset required")
        return obs, priv, seat, ep, rew4, done

    def results(self):
        if not self._ready:
            raise RuntimeError("reset required")
        return self._x.copy(), self._phys.copy(), self._log.copy()
