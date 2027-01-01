"""Borrow native float64, Fortran-contiguous matrices for the duration of run()."""

import ctypes as ct
from pathlib import Path
import sys

import numpy as np

_ext = {"darwin": "dylib", "linux": "so", "win32": "dll"}[sys.platform]
_name = "grf_core" if sys.platform == "win32" else "libgrf_core"
_run = ct.CDLL(
    str(Path(__file__).resolve().parents[1] / f"target/release/{_name}.{_ext}")
).grf_run
_ptr = ct.POINTER(ct.c_double)
_run.argtypes = [_ptr, _ptr, ct.c_size_t, _ptr, ct.c_size_t, _ptr, ct.c_size_t]
_run.restype = ct.c_int


def run(
    op,
    train,
    p,
    query=None,
    *,
    arg=0,
    trees=500,
    seed=1,
    clustered=False,
    se=False,
    min_leaf=5,
):
    for a in (train, query) if query is not None else (train,):
        if (
            a.ndim != 2
            or a.dtype != np.float64
            or not a.flags.f_contiguous
            or not a.flags.aligned
            or not a.size
        ):
            raise ValueError("expected nonempty aligned Fortran float64 matrix")
    if query is not None and (query.shape[1] != p or op >= 7):
        raise ValueError("invalid query")
    n, cols = train.shape
    d = cols - p - int(clustered)
    m = n if query is None else query.shape[0]
    contrasts = d - 3
    if op == 4 and d == 2:
        arm = train[:, p + 1]
        if not np.all((arm >= 0) & (arm < n) & (arm == np.floor(arm))):
            raise ValueError("invalid arm")
        contrasts = int(arm.max())
    shape = {
        7: (p, 2),
        8: (1, 4),
        9: (n, 1),
        10: (n, d // 2),
        11: (1, 4),
        12: (2, 3),
    }.get(op, (m, (contrasts if op == 4 else 1) * (1 + int(se))))
    out = np.empty(shape, order="F")
    spec = (ct.c_double * 9)(op, n, p, arg, trees, seed, clustered, se, min_leaf)
    rc = _run(
        spec,
        train.ctypes.data_as(_ptr),
        train.size,
        query.ctypes.data_as(_ptr) if query is not None else None,
        0 if query is None else query.size,
        out.ctypes.data_as(_ptr),
        out.size,
    )
    if rc:
        raise ValueError(
            f"grf_run failed ({rc}), check layout, overlap and identification"
        )
    return out
