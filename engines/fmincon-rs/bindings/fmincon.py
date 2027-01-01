"""NumPy adapter for the local release library."""

import ctypes as ct
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

D, S, V = ct.c_double, ct.c_size_t, ct.c_void_p
P = ct.POINTER(D)
Eval = ct.CFUNCTYPE(D, V, P, P, P, P)
Hess = ct.CFUNCTYPE(None, V, P, P, P)
METHODS = (
    "active",
    "ip",
    "linear-active",
    "linear-ip",
    "trf",
    "lm",
    "root-trf",
    "root-lm",
    "barrier",
    "sqp",
)
STATUS = ("converged", "limit", "numerical", "infeasible", "stalled", "invalid")


class Input(ct.Structure):
    _fields_ = [("method", ct.c_int), ("hessian", ct.c_int)]
    _fields_ += [(k, S) for k in ("n", "m", "eq", "r", "max_iter")]
    _fields_ += [("tol", D)]
    _fields_ += [(k, P) for k in ("x", "lower", "upper", "matrix", "vector", "a", "b")]
    _fields_ += [("ctx", V), ("eval", Eval), ("hess", Hess)]


class Report(ct.Structure):
    _fields_ = [("value", D), ("optimality", D), ("violation", D), ("iterations", S)]


_name = {"darwin": "libfmincon_core.dylib", "win32": "fmincon_core.dll"}.get(
    sys.platform, "libfmincon_core.so"
)
_path = Path(__file__).resolve().parents[1] / "target" / "release" / _name
_solve = ct.CDLL(os.environ.get("FMINCON_LIB", str(_path))).fm_solve
_solve.argtypes = [ct.POINTER(Input), ct.POINTER(Report)]
_solve.restype = ct.c_int


def solve(
    method,
    x0,
    *,
    lower=-np.inf,
    upper=np.inf,
    matrix=None,
    vector=None,
    a=None,
    b=None,
    eq=0,
    fun=None,
    m=0,
    r=0,
    hessian="bfgs",
    tol=1e-8,
    max_iter=200,
):
    """See fmincon.h for dimensions. fun returns (residual, J) or (f, g, c, J)."""
    x = np.array(x0, dtype=float, order="C", copy=True)
    if x.ndim != 1 or not x.size:
        raise ValueError("x0 must be a nonempty vector")
    n = x.size
    mid = METHODS.index(method)
    if mid < 4:
        if vector is None or matrix is None or (a is None) != (b is None):
            raise ValueError("supply matrix, vector and optional paired a, b")
        m = 0 if b is None else len(b)
        r = n if mid < 2 else len(vector)
    elif fun is None:
        raise ValueError("missing fun")
    if not (0 <= eq <= m and r >= 0 and 0 <= max_iter <= sys.maxsize):
        raise ValueError("invalid dimensions or iteration limit")
    if 4 <= mid < 8 and (m or not r):
        raise ValueError("least squares requires r > 0 and m = 0")
    if max(m, r) > sys.maxsize:
        raise ValueError("dimension overflow")
    keep = []

    def ptr(v, shape, broadcast=False):
        if v is None:
            return P()
        arr = np.require(
            np.broadcast_to(v, shape) if broadcast else v,
            dtype=float,
            requirements=["C", "A"],
        )
        if arr.shape != shape:
            raise ValueError(f"expected shape {shape}, got {arr.shape}")
        keep.append(arr)
        return arr.ctypes.data_as(P)

    def put(dst, v, shape):
        arr = np.asarray(v, dtype=float)
        if arr.size or np.prod(shape):
            if arr.shape != shape:
                raise ValueError(f"callback expected shape {shape}, got {arr.shape}")
            np.ctypeslib.as_array(dst, shape=shape)[:] = arr

    errors = []

    @Eval
    def evaluate(_, xx, g, c, j):
        try:
            result = fun(np.ctypeslib.as_array(xx, (n,)).copy())
            if mid < 8:
                residual, jac = result
                put(g, residual, (r,))
                put(j, jac, (r, n))
                return 0.0
            value, grad, cons, jac = result
            put(g, grad, (n,))
            put(c, cons, (m,))
            put(j, jac, (m, n))
            return float(value)
        except BaseException as exc:  # noqa: BLE001 - re-raise after returning from C
            errors.append(exc)
            g[0] = np.nan
            return np.nan

    @Hess
    def second(_, xx, lam, h):
        try:
            value = hessian(
                np.ctypeslib.as_array(xx, (n,)).copy(),
                np.ctypeslib.as_array(lam, (m,)).copy(),
            )
            put(h, value, (n, n))
        except BaseException as exc:  # noqa: BLE001 - re-raise after returning from C
            errors.append(exc)
            h[0] = np.nan

    hid = 1 if callable(hessian) else {"bfgs": 0, "sr1": 2}[hessian]
    problem = Input(
        mid,
        hid,
        n,
        m,
        eq,
        r,
        max_iter,
        tol,
        ptr(x, (n,)),
        ptr(lower, (n,), True),
        ptr(upper, (n,), True),
        ptr(matrix, (r, n)),
        ptr(vector, (r,)),
        ptr(a, (m, n)),
        ptr(b, (m,)),
        None,
        evaluate,
        second,
    )
    out = Report()
    status = _solve(ct.byref(problem), ct.byref(out))
    if errors:
        raise errors[0]
    if status == 5:
        raise ValueError("invalid problem")
    return SimpleNamespace(
        x=x,
        status=STATUS[status],
        success=status == 0,
        **{name: getattr(out, name) for name, _ in out._fields_},
    )


def linear_inference(
    matrix, vector, *, kind="HC3", groups=None, lags=None, draws=999, seed=None
):
    """Unrestricted full-rank OLS only. Supply any intercept explicitly."""
    a, y = np.asarray(matrix, float), np.asarray(vector, float)
    if (
        a.ndim != 2
        or y.shape != (len(a),)
        or not np.isfinite(a).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("expected finite matrix and response vector")
    n, p = a.shape
    if not 0 < p < n or np.linalg.matrix_rank(a) != p:
        raise ValueError("inference requires full column rank and positive residual df")
    fit = solve("linear-active", np.zeros(p), matrix=a, vector=y)
    if not fit.success:
        raise ArithmeticError(fit.status)
    q, r = np.linalg.qr(a)
    influence = np.linalg.solve(r, q.T)
    err = y - a @ fit.x
    leverage = np.einsum("ij,ij->i", q, q)
    scores = influence * err
    if kind in ("HC0", "HC1", "HC2", "HC3"):
        if kind == "HC1":
            scores *= np.sqrt(n / (n - p))
        elif kind in ("HC2", "HC3"):
            if np.any(1 - leverage <= np.finfo(float).eps * n):
                raise ValueError("unit leverage")
            scores /= (1 - leverage) ** (0.5 if kind == "HC2" else 1)
        cov = scores @ scores.T
    elif kind in ("CRV1", "CRV2", "CRV3"):
        labels = np.asarray(groups, dtype=object)
        if labels.shape != (n,) or any(
            v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v))
            for v in labels
        ):
            raise ValueError("one nonmissing cluster label per row required")
        ids = np.unique(labels, return_inverse=True)[1].reshape(-1)
        count = ids.max() + 1
        if count < 2:
            raise ValueError("at least two clusters required")
        cluster = np.zeros((count, p))
        if kind == "CRV1":
            np.add.at(cluster, ids, scores.T)
            scale = count / (count - 1) * (n - 1) / (n - p)
        else:
            # Apply (I - Q_g Q_g')^(-1/2) or its square via thin SVD.
            for i in range(count):
                mask = ids == i
                u, s, _ = np.linalg.svd(q[mask], full_matrices=False)
                if np.any(1 - s * s <= np.finfo(float).eps * n):
                    raise ValueError("singular leave-cluster-out design")
                adj = (1 - s * s) ** (-0.5 if kind == "CRV2" else -1) - 1
                e = err[mask]
                cluster[i] = influence[:, mask] @ (e + u @ (adj * (u.T @ e)))
            scale = (count - 1) / count if kind == "CRV3" else 1
        cov = scale * (cluster.T @ cluster)
    elif kind == "HAC":
        if not isinstance(lags, int) or not 0 <= lags < n:
            raise ValueError("supply an integer lag count in [0, n)")
        cov = scores @ scores.T
        for j in range(1, lags + 1):
            cross = scores[:, j:] @ scores[:, :-j].T
            cov += (1 - j / (lags + 1)) * (cross + cross.T)
    elif kind == "bootstrap":
        if not isinstance(draws, int) or draws < 2:
            raise ValueError("at least two pairs resamples required")
        rng = np.random.default_rng(seed)
        betas = np.empty((draws, p))
        for i in range(draws):
            take = rng.integers(n, size=n)
            beta, _, rank, _ = np.linalg.lstsq(a[take], y[take], rcond=None)
            if rank < p:
                raise ValueError("rank-deficient bootstrap draw")
            betas[i] = beta
        cov = np.atleast_2d(np.cov(betas, rowvar=False))
    else:
        raise ValueError("unknown covariance estimator")
    if not np.isfinite(cov).all() or np.any(np.diag(cov) < 0):
        raise ArithmeticError("invalid covariance")
    fit.covariance = cov
    fit.se = np.sqrt(np.diag(cov))
    fit.leverage = leverage
    fit.residuals = err
    return fit
