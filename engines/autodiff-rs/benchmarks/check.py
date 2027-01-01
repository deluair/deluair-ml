"""Verify real-data derivatives before writing local measurements."""
import ast
import gzip
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import statsmodels.api as sm
from scipy.optimize import rosen, rosen_der, rosen_hess_prod

DATA = Path("data/ff49_daily_2000_2026.csv.gz")
PARAMS = np.array([0.0005, 0.05, 0.08, 0.86])
LIMIT = 1e-10


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def compare(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError((a.shape, b.shape))
    error = np.max(np.abs(a - b)).item()
    if not error <= LIMIT:
        raise ValueError(f"maximum absolute difference {error}")
    return error


def check_cli():
    x = np.array([-1.25, 1.0, 0.75, -0.5, 2.0])
    lines = command("target/release/autodiff", *map(str, x)).splitlines()
    expected = [rosen(x), rosen_der(x), rosen_hess_prod(x, np.ones_like(x))]
    for line, ref in zip(lines, expected, strict=True):
        np.testing.assert_array_equal(ast.literal_eval(line.split(" = ")[1]), ref)


def panel():
    digests = {}
    for blob, name in [(DATA.read_bytes(), DATA.name), (gzip.decompress(DATA.read_bytes()), DATA.stem)]:
        digests[name] = hashlib.sha256(blob).hexdigest()
        if f"| {name} | `{digests[name]}` |" not in Path("data/MANIFEST.md").read_text():
            raise ValueError(f"unexpected checksum for {name}")
    with gzip.open(DATA, "rt") as f:
        names = f.readline().strip().split(",")[1:]
        raw = np.loadtxt(f, delimiter=",")
    if (raw.shape != (6748, 50) or len(set(names)) != 49 or
            not np.all(np.diff(raw[:, 0]) > 0) or not np.isfinite(raw).all()):
        raise ValueError("invalid panel")
    return names, np.ascontiguousarray(raw[:, 1:]), digests


def numpy_kernel(paths, p):
    w, a, g, b = p
    m = paths.shape[1]
    h = np.full(m, .01, dtype=p.dtype)
    dh = np.zeros((4, m), dtype=p.dtype)
    loss = np.zeros_like(h)
    grad = np.zeros_like(dh)
    for row in paths:
        x = row * 10.
        q = x * x
        neg = q * (x < 0.)
        e = h - q
        loss += e * e
        grad += (2. * e) * dh
        dh *= b
        dh[0] += 1.
        dh[1] += q
        dh[2] += neg
        dh[3] += h
        h = w + a*q + g*neg + b*h
    return np.column_stack((loss, grad.T)) / len(paths)


def measure(paths):
    ms = []
    for i in range(12):
        start = time.perf_counter_ns()
        values = numpy_kernel(paths, PARAMS)
        dt = (time.perf_counter_ns() - start) / 1e6
        if i >= 3:
            ms.append(dt)
    return {"ms": ms, "values": values.tolist()}


def fit_checks(paths, names):
    y, a, b = paths[:, [names.index(k) for k in ("Banks", "Insur", "Fin")]].T
    model = sm.OLS(y, sm.add_constant(np.column_stack((a, b)))).fit()
    checks = {}
    for method in ["HC0", "HC1", "HC2", "HC3", "HAC:5"]:
        ref = (model.get_robustcov_results(cov_type="HAC", maxlags=5, use_correction=False)
               if method.startswith("HAC") else model.get_robustcov_results(cov_type=method))
        fit = json.loads(command("target/release/fit", DATA, method, "Banks", "Insur", "Fin"))
        checks[method] = max(compare(fit["coefficients"], ref.params), compare(fit["se"], ref.bse))
        if method == "HC3":
            empirical = fit
    # Explicit cluster blocks on a real subsample check the low-rank implementation.
    test = Path("target/groups.json")
    groups = np.arange(240) // 12
    test.write_text(json.dumps([dict(y=r, x=s, group=int(k)) for r, s, k in zip(y, a, groups)]))
    x = sm.add_constant(a[:240])
    inv = np.linalg.pinv(x)
    resid = y[:240] - x @ inv @ y[:240]
    for kind, power, scale in [("CRV1", 0, 20/19*239/238), ("CRV2", -.5, 1), ("CRV3", -1, 19/20)]:
        var = np.zeros(2)
        for group in np.unique(groups):
            ix = groups == group
            d, q = np.linalg.eigh(np.eye(12) - x[ix] @ inv[:, ix])
            adjusted = q @ ((d**power) * (q.T @ resid[ix]))
            var += (inv[:, ix] @ adjusted)**2
        fit = json.loads(command("target/release/fit", test, kind+":group", "y", "x"))
        checks[kind] = compare(fit["se"], np.sqrt(scale*var))
    deficient = json.loads(command("target/release/fit", DATA, "HC0", "Banks", "Insur", "Insur"))
    if deficient["rank"] != 2:
        raise ValueError("rank deficiency not detected")
    checks["rank_deficient"] = compare(deficient["coefficients"], np.linalg.lstsq(
        np.column_stack((np.ones_like(a), a, a)), y, rcond=None)[0])
    return {"banks": empirical, "max_abs_errors": checks}


def sparse_checks(r, matrices):
    q = (10*r)**2
    z = np.log(.01 + q)
    ratio = q*np.exp(-z)
    dz = np.diff(z, prepend=z[0])
    n = len(r)
    result = {}
    for kind, data in matrices.items():
        hessian = kind == "hessian"
        expected = []
        cols = []
        offsets = [0]
        for i in range(n):
            if i:
                cols.append(i-1)
                expected.append(-1 if hessian else -dz[i])
            cols.append(i)
            if hessian:
                expected.append(.5*ratio[i] + int(i > 0) + int(i+1 < n))
                if i+1 < n:
                    cols.append(i+1)
                    expected.append(-1)
            else:
                expected.append(.5*(1-ratio[i]) + dz[i])
            offsets.append(len(cols))
        if data["rows"] != offsets or data["cols"] != cols:
            raise ValueError("incorrect structural pattern")
        result[kind] = {"nnz": len(cols), "colors": data["colors"],
                        "max_abs_error": compare(expected, data["values"])}
    return result


def main():
    check_cli()
    names, paths, digests = panel()
    raw = Path("target/series.bin")
    paths.T.tofile(raw)
    args = (raw, str(len(names)), str(len(paths)))
    rust = json.loads(command("target/release/kernel", DATA))
    if rust["columns"] != names or rust["rows"] != len(paths) or rust["parameters"] != PARAMS.tolist():
        raise ValueError("panel or parameter mismatch")
    engines = {"Rust": rust, "Clang": json.loads(command("target/reference", *args)),
               "NumPy": measure(paths)}
    r_version = None
    if shutil.which("Rscript"):
        r_version = command("Rscript", "--version")
        r = np.array(command("Rscript", "--vanilla", "benchmarks/reference.R", *args).split(), float)
        engines["R"] = {"ms": r[:9].tolist(), "values": r[9:].reshape(-1, 5).tolist()}
    for name, result in engines.items():
        times = result["ms"]
        if len(times) != 9 or not np.all(np.isfinite(times)) or min(times) <= 0:
            raise ValueError("invalid samples")
        result["median_ms"] = statistics.median(times)
        result["rust_speedup"] = result["median_ms"] / rust["median_ms"]
        result["max_abs_error"] = compare(result["values"], rust["values"])
        result["checksum"] = np.mean(result["values"], axis=0).tolist()
        result["checksum_max_abs_error"] = compare(result["checksum"], rust["checksum"])
        print(name, result["median_ms"], "ms", result["rust_speedup"], "x", result["max_abs_error"])
    audit = json.loads(command("target/release/audit", DATA, "Banks"))
    tape = np.array(audit["values"], float)
    complex_p = PARAMS + 1e-20j * np.array(audit["direction"])
    hv = numpy_kernel(paths, complex_p).imag[:, 1:] / 1e-20
    report = {
        "utc": datetime.now(timezone.utc).isoformat(), "host": platform.platform(),
        "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin" else platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(), "rustc": command("rustc", "-V"),
        "rustflags": os.environ.get("RUSTFLAGS"), "clang": command("clang", "--version").splitlines()[0],
        "c_flags": os.environ["C_FLAGS"], "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "statsmodels": sm.__version__, "R": r_version,
        "sha256": digests, "observations": int(paths.size), "warmups": 3,
        "kernel": "GJR one-step variance MSE and gradient by industry, decimal returns times 10",
        "engines": engines,
        "audit": {"direction": audit["direction"], "reverse_max_abs_error": compare(tape[:, :5], rust["values"]),
                  "hvp_complex_step_max_abs_error": compare(tape[:, 5:], hv), "hvp": tape[:, 5:].tolist()},
        "banks_sparse": sparse_checks(paths[:, names.index("Banks")], audit["sparse"]),
        "regression": fit_checks(paths, names),
    }
    Path("benchmarks/results.json" if "--record" in sys.argv else "target/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
