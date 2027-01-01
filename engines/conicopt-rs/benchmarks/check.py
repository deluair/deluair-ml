"""Compare solver outputs and time fixed-work ADMM sweeps in each runtime."""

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
import tempfile
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix, csr_matrix

DATA = Path("data/ff49_daily_2000_2026.csv.gz")
CLI = "target/release/conicopt"
STEPS = 224
CAP = 0.02
THREADS = min(6, os.cpu_count() or 1)
RUNS = 9
WARMUP = 2


def output(*argv):
    return subprocess.check_output(argv, text=True).strip()


def compare_cli():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "problem.lp"

        def check(method, expected_x, objective):
            lines = output("target/release/conicopt", method, path).splitlines()
            fields = dict(line.split(" ", 1) for line in lines)
            np.testing.assert_allclose(
                float(fields["objective"]), objective, rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                ast.literal_eval(fields["x"]), expected_x, rtol=0, atol=1e-10
            )

        path.write_text("""Maximize
 obj: 3 x + 2 y + 7
Subject To
 cap: x + y <= 4
Bounds
 0 <= x <= 2
 0 <= y <= 3
End
""")
        lp = linprog([-3, -2], A_ub=[[1, 1]], b_ub=[4], bounds=[(0, 2), (0, 3)])
        assert lp.success
        for mode in ("simplex", "crossover", "admm", "ipm"):
            check(mode, lp.x, 7 - lp.fun)

        path.write_text("""Minimize
 obj: -3 x -2 y + [ 2 x^2 + 2 x * y + 2 y^2 ] / 2
Subject To
 cap: x + y <= 4
Bounds
 0 <= x <= 2
 0 <= y <= 3
End
""")
        qp = minimize(
            lambda v: v[0] ** 2 + v[0] * v[1] + v[1] ** 2 - 3 * v[0] - 2 * v[1],
            [0.0, 0.0],
            jac=lambda v: [2 * v[0] + v[1] - 3, v[0] + 2 * v[1] - 2],
            method="SLSQP",
            bounds=[(0, 2), (0, 3)],
            constraints={"type": "ineq", "fun": lambda v: 4 - sum(v)},
            options={"ftol": 1e-14},
        )
        assert qp.success
        for mode in ("admm", "ipm"):
            check(mode, qp.x, qp.fun)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def max_abs(x):
    return float(np.abs(x).max())


def csc(mat):
    a = csc_matrix(mat)
    return {
        "m": a.shape[0],
        "n": a.shape[1],
        "colptr": a.indptr.tolist(),
        "rowval": a.indices.tolist(),
        "nzval": a.data.tolist(),
    }


def check_worst_day(r, dates):
    # Minimize the largest daily loss of a single fully invested long-only allocation.
    t, n = r.shape
    loss = np.column_stack((r, np.ones(t)))
    budget = np.r_[np.ones(n), 0.0]
    q = np.r_[np.zeros(n), 1.0]
    optimum = linprog(
        q,
        A_ub=-loss,
        b_ub=np.zeros(t),
        A_eq=budget[None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * n + [(None, None)],
        method="highs-ds",
    )
    assert optimum.success, optimum.message
    model = {
        "p": csc(np.zeros((n + 1, n + 1))),
        "q": q.tolist(),
        "a": csc(np.vstack((budget, np.eye(n, n + 1), loss))),
        "lower": [1.0] + [0.0] * (t + n),
        "upper": [1.0] + [None] * (t + n),
    }
    stats = {
        "scipy_minimax_loss": float(optimum.fun),
        "equal_worst_return": float(r.mean(axis=1).min()),
        "equal_worst_date": int(dates[r.mean(axis=1).argmin()]),
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "worst_day.json"
        path.write_text(json.dumps(model))
        for mode in ("simplex", "crossover", "ipm"):
            fields = dict(
                line.split(" ", 1) for line in output(CLI, mode, path).splitlines()
            )
            x = np.asarray(ast.literal_eval(fields["x"]))
            daily = r @ x[:-1]
            diff = abs(float(fields["objective"]) - optimum.fun)
            violation = max(
                abs(x[:-1].sum() - 1), -x[:-1].min(), abs(daily.min() + x[-1])
            )
            assert max(diff, violation) <= 1e-10, (mode, diff, violation)
            stats[mode] = {
                "max_violation": float(violation),
                "objective_diff": float(diff),
                "worst_return": float(daily.min()),
            }
            if mode == "simplex":
                stats["binding_dates"] = dates[np.abs(daily + x[-1]) < 1e-10].tolist()
                stats["weights"] = x[:-1].tolist()
                prices = np.asarray(ast.literal_eval(fields["shadow_prices"]))[-t:]
                assert abs(prices.sum() - 1) <= 1e-10 and prices.min() >= -1e-10
                stats["total_daily_shadow_price"] = float(prices.sum())
    return stats


def check_minvar(returns, names):
    stats = json.loads(output(CLI, "minvar", DATA))
    t, n = returns.shape
    assert stats["dates"] == t and stats["skipped"] == 0 and stats["columns"] == names
    assert stats["rank"] == np.linalg.matrix_rank(returns - returns.mean(axis=0))
    cov = np.cov(returns, rowvar=False)
    p = cov / np.linalg.eigvalsh(cov)[-1]
    fit = minimize(
        lambda x: 0.5 * x @ p @ x,
        np.full(n, 1 / n),
        jac=lambda x: p @ x,
        method="SLSQP",
        bounds=[(0, None)] * n,
        constraints={
            "type": "eq",
            "fun": lambda x: x.sum() - 1,
            "jac": lambda x: np.ones_like(x),
        },
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert fit.success, fit.message
    # Refine SLSQP's active set with the equality KKT equations and verify signs.
    active = fit.x > 1e-7
    w = np.zeros(n)
    v = np.linalg.solve(p[np.ix_(active, active)], np.ones(active.sum()))
    w[active] = v / v.sum()
    gradient = p @ w
    assert w.min() >= 0 and abs(w.sum() - 1) <= 1e-12
    assert max_abs(gradient[active] - gradient.min()) <= 1e-12
    stats["scipy_kkt_max_weight_diff"] = max_abs(w - stats["weights"])
    stats["variance_abs_diff"] = abs(float(w @ cov @ w) - stats["daily_variance"])
    assert (
        max(
            stats["scipy_kkt_max_weight_diff"],
            stats["variance_abs_diff"],
            *stats["residuals"].values(),
        )
        <= 1e-10
    )
    stats["equal_daily_variance"] = float(returns.mean(axis=1).var(ddof=1))
    stats["positive_weights_above_1e-10"] = int((w > 1e-10).sum())
    stats["largest_weight_column"] = names[int(w.argmax())]
    with tempfile.TemporaryDirectory() as tmp:
        model = {
            "p": csc(np.triu(p)),
            "q": [0.0] * n,
            "a": csc(np.vstack([np.ones(n), np.eye(n)])),
            "lower": [1.0] + [0.0] * n,
            "upper": [1.0] + [None] * n,
        }
        path = Path(tmp) / "covariance.json"
        path.write_text(json.dumps(model))
        for mode in ("ipm", "admm"):
            fields = dict(
                line.split(" ", 1) for line in output(CLI, mode, path).splitlines()
            )
            stats[mode + "_json_objective_diff"] = abs(
                float(fields["objective"]) - 0.5 * w @ p @ w
            )
            assert stats[mode + "_json_objective_diff"] <= 1e-10
            assert max(json.loads(fields["residuals"]).values()) <= 1e-10
    return stats


def independent_solution(r):
    # Every date has its own equality multiplier. Its clipped row sum is monotone.
    left, right = r.min(axis=1, keepdims=True) - CAP, r.max(axis=1, keepdims=True) + CAP
    for _ in range(64):
        mid = (left + right) / 2
        positive = np.clip(r - mid, -CAP, CAP).sum(axis=1, keepdims=True) > 0
        left = np.where(positive, mid, left)
        right = np.where(positive, right, mid)
    z = np.clip(r - mid, -CAP, CAP)
    return np.stack((z, 2 * (r - mid - z)))


def native(binary, source, dest, shape, runs):
    args = [binary, source, dest, str(CAP), str(STEPS), str(THREADS), str(runs)]
    if binary == "target/reference":
        args.extend(map(str, shape))
    samples = [
        (int(ns), h) for ns, h in (line.split() for line in output(*args).splitlines())
    ]
    assert len(samples) == runs
    result = np.fromfile(dest, dtype="<f8").reshape(2, *shape)
    return samples, result


def python_runs(r, sparse):
    cost = np.ascontiguousarray(2 * r.T)
    n, t = cost.shape
    inv = 1 / n
    z, y, b = (np.empty_like(cost) for _ in range(3))
    mean = np.empty(t)
    aggregate = csr_matrix(np.ones((1, n)))
    samples = []
    for run in range(RUNS + WARMUP):
        z.fill(0)
        y.fill(0)
        start = time.perf_counter_ns()
        for _ in range(STEPS):
            np.subtract(z, y, out=b)
            b += cost
            b *= 1 / 3
            if sparse:
                mean = (aggregate @ b)[0]
            else:
                np.sum(b, axis=0, out=mean)
            mean *= inv
            b += y
            b -= mean
            np.clip(b, -CAP, CAP, out=z)
            np.subtract(b, z, out=y)
        ns = time.perf_counter_ns() - start
        if run >= WARMUP:
            result = np.ascontiguousarray(np.stack((z.T, y.T)), dtype="<f8")
            samples.append((ns, digest(result)))
    return samples, result


def benchmark(r):
    runs = {name: [] for name in ("rust", "clang", "numpy", "scipy_csr")}
    values = {}
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "returns.bin"
        dest = Path(tmp) / "output.bin"
        r.tofile(src)
        engines = [
            ("rust", "target/release/kernel", DATA),
            ("clang", "target/reference", src),
        ]
        # Alternate native order. Each new process runs two untimed warmups.
        for batch, count in enumerate((3, 3, 3)):
            for name, binary, source in engines[:: 1 if batch % 2 == 0 else -1]:
                samples, result = native(binary, source, dest, r.shape, count)
                if name in values:
                    np.testing.assert_array_equal(result, values[name])
                runs[name].extend(samples)
                values[name] = result
    for name in ("numpy", "scipy_csr"):
        runs[name], values[name] = python_runs(r, name == "scipy_csr")

    exact = independent_solution(r)
    reference = values["rust"]
    medians = {k: statistics.median(ns for ns, _ in v) / 1e6 for k, v in runs.items()}
    comparisons = {}
    for name, samples in runs.items():
        assert len(samples) == RUNS and all(ns > 0 for ns, _ in samples)
        assert len({h for _, h in samples}) == 1
        result = values[name]
        vs_rust = max_abs(result - reference)
        vs_exact = max_abs(result - exact)
        neutrality = max_abs(result[0].sum(axis=1))
        assert np.isfinite(result).all() and max(vs_rust, vs_exact, neutrality) <= 1e-10
        comparisons[name] = {
            "samples_ns": [ns for ns, _ in samples],
            "median_ms": medians[name],
            "reference_over_rust": medians[name] / medians["rust"],
            "sha256_z_dual": digest(result),
            "max_abs_vs_rust": vs_rust,
            "max_abs_vs_bisection": vs_exact,
            "max_abs_daily_sum": neutrality,
        }
    return {
        "kernel": "neutral bounded least squares, ADMM rho=1",
        "steps": STEPS,
        "variables": r.size,
        "cap": CAP,
        "dates": r.shape[0],
        "industries": r.shape[1],
        "at_cap": int((np.abs(reference[0]) == CAP).sum()),
        "objective": float(np.square(reference[0] - r).sum()),
        "native_threads": THREADS,
        "runs": RUNS,
        "native_batches": [3, 3, 3],
        "warmups_per_process": WARMUP,
        "engines": comparisons,
    }


def main():
    compare_cli()
    raw = gzip.decompress(DATA.read_bytes())
    manifest = Path("data/MANIFEST.md").read_text()
    hashes = {"csv": digest(raw), "gzip": digest(DATA.read_bytes())}
    assert all(h in manifest for h in hashes.values())
    names = raw.splitlines()[0].decode().split(",")[1:]
    panel = np.loadtxt(DATA, delimiter=",", skiprows=1)
    dates = panel[:, 0].astype(int)
    r = np.ascontiguousarray(panel[:, 1:])
    assert (dates[0], dates[-1]) == (20000103, 20261030) and (np.diff(dates) > 0).all()
    assert r.shape == (6748, 49) and np.isfinite(r).all()
    stats = check_minvar(r, names)
    worst_day = check_worst_day(r, dates)
    stats["worst_return"] = float((r @ stats["weights"]).min())
    worst_day["daily_variance"] = float((r @ worst_day["weights"]).var(ddof=1))
    bench = benchmark(r)
    darwin = platform.system() == "Darwin"
    data = {
        "utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
        if darwin
        else platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "rustc": output("rustc", "-V"),
        "dependencies": {
            pkg["name"]: pkg["version"]
            for pkg in tomllib.loads(Path("Cargo.lock").read_text())["package"]
            if pkg["name"] in {"osqp", "highs-sys", "nalgebra", "clarabel"}
        },
        "native_tile_dates": 16,
        "python_blas_threads": int(os.environ["OPENBLAS_NUM_THREADS"]),
        "rustflags": os.environ["RUSTFLAGS"],
        "clang": output("clang", "--version").splitlines()[0],
        "clang_flags": os.environ["CLANG_FLAGS"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "Rscript": shutil.which("Rscript"),
        "stata-se": shutil.which("stata-se"),
        "dataset": str(DATA),
        "sha256": hashes,
        "minvar": stats,
        "worst_day": worst_day,
        **bench,
    }
    report = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if sys.argv[1:] == ["--record"]:
        Path("benchmarks/results.json").write_text(report)
    for name, item in data["engines"].items():
        print(
            name,
            item["median_ms"],
            "ms",
            item["reference_over_rust"],
            "x",
            "max delta",
            item["max_abs_vs_rust"],
            "vs bisection",
            item["max_abs_vs_bisection"],
        )


if __name__ == "__main__":
    main()
