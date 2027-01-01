"""Local parity and in-process timing. Run via scripts/verify.sh."""

import datetime
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
import statsmodels.api as sm
from scipy import optimize

DATA = Path("data/ff49_daily_2000_2026.csv.gz")
CLI = "target/release/optmodel-cli"
RUNS = 9
WARMUPS = 2
TOL = 1e-10


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def solve(method, model, expected):
    result = subprocess.run(
        ["target/release/optmodel-cli", method],
        input=model,
        text=True,
        capture_output=True,
        check=True,
    )
    np.testing.assert_allclose(
        list(map(float, result.stdout.split())), expected, rtol=1e-6, atol=1e-6
    )


def parity():
    a = [[3, 2], [1, 3]]
    b = [17, 15]
    c = [-5, -4]
    model = """var 0 inf real
var 0 inf real
min x0 -5 * x1 -4 * +
le x0 3 * x1 2 * + 17 -
le x0 x1 3 * + 15 -
"""
    lp = optimize.linprog(c, A_ub=a, b_ub=b)
    assert lp.success
    for method in ("primal", "dual", "interior"):
        solve(method, model, [lp.fun, *lp.x])
    mip = optimize.milp(
        c, integrality=1, constraints=optimize.LinearConstraint(a, -np.inf, b)
    )
    assert mip.success
    solve("milp", model.replace("real", "int"), [mip.fun, *mip.x])
    qp = optimize.minimize(
        lambda x: x[0] ** 2 + 2 * x[1] ** 2,
        [1.0, 1.0],
        constraints={"type": "eq", "fun": lambda x: sum(x) - 3},
        tol=1e-12,
    )
    assert qp.success
    solve(
        "interior",
        """var 0 inf real
var 0 inf real
min x0 x0 * x1 x1 * 2 * +
eq x0 x1 + 3 -
""",
        [qp.fun, *qp.x],
    )
    solve("interior", "var 0 inf real\nmin x0\nsoc x0 | 3 | 4\n", [5.0, 5.0])
    nlp = optimize.minimize(
        lambda x: sum(x * x),
        [1.8, 0.8],
        bounds=[(0.1, 5)] * 2,
        constraints={"type": "eq", "fun": lambda x: x.prod() - 1},
        tol=1e-12,
    )
    assert nlp.success
    solve(
        "sqp",
        """var 0.1 5 real
var 0.1 5 real
min x0 x0 * x1 x1 * +
eq x0 x1 * 1 -
start 1.8 0.8
""",
        [nlp.fun, *nlp.x],
    )


def read_panel():
    packed = DATA.read_bytes()
    raw = gzip.decompress(packed)
    hashes = {
        "gzip_sha256": hashlib.sha256(packed).hexdigest(),
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
    }
    manifest = Path("data/MANIFEST.md").read_text()
    assert all(digest in manifest for digest in hashes.values())
    names = raw.splitlines()[0].decode().split(",")[1:]
    a = np.loadtxt(DATA, delimiter=",", skiprows=1)
    dates = a[:, 0].astype(np.int64)
    assert a.shape == (6748, 50) and len(set(names)) == 49
    assert np.isfinite(a).all() and (np.diff(dates) > 0).all()
    assert (dates[0], dates[-1]) == (20000103, 20261030)
    m = a[:, 1:].copy()
    info = dict(
        file=str(DATA),
        **hashes,
        rows=len(m),
        industries=len(names),
        observations=m.size,
        first_date=int(dates[0]),
        last_date=int(dates[-1]),
    )
    return m, dates, names, info


def tracking(m, dates, names):
    def fit(kind, *factors):
        return json.loads(command(CLI, "track", DATA, kind, "Banks", *factors))

    y = m[:, names.index("Banks")]
    x = sm.add_constant(m[:, [names.index("Insur"), names.index("Fin")]])
    model = sm.OLS(y, x).fit()
    year = dates // 10000
    reference = {f"hc{k}": getattr(model, f"HC{k}_se") for k in range(4)}
    reference["hac:5"] = model.get_robustcov_results(
        cov_type="HAC", maxlags=5, use_correction=False
    ).bse
    reference["crv1:4"] = model.get_robustcov_results(
        cov_type="cluster", groups=year, use_correction=True
    ).bse
    # Direct observation-space block correction, independent of Rust's rank-space solve.
    pinv = np.linalg.pinv(x)
    for k in (2, 3):
        var = np.zeros(x.shape[1])
        for group in np.unique(year):
            mask = year == group
            p = pinv[:, mask]
            h = x[mask] @ p
            d, u = np.linalg.eigh(np.eye(len(h)) - h)
            var += (p @ u @ ((u.T @ model.resid[mask]) / d ** ((k - 1) / 2))) ** 2
        reference[f"crv{k}:4"] = np.sqrt(var)
    fits = {}
    for name, expected in reference.items():
        result = fit(name, "Insur", "Fin")
        np.testing.assert_allclose(
            result["coefficients"], model.params, atol=TOL, rtol=0
        )
        np.testing.assert_allclose(
            result["standard_errors"], expected, atol=TOL, rtol=0
        )
        fits[name] = {
            "se": result["standard_errors"],
            "max_abs_error": float(np.max(abs(expected - result["standard_errors"]))),
        }
    deficient = fit("hc3", "Insur", "Insur", "Fin")
    assert deficient["rank"] == 3
    np.testing.assert_allclose(
        deficient["coefficients"],
        np.linalg.lstsq(x[:, [0, 1, 1, 2]], y, rcond=None)[0],
        atol=TOL,
        rtol=0,
    )
    boot = fit("pairs:99:42", "Insur", "Fin")
    assert (
        boot == fit("pairs:99:42", "Insur", "Fin") and min(boot["standard_errors"]) > 0
    )
    with tempfile.TemporaryDirectory() as folder:
        rows = [
            {"date": int(date), "Banks": float(row[0]), "Insur": float(row[1])}
            for date, row in zip(
                dates[:12], m[:12, [names.index("Banks"), names.index("Insur")]]
            )
        ]
        rows[0]["Insur"] = None
        rows[1]["Insur"] = "NaN"
        path = Path(folder) / "panel.json"
        path.write_text(json.dumps(rows))
        csv = path.with_suffix(".csv")
        csv.write_text(
            "date,Banks,Insur\n"
            + "".join(
                f"{r['date']},{r['Banks']},{'' if r['Insur'] is None else r['Insur']}\n"
                for r in rows
            )
        )
        values = [
            command(CLI, "allocate", f, "1", "0.8").splitlines() for f in (csv, path)
        ]
        assert values[0] == values[1] and json.loads(values[0][0])["dropped"] == 2
        for line, r in zip(values[0][1:], rows[2:], strict=True):
            weights = json.loads(line)["weights"]
            v = np.clip((1 + r["Banks"] - r["Insur"]) / 2, 0.2, 0.8)
            np.testing.assert_allclose(weights, [v, 1 - v], atol=TOL, rtol=0)
    return {
        "target": "Banks",
        "factors": ["Insur", "Fin"],
        "coefficients": result["coefficients"],
        "rmse": result["rmse"],
        "max_leverage": result["max_leverage"],
        "rank": result["rank"],
        "standard_errors": fits,
        "pairs_99_seed_42": boot["standard_errors"],
    }


def native(engine, workers, m):
    n, d = m.shape
    if engine == "Rust":
        raw = subprocess.check_output(["target/release/bench", DATA, str(workers)])
    else:
        raw = subprocess.check_output(
            ["target/reference", str(n), str(d), str(workers)], input=m.tobytes()
        )
    records = np.frombuffer(
        raw, dtype=[("ns", "<u8"), ("dual", "<f8", n), ("x", "<f8", (n, d))]
    )
    for ns, dual, x in records:
        yield int(ns), dual, x


def python_runs(m, scipy_solver):
    n = len(m)
    lo, hi = m.min(1) - 0.04, m.max(1)
    x = np.empty_like(m)
    dual = np.empty(n)

    def brent():
        for i, row in enumerate(m):
            dual[i] = optimize.brentq(
                lambda z, row=row: np.clip(row - z, 0.0, 0.04).sum() - 1.0,
                lo[i],
                hi[i],
                xtol=1e-16,
                rtol=1e-15,
            )
        np.subtract(m, dual[:, None], out=x)
        np.clip(x, 0.0, 0.04, out=x)

    def newton():
        l, h = lo.copy(), hi.copy()
        dual[:] = 0.5 * l + 0.5 * h
        for k in range(80):
            np.subtract(m, dual[:, None], out=x)
            np.clip(x, 0.0, 0.04, out=x)
            r = x.sum(axis=1) - 1.0
            active = np.abs(r) > 16 * np.finfo(float).eps
            if not active.any():
                return
            np.copyto(l, dual, where=r > 0)
            np.copyto(h, dual, where=r < 0)
            slope = ((x > 0) & (x < 0.04)).sum(axis=1)
            step = dual + r / np.maximum(slope, 1)
            ok = (slope > 0) & (step > l) & (step < h) & (k < 12)
            np.copyto(dual, np.where(ok, step, 0.5 * l + 0.5 * h), where=active)
        raise ArithmeticError("Newton limit")

    kernel = brent if scipy_solver else newton
    for i in range(WARMUPS + RUNS):
        start = time.perf_counter_ns()
        kernel()
        elapsed = time.perf_counter_ns() - start
        if i >= WARMUPS:
            yield elapsed, dual, x


def measure(runs, m, baseline):
    samples = []
    weights = (np.arange(m.size) % 127 + 1).reshape(m.shape) / 127
    errors = {
        "multiplier": 0.0,
        "allocation": 0.0,
        "checksum": 0.0,
        "budget": 0.0,
        "stationarity": 0.0,
    }
    for ns, t, x in runs:
        assert ns > 0 and np.isfinite(t).all() and np.isfinite(x).all()
        assert x.min() >= 0 and x.max() <= 0.04
        check = math.fsum((x * weights).ravel())
        if not baseline:
            baseline.update(dual=t.copy(), x=x.copy(), checksum=check)
        diffs = {
            "multiplier": np.max(abs(t - baseline["dual"])),
            "allocation": np.max(abs(x - baseline["x"])),
            "checksum": abs(check - baseline["checksum"]),
            "budget": np.max(abs(x.sum(axis=1) - 1.0)),
            "stationarity": np.max(abs(x - np.clip(m - t[:, None], 0.0, 0.04))),
        }
        for key, value in diffs.items():
            assert value <= TOL, (key, value)
            errors[key] = max(errors[key], float(value))
        samples.append(ns)
    assert len(samples) == RUNS
    return {
        "samples_ns": samples,
        "median_ms": statistics.median(samples) / 1e6,
        "weighted_checksum": check,
        "max_abs_errors": errors,
    }


def exact_positions(m, x):
    # All observed returns are integer basis points. Bracket the multiplier
    # between consecutive integers and distribute the remaining budget exactly.
    b = np.rint(m * 10000).astype(np.int64)
    np.testing.assert_array_equal(m, b / 10000)
    lo, hi = b.min(1) - 400, b.max(1)
    while (hi - lo).max() > 1:
        mid = (lo + hi) // 2
        above = np.clip(b - mid[:, None], 0, 400).sum(1) > 10000
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    v = b - hi[:, None]
    free = (v >= 0) & (v < 400)
    denominator = np.maximum(1, free.sum(1, keepdims=True))
    integer = np.clip(v, 0, 400)
    remainder = 10000 - integer.sum(1, keepdims=True)
    assert np.all((remainder >= 0) & (remainder < denominator))
    numerator = integer * denominator + free * remainder
    np.testing.assert_array_equal(numerator.sum(1, keepdims=True), 10000 * denominator)
    exact = numerator / (10000 * denominator)
    np.testing.assert_allclose(x, exact, atol=TOL, rtol=0)
    inside = (numerator > 0) & (numerator < 400 * denominator)
    return {
        "zero": int((numerator == 0).sum()),
        "capped": int((numerator == 400 * denominator).sum()),
        "interior": int(inside.sum()),
        "unconstrained_days": int(inside.all(1).sum()),
        "max_abs_error": float(abs(exact - x).max()),
    }


def benchmark(m):
    baseline = {}
    results = {}
    threads = min(6, os.cpu_count() or 1)
    for workers in sorted({1, threads}):
        for engine in ("Rust", "Clang"):
            results[f"{engine} ({workers})"] = measure(
                native(engine, workers, m), m, baseline
            )
    for name in ("NumPy", "SciPy Brent"):
        results[name] = measure(python_runs(m, name == "SciPy Brent"), m, baseline)
    for name, row in results.items():
        match = "Rust (1)" if name.endswith("(1)") else f"Rust ({threads})"
        row["rust_reference"] = match
        row["speedup_vs"] = row["median_ms"] / results[match]["median_ms"]
    return results, exact_positions(m, baseline["x"])


def hardware():
    if platform.system() == "Darwin":

        def query(key):
            return command("sysctl", "-n", key)

        return {
            "cpu": query("machdep.cpu.brand_string"),
            "physical_cores": int(query("hw.physicalcpu")),
            "ram_bytes": int(query("hw.memsize")),
        }
    return {
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
    }


def tables(report):
    data = report["data"]
    counts = report["positions"]
    fit = report["tracking"]
    lines = [
        "| Historical allocation | Count |",
        "|---|---:|",
        f"| Trading days | {data['rows']:,} |",
        f"| Industry-day observations | {data['observations']:,} |",
        f"| Zero weights | {counts['zero']:,} |",
        f"| Positive weights below the cap | {counts['interior']:,} |",
        f"| Weights at the cap | {counts['capped']:,} |",
        f"| Days with every weight strictly inside the bounds | {counts['unconstrained_days']:,} |",
        "",
        "A separate least-squares fit tracks `Banks` with an intercept, `Insur` and `Fin` over the same dates. The columns below show how the uncertainty estimate changes with the error model.",
        "",
        "| Term | Coefficient | HC3 SE | Bartlett HAC SE (5 lags) | CRV2 SE (year) |",
        "|---|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(["Intercept", *fit["factors"]]):
        values = [fit["coefficients"][i]] + [
            fit["standard_errors"][k]["se"][i] for k in ("hc3", "hac:5", "crv2:4")
        ]
        lines.append(
            "| " + name + " | " + " | ".join(f"{v:.8f}" for v in values) + " |"
        )
    lines.extend(
        [
            "",
            f"## Same-host allocation benchmark on {report['hardware']['cpu']}",
            "",
            "| Engine (workers) | Median ms | Reference time / Rust time | Weighted checksum | Max Δ checksum | Max Δ weight | Max Δ multiplier | Max budget error |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, row in report["engines"].items():
        errors = row["max_abs_errors"]
        diffs = " | ".join(
            f"{errors[key]:.3g}"
            for key in ("checksum", "allocation", "multiplier", "budget")
        )
        lines.append(
            f"| {name} | {row['median_ms']:.6f} | {row['speedup_vs']:.2f}× | {row['weighted_checksum']!r} | {diffs} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    parity()
    m, dates, names, data = read_panel()
    fit = tracking(m, dates, names)
    engines, counts = benchmark(m)
    r = shutil.which("Rscript")
    report = {
        "measured_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": platform.platform(),
        "hardware": hardware(),
        "versions": {
            "rustc": command("rustc", "-V"),
            "clang": command("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": sm.__version__,
            "Rscript": command(r, "--version") if r else "absent from PATH",
        },
        "flags": {
            "rust": os.environ["RUSTFLAGS"],
            "clang": "-O3 " + os.environ["CLANG_CPU"],
        },
        "kernel": "daily capped diagonal QP",
        "budget": 1.0,
        "cap": 0.04,
        "inverse_curvature": 1.0,
        "warmups": WARMUPS,
        "runs": RUNS,
        "absolute_tolerance": TOL,
        "data": data,
        "positions": counts,
        "tracking": fit,
        "engines": engines,
    }
    raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
    Path("target/results.json").write_text(raw)
    receipt = Path("benchmarks/results.json")
    readme = Path("README.md")
    start, end = "<!-- empirical:start -->", "<!-- empirical:end -->"
    before, rest = readme.read_text().split(start)
    existing, after = rest.split(end)
    if os.getenv("RECORD") == "1":
        receipt.write_text(raw)
        readme.write_text(before + start + "\n" + tables(report) + "\n" + end + after)
    else:
        saved = json.loads(receipt.read_text())
        assert saved["data"] == data
        for key, value in counts.items():
            if key != "max_abs_error":
                assert saved["positions"][key] == value
        assert saved["positions"]["max_abs_error"] <= TOL
        assert existing.strip() == tables(saved)
        for row in saved["engines"].values():
            assert row["median_ms"] == statistics.median(row["samples_ns"]) / 1e6
            assert (
                row["speedup_vs"]
                == row["median_ms"]
                / saved["engines"][row["rust_reference"]]["median_ms"]
            )
            assert max(row["max_abs_errors"].values()) <= TOL
    print(tables(report))
