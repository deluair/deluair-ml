"""Local solver parity and full-history Treasury benchmarks."""

import csv
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
import statsmodels.api as sm
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
from fmincon import linear_inference, solve


def output(*args, stdin=None):
    return subprocess.check_output(args, input=stdin, text=True).strip()


def compare(result, expected, atol=2e-7):
    if not result.success:
        raise RuntimeError(result)
    np.testing.assert_allclose(result.x, expected, rtol=0, atol=atol)


def parity():
    def residual(x):
        return [10 * (x[1] - x[0] ** 2), 1 - x[0]], [[-20 * x[0], 10], [-1, 0]]

    x0 = [-1.2, 1.0]
    root = optimize.root(lambda x: residual(x)[0], x0)
    assert root.success
    fit = optimize.least_squares(lambda x: residual(x)[0], x0, bounds=(-2, [0.8, 2]))
    assert fit.success
    for method in ("lm", "trf"):
        compare(solve("root-" + method, x0, fun=residual, r=2), root.x)
        compare(solve(method, x0, fun=residual, r=2, lower=-2, upper=[0.8, 2]), fit.x)

    def circle(x):
        d = x - [2, 1]
        return d @ d / 2, d, [x @ x - 1], [2 * x]

    ref = optimize.minimize(
        lambda x: circle(x)[0],
        [0.3, 0.4],
        method="SLSQP",
        constraints={"type": "ineq", "fun": lambda x: 1 - x @ x},
        options={"ftol": 1e-12},
    )
    assert ref.success
    for method in ("barrier", "sqp"):
        for h in ("bfgs", "sr1", lambda x, l: (1 + 2 * l[0]) * np.eye(2)):
            compare(solve(method, [0.3, 0.4], m=1, fun=circle, hessian=h), ref.x)

    def hs071(x):
        a, b, c, d = x
        t = a + b + c
        return (
            a * d * t + c,
            [d * (t + a), a * d, a * d + 1, a * t],
            [x @ x - 40, 25 - np.prod(x)],
            [2 * x, -np.prod(x) / x],
        )

    def curvature(x, lam):
        a, b, c, d = x
        t = 2 * a + b + c
        h = np.array([[2 * d, d, d, t], [d, 0, 0, a], [d, 0, 0, a], [t, a, a, 0]])
        cross = -lam[1] * np.prod(x) / np.outer(x, x)
        np.fill_diagonal(cross, 2 * lam[0])
        return h + cross

    start = [1.0, 5.0, 5.0, 1.0]
    ref = optimize.minimize(
        lambda x: hs071(x)[0],
        start,
        method="SLSQP",
        jac=lambda x: hs071(x)[1],
        bounds=[(1.0, 5.0)] * 4,
        constraints=[
            {"type": "eq", "fun": lambda x: x @ x - 40},
            {"type": "ineq", "fun": lambda x: np.prod(x) - 25},
        ],
        options={"ftol": 1e-11},
    )
    assert ref.success
    for method in ("barrier", "sqp"):
        for h in ("bfgs", "sr1", curvature):
            result = solve(
                method, start, lower=1, upper=5, fun=hs071, m=2, eq=1, hessian=h
            )
            compare(result, ref.x, 1e-6)
            assert result.violation <= 1e-8 and result.optimality <= 1e-8

    design = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    target = np.array([1.0, 1.0, 1.0])
    ref = optimize.lsq_linear(design, target, bounds=(0, 0.6))
    assert ref.success
    for method in ("active", "ip"):
        compare(
            solve(
                "linear-" + method,
                [0.0, 0.0],
                matrix=design,
                vector=target,
                lower=0,
                upper=0.6,
            ),
            ref.x,
        )
        data = "2 1 1 2 0 0 2 -2 0 1 1 1 0 0 0.75 1 0.5 0.5"
        np.testing.assert_allclose(
            json.loads(output("target/release/fmincon-cli", method, stdin=data)),
            [0.75, 0.25],
            atol=1e-7,
            rtol=0,
        )


DATA = Path("data/gsw.csv.gz")
RESULTS = Path("benchmarks/results.json")
LIMIT = 1e-10


def load():
    raw = DATA.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    csv_digest = hashlib.sha256(gzip.decompress(raw)).hexdigest()
    manifest = Path("data/MANIFEST.md").read_text()
    assert digest in manifest and csv_digest in manifest
    with gzip.open(DATA, "rt") as stream:
        reader = csv.reader(stream)
        assert next(reader) == ["Date"] + [f"SVENY{i:02}" for i in range(1, 31)]
        rows = list(reader)
    dates = np.array([r[0] for r in rows])
    y = np.array([[float(v) if v != "NA" else np.nan for v in r[1:]] for r in rows])
    assert np.all(dates[1:] > dates[:-1]) and y.shape == (17093, 30)
    obs = np.isfinite(y)
    assert obs.sum() == 383792 and not np.any(np.diff(obs.astype(int), axis=1) > 0)
    info = {
        "file": str(DATA),
        "sha256": digest,
        "csv_sha256": csv_digest,
        "rows": len(y),
        "columns": 31,
        "first": dates[0],
        "last": dates[-1],
        "observed": int(obs.sum()),
        "empty": int((~obs.any(axis=1)).sum()),
    }
    return dates[obs[:, 0]], y[obs[:, 0]], info


def inference_parity(a, b, dates):
    # A small real subsample allows explicit dense cluster residual makers.
    a, b = a[:252], b[:252]
    group = np.array([d[:7] for d in dates[:252]])
    ids = np.unique(group)
    inv = np.linalg.pinv(a)
    beta = inv @ b
    resid = b - a @ beta
    scores, jack = [], []
    for label in ids:
        take = group == label
        m = np.eye(take.sum()) - a[take] @ inv[:, take]
        w, u = np.linalg.eigh(m)
        adj = (u / np.sqrt(w)) @ u.T
        scores.append(inv[:, take] @ adj @ resid[take])
        jack.append(np.linalg.lstsq(a[~take], b[~take], rcond=None)[0] - beta)
    cr2 = np.array(scores).T @ scores
    cr3 = (len(ids) - 1) / len(ids) * (np.array(jack).T @ jack)
    for kind, cov in (("CRV2", cr2), ("CRV3", cr3)):
        fit = linear_inference(a, b, kind=kind, groups=group)
        np.testing.assert_allclose(fit.covariance, cov, rtol=0, atol=LIMIT)
    result = linear_inference(a, b, kind="bootstrap", draws=100, seed=1)
    samples = np.random.default_rng(1).integers(len(b), size=(100, len(b)))
    expected = np.array([np.linalg.pinv(a[t]) @ b[t] for t in samples])
    np.testing.assert_allclose(
        result.se, expected.std(axis=0, ddof=1), rtol=0, atol=LIMIT
    )


def empirical_fit(dates, y):
    mask = np.isfinite(y[:, 9])
    a = y[mask][:, [0, 9]]
    b = y[mask, 4]
    groups = np.array([d[:4] for d in dates[mask]])
    inference_parity(a, b, dates[mask])
    ols = sm.OLS(b, a).fit()
    args = [str(DATA), "SVENY05", "SVENY01", "SVENY10"]
    fit = json.loads(output("target/release/fmincon-cli", "fit", *args))
    assert fit["observations"] == len(b) and fit["skipped"] == 17093 - len(b)
    np.testing.assert_allclose(fit["x"], ols.params, rtol=0, atol=LIMIT)
    np.testing.assert_allclose(fit["half_sse"], ols.ssr / 2, rtol=0, atol=LIMIT)
    with gzip.open(DATA, "rt") as stream:
        records = [
            {k: None if row[k] == "NA" else float(row[k]) for k in args[1:]}
            for row in csv.DictReader(stream)
        ]
    json_file = Path("target/yields.json")
    json_file.write_text(json.dumps(records, allow_nan=False))
    from_json = json.loads(
        output("target/release/fmincon-cli", "fit", str(json_file), *args[1:])
    )
    assert from_json == fit
    nnls = json.loads(output("target/release/fmincon-cli", "nnls", *args))
    np.testing.assert_allclose(nnls["x"], optimize.nnls(a, b)[0], rtol=0, atol=LIMIT)
    for method in ("linear-active", "linear-ip"):
        duplicate = a[:200, [0, 0, 1]]
        compare(
            solve(method, np.zeros(3), matrix=duplicate, vector=b[:200]),
            np.linalg.lstsq(duplicate, b[:200], rcond=None)[0],
            LIMIT,
        )
    se = {}
    for kind in ("HC0", "HC1", "HC2", "HC3", "HAC", "CRV1"):
        kw = {}
        ref = kind
        if kind == "HAC":
            kw = {"maxlags": 5, "use_correction": False}
        if kind == "CRV1":
            ref, kw = "cluster", {"groups": groups, "use_correction": True}
        result = linear_inference(a, b, kind=kind, groups=groups, lags=5)
        expected = ols.get_robustcov_results(cov_type=ref, **kw)
        np.testing.assert_allclose(result.se, expected.bse, rtol=0, atol=LIMIT)
        se[kind] = result.se.tolist()
    return dict(
        response="SVENY05",
        **fit,
        se=se,
        max_coefficient_error=float(np.max(abs(ols.params - fit["x"]))),
    )


def prepare(y):
    curves = [r[np.isfinite(r)] for r in y]
    offsets = np.cumsum([0] + [len(r) for r in curves], dtype=np.uint64)
    np.concatenate(curves).tofile("target/curves.bin")
    offsets.tofile("target/offsets.bin")
    # 252 successive observed changes in basis points, sample covariance.
    delta = 100 * np.diff(y[:, :7], axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(delta, 252, axis=0)
    mats = np.ones((len(windows), 8, 8))
    for i, w in enumerate(windows):
        mats[i, :7, :7] = np.cov(w) + np.eye(7)
    mats[:, -1, -1] = 0
    mats.tofile("target/kkt.bin")
    rhs = np.zeros((len(mats), 8, 1))
    rhs[:, -1] = 1
    return curves, mats, rhs


def timings(fn):
    times = []
    for _ in range(10):
        start = time.perf_counter_ns()
        x = fn()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return times, x


def native(binary, engine):
    lines = output(binary).splitlines()
    assert len(lines) == 20
    return {
        key: (
            [float(line.split()[1]) for line in lines if line.split()[0] == key],
            np.fromfile(f"target/{engine}-{key}.bin"),
        )
        for key in ("curves", "kkt")
    }


def record(samples, reference):
    rows = {}
    ref = samples[reference][1].ravel()
    for name, (times, x) in samples.items():
        x = x.ravel()
        assert x.shape == ref.shape and np.isfinite(x).all()
        assert len(times) == 10 and min(times) > 0
        diff = float(np.max(abs(x - ref)))
        assert diff <= LIMIT, (name, diff)
        checksum = math.fsum(v * ((i % 31) + 1) for i, v in enumerate(x)) / len(x)
        rows[name] = {
            "ms": times[1:],
            "warmup_ms": times[0],
            "median_ms": statistics.median(times[1:]),
            "max_abs_error": diff,
            "checksum": checksum,
            "output_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        }
    for r in rows.values():
        r["rust_speedup"] = r["median_ms"] / rows["rust"]["median_ms"]
        r["checksum_error"] = abs(r["checksum"] - rows[reference]["checksum"])
        assert r["checksum_error"] <= LIMIT
    return rows


def report(result):
    f = result["findings"]
    fit = f["fit"]
    data = result["data"]
    lines = [
        "## Treasury yield results",
        "",
        (
            f"The [Federal Reserve extract](data/MANIFEST.md) spans {data['first']} through "
            f"{data['last']}. It contains {data['observed']:,} fitted zero-coupon yields across "
            f"{data['rows']:,} dates. We excluded {data['empty']:,} dates with no yields from both kernels."
        ),
        "",
        "| Daily nondecreasing fit | Result |",
        "| --- | ---: |",
        f"| Curves with observations | {f['curves']:,} |",
        f"| Curves with at least one downward adjacent step | {f['inverted']:,} |",
        f"| RMS adjustment over observed yields | {f['rmse_bp']:.4f} bp |",
        f"| Largest absolute adjustment, {f['peak_date']} | {f['peak_bp']:.4f} bp |",
        "",
        (
            "The fit minimizes the sum of squared changes subject to nondecreasing yields by maturity. "
            "It measures the effect of imposing that shape. An inverted yield curve is economically possible."
        ),
        "",
        (
            f"A separate no-intercept fit of the five-year yield uses {fit['observations']:,} complete "
            f"dates and skips {fit['skipped']:,}. Both coefficients are positive, so imposing "
            "nonnegativity leaves the solution unchanged."
        ),
        "",
        "| Predictor | Coefficient | HC3 SE | HAC SE, 5 lags | CRV1 SE, calendar year |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for i, name in enumerate(fit["predictors"]):
        se = fit["se"]
        lines.append(
            f"| {name} | {fit['x'][i]:.8f} | {se['HC3'][i]:.8f} | "
            f"{se['HAC'][i]:.8f} | {se['CRV1'][i]:.8f} |"
        )
    lines.extend(
        [
            "",
            "## Same-host kernel benchmark",
            "",
            (
                f"[Recorded run](benchmarks/results.json) on {result['cpu']}, {result['timestamp'][:10]} UTC. "
                f"One thread, one warmup and {result['batches']} timed passes. Each median covers the full "
                "history. Speedup is the engine median divided by the Rust median."
            ),
            "",
            "| Workload | Engine | Median ms | Rust speedup | Max absolute error | Checksum difference |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    labels = {"rust": "Rust", "clang": "Clang", "numpy": "NumPy", "scipy": "SciPy"}
    for key, label in [
        ("curves", f"{f['curves']:,} curve fits"),
        ("kkt", f"{f['kkt_systems']:,} KKT solves"),
    ]:
        for name, row in result["measurements"][key].items():
            lines.append(
                f"| {label} | {labels[name]} | {row['median_ms']:.6f} | "
                f"{row['rust_speedup']:.2f}× | {row['max_abs_error']:.3g} | "
                f"{row['checksum_error']:.3g} |"
            )
    return "\n".join(lines) + "\n\n"


def main():
    parity()
    dates, y, data = load()
    fit = empirical_fit(dates, y)
    curves, mats, rhs = prepare(y)
    rust = native("target/release/bench", "rust")
    clang = native("target/reference", "clang")
    pava = timings(
        lambda: np.concatenate([optimize.isotonic_regression(r).x for r in curves])
    )
    kkt = timings(lambda: np.linalg.solve(mats, rhs))
    measurements = {
        "curves": record(
            {"rust": rust["curves"], "clang": clang["curves"], "scipy": pava}, "scipy"
        ),
        "kkt": record(
            {"rust": rust["kkt"], "clang": clang["kkt"], "numpy": kkt}, "numpy"
        ),
    }
    x = rust["kkt"][1].reshape(rhs.shape)
    residual = float(np.max(abs(mats @ x - rhs)))
    assert residual <= LIMIT
    for method in ("active", "ip"):
        for i in (0, len(mats) // 2, -1):
            compare(
                solve(
                    method,
                    np.zeros(7),
                    matrix=mats[i, :7, :7],
                    vector=np.zeros(7),
                    a=[np.ones(7)],
                    b=[1],
                    eq=1,
                    tol=LIMIT,
                ),
                x[i, :7, 0],
                LIMIT,
            )
    diff = rust["curves"][1] - np.concatenate(curves)
    starts = np.cumsum([0] + [len(r) for r in curves[:-1]])
    peak = np.maximum.reduceat(abs(diff), starts)
    inverted = sum(bool(np.any(np.diff(r) < 0)) for r in curves)
    assert inverted == int(np.count_nonzero(peak))
    findings = {
        "curves": len(curves),
        "inverted": inverted,
        "peak_date": dates[peak.argmax()],
        "peak_bp": float(100 * peak.max()),
        "rmse_bp": float(100 * np.sqrt(np.mean(diff**2))),
        "kkt_systems": len(mats),
        "kkt_residual": residual,
        "fit": fit,
    }
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
    inputs = {
        key: hashlib.sha256(Path(f"target/{key}.bin").read_bytes()).hexdigest()
        for key in ("curves", "offsets", "kkt")
    }
    result = {
        "input_sha256": inputs,
        "timestamp": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "rustc": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "c_flags": os.environ["C_BENCH_FLAGS"],
        "rustflags": os.environ["RUSTFLAGS"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": sm.__version__,
        "Rscript": shutil.which("Rscript"),
        "threads": 1,
        "warmup_batches": 1,
        "batches": 9,
        "unit": "ms per full history",
        "checksum": "sum((i % 31 + 1) * x[i]) / len(x), zero-based, math.fsum",
        "data": data,
        "findings": findings,
        "measurements": measurements,
    }
    print(json.dumps(findings))
    for key, rows in measurements.items():
        for name, r in rows.items():
            print(key, name, r["median_ms"], r["rust_speedup"], r["max_abs_error"])
    readme = Path("README.md")
    doc = readme.read_text()
    start = doc.index("## Treasury yield results")
    end = doc.index("### Measurement protocol")
    if "--record" in sys.argv:
        readme.write_text(doc[:start] + report(result) + doc[end:])
        RESULTS.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        saved = json.loads(RESULTS.read_text())
        assert doc[start:end] == report(saved)
        assert saved["data"] == data
        original = saved["findings"]
        for field in ("curves", "inverted", "peak_date", "kkt_systems"):
            assert original[field] == findings[field]
        for field in ("peak_bp", "rmse_bp"):
            assert abs(original[field] - findings[field]) <= LIMIT
        for field in ("observations", "skipped", "predictors"):
            assert original["fit"][field] == fit[field]
        for column in ("x", "half_sse"):
            np.testing.assert_allclose(
                original["fit"][column], fit[column], atol=LIMIT, rtol=0
            )
        for name, values in fit["se"].items():
            np.testing.assert_allclose(
                original["fit"]["se"][name], values, atol=LIMIT, rtol=0
            )
        for key, rows in measurements.items():
            for name, row in rows.items():
                previous = saved["measurements"][key][name]
                assert abs(previous["checksum"] - row["checksum"]) <= LIMIT
                assert previous["max_abs_error"] <= LIMIT
                assert len(previous["ms"]) == 9 and min(previous["ms"]) > 0
                assert statistics.median(previous["ms"]) == previous["median_ms"]
                baseline = saved["measurements"][key]["rust"]["median_ms"]
                assert previous["rust_speedup"] == previous["median_ms"] / baseline
                assert previous["checksum_error"] <= LIMIT


if __name__ == "__main__":
    main()
