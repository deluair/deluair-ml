# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.6.0", "scipy==1.18.1", "statsmodels==0.15.0", "scikit-learn==1.10.0"]
# ///
"""Run from the workspace root after compiling both kernels."""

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
from bisect import bisect_left, insort_left
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import scipy
import sklearn
import statsmodels
from empirical import SIPP, evaluate
from scipy.stats import quantile

data = Path("benchmarks/realgdp.txt").read_bytes()
digest = hashlib.sha256(data).hexdigest()
assert digest == "825e3fb803877abfa465bbd6d534ac60c73b34284f225b9fef2ccf220d0c4d90"
y = np.fromstring(data, sep=" ")
assert len(y) == 203 and np.isfinite(y).all()
cli = "target/release/conformal"


def check(args, rows, expected):
    stdin = "".join(" ".join(map(str, row)) + "\n" for row in rows)
    output = subprocess.check_output([cli, *args.split()], input=stdin, text=True)
    actual = np.fromstring(output, sep=" ")
    np.testing.assert_array_equal(actual, np.ravel(expected), err_msg=args)


def robust(scores, p, ptest, gamma, base, alpha):
    odds = (1 - p) / p
    test = base + gamma * (1 - ptest) / ptest
    for q in np.unique(scores):
        left = (base + odds[scores <= q] / gamma).sum()
        right = (base + odds[scores > q] * gamma).sum()
        if left / (left + right + test) >= 1 - alpha:
            return q
    return np.inf


def parity():
    # Persistence forecasts and lagged absolute changes for quantile bands.
    obs, pred = y[2:65], y[1:64]
    scores = abs(obs - pred)
    q = quantile(np.r_[scores, np.inf], 0.875, method="inverted_cdf")
    check(f"split .125 {y[64]}", zip(obs, pred), [y[64] - q, y[64] + q])
    check("split .001 0", zip(obs, pred), [-np.inf, np.inf])
    widths = abs(pred - y[:63])
    lo, hi = pred - widths, pred + widths
    signed = np.maximum(lo - obs, obs - hi)
    q = np.sort(signed)[55]
    check(f"cqr .125 {lo[-1]} {hi[-1]}", zip(obs, lo, hi), [lo[-1] - q, hi[-1] + q])
    weights = pred / pred.mean()
    q = quantile(
        np.r_[scores, np.inf], 0.875, weights=np.r_[weights, 1.0], method="inverted_cdf"
    )
    check("weighted .125 1", zip(scores, weights), q)
    check("weighted .125 1000", zip(scores, weights), np.inf)
    for k in [7, len(obs)]:
        folds = np.arange(len(obs)) % k
        models = np.array([obs[folds != j].mean() for j in range(k)])
        fit = models[folds]
        err = abs(obs - fit)
        args = ".125 " + " ".join(map(str, models))
        expected = [np.sort(fit - err)[7], np.sort(fit + err)[55]]
        if k == 7:
            check("cv " + args, zip(obs, fit, folds), expected)
        else:
            check("jackknife " + args, zip(obs, fit), expected)
            q = np.sort(err)[55]
            check("minmax " + args, zip(obs, fit), [fit.min() - q, fit.max() + q])
    # Numerical checks only. GDP growth sign partitions rows, with past
    # growth frequency as the probability input. No causal interpretation.
    t = (pred > y[:63]).astype(int)
    e = (1 + np.cumsum(t)) / (2 + np.arange(1, len(t) + 1))
    for g in [1, 2]:
        q = robust(signed, e, e[-1], g, 0, 0.25)
        check(
            f"cf .25 {g} {e[-1]} {lo[-1]} {hi[-1]}",
            zip(obs, lo, hi, e),
            [lo[-1] - q, hi[-1] + q],
        )
        q0 = robust(scores[t == 0], 1 - e[t == 0], 1 - e[-1], g, 1, 0.125)
        q1 = robust(scores[t == 1], e[t == 1], e[-1], g, 1, 0.125)
        lower, upper = pred[0], pred[-1]
        check(
            f"ite .25 {g} {e[-1]} {lower} {lower} {upper} {upper}",
            zip(t, obs, pred, pred, e),
            [(upper - q1) - (lower + q0), (upper + q1) - (lower - q0)],
        )
    draws = np.random.default_rng(0).integers(len(obs), size=(32, len(obs)))
    mask = np.array([~np.isin(np.arange(len(obs)), d) for d in draws]).T
    forecasts = obs[draws].mean(axis=1)
    centers = [np.add.accumulate(forecasts[m])[-1] / m.sum().item() for m in mask]
    center = np.sort(centers)[55]
    errors = list(abs(obs - centers))
    rows = [[v, *forecasts, *m.astype(int)] for v, m in zip(obs, mask)]
    expected = []
    for v in y[65:]:
        radius = sorted(errors)[55]
        expected.append([center - radius, center + radius])
        errors = errors[1:] + [abs(v - center)]
        rows.append([v, *forecasts])
    check("enbpi .125 63", rows, expected)
    for args, row in [
        ("weighted .1 1", "1 -1"),
        ("cf .2 1 0 1 2", "1 1 2 1"),
        ("cv .2 1 2", "1 1 2"),
        ("enbpi .2 1", "1 1 0"),
        ("cqr .1 2 1", "1 1 2"),
        ("split .1 1", "NaN 1"),
    ]:
        r = subprocess.run(
            [cli, *args.split()], input=row, text=True, capture_output=True, check=False
        )
        assert r.returncode == 1 and r.stderr and not r.stdout, args

    check(
        "aci .125 .00390625",
        [abs(np.diff(y[:25])), *zip(y[24:-1], y[24:-1], y[25:])],
        list(gdp_aci()),
    )
    check("weighted .1 .1", zip(scores[:9], [0.1] * 9), max(scores[:9]))
    check("weighted .1 1e308", zip(scores[:9], [1e308] * 9), max(scores[:9]))
    check("weighted .1 1", zip(scores[:9], [0] * 9), np.inf)


def gdp_aci():
    delta = abs(np.diff(y))
    level = 0.125
    for i in range(24, len(delta)):
        rank = 24 - math.floor(25 * level)
        radius = sorted(delta[i - 24 : i])[rank] if rank < 24 else np.inf
        lo, hi = y[i] - radius, y[i] + radius
        yield lo, hi
        level += (0.125 - int(y[i + 1] < lo or y[i + 1] > hi)) / 256


PANEL = Path("data/ff49_daily_2000_2026.csv.gz")
WINDOW = 252
ALPHA = 0.125
STEP = 1 / 256


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_panel():
    hashes = {
        str(p): sha(p.read_bytes())
        for p in (PANEL, SIPP, Path("benchmarks/realgdp.txt"))
    }
    raw = gzip.decompress(PANEL.read_bytes())
    hashes["uncompressed_panel"] = sha(raw)
    manifest = Path("data/MANIFEST.md").read_text()
    assert all(v in manifest for v in hashes.values() if v != digest)
    panel = np.loadtxt(PANEL, delimiter=",", skiprows=1)
    assert panel.shape == (6748, 50) and np.isfinite(panel).all()
    assert (np.diff(panel[:, 0]) > 0).all()
    assert tuple(panel[[0, -1], 0]) == (20000103, 20261030)
    return hashes, np.ascontiguousarray(panel[:, 1:].T), int(panel[WINDOW, 0])


def python_kernel(panel, out):
    for y, dst in zip(panel, out):
        scores = np.abs(y).tolist()
        ordered = sorted(scores[:WINDOW])
        level = ALPHA
        for i, v in enumerate(scores[WINDOW:]):
            rank = WINDOW - math.floor((WINDOW + 1) * level)
            q = (
                -math.inf
                if level >= 1
                else math.inf
                if rank >= WINDOW
                else ordered[rank]
            )
            dst[i] = (-q, q)
            level += STEP * (ALPHA - (v > q))
            old = scores[i]
            if v != old:
                ordered.pop(bisect_left(ordered, old))
                insort_left(ordered, v)


def numpy_kernel(panel, out):
    for y, dst in zip(panel, out):
        scores = np.abs(y)
        windows = np.lib.stride_tricks.sliding_window_view(scores[:-1], WINDOW)
        ordered = np.sort(windows, axis=1)
        level = ALPHA
        for i, v in enumerate(scores[WINDOW:]):
            rank = WINDOW - math.floor((WINDOW + 1) * level)
            q = (
                -math.inf
                if level >= 1
                else math.inf
                if rank >= WINDOW
                else ordered[i, rank]
            )
            dst[i] = (-q, q)
            level += STEP * (ALPHA - int(v > q))


def version(*cmd):
    return subprocess.check_output(
        cmd, text=True, stderr=subprocess.STDOUT
    ).splitlines()[0]


def benchmark():
    hashes, panel, first_date = load_panel()
    shape = (len(panel), panel.shape[1] - WINDOW, 2)
    reference = np.empty(shape)
    runs = {}

    def record(name, times, values):
        assert len(times) == 9 and min(times) > 0 and values.shape == shape
        np.testing.assert_allclose(
            values, reference, atol=1e-10, rtol=0, equal_nan=False
        )
        assert np.isfinite(values).all()
        runs[name] = {
            "runs_ns": times,
            "median_ms": statistics.median(times) / 1e6,
            "max_abs_error": float(np.max(abs(values - reference))),
            "endpoint_sha256_native_f64": sha(values.tobytes()),
            "sum_widths": float(np.sum(values[:, :, 1] - values[:, :, 0])),
        }
        print(name, runs[name]["median_ms"], "ms", flush=True)

    for name, fn in [("numpy", numpy_kernel), ("python_bisect", python_kernel)]:
        times = []
        values = np.empty(shape)
        for r in range(11):
            start = perf_counter_ns()
            fn(panel, values)
            elapsed = perf_counter_ns() - start
            if r >= 2:
                times.append(elapsed)
        if name == "numpy":
            reference[:] = values
        record(name, times, values)
    rscript = shutil.which("Rscript")
    engines = {}
    if rscript:
        with TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "panel.bin", Path(tmp) / "endpoints.bin"
            panel.tofile(src)
            result = subprocess.run(
                [
                    rscript,
                    "--vanilla",
                    "benchmarks/reference.R",
                    str(panel.shape[1]),
                    src,
                    dst,
                ],
                capture_output=True,
                check=True,
            )
            record(
                "r",
                list(map(int, result.stderr.splitlines())),
                np.fromfile(dst, dtype=np.float64).reshape(shape),
            )
    for workers in (1, 4):
        for name, binary in [
            ("clang", "target/reference"),
            ("rust", "target/release/kernel-bench"),
        ]:
            engines[f"{name}_{workers}"] = [binary, str(panel.shape[1]), str(workers)]
    for name, cmd in engines.items():
        result = subprocess.run(
            cmd, input=panel.tobytes(), capture_output=True, check=True
        )
        record(
            name,
            list(map(int, result.stderr.splitlines())),
            np.frombuffer(result.stdout, dtype=np.float64).reshape(shape),
        )
    for obs in runs.values():
        for w in [1, 4]:
            obs[f"time_over_rust_{w}"] = (
                obs["median_ms"] / runs[f"rust_{w}"]["median_ms"]
            )
    covered = (reference[:, :, 0] <= panel[:, WINDOW:]) & (
        panel[:, WINDOW:] <= reference[:, :, 1]
    )
    mac = sys.platform == "darwin"
    return {
        "utc": datetime.now(UTC).isoformat(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "cpu": version("sysctl", "-n", "machdep.cpu.brand_string")
            if mac
            else platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(),
            "memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        },
        "versions": {
            "rust": version("rustc", "-V"),
            "clang": version("clang", "--version"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "scikit-learn": sklearn.__version__,
            "r": version(rscript, "--version")
            if rscript
            else "Rscript absent from PATH",
        },
        "rustflags": os.environ["RUSTFLAGS"],
        "clang_flags": os.environ["BENCH_CFLAGS"],
        "profile": {"opt-level": 3, "lto": "fat", "codegen-units": 1},
        "input_sha256": hashes,
        "kernel": "ACI zero forecast, chronological per industry, industry-major f64",
        "dates": panel.shape[1],
        "series": len(panel),
        "returns": panel.size,
        "window": WINDOW,
        "alpha": ALPHA,
        "step": STEP,
        "warmups": 2,
        "repetitions": 9,
        "first_holdout_date": first_date,
        "intervals": covered.size,
        "covered": int(covered.sum()),
        "coverage": float(covered.mean()),
        "mean_width": float((reference[:, :, 1] - reference[:, :, 0]).mean()),
        "reference": "numpy",
        "engines": runs,
    }


def markdown(report):
    rows = [
        "| Engine | Workers | Median ms | Time / Rust (1) | Time / Rust (4) | Max absolute error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label, count in [
        ("rust_1", "Rust", 1),
        ("clang_1", "Clang", 1),
        ("rust_4", "Rust", 4),
        ("clang_4", "Clang", 4),
        ("python_bisect", "Python + bisect", 1),
        ("numpy", "Python + NumPy", 1),
        ("r", "R", 1),
    ]:
        if key in report["engines"]:
            e = report["engines"][key]
            rows.append(
                f"| {label} | {count} | {e['median_ms']:.3f} | {e['time_over_rust_1']:.2f}× | {e['time_over_rust_4']:.2f}× | {e['max_abs_error']:.3g} |"
            )
    return "\n".join(rows)


def empirical_table(report):
    sipp = report["sipp"]
    ols = sipp["ols"]
    rows = [
        "| SIPP method | Covered / holdout | Coverage | Mean width (USD thousands) |",
        "|---|---:|---:|---:|",
    ]
    for name, data in [("Split OLS", ols["split"]), ("CQR", sipp["cqr"])]:
        rows.append(
            f"| {name} | {data['covered']:,} / {ols['holdout']:,} | {data['coverage']:.2%} | {data['mean_width']:.3f} |"
        )
    return "\n".join(rows)


def verify_saved(saved, report):
    for key in (
        "input_sha256",
        "returns",
        "intervals",
        "covered",
        "window",
        "alpha",
        "step",
        "dates",
        "series",
        "first_holdout_date",
    ):
        assert saved[key] == report[key], key
    for e in saved["engines"].values():
        assert len(e["runs_ns"]) == saved["repetitions"] == 9
        assert e["median_ms"] == statistics.median(e["runs_ns"]) / 1e6
        assert e["max_abs_error"] <= 1e-10
        for w in (1, 4):
            assert (
                e[f"time_over_rust_{w}"]
                == e["median_ms"] / saved["engines"][f"rust_{w}"]["median_ms"]
            )
    assert saved["coverage"] == saved["covered"] / saved["intervals"]
    if sys.byteorder == "little":
        assert (
            saved["engines"]["numpy"]["endpoint_sha256_native_f64"]
            == report["engines"]["numpy"]["endpoint_sha256_native_f64"]
        )
    for g, bounds in saved["sipp"]["observed_ite"]["bounds_by_gamma"].items():
        np.testing.assert_allclose(
            bounds,
            report["sipp"]["observed_ite"]["bounds_by_gamma"][g],
            atol=1e-10,
            rtol=0,
        )
    readme = Path("README.md").read_text()
    assert markdown(saved) in readme
    assert empirical_table(saved) == empirical_table(report)
    assert empirical_table(saved) in readme


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parity()
    empirical = evaluate()
    report = benchmark()
    report["sipp"] = empirical
    path = Path("benchmarks/results.json")
    if "--record" in sys.argv:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        saved = json.loads(path.read_text())
        verify_saved(saved, report)
    print(empirical_table(report))
    print(markdown(report))
