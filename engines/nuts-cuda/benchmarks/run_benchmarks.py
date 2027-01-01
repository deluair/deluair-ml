#!/usr/bin/env python3
"""Same-process timers for the FF49 random-slope Gaussian likelihood and score."""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
DATA = Path("data/ff49.csv.gz")
SPEC = Path("benchmarks/ff49.json")
RESULTS = Path("benchmarks/results.json")
RUNS = 9
TOL = 1e-10
NATIVE = [
    "-O3",
    "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native",
    "-ffp-contract=off",
]
RUST = "-C target-cpu=native"


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_panel():
    packed = DATA.read_bytes()
    raw = gzip.decompress(packed)
    manifest = Path("data/MANIFEST.md").read_text()
    assert digest(raw) in manifest and digest(packed) in manifest
    rows = np.loadtxt(DATA, delimiter=",", skiprows=1, dtype="U16")
    assert rows.shape == (330603, 4)
    panel = rows.reshape(49, -1, 4)
    assert np.unique(panel[:, 0, 0]).size == len(panel)
    assert np.all(panel[:, :, 0] == panel[:, :1, 0])
    assert np.all(panel[:, :, 1] == panel[:1, :, 1])
    assert np.all(np.diff(panel[0, :, 1].astype(int)) > 0)
    y, x = (np.ascontiguousarray(panel[:, :, i], dtype="<f8") for i in (2, 3))
    assert np.array_equal(x[:, 1:], y[:, :-1]) and np.isfinite([x, y]).all()
    # Evaluate at pooled regression coefficients and pooled ML residual scale.
    b = np.cov(x.ravel(), y.ravel(), ddof=0)[0, 1] / x.var()
    a = y.mean() - b * x.mean()
    s = np.log(np.sqrt(np.mean((y - a - b * x) ** 2)))
    params = np.tile([a, b, s], (len(y), 1)).astype("<f8")
    return (
        x,
        y,
        params,
        {
            "file": str(DATA),
            "sha256": digest(packed),
            "csv_sha256": digest(raw),
            "rows": y.size,
            "groups": len(y),
            "dates": y.shape[1],
            "first": panel[0, 0, 1],
            "last": panel[0, -1, 1],
            "mean_pct": float(y.mean()),
            "positive": int((y > 0).sum()),
            "negative": int((y < 0).sum()),
            "zero": int((y == 0).sum()),
            "probe": params[0].tolist(),
            "model_sha256": digest(SPEC.read_bytes()),
        },
    )


def fit(x, y):
    mx, my = x.mean(1), y.mean(1)
    dx, dy = x - mx[:, None], y - my[:, None]
    xx = np.einsum("ij,ij->i", dx, dx)
    slope = np.einsum("ij,ij->i", dx, dy) / xx
    r = dy - slope[:, None] * dx
    return x.shape[1], mx, my, xx, slope, np.einsum("ij,ij->i", r, r)


def score(stats, p, out):
    n, mx, my, xx, slope, rss = stats
    a, b, s = p.T
    s = float(s[0])
    inv = math.exp(-2 * s)
    r = (my - a) - b * mx
    delta = slope - b
    dr, db = n * r, xx * delta
    dev = (rss + db * delta + dr * r) * inv
    out[:, 0] = -n * (0.5 * math.log(2 * math.pi) + s) - 0.5 * dev
    out[:, 1] = dr * inv
    out[:, 2] = (db + mx * dr) * inv
    out[:, 3] = dev - n


def direct(x, y, p):
    a, b, s = p.T[:, :, None]
    r = (y - a) - b * x
    inv = np.exp(-2 * s)
    return np.stack(
        [
            (-0.5 * np.log(2 * np.pi) - s - 0.5 * r * r * inv).sum(1),
            (r * inv).sum(1),
            (r * x * inv).sum(1),
            (r * r * inv - 1).sum(1),
        ],
        axis=1,
    )


def measure(x, y, p, blob, cached, reps):
    g, n = x.shape
    stats = fit(x, y)
    out = np.empty((g, 4))
    values = {}
    for name, exe in [
        ("rust", "target/release/examples/group_score"),
        ("clang", "target/group_score"),
    ]:
        buf = subprocess.check_output(
            [exe, *map(str, (n, g, RUNS, reps, int(cached)))], input=blob
        )
        v = np.fromstring(buf.decode(), sep=" ")
        values[name] = v[:RUNS].tolist(), v[RUNS:].reshape(g, 4)
    timings = []
    for run in range(RUNS + 1):
        start = time.perf_counter_ns()
        for _ in range(reps):
            score(stats if cached else fit(x, y), p, out)
        elapsed = (time.perf_counter_ns() - start) * 1e-6 / reps
        if run:
            timings.append(elapsed)
    values["numpy"] = timings, out
    if shutil.which("Rscript"):
        buf = subprocess.check_output(
            [
                "Rscript",
                "--vanilla",
                "benchmarks/group_score.R",
                *map(str, (n, g, RUNS, reps, int(cached))),
            ],
            input=blob,
        )
        v = np.fromstring(buf.decode(), sep=" ")
        values["r"] = v[:RUNS].tolist(), v[RUNS:].reshape(g, 4)
    baseline = values["rust"][1]
    oracle = direct(x, y, p)
    rust_ms = statistics.median(values["rust"][0])
    engines = {}
    for name, (times, v) in values.items():
        median = statistics.median(times)
        checksum = math.fsum(v.ravel()) / g
        diff = float(np.max(np.abs(v - baseline)))
        raw_diff = float(np.max(np.abs(v - oracle)))
        assert max(diff, raw_diff) <= TOL and np.isfinite(v).all(), (
            name,
            diff,
            raw_diff,
        )
        engines[name] = {
            "runs_ms": times,
            "median_ms": median,
            "rust_speedup": median / rust_ms,
            "checksum": checksum,
            "max_abs_diff": diff,
            "max_abs_vs_direct": raw_diff,
            "checksum_abs_diff": abs(checksum - math.fsum(baseline.ravel()) / g),
        }
    return {"repetitions": reps, "engines": engines}


def pooled_reference(x, y, blob):
    """Check the closed-form Rust sandwich calculations by matrix operations."""
    g, t = x.shape
    lag, reps = 5, 999
    lines = (
        subprocess.check_output(
            [
                "target/release/examples/group_score",
                str(t),
                str(g),
                str(lag),
                str(reps),
                "2",
            ],
            input=blob,
        )
        .decode()
        .splitlines()
    )
    got = {
        key: [float(a), float(b)]
        for key, a, b in (row.split() for row in lines[:-reps])
    }
    picks = np.array([list(map(int, line.split())) for line in lines[-reps:]])
    design = np.column_stack([np.ones(x.size), x.ravel()])
    q, r = np.linalg.qr(design)
    k = np.linalg.inv(r)
    beta = np.linalg.lstsq(design, y.ravel(), rcond=None)[0]
    errors = y.ravel() - design @ beta
    influence = q @ k.T * errors[:, None]
    hc = 1 - (q * q).sum(1)

    def norm(vals):
        return np.linalg.norm(vals, axis=0)

    ref = {
        "coefficients": beta,
        "HC0": norm(influence),
        "HC1": norm(influence) * np.sqrt(x.size / (x.size - 2)),
        "HC2": norm(influence / np.sqrt(hc[:, None])),
        "HC3": norm(influence / hc[:, None]),
    }
    grouped = influence.reshape(g, t, 2)
    ref["CRV1"] = norm(grouped.sum(1)) * np.sqrt(
        g / (g - 1) * (x.size - 1) / (x.size - 2)
    )
    cr2 = []
    for block, err in zip(q.reshape(g, t, 2), errors.reshape(g, t)):
        v, u = np.linalg.eigh(np.eye(2) - block.T @ block)
        cr2.append(k @ u @ np.diag(1 / np.sqrt(v)) @ u.T @ (block.T @ err))
    ref["CRV2"] = norm(cr2)
    d = design.reshape(g, t, 2)
    xx = d.transpose(0, 2, 1) @ d
    xy = d.transpose(0, 2, 1) @ y[:, :, None]
    drop = np.linalg.solve(xx.sum(0) - xx, xy.sum(0) - xy)[:, :, 0]
    ref["CRV3"] = norm(drop - beta) * np.sqrt((g - 1) / g)
    daily = grouped.sum(0)
    # Bartlett long-run covariance as overlapping zero-padded window sums.
    windows = np.array([np.convolve(col, np.ones(lag + 1)) for col in daily.T])
    ref["HAC"] = norm(windows.T) / np.sqrt(lag + 1)
    ref["cluster_bootstrap"] = np.linalg.solve(xx[picks].sum(1), xy[picks].sum(1))[
        :, :, 0
    ].std(axis=0, ddof=1)
    diffs = {
        name: float(np.max(np.abs(values - got[name]))) for name, values in ref.items()
    }
    assert max(diffs.values()) <= TOL, diffs
    return {
        "estimates": got,
        "max_abs_diff": diffs,
        "hac_lags": lag,
        "bootstrap_draws": reps,
        "seed": 2026,
    }


def sample(runs, sampler):
    times = []
    for _ in range(runs):
        obj = json.loads(
            command("target/release/nuts", "--input", str(SPEC), "--sampler", sampler)
        )
        assert (
            obj["observations"] == 330603 and obj["dropped"] == 0 and obj["dim"] == 104
        )
        assert sum(obj["divergences"] + obj["max_treedepth_hits"]) == 0
        assert min(obj["ebfmi"]) > 0.3
        assert all(
            d["split_rhat"] < 1.01 and min(d["bulk_ess"], d["tail_ess"]) > 400
            for d in obj["diagnostics"]
        )
        times.append(obj.pop("elapsed_ms"))
    obj.update(runs_ms=times, median_ms=statistics.median(times))
    return obj


def posterior_agreement(samplers):
    baseline = samplers["nuts"]["diagnostics"]
    assert len(baseline) == 6
    for fit in samplers.values():
        for a, b in zip(baseline, fit["diagnostics"], strict=True):
            assert a["name"] == b["name"]
            assert abs(a["mean"] - b["mean"]) <= 5 * math.hypot(a["mcse"], b["mcse"])


def table_rows(result):
    for name, kernel in result["kernels"].items():
        phase = {
            "prepare_and_score": "Prepare + score",
            "cached_score": "Cached score",
        }[name]
        for key, v in kernel["engines"].items():
            label = {"rust": "Rust", "clang": "Clang", "numpy": "NumPy", "r": "R"}[key]
            yield (
                f"| {phase} | {label} | {v['median_ms']:.9f} | {v['rust_speedup']:.2f}× | "
                f"{v['max_abs_diff']:.6g} | {v['max_abs_vs_direct']:.6g} |"
            )
    for key, fit in result["samplers"].items():
        diags = fit["diagnostics"]
        label = {"nuts": "CPU NUTS", "chees": "CPU ChEES-HMC", "metal": "Metal HMC"}[
            key
        ]
        yield (
            f"| {label} | {fit['median_ms']:.2f} | {max(d['split_rhat'] for d in diags):.5f} | "
            f"{min(d['bulk_ess'] for d in diags):.1f} | {min(d['tail_ess'] for d in diags):.1f} | "
            f"{min(fit['ebfmi']):.3f} | {sum(fit['divergences'])} |"
        )
    for d in result["samplers"]["nuts"]["diagnostics"]:
        yield (
            f"| `{d['name']}` | {d['mean']:.6f} | {d['sd']:.6f} | {d['q05']:.6f} | {d['q95']:.6f} |"
        )


def validate(result):
    posterior_agreement(result["samplers"])
    assert result["config"] == json.loads(SPEC.read_text())
    assert result["gradient_check"]["max_rel_diff"] <= 1e-6
    for kernel in result["kernels"].values():
        engines = kernel["engines"]
        assert {"rust", "clang", "numpy"} <= engines.keys()
        for e in engines.values():
            assert len(e["runs_ms"]) == RUNS and min(e["runs_ms"]) > 0
            assert statistics.median(e["runs_ms"]) == e["median_ms"]
            assert e["rust_speedup"] == e["median_ms"] / engines["rust"]["median_ms"]
            assert e["checksum_abs_diff"] == abs(
                e["checksum"] - engines["rust"]["checksum"]
            )
            assert (
                max(e["checksum_abs_diff"], e["max_abs_diff"], e["max_abs_vs_direct"])
                <= TOL
            )
    for m in result["samplers"].values():
        assert (
            len(m["runs_ms"]) == 7 and statistics.median(m["runs_ms"]) == m["median_ms"]
        )
        assert sum(m["divergences"] + m["max_treedepth_hits"]) == 0
        assert all(
            d["split_rhat"] < 1.01 and min(d["bulk_ess"], d["tail_ess"]) > 400
            for d in m["diagnostics"]
        )
    assert max(result["pooled"]["max_abs_diff"].values()) <= TOL


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    x, y, p, data = read_panel()
    blob = x.tobytes() + y.tobytes() + p.tobytes()
    data["kernel_input_sha256"] = digest(blob)
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--workspace",
            "--bins",
            "--examples",
        ],
        env=dict(os.environ, RUSTFLAGS=RUST),
        check=True,
    )
    subprocess.run(
        [
            "clang",
            *NATIVE,
            "-Wall",
            "-Wextra",
            "-Werror",
            "benchmarks/group_score.c",
            "-o",
            "target/group_score",
            "-lm",
        ],
        check=True,
    )
    kernels = {
        key: measure(x, y, p, blob, cached, reps)
        for key, cached, reps in [
            ("prepare_and_score", False, 32),
            ("cached_score", True, 16384),
        ]
    }
    for key, v in kernels.items():
        print(key, {k: e["median_ms"] for k, e in v["engines"].items()}, flush=True)
    pooled = pooled_reference(x, y, blob)
    grad = json.loads(
        command("target/release/nuts", "--input", str(SPEC), "--mode", "grad-check")
    )
    assert grad["max_rel_diff"] <= 1e-6
    names = ["nuts", "chees"]
    if platform.system() == "Darwin" and shutil.which("swiftc"):
        subprocess.run(
            ["swiftc", "-O", "scripts/metal.swift", "-o", "target/release/nuts-metal"],
            check=True,
        )
        names.append("metal")
    samplers = {}
    for name in names:
        samplers[name] = sample(1 if args.check else 7, name)
        print(name, samplers[name]["median_ms"], flush=True)
    posterior_agreement(samplers)
    if args.check:
        saved = json.loads(RESULTS.read_text())
        validate(saved)
        readme = Path("README.md").read_text().splitlines()
        for row in table_rows(saved):
            assert readme.count(row) == 1, row
        for key, v in pooled["estimates"].items():
            assert (
                np.max(np.abs(np.array(v) - saved["pooled"]["estimates"][key])) <= TOL
            )
        for field in [
            "groups",
            "dates",
            "rows",
            "first",
            "last",
            "positive",
            "negative",
            "zero",
            "csv_sha256",
        ]:
            assert data[field] == saved["data"][field]
        assert abs(data["mean_pct"] - saved["data"]["mean_pct"]) <= TOL
        assert (
            data["sha256"] == saved["data"]["sha256"]
            and data["model_sha256"] == saved["data"]["model_sha256"]
        )
        for key, k in kernels.items():
            assert (
                abs(
                    k["engines"]["rust"]["checksum"]
                    - saved["kernels"][key]["engines"]["rust"]["checksum"]
                )
                <= TOL
            )
        return
    host = {
        "system": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "logical_cpus": os.cpu_count(),
    }
    if platform.system() == "Darwin":
        host.update(
            cpu=command("sysctl", "-n", "machdep.cpu.brand_string"),
            gpu=json.loads(command("system_profiler", "SPDisplaysDataType", "-json"))[
                "SPDisplaysDataType"
            ][0]["sppci_model"],
            ram_bytes=int(command("sysctl", "-n", "hw.memsize")),
            os_version=platform.mac_ver()[0],
        )
    result = {
        "utc": datetime.now(UTC).isoformat(),
        "host": host,
        "versions": {
            "rust": command("rustc", "--version"),
            "clang": command("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "swift": command("swiftc", "--version").splitlines()[0]
            if "metal" in names
            else None,
            "numpy": np.__version__,
            "r": command("Rscript", "--version") if shutil.which("Rscript") else None,
        },
        "flags": {"rust": RUST, "clang": NATIVE},
        "data": data,
        "kernels": kernels,
        "samplers": samplers,
        "pooled": pooled,
        "gradient_check": grad,
        "config": json.loads(SPEC.read_text()),
        "checksum": "fsum of log likelihood and three score components across industries / industry count",
    }
    validate(result)
    RESULTS.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
