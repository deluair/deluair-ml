#!/usr/bin/env python3
"""Real-data integration timings. Each engine self-times a warm-up and nine trials."""

import argparse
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
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
CLI = "target/release/hmcsmc"
EXAMPLE = "target/release/examples/trajectories"
FLAGS = ["-O3", "-mcpu=native", "-pthread"]
R = shutil.which("Rscript")
SIPP = Path("data/sipp1991_401k.csv")
FRENCH = Path("data/ff49_daily_2000_2026.csv.gz")
THREADS = 10


def run(*args):
    return subprocess.check_output(list(map(str, args)), text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(path):
    returns = pd.read_csv(FRENCH, index_col=0)
    assert returns.shape == (6748, 49) and returns.index.is_monotonic_increasing
    values = returns.to_numpy()
    frame = pd.DataFrame(
        {
            "date": np.repeat(returns.index[2:], 49),
            "industry": np.tile(returns.columns, len(returns) - 2),
            "ret": values[2:].ravel(),
            "lag": values[1:-1].ravel(),
            "lag2": values[:-2].ravel(),
            "magnitude": np.abs(values[1:-1]).ravel(),
            "market": np.repeat(values[1:-1].mean(axis=1), 49),
        }
    )
    assert not frame.isnull().values.any()
    frame.to_csv(path, index=False)
    return len(frame)


def numpy_reference(path, n, chains, steps):
    raw = np.fromfile(path, dtype="<f8")
    eps = raw[0]
    x = raw[1 : 1 + 5 * n].reshape(5, n)
    y = raw[1 + 5 * n : 1 + 6 * n]
    initial = raw[1 + 6 * n :].reshape(chains, 10)
    times = []
    for _ in range(10):
        q, p = initial[:, :5].copy(), initial[:, 5:].copy()
        start = time.perf_counter_ns()
        for k in range(steps + 1):
            r = y - q @ x
            g = (5 * r / (4 + r * r)) @ x.T - q
            p += (eps * 0.5 if k in (0, steps) else eps) * g
            if k < steps:
                q += eps * p
        times.append((time.perf_counter_ns() - start) * 1e-6)
    return np.r_[times, np.column_stack([q, p]).ravel()]


def compare(tmp, name, path, y, features, sigma, n, chains, steps):
    binary = tmp / "inputs.bin"
    runs = {}
    for workers in [1, THREADS]:
        rust = run(EXAMPLE, path, y, features, sigma, chains, steps, workers, binary)
        runs[f"rust{workers}"] = np.fromstring(rust, sep=" ")
        c = run(tmp / "ref", binary, n, chains, steps, workers)
        runs[f"clang{workers}"] = np.fromstring(c, sep=" ")
    runs["numpy"] = numpy_reference(binary, n, chains, steps)
    if R:
        runs["R"] = np.fromstring(
            run(R, "--vanilla", "benchmarks/reference.R", binary, n, chains, steps),
            sep=" ",
        )
    engines = {}
    ref = runs[f"rust{THREADS}"][10:]
    for label, output in runs.items():
        assert output.shape == (10 + 10 * chains,) and np.isfinite(output).all()
        times = output[1:10].tolist()
        diff = float(np.max(np.abs(output[10:] - ref)))
        assert diff <= 1e-10 and min(times) > 0, (name, label, diff, times)
        engines[label] = {
            "ms": times,
            "median_ms": statistics.median(times),
            "mean_state": float(output[10:].mean()),
            "checksum_abs_error": float(abs(output[10:].mean() - ref.mean())),
            "max_abs_error": diff,
            "state_sha256": hashlib.sha256(output[10:].tobytes()).hexdigest(),
        }
    for label, entry in engines.items():
        entry["speedup_rust10"] = entry["median_ms"] / engines["rust10"]["median_ms"]
        entry["speedup_rust1"] = entry["median_ms"] / engines["rust1"]["median_ms"]
        print(
            name,
            label,
            entry["median_ms"],
            entry["speedup_rust10"],
            entry["max_abs_error"],
            flush=True,
        )
    return {
        "n": n,
        "response": y,
        "predictors": features,
        "scale": sigma,
        "chains": chains,
        "steps": steps,
        "input_sha256": digest(path),
        "shared_buffer_sha256": digest(binary),
        "engines": engines,
    }


def panel_clusters(path):
    """Compare the date-clustered fit against an independent statsmodels sandwich."""
    cols = ["lag", "lag2", "magnitude", "market"]
    ols = json.loads(
        run(
            CLI,
            "--mode",
            "ols",
            "--data",
            path,
            "--y",
            "ret",
            "--x",
            ",".join(cols),
            "--cluster",
            "date",
            "--se",
            "crv1",
        )
    )
    df = pd.read_csv(path)
    x = df[cols].to_numpy()
    x = sm.add_constant((x - x.mean(0)) / x.std(0))
    fit = sm.OLS(df.ret.to_numpy(), x).fit(
        cov_type="cluster", cov_kwds={"groups": df.date.to_numpy()}
    )
    ols["clusters"] = int(df.date.nunique())
    ols["statsmodels_max_abs_error"] = float(
        max(max(abs(fit.params - ols["coef"])), max(abs(fit.bse - ols["se"])))
    )
    assert ols["statsmodels_max_abs_error"] < 1e-10
    return ols


def empirical():
    base = [
        "--data",
        SIPP,
        "--model",
        "gaussian",
        "--y",
        "net_tfa",
        "--x",
        "e401,age,inc,educ",
        "--sigma",
        60000,
    ]

    def fit(mode, *args):
        return json.loads(run(CLI, "--mode", mode, *base, *args))

    exact = fit("exact", "--loo")
    ols = fit("ols")
    df = pd.read_csv(SIPP)
    x = df[exact["names"][1:]].to_numpy()
    x = sm.add_constant((x - x.mean(0)) / x.std(0))
    y = df.net_tfa.to_numpy() / 60000
    ref = sm.OLS(y, x).fit(cov_type="HC3")
    cov = np.linalg.inv(x.T @ x + np.eye(x.shape[1]))
    mu = cov @ (x.T @ y)
    errors = {
        "hc3": float(max(abs(ref.bse - np.array(ols["se"]) / 60000))),
        "coef": float(max(abs(ref.params - np.array(ols["coef"]) / 60000))),
        "mean": float(max(abs(mu - np.array(exact["mean"]) / 60000))),
        "sd": float(max(abs(np.sqrt(cov.diagonal()) - np.array(exact["sd"]) / 60000))),
    }
    leverage = np.sum((x @ cov) * x, axis=1)
    loo = -np.log(60000 * np.sqrt(2 * np.pi)) + 0.5 * (
        np.log1p(-leverage) - (y - x @ mu) ** 2 / (1 - leverage)
    )
    errors["elpd_per_household"] = float(abs(loo.mean() - exact["elpd_loo"] / len(y)))
    for se in ("HC0", "HC1", "HC2", "HAC"):
        option = "hac:4" if se == "HAC" else se.lower()
        result = fit("ols", "--se", option)
        kwargs = {"maxlags": 4, "use_correction": False} if se == "HAC" else {}
        baseline = sm.OLS(y, x).fit(cov_type=se, cov_kwds=kwargs)
        errors[option] = float(max(abs(baseline.bse - np.array(result["se"]) / 60000)))
    assert max(errors.values()) < 1e-10
    nuts = fit(
        "nuts",
        "--metric",
        "dense",
        "--warmstart",
        "--warmup",
        400,
        "--samples",
        600,
        "--loo",
    )
    chees = fit(
        "chees",
        "--chains",
        1024,
        "--warmup",
        150,
        "--samples",
        100,
        "--metric",
        "dense",
    )
    smc = fit("smc", "--particles", 16384)
    for obj in [nuts, chees, smc]:
        print(
            obj["mode"],
            obj["elapsed_ms"],
            obj.get("divergences"),
            obj.get("max_rhat"),
            obj.get("log_marginal_likelihood"),
            flush=True,
        )
        obj["max_mean_error_in_sd"] = max(
            abs(p["mean"] - m) / s
            for p, m, s in zip(obj["params"], exact["mean"], exact["sd"], strict=True)
        )
        assert obj["max_mean_error_in_sd"] < 0.3, obj
    assert max(p["rhat"] for p in nuts["params"]) < 1.05 and chees["max_rhat"] < 1.05
    assert abs(smc["log_marginal_likelihood"] - exact["log_z"]) < 0.5
    assert nuts["divergences"] == chees["divergences"] == 0
    assert np.isfinite(nuts["loo"]["elpd"])
    parity = json.loads(run(CLI, "--mode", "parity"))
    assert (
        parity["eight_schools_max_rhat"] < 1.05
        and parity["psis_loo_vs_exact_abs_err"] < 0.1
    )
    reduced = json.loads(
        run(
            CLI,
            "--mode",
            "exact",
            "--data",
            SIPP,
            "--model",
            "gaussian",
            "--y",
            "net_tfa",
            "--x",
            "age,inc,educ",
            "--sigma",
            60000,
        )
    )
    advi = fit("advi", "--family", "fullrank", "--iters", 2000)
    pathfinder = fit("pathfinder")
    for obj in [advi, pathfinder]:
        obj["max_mean_error_in_sd"] = max(
            abs(p["mean"] - m) / s
            for p, m, s in zip(obj["params"], exact["mean"], exact["sd"], strict=True)
        )
        assert obj["max_mean_error_in_sd"] < 0.3
    gpu = {}
    if (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and shutil.which("swiftc")
    ):
        run(
            "swiftc",
            "-O",
            "-emit-library",
            "metal/bridge.swift",
            "-o",
            "target/libhmc.dylib",
        )
        compact = run(CLI, "--mode", "compact", *base)
        for mode in ["nuts", "chees", "smc", "smc_rwmh"]:
            cmd = [
                sys.executable,
                "metal/sample.py",
                "--mode",
                mode.split("_")[0],
                "--count",
                "16384" if mode.startswith("smc") else "1024",
            ]
            if mode == "smc_rwmh":
                cmd.extend(["--mutation", "rwmh", "--metric", "diagonal"])
            out = json.loads(subprocess.check_output(cmd, input=compact, text=True))
            out["max_mean_error_in_sd"] = float(
                max(abs((np.array(out["mean"]) - exact["mean"]) / exact["sd"]))
            )
            out["max_sd_relative_error"] = float(
                max(abs(np.array(out["sd"]) / exact["sd"] - 1))
            )
            assert (
                out["max_mean_error_in_sd"] < 0.12
                and out["max_sd_relative_error"] < 0.12
            ), out
            if "log_z" in out:
                assert abs(out["log_z"] - exact["log_z"]) < 0.5
            else:
                assert out["divergence_rate"] == 0
            gpu[mode] = out
    return {
        "exact": exact,
        "hc3": ols,
        "log_bf_e401": exact["log_z"] - reduced["log_z"],
        "reduced_log_z": reduced["log_z"],
        "advi": advi,
        "pathfinder": pathfinder,
        "metal": gpu,
        "statsmodels_numpy_scaled_abs_error": errors,
        "nuts": nuts,
        "chees": chees,
        "smc": smc,
        "internal": parity,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--panel", type=Path, help="Export the empirical FF49 panel and exit"
    )
    args = parser.parse_args()
    if args.panel:
        print(panel(args.panel))
        return
    os.environ["RUSTFLAGS"] = "-C target-cpu=native"
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--bin",
            "hmcsmc",
            "--example",
            "trajectories",
        ],
        check=True,
    )
    results = {
        "utc": datetime.now(UTC).isoformat(),
        "host": {
            "os": platform.system(),
            "version": platform.release(),
            "arch": platform.machine(),
            "cpu": run("sysctl", "-n", "machdep.cpu.brand_string")
            if platform.system() == "Darwin"
            else platform.processor(),
            "logical_cpus": os.cpu_count(),
            "ram_bytes": int(run("sysctl", "-n", "hw.memsize"))
            if platform.system() == "Darwin"
            else None,
            "numpy_blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"][
                "name"
            ],
            "r_blas": run(
                R, "--vanilla", "-e", 'cat(basename(extSoftVersion()[["BLAS"]]))'
            )
            if R
            else None,
        },
        "versions": {
            "swift": run("swiftc", "--version").splitlines()[0]
            if shutil.which("swiftc")
            else None,
            "rust": run("rustc", "-V"),
            "clang": run("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "statsmodels": sm.__version__,
            "R": run(R, "--version") if R else None,
        },
        "flags": {"rust": os.environ["RUSTFLAGS"], "clang": FLAGS},
        "sha256": {str(p): digest(p) for p in (SIPP, FRENCH)},
        "warmups": 1,
        "repeats": 9,
        "seed": 42,
    }
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        run("clang", *FLAGS, "benchmarks/reference.c", "-o", tmp / "ref")
        ff = tmp / "panel.csv"
        n = panel(ff)
        results["workloads"] = {
            "SIPP": compare(
                tmp, "SIPP", SIPP, "net_tfa", "e401,age,inc,educ", 60000, 9915, 1024, 8
            ),
            "FF49": compare(
                tmp, "FF49", ff, "ret", "lag,lag2,magnitude,market", 0.015, n, 32, 6
            ),
        }
        results["panel_crv1"] = panel_clusters(ff)
        results["panel_exact"] = json.loads(
            run(
                CLI,
                "--mode",
                "exact",
                "--model",
                "gaussian",
                "--data",
                ff,
                "--y",
                "ret",
                "--x",
                "lag,lag2,magnitude,market",
                "--sigma",
                0.015,
            )
        )
    results["empirical"] = empirical()
    out = Path("benchmarks/results.json")
    if args.check:
        old = json.loads(out.read_text())
        assert results["sha256"] == old["sha256"]
        manifest = Path("data/MANIFEST.md").read_text()
        for sha in [
            *results["sha256"].values(),
            results["workloads"]["FF49"]["input_sha256"],
        ]:
            assert sha in manifest
        assert old["panel_crv1"]["statsmodels_max_abs_error"] <= 1e-10
        for key in ("panel_crv1", "panel_exact"):
            for stat in ("coef", "se", "mean", "sd"):
                if stat in old[key]:
                    np.testing.assert_allclose(
                        results[key][stat], old[key][stat], rtol=0, atol=1e-10
                    )
        for stat in ("mean", "sd", "log_z", "elpd_loo"):
            np.testing.assert_allclose(
                results["empirical"]["exact"][stat],
                old["empirical"]["exact"][stat],
                rtol=1e-12,
                atol=1e-10,
            )
        assert old["workloads"].keys() == results["workloads"].keys()
        for name, w in old["workloads"].items():
            assert {"clang1", "clang10", "rust1", "rust10", "numpy"} <= w[
                "engines"
            ].keys()
            if old["versions"]["R"]:
                assert "R" in w["engines"]
            assert (
                w["shared_buffer_sha256"]
                == results["workloads"][name]["shared_buffer_sha256"]
            )
            assert w["input_sha256"] == results["workloads"][name]["input_sha256"]
            for e in w["engines"].values():
                assert (
                    len(e["ms"]) == 9
                    and statistics.median(e["ms"]) == e["median_ms"] > 0
                    and min(e["ms"]) > 0
                    and e["speedup_rust10"]
                    == e["median_ms"] / w["engines"]["rust10"]["median_ms"]
                    and e["speedup_rust1"]
                    == e["median_ms"] / w["engines"]["rust1"]["median_ms"]
                    and e["checksum_abs_error"] <= 1e-10
                    and e["max_abs_error"] <= 1e-10
                )
    else:
        out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
