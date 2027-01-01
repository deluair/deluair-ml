#!/usr/bin/env python3
"""True 5-engine same-host benchmark and parity suite for pdslasso-rs (SOTA v2).

Engines benchmarked on real public empirical microdata (SIPP 1991 401(k), NLSW 1988, Mroz 1987):
  1. Rust (`pdslasso-core` release, in-process `bench_kernel`, multi-thread & 1-thread)
  2. Symmetric C reference (`benchmarks/bench_c.c` compiled with `clang -O3 -mcpu=native`)
  3. Actual StataNow 19.5 SE (`dsregress`, `poregress`, `xporegress`, `poivregress`, `dslogit`, `dspoisson`)
  4. Actual R 4.6.2 (`glmnet`, `sandwich`, `clubSandwich`, `data.table`)
  5. Actual Python 3.12 (`scikit-learn`, `scipy`, `numpy`, `statsmodels`)

Modes:
  --full    Run all 5 engines including StataNow 19.5 SE and n=198,300 stress workload, writing results.json
  --verify  Fast live parity & kernel check (Rust + C + R + Python on real SIPP/NLSW88/Mroz) for scripts/verify.sh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm
from scipy.optimize import minimize, nnls
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RUST_BENCH_BIN = REPO_ROOT / "target" / "release" / "bench_kernel"
C_SRC = REPO_ROOT / "benchmarks" / "bench_c.c"
C_BIN = REPO_ROOT / "benchmarks" / "bench_c"
R_SCRIPT = REPO_ROOT / "benchmarks" / "bench_r.R"
STATA_DO = REPO_ROOT / "benchmarks" / "bench_stata.do"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"
STATA_BIN = Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bin_matrix(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads [u64 n, u64 p, f64 y[n], f64 d[n], f64 X_col_major[p*n]] -> (y, d, X_row_major)."""
    raw = path.read_bytes()
    n, p = struct.unpack_from("<QQ", raw, 0)
    offset = 16
    arr = np.frombuffer(raw, dtype="<f8", offset=offset)
    y = arr[:n].copy()
    d = arr[n : 2 * n].copy()
    x_col = arr[2 * n : 2 * n + n * p].reshape((p, n))
    x_row = np.ascontiguousarray(x_col.T)
    return y, d, x_row


def bench_py(runs: int, fn):
    out = fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), min(ts), out


def py_ref_glm_hc1(y: np.ndarray, design: np.ndarray, family: str) -> tuple[float, float]:
    n, k = design.shape

    def nll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = design @ beta
        if family == "logit":
            ec = np.clip(eta, -30.0, 30.0)
            mu = 1.0 / (1.0 + np.exp(-ec))
            nll = float(np.sum(np.log1p(np.exp(ec)) - y * ec))
        else:
            ec = np.clip(eta, -20.0, 20.0)
            mu = np.exp(ec)
            nll = float(np.sum(mu - y * ec))
        return nll, design.T @ (mu - y)

    res = minimize(
        nll_and_grad,
        np.zeros(k),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 250},
    )
    beta = res.x
    eta = design @ beta
    if family == "logit":
        ec = np.clip(eta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-ec))
        w = np.maximum(mu * (1.0 - mu), 1e-10)
    else:
        ec = np.clip(eta, -20.0, 20.0)
        mu = np.exp(ec)
        w = np.maximum(mu, 1e-10)
    bread = np.linalg.inv((design * w[:, None]).T @ design)
    hc1 = n / max(n - k, 1)
    meat = (design * (((y - mu) ** 2) * hc1)[:, None]).T @ design
    vcov = bread @ meat @ bread
    return float(beta[1]), float(math.sqrt(max(vcov[1, 1], 0.0)))


def py_ddml_plr_sipp(y: np.ndarray, d: np.ndarray, x: np.ndarray, n_folds: int = 5) -> float:
    n = len(y)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    def oof_stack(target: np.ndarray) -> np.ndarray:
        oof = np.zeros((n, 4))
        for tr, va in kf.split(x):
            x_tr, x_va = x[tr], x[va]
            y_tr = target[tr]
            oof[va, 0] = LinearRegression().fit(x_tr, y_tr).predict(x_va)
            oof[va, 1] = RidgeCV(alphas=np.logspace(-3, 2, 6)).fit(x_tr, y_tr).predict(x_va)
            oof[va, 2] = LassoCV(cv=5, alphas=25, random_state=42).fit(x_tr, y_tr).predict(x_va)
            oof[va, 3] = (
                RandomForestRegressor(
                    n_estimators=25,
                    max_depth=5,
                    min_samples_leaf=5,
                    n_jobs=1,
                    random_state=42,
                )
                .fit(x_tr, y_tr)
                .predict(x_va)
            )
        w, _ = nnls(oof, target)
        s = float(np.sum(w))
        if s > 0:
            w = w / s
        return oof @ w

    y_res = y - oof_stack(y)
    d_res = d - oof_stack(d)
    return float(np.dot(d_res, y_res) / np.dot(d_res, d_res))


def run_python_suite(
    stage_dir: Path,
    rust_mt: dict,
    runs: int,
    run_stress: bool,
    run_ddml: bool,
) -> dict:
    wall_t0 = time.perf_counter()
    y_tfa, d_e401, x_sipp = load_bin_matrix(stage_dir / "sipp_128.bin")
    y_10k = y_tfa / 10000.0

    lasso_med, lasso_min, m_lasso = bench_py(
        runs,
        lambda: Lasso(alpha=0.15, fit_intercept=True, tol=1e-12, max_iter=20000).fit(x_sipp, y_10k),
    )
    enet_med, enet_min, m_enet = bench_py(
        runs,
        lambda: ElasticNet(
            alpha=0.20, l1_ratio=0.5, fit_intercept=True, tol=1e-12, max_iter=20000
        ).fit(x_sipp, y_10k),
    )

    # Double-selection workflow in Python (2x Lasso + OLS HC1, plus LassoCV on canonical SIPP)
    def py_ds_workflow():
        fy = LassoCV(cv=5, alphas=15, max_iter=2000, tol=1e-4, random_state=42, n_jobs=1).fit(x_sipp, y_tfa)
        fd = LassoCV(cv=5, alphas=15, max_iter=2000, tol=1e-4, random_state=42, n_jobs=1).fit(x_sipp, d_e401)
        sel = np.where((fy.coef_ != 0) | (fd.coef_ != 0))[0]
        des = np.column_stack([np.ones(len(y_tfa)), d_e401, x_sipp[:, sel]])
        m = sm.OLS(y_tfa, des).fit(cov_type="HC1")
        return float(m.params[1]), float(m.bse[1])

    ds_wf_med, _, _ = bench_py(min(runs, 3), py_ds_workflow)

    # Exact post-selection OLS / Logit / Poisson HC1 parity on Rust's selected sets
    sipp_df = pd.read_csv(stage_dir / "sipp_128.csv")
    pois_df = pd.read_csv(stage_dir / "sipp_pois_48.csv")
    sel_ds = [int(j) for j in rust_mt["sipp_estimates"]["dsregress_selected"]]
    des_ds = np.column_stack([np.ones(len(y_tfa)), d_e401, x_sipp[:, sel_ds]])
    m_pds = sm.OLS(y_tfa, des_ds).fit(cov_type="HC1")

    sel_lg = [int(j) for j in rust_mt["sipp_estimates"]["dslogit_selected"]]
    des_lg = np.column_stack([np.ones(len(y_tfa)), d_e401, x_sipp[:, sel_lg]])
    logit_coef, logit_se = py_ref_glm_hc1(sipp_df["pira"].to_numpy(dtype=np.float64), des_lg, "logit")

    sel_ps = [int(j) for j in rust_mt["sipp_estimates"]["dspois_selected"]]
    x_ps = pois_df[[f"x{j + 1}" for j in sel_ps]].to_numpy(dtype=np.float64)
    des_ps = np.column_stack([np.ones(len(pois_df)), pois_df["e401"].to_numpy(dtype=np.float64), x_ps])
    pois_coef, pois_se = py_ref_glm_hc1(pois_df["fsize"].to_numpy(dtype=np.float64), des_ps, "poisson")

    # NLSW 1988 exact HC0-HC3 parity via statsmodels
    nlsw = pd.read_csv(DATA_DIR / "nlsw88.csv")[
        ["wage", "union", "age", "grade", "ttl_exp", "tenure", "south", "industry"]
    ].dropna()
    des_nlsw = sm.add_constant(nlsw[["union", "age", "grade", "ttl_exp", "tenure", "south"]])
    ols_nlsw = sm.OLS(nlsw["wage"], des_nlsw).fit()
    nlsw_py = {
        "n_kept": len(nlsw),
        "union_coef": float(ols_nlsw.params["union"]),
        "se_hc0": float(ols_nlsw.get_robustcov_results(cov_type="HC0").bse[1]),
        "se_hc1": float(ols_nlsw.get_robustcov_results(cov_type="HC1").bse[1]),
        "se_hc2": float(ols_nlsw.get_robustcov_results(cov_type="HC2").bse[1]),
        "se_hc3": float(ols_nlsw.get_robustcov_results(cov_type="HC3").bse[1]),
    }

    ddml_ms = None
    ddml_theta = None
    if run_ddml:
        ddml_ms, _, ddml_theta = bench_py(
            1, lambda: py_ddml_plr_sipp(y_tfa, d_e401, x_sipp[:, :24], n_folds=5)
        )

    stress_lasso_ms = None
    stress_ds_ms = None
    stress_bin = stage_dir / "sipp_stress_198k.bin"
    if run_stress and stress_bin.exists():
        by, bd, bx = load_bin_matrix(stress_bin)
        by10 = by / 10000.0
        # sklearn default tol=1e-4 (matching standard sklearn user usage at n=198,300)
        stress_lasso_ms, _, _ = bench_py(
            3,
            lambda: Lasso(alpha=0.15, fit_intercept=True, tol=1e-4, max_iter=2000).fit(bx, by10),
        )

        def py_stress_ds():
            fy = Lasso(alpha=1500.0, fit_intercept=True, tol=1e-4, max_iter=1000).fit(bx, by)
            fd = Lasso(alpha=0.01, fit_intercept=True, tol=1e-4, max_iter=1000).fit(bx, bd)
            sel = np.where((fy.coef_ != 0) | (fd.coef_ != 0))[0]
            des = np.column_stack([np.ones(len(by)), bd, bx[:, sel]])
            return float(sm.OLS(by, des).fit(cov_type="HC1").params[1])

        stress_ds_ms, _, _ = bench_py(3, py_stress_ds)

    wall_ms = (time.perf_counter() - wall_t0) * 1000.0
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "sklearn_version": sklearn.__version__,
        "statsmodels_version": statsmodels.__version__,
        "wall_total_ms": round(wall_ms, 3),
        "lasso_median_ms": round(lasso_med, 3),
        "lasso_min_ms": round(lasso_min, 3),
        "enet_median_ms": round(enet_med, 3),
        "enet_min_ms": round(enet_min, 3),
        "ds_workflow_median_ms": round(ds_wf_med, 3),
        "ddml_plr_ms": round(ddml_ms, 3) if ddml_ms is not None else None,
        "ddml_plr_coef": ddml_theta,
        "stress_lasso_median_ms": round(stress_lasso_ms, 3) if stress_lasso_ms is not None else None,
        "stress_ds_median_ms": round(stress_ds_ms, 3) if stress_ds_ms is not None else None,
        "lasso_intercept": float(m_lasso.intercept_),
        "lasso_coef": m_lasso.coef_.tolist(),
        "enet_intercept": float(m_enet.intercept_),
        "enet_coef": m_enet.coef_.tolist(),
        "pds_coef": float(m_pds.params[1]),
        "pds_se": float(m_pds.bse[1]),
        "logit_coef": logit_coef,
        "logit_se": logit_se,
        "pois_coef": pois_coef,
        "pois_se": pois_se,
        "nlsw88": nlsw_py,
    }


def run_stata_suite(stage_dir: Path, runs: int, run_stress: bool) -> dict | None:
    if not STATA_BIN.exists():
        return None
    res_path = stage_dir / "stata_results.txt"
    t0 = time.perf_counter()
    do_cmd = (
        f'do "{STATA_DO}" "{stage_dir}" "{DATA_DIR}" {runs} {1 if run_stress else 0}'
    )
    proc = subprocess.run(
        [str(STATA_BIN), "-b", do_cmd],
        cwd=str(stage_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    _ = proc
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if not res_path.exists():
        return None
    log_txt = res_path.read_text(encoding="utf-8", errors="replace")

    timings: dict[str, list[float]] = {}
    ests: dict[str, dict] = {}
    nlsw: dict = {}
    for line in log_txt.splitlines():
        s = line.strip()
        if s.startswith("STATA_TIME|"):
            parts = s.split("|")
            if len(parts) >= 4:
                key = parts[1].strip()
                timings.setdefault(key, []).append(float(parts[3].strip()))
        elif s.startswith("STATA_EST|"):
            parts = s.split("|")
            if len(parts) >= 5:
                key = parts[1].strip()
                ests[key] = {
                    "coef": float(parts[2].strip()),
                    "se": float(parts[3].strip()),
                    "meta": float(parts[4].strip()),
                }
        elif s.startswith("STATA_NLSW|"):
            parts = s.split("|")
            if len(parts) >= 5:
                nlsw = {
                    "n_kept": int(float(parts[1].strip())),
                    "union_coef": float(parts[2].strip()),
                    "se_hc1": float(parts[3].strip()),
                    "se_crv1": float(parts[4].strip()),
                }

    medians = {f"{k}_median_ms": round(statistics.median(v), 3) for k, v in timings.items() if v}
    mins = {f"{k}_min_ms": round(min(v), 3) for k, v in timings.items() if v}
    return {
        "stata_version": "StataNow 19.5 SE",
        "wall_total_ms": round(wall_ms, 3),
        "compute_medians_ms": medians,
        "compute_mins_ms": mins,
        "estimates": ests,
        "nlsw88": nlsw,
    }


def get_tool_version(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        line = (out.stdout or out.stderr).splitlines()[0].strip()
        return line
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unavailable"


def get_hardware_info() -> dict:
    cpu = "unknown"
    mem_gib = 0.0
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        mem_gib = round(mem_bytes / (1024**3), 1)
    except (OSError, subprocess.SubprocessError, ValueError):
        cpu = platform.processor() or platform.machine()
    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count() or 1,
        "memory_gib": mem_gib,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
    }


def compile_c_bench() -> None:
    if not C_BIN.exists() or C_BIN.stat().st_mtime < C_SRC.stat().st_mtime:
        subprocess.run(
            ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", str(C_SRC), "-o", str(C_BIN), "-lm"],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="5-engine real-data benchmark & parity suite")
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    parser.add_argument("--full", action="store_true", help="Run full 5-engine suite including Stata & 198k stress")
    parser.add_argument("--verify", action="store_true", help="Fast live parity check without Stata/stress")
    parser.add_argument("--runs", type=int, default=9)
    args = parser.parse_args()

    if not RUST_BENCH_BIN.exists():
        raise FileNotFoundError(f"Release binary missing at {RUST_BENCH_BIN}; run cargo build --release")
    compile_c_bench()

    run_stress = args.full or (not args.verify)
    run_stata = args.full and STATA_BIN.exists()
    run_ddml = not args.verify
    runs = 3 if args.verify else max(args.runs, 7)

    with tempfile.TemporaryDirectory(prefix="pdslasso_v2_") as td:
        stage_dir = Path(td)

        # 1. Rust MT (also exports bit-identical matrices for C, R, Python, Stata)
        rust_mt_cmd = [
            str(RUST_BENCH_BIN),
            "--data-dir",
            str(DATA_DIR),
            "--export-dir",
            str(stage_dir),
            "--runs",
            str(runs),
            "--scale-mult",
            "20",
        ]
        if not run_stress:
            rust_mt_cmd.append("--skip-stress")
        if not run_ddml:
            rust_mt_cmd.append("--skip-ddml")
        print("[1/6] Running Rust MT (in-process bench_kernel)...", flush=True)
        t0 = time.perf_counter()
        rust_mt_proc = subprocess.run(rust_mt_cmd, capture_output=True, text=True, check=True)
        rust_mt_wall = (time.perf_counter() - t0) * 1000.0
        rust_mt = json.loads(rust_mt_proc.stdout)
        print(f"      Rust MT done in {rust_mt_wall:.1f} ms", flush=True)

        # 2. Rust 1T (explicit single-thread comparison vs single-threaded Clang C)
        print("[2/6] Running Rust 1T...", flush=True)
        rust_1t_cmd = [
            str(RUST_BENCH_BIN),
            "--data-dir",
            str(DATA_DIR),
            "--runs",
            str(runs),
            "--scale-mult",
            "20",
            "--threads",
            "1",
            "--skip-ddml",
        ]
        if not run_stress:
            rust_1t_cmd.append("--skip-stress")
        rust_1t_proc = subprocess.run(rust_1t_cmd, capture_output=True, text=True, check=True)
        rust_1t = json.loads(rust_1t_proc.stdout)

        # Write Rust selected variable indices for exact post-selection parity in R
        sel_lines = [
            "ds=" + ",".join(str(int(j)) for j in rust_mt["sipp_estimates"]["dsregress_selected"]),
            "logit=" + ",".join(str(int(j)) for j in rust_mt["sipp_estimates"]["dslogit_selected"]),
            "pois=" + ",".join(str(int(j)) for j in rust_mt["sipp_estimates"]["dspois_selected"]),
        ]
        (stage_dir / "rust_selected.json").write_text("\n".join(sel_lines) + "\n", encoding="utf-8")

        # 3. Symmetric Clang -O3 -mcpu=native C reference
        print("[3/6] Running Clang -O3 -mcpu=native C reference...", flush=True)
        c_cmd = [str(C_BIN), str(stage_dir / "sipp_128.bin"), str(runs)]
        if run_stress and (stage_dir / "sipp_stress_198k.bin").exists():
            c_cmd.append(str(stage_dir / "sipp_stress_198k.bin"))
        t0 = time.perf_counter()
        c_proc = subprocess.run(c_cmd, capture_output=True, text=True, check=True)
        c_wall = (time.perf_counter() - t0) * 1000.0
        c_out = json.loads(c_proc.stdout)
        print(f"      Clang C done in {c_wall:.1f} ms", flush=True)

        # 4. Actual R 4.6.2 (`glmnet` + `sandwich` + `clubSandwich`)
        print("[4/6] Running R 4.6.2 (glmnet + sandwich + clubSandwich)...", flush=True)
        r_out = None
        r_wall = 0.0
        r_bin = shutil.which("Rscript") or "/opt/homebrew/bin/Rscript"
        if Path(r_bin).exists():
            t0 = time.perf_counter()
            r_proc = subprocess.run(
                [r_bin, str(R_SCRIPT), str(stage_dir), str(DATA_DIR), str(runs), "1" if run_stress else "0"],
                capture_output=True,
                text=True,
                check=True,
            )
            r_wall = (time.perf_counter() - t0) * 1000.0
            r_out = json.loads(r_proc.stdout)
        print(f"      R 4.6.2 done in {r_wall:.1f} ms", flush=True)

        # 5. Actual Python 3.12 (`scikit-learn` + `scipy` + `statsmodels`)
        print("[5/6] Running Python 3.12 (sklearn + scipy + statsmodels)...", flush=True)
        py_out = run_python_suite(stage_dir, rust_mt, runs, run_stress, run_ddml)
        print(f"      Python 3.12 done in {py_out['wall_total_ms']:.1f} ms", flush=True)

        # 6. Actual StataNow 19.5 SE
        if run_stata:
            print("[6/6] Running actual StataNow 19.5 SE...", flush=True)
        stata_out = run_stata_suite(stage_dir, min(runs, 7), run_stress) if run_stata else None
        if stata_out:
            print(f"      StataNow 19.5 SE done in {stata_out['wall_total_ms']:.1f} ms", flush=True)

    # -----------------------------------------------------------------------
    # Cross-Engine Exact Parity Verification
    # -----------------------------------------------------------------------
    est = rust_mt["sipp_estimates"]
    nlsw_r = rust_mt["nlsw88_vce"]
    checks: list[tuple[str, float, float]] = []

    # Rust vs Clang C
    checks.append(("c.lasso_max_coef", 0.0, float(np.max(np.abs(np.array(est["lasso_coef"]) - np.array(c_out["lasso_coef"]))))))
    checks.append(("c.lasso_intercept", float(est["lasso_intercept"]), float(c_out["lasso_intercept"])))
    checks.append(("c.enet_max_coef", 0.0, float(np.max(np.abs(np.array(est["enet_coef"]) - np.array(c_out["enet_coef"]))))))
    checks.append(("c.enet_intercept", float(est["enet_intercept"]), float(c_out["enet_intercept"])))
    checks.append(("c.dsregress_coef", float(est["dsregress_coef"]), float(c_out["dsregress_coef"])))
    checks.append(("c.dsregress_se", float(est["dsregress_se"]), float(c_out["dsregress_se"])))

    # Rust vs Python (scikit-learn + statsmodels + SciPy)
    checks.append(("py.lasso_max_coef", 0.0, float(np.max(np.abs(np.array(est["lasso_coef"]) - np.array(py_out["lasso_coef"]))))))
    checks.append(("py.enet_max_coef", 0.0, float(np.max(np.abs(np.array(est["enet_coef"]) - np.array(py_out["enet_coef"]))))))
    checks.append(("py.dsregress_coef", float(est["dsregress_coef"]), float(py_out["pds_coef"])))
    checks.append(("py.dsregress_se", float(est["dsregress_se"]), float(py_out["pds_se"])))
    checks.append(("py.dslogit_coef", float(est["dslogit_coef"]), float(py_out["logit_coef"])))
    checks.append(("py.dslogit_se", float(est["dslogit_se"]), float(py_out["logit_se"])))
    checks.append(("py.dspois_coef", float(est["dspois_coef"]), float(py_out["pois_coef"])))
    checks.append(("py.dspois_se", float(est["dspois_se"]), float(py_out["pois_se"])))
    for k_vce in ("union_coef", "se_hc0", "se_hc1", "se_hc2", "se_hc3"):
        checks.append((f"py.nlsw88.{k_vce}", float(nlsw_r[k_vce]), float(py_out["nlsw88"][k_vce])))

    # Rust vs R 4.6.2 (`glmnet` + `sandwich` + `clubSandwich`)
    if r_out is not None:
        checks.append(("r.glmnet_lasso_max_coef", 0.0, float(np.max(np.abs(np.array(est["lasso_coef"]) - np.array(r_out["lasso_coef"]))))))
        checks.append(("r.glmnet_enet_max_coef", 0.0, float(np.max(np.abs(np.array(est["enet_coef"]) - np.array(r_out["enet_coef"]))))))
        checks.append(("r.dsregress_coef", float(est["dsregress_coef"]), float(r_out["pds_coef"])))
        checks.append(("r.dsregress_se", float(est["dsregress_se"]), float(r_out["pds_se"])))
        checks.append(("r.dslogit_coef", float(est["dslogit_coef"]), float(r_out["logit_coef"])))
        checks.append(("r.dslogit_se", float(est["dslogit_se"]), float(r_out["logit_se"])))
        checks.append(("r.dspois_coef", float(est["dspois_coef"]), float(r_out["pois_coef"])))
        checks.append(("r.dspois_se", float(est["dspois_se"]), float(r_out["pois_se"])))
        for k_vce in ("union_coef", "se_hc0", "se_hc1", "se_hc2", "se_hc3", "se_crv1", "se_crv2", "se_crv3", "se_hac4"):
            checks.append((f"r.nlsw88.{k_vce}", float(nlsw_r[k_vce]), float(r_out["nlsw88"][k_vce])))

    # Rust vs StataNow 19.5 SE exact parity (SIPP dsregress/poregress plugin + NLSW88 OLS/HC1/CRV1)
    if stata_out is not None:
        st_est = stata_out.get("estimates", {})
        if "dsregress" in st_est:
            checks.append(("stata.sipp.dsregress_coef", float(est["dsregress_coef"]), float(st_est["dsregress"]["coef"])))
            checks.append(("stata.sipp.dsregress_se", float(est["dsregress_se"]), float(st_est["dsregress"]["se"])))
        if "poregress" in st_est:
            checks.append(("stata.sipp.poregress_coef", float(est["poregress_coef"]), float(st_est["poregress"]["coef"])))
            checks.append(("stata.sipp.poregress_se", float(est["poregress_se"]), float(st_est["poregress"]["se"])))
        if stata_out.get("nlsw88"):
            st_nlsw = stata_out["nlsw88"]
            checks.append(("stata.nlsw88.union_coef", float(nlsw_r["union_coef"]), float(st_nlsw["union_coef"])))
            checks.append(("stata.nlsw88.se_hc1", float(nlsw_r["se_hc1"]), float(st_nlsw["se_hc1"])))
            checks.append(("stata.nlsw88.se_crv1", float(nlsw_r["se_crv1"]), float(st_nlsw["se_crv1"])))

    parity_details = {}
    max_abs = 0.0
    max_rel = 0.0
    worst_metric = ""
    worst_rel_metric = ""
    for name, a, b in checks:
        ad = abs(a - b)
        rd = ad / max(abs(a), abs(b), 1.0)
        parity_details[name] = {"abs_diff": ad, "rel_diff": rd}
        if ad > max_abs:
            max_abs = ad
            worst_metric = name
        if rd > max_rel:
            max_rel = rd
            worst_rel_metric = name

    y_tfa_sd = float(np.std(pd.read_csv(DATA_DIR / "sipp1991_401k.csv")["net_tfa"].to_numpy(dtype=np.float64)))
    lasso_kkt = float(est["lasso_kkt"])
    enet_kkt = float(est["enet_kkt"])
    rlasso_kkt_rel = float(est["rlasso_kkt"]) / max(y_tfa_sd, 1.0)
    max_kkt = max(lasso_kkt, enet_kkt, rlasso_kkt_rel)
    ddml_t_diff = (
        abs(float(est["ddml_plr_coef"]) - float(est["ddml_plr_1t_coef"]))
        if "ddml_plr_coef" in est and "ddml_plr_1t_coef" in est
        else 0.0
    )

    if max_rel > 1e-6:
        raise AssertionError(f"Parity failed: max_rel={max_rel:.3e} ({worst_rel_metric})")
    if max_kkt > 1e-8:
        raise AssertionError(f"KKT violation failed: max_kkt={max_kkt:.3e}")
    if ddml_t_diff > 1e-12:
        raise AssertionError(f"DDML thread determinism failed: diff={ddml_t_diff:.3e}")

    if args.verify:
        print(
            f"VERIFY PASS ({len(checks)} cross-engine checks): "
            f"max_rel={max_rel:.3e} ({worst_rel_metric}), max_abs={max_abs:.3e} ({worst_metric}), "
            f"max_kkt={max_kkt:.3e}, "
            f"sipp_ds_ms={rust_mt['sipp_timings_ms']['dsregress_median_ms']:.2f}ms vs "
            f"c={c_out['dsregress_median_ms']:.2f}ms"
        )
        return

    # Assemble complete benchmarks/results.json receipt
    rt = rust_mt["sipp_timings_ms"]
    rt1 = rust_1t["sipp_timings_ms"]
    stress_r = rust_mt.get("stress", {})
    stata_med = stata_out["compute_medians_ms"] if stata_out else {}

    speedups: dict[str, float] = {
        "sipp_lasso_rust_vs_c": round(c_out["lasso_median_ms"] / rt["lasso_median_ms"], 2),
        "sipp_enet_rust_vs_c": round(c_out["enet_median_ms"] / rt["enet_median_ms"], 2),
        "sipp_dsregress_rust_mt_vs_c": round(c_out["dsregress_median_ms"] / rt["dsregress_median_ms"], 2),
        "sipp_lasso_rust_vs_python": round(py_out["lasso_median_ms"] / rt["lasso_median_ms"], 2),
        "sipp_enet_rust_vs_python": round(py_out["enet_median_ms"] / rt["enet_median_ms"], 2),
        "sipp_dsregress_rust_vs_python": round(py_out["ds_workflow_median_ms"] / rt["dsregress_median_ms"], 2),
    }
    if r_out is not None:
        speedups["sipp_lasso_rust_vs_r_glmnet"] = round(r_out["lasso_median_ms"] / rt["lasso_median_ms"], 2)
        speedups["sipp_enet_rust_vs_r_glmnet"] = round(r_out["enet_median_ms"] / rt["enet_median_ms"], 2)
        speedups["sipp_dsregress_rust_vs_r"] = round(r_out["ds_workflow_median_ms"] / rt["dsregress_median_ms"], 2)
    if py_out["ddml_plr_ms"] and rt["ddml_plr_mt_ms"] > 0:
        speedups["sipp_ddml_rust_mt_vs_python"] = round(py_out["ddml_plr_ms"] / rt["ddml_plr_mt_ms"], 2)
        speedups["sipp_ddml_rust_mt_vs_1t"] = round(rt["ddml_plr_1t_ms"] / rt["ddml_plr_mt_ms"], 2)
    if stata_med:
        if "dsregress_median_ms" in stata_med:
            speedups["sipp_dsregress_rust_vs_stata"] = round(stata_med["dsregress_median_ms"] / rt["dsregress_median_ms"], 2)
        if "poregress_median_ms" in stata_med:
            speedups["sipp_poregress_rust_vs_stata"] = round(stata_med["poregress_median_ms"] / rt["poregress_median_ms"], 2)
        if "xporegress_median_ms" in stata_med:
            speedups["sipp_xporegress_rust_vs_stata"] = round(stata_med["xporegress_median_ms"] / rt["xporegress_median_ms"], 2)
        if "poivregress_median_ms" in stata_med:
            speedups["sipp_poivregress_rust_vs_stata"] = round(stata_med["poivregress_median_ms"] / rt["poivregress_median_ms"], 2)
        if "dslogit_median_ms" in stata_med:
            speedups["sipp_dslogit_rust_vs_stata"] = round(stata_med["dslogit_median_ms"] / rt["dslogit_median_ms"], 2)
        if "dspoisson_median_ms" in stata_med:
            speedups["sipp_dspoisson_rust_vs_stata"] = round(stata_med["dspoisson_median_ms"] / rt["dspois_median_ms"], 2)
    if stress_r:
        speedups["stress_198k_lasso_rust_vs_c"] = round(c_out["stress_lasso_median_ms"] / stress_r["lasso_median_ms"], 2)
        speedups["stress_198k_dsregress_rust_mt_vs_c"] = round(c_out["stress_dsregress_median_ms"] / stress_r["dsregress_mt_median_ms"], 2)
        if py_out["stress_lasso_median_ms"]:
            speedups["stress_198k_lasso_rust_vs_python"] = round(py_out["stress_lasso_median_ms"] / stress_r["lasso_median_ms"], 2)
        if r_out and r_out.get("stress_lasso_median_ms"):
            speedups["stress_198k_lasso_rust_vs_r_glmnet"] = round(r_out["stress_lasso_median_ms"] / stress_r["lasso_median_ms"], 2)
        if r_out and r_out.get("stress_ds_workflow_median_ms"):
            speedups["stress_198k_dsregress_rust_vs_r"] = round(r_out["stress_ds_workflow_median_ms"] / stress_r["dsregress_mt_median_ms"], 2)
        if stata_med.get("stress_dsregress_median_ms"):
            speedups["stress_198k_dsregress_rust_vs_stata"] = round(stata_med["stress_dsregress_median_ms"] / stress_r["dsregress_mt_median_ms"], 2)

    receipt = {
        "repo": "pdslasso-rs",
        "version": "0.2.0-sota-v2",
        "domain": "Stata: Causal Inference, DiD, RD & Spatial (High-Dimensional Regularized Inference)",
        "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": get_hardware_info(),
        "toolchains": {
            "rustc": get_tool_version(["rustc", "--version"]),
            "clang": get_tool_version(["clang", "--version"]),
            "r": r_out["r_version"] if r_out else "unavailable",
            "r_glmnet": r_out["glmnet_version"] if r_out else "unavailable",
            "python": py_out["python_version"],
            "numpy": py_out["numpy_version"],
            "scipy": py_out["scipy_version"],
            "sklearn": py_out["sklearn_version"],
            "statsmodels": py_out["statsmodels_version"],
            "stata": stata_out["stata_version"] if stata_out else "unavailable",
        },
        "datasets": {
            "sipp1991_401k": {
                "path": "data/sipp1991_401k.csv",
                "rows": 9915,
                "cols": 14,
                "expanded_p": int(rust_mt["p_sipp"]),
                "sha256": sha256_file(DATA_DIR / "sipp1991_401k.csv"),
            },
            "nlsw88": {
                "path": "data/nlsw88.csv",
                "rows": 2246,
                "complete_rows_model": int(nlsw_r["n_kept"]),
                "dropped_missing": int(nlsw_r["n_dropped"]),
                "sha256": sha256_file(DATA_DIR / "nlsw88.csv"),
            },
            "mroz": {
                "path": "data/mroz.csv",
                "rows": 753,
                "complete_rows_iv": int(rust_mt["mroz_iv"]["n_kept"]),
                "dropped_missing": int(rust_mt["mroz_iv"]["n_dropped"]),
                "sha256": sha256_file(DATA_DIR / "mroz.csv"),
            },
            "sipp_stress_198k": {
                "rows": int(stress_r.get("n_obs", 0)),
                "expanded_p": int(stress_r.get("p_controls", 0)),
                "cells": int(stress_r.get("n_obs", 0)) * int(stress_r.get("p_controls", 0)),
            },
        },
        "timings_ms": {
            "runs_median": runs,
            "sipp_9915x128": {
                "rust_mt": {k: round(v, 3) for k, v in rt.items()},
                "rust_1t": {
                    "lasso_median_ms": round(rt1["lasso_median_ms"], 3),
                    "enet_median_ms": round(rt1["enet_median_ms"], 3),
                    "dsregress_median_ms": round(rt1["dsregress_median_ms"], 3),
                },
                "rust_wall_total_ms": round(rust_mt_wall, 3),
                "clang_c_o3_native": {
                    "lasso_median_ms": round(c_out["lasso_median_ms"], 3),
                    "enet_median_ms": round(c_out["enet_median_ms"], 3),
                    "dsregress_median_ms": round(c_out["dsregress_median_ms"], 3),
                    "wall_total_ms": round(c_wall, 3),
                },
                "r_462": (
                    {
                        "lasso_median_ms": round(r_out["lasso_median_ms"], 3),
                        "enet_median_ms": round(r_out["enet_median_ms"], 3),
                        "ds_workflow_median_ms": round(r_out["ds_workflow_median_ms"], 3),
                        "wall_total_ms": round(r_wall, 3),
                    }
                    if r_out
                    else None
                ),
                "python_312": {
                    "lasso_median_ms": py_out["lasso_median_ms"],
                    "enet_median_ms": py_out["enet_median_ms"],
                    "ds_workflow_median_ms": py_out["ds_workflow_median_ms"],
                    "ddml_plr_ms": py_out["ddml_plr_ms"],
                    "wall_total_ms": py_out["wall_total_ms"],
                },
                "stata_19_5_se": (
                    {
                        "compute_medians_ms": stata_med,
                        "compute_mins_ms": stata_out["compute_mins_ms"],
                        "wall_total_ms": stata_out["wall_total_ms"],
                    }
                    if stata_out
                    else None
                ),
            },
            "stress_198300x128": {
                "rust_mt": {
                    "lasso_median_ms": round(stress_r.get("lasso_median_ms", 0.0), 3),
                    "dsregress_mt_median_ms": round(stress_r.get("dsregress_mt_median_ms", 0.0), 3),
                    "dsregress_1t_median_ms": round(stress_r.get("dsregress_1t_median_ms", 0.0), 3),
                },
                "clang_c_o3_native": {
                    "lasso_median_ms": round(c_out.get("stress_lasso_median_ms", 0.0), 3),
                    "dsregress_median_ms": round(c_out.get("stress_dsregress_median_ms", 0.0), 3),
                },
                "r_462": (
                    {
                        "lasso_median_ms": round(r_out["stress_lasso_median_ms"], 3)
                        if r_out.get("stress_lasso_median_ms") is not None
                        else None,
                        "ds_workflow_median_ms": round(r_out["stress_ds_workflow_median_ms"], 3)
                        if r_out.get("stress_ds_workflow_median_ms") is not None
                        else None,
                    }
                    if r_out
                    else None
                ),
                "python_312": {
                    "lasso_median_ms": py_out["stress_lasso_median_ms"],
                    "ds_median_ms": py_out["stress_ds_median_ms"],
                },
                "stata_19_5_se": {
                    "dsregress_median_ms": stata_med.get("stress_dsregress_median_ms")
                }
                if stata_out
                else None,
            },
        },
        "speedups": speedups,
        "empirical_findings": {
            "sipp1991_401k_p128": {
                "dsregress_e401_coef": round(float(est["dsregress_coef"]), 3),
                "dsregress_e401_se": round(float(est["dsregress_se"]), 3),
                "dsregress_selected_k": len(est["dsregress_selected"]),
                "poregress_e401_coef": round(float(est["poregress_coef"]), 3),
                "poregress_e401_se": round(float(est["poregress_se"]), 3),
                "xporegress_e401_coef": round(float(est["xporegress_coef"]), 3),
                "xporegress_e401_se": round(float(est["xporegress_se"]), 3),
                "poivregress_p401_coef": round(float(est["poivregress_coef"]), 3),
                "poivregress_p401_se": round(float(est["poivregress_se"]), 3),
                "poivregress_first_stage_f": round(float(est["poivregress_f"]), 2),
                "dslogit_pira_or": round(float(est["dslogit_or"]), 6),
                "dslogit_pira_log_or": round(float(est["dslogit_coef"]), 6),
                "dslogit_pira_se": round(float(est["dslogit_se"]), 6),
                "dspois_fsize_irr": round(float(est["dspois_irr"]), 6),
                "dspois_fsize_se": round(float(est["dspois_se"]), 6),
                "ddml_plr_e401_coef": round(float(est.get("ddml_plr_coef", 0.0)), 3),
                "ddml_plr_e401_se": round(float(est.get("ddml_plr_se", 0.0)), 3),
                "ddml_ate_e401_coef": round(float(est.get("ddml_ate_coef", 0.0)), 3),
                "ddml_ate_e401_se": round(float(est.get("ddml_ate_se", 0.0)), 3),
                "ddml_late_p401_coef": round(float(est.get("ddml_late_coef", 0.0)), 3),
                "ddml_late_p401_se": round(float(est.get("ddml_late_se", 0.0)), 3),
                "stata_estimates": stata_out["estimates"] if stata_out else None,
            },
            "nlsw88_union_wage_vce": {k: round(float(v), 7) for k, v in nlsw_r.items()},
            "mroz1987_returns_to_schooling_iv": {
                k: round(float(v), 6) for k, v in rust_mt["mroz_iv"].items()
            },
        },
        "parity": {
            "checks_count": len(checks),
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "worst_abs_metric": worst_metric,
            "worst_rel_metric": worst_rel_metric,
            "max_kkt_violation": max_kkt,
            "ddml_thread_diff_t1_vs_mt": ddml_t_diff,
            "c_verified": True,
            "r_verified": r_out is not None,
            "python_verified": True,
            "stata_verified": stata_out is not None,
            "checks": parity_details,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote complete 5-engine benchmark receipt to {args.out}")
    print(json.dumps({"speedups": speedups, "parity_summary": {k: receipt["parity"][k] for k in ("checks_count", "max_abs_diff", "max_rel_diff", "worst_rel_metric", "max_kkt_violation", "stata_verified", "r_verified")}}, indent=2))


if __name__ == "__main__":
    main()
