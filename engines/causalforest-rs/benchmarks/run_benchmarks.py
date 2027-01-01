#!/usr/bin/env python3
"""Local same-host timings and independent numerical validation."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import re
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
import sklearn
import statsmodels
from generate_data import (
    generate_causal_dgp,
    generate_iv_dgp,
    generate_policy_dgp,
    generate_quantile_dgp,
    generate_survival_dgp,
)
from scipy.stats import chi2, norm, pearsonr

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "causalforest"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def _brute_force_depth1(idxs: np.ndarray, x: np.ndarray, gamma: np.ndarray) -> float:
    if len(idxs) == 0:
        return 0.0
    best = float(np.max(np.sum(gamma[idxs], axis=0)))
    p = x.shape[1]
    for j in range(p):
        vals = np.unique(x[idxs, j])
        for a, b in itertools.pairwise(vals):
            thr = 0.5 * (a + b)
            mask = x[idxs, j] <= thr
            l_idx = idxs[mask]
            r_idx = idxs[~mask]
            val = float(
                np.max(np.sum(gamma[l_idx], axis=0))
                + np.max(np.sum(gamma[r_idx], axis=0))
            )
            best = max(best, val)
    return best


def _brute_force_depth2(x: np.ndarray, gamma: np.ndarray) -> float:
    n = x.shape[0]
    all_idx = np.arange(n)
    best = _brute_force_depth1(all_idx, x, gamma)
    for j in range(x.shape[1]):
        vals = np.unique(x[:, j])
        for a, b in itertools.pairwise(vals):
            thr = 0.5 * (a + b)
            mask = x[:, j] <= thr
            val = _brute_force_depth1(all_idx[mask], x, gamma) + _brute_force_depth1(
                all_idx[~mask], x, gamma
            )
            best = max(best, val)
    return best


def validation():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Exact depth-2 Policy Tree parity vs independent Python brute-force search
        pol_dgp = generate_policy_dgp(n=18, p=2, k=3, seed=20261230)
        pol_in = tmp / "policy.json"
        pol_in.write_text(json.dumps(pol_dgp), encoding="utf-8")
        pol_raw = subprocess.run(
            [str(RUST_BIN), "policy-tree", "--input", str(pol_in), "--depth", "2"],
            capture_output=True,
            check=True,
            text=True,
        )
        rust_reward = float(json.loads(pol_raw.stdout)["total_reward"])
        py_reward = _brute_force_depth2(
            np.asarray(pol_dgp["x"], dtype=np.float64),
            np.asarray(pol_dgp["gamma"], dtype=np.float64),
        )
        max_abs_diff = abs(rust_reward - py_reward)
        max_rel_diff = max_abs_diff / max(abs(py_reward), 1e-15)
        if max_abs_diff > 1e-10:
            raise RuntimeError(f"Policy tree exact parity failed: diff={max_abs_diff}")

        # 2. Statistical Validation Suite (Causal, IV, Survival, Quantile)
        causal_dgp = generate_causal_dgp(n=1200, p=6, seed=101)
        causal_in = tmp / "causal_val.json"
        causal_in.write_text(json.dumps(causal_dgp), encoding="utf-8")
        c_raw = subprocess.run(
            [
                str(RUST_BIN),
                "causal",
                "--input",
                str(causal_in),
                "--trees",
                "200",
                "--variance",
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        c_out = json.loads(c_raw.stdout)
        oob_tau = np.asarray(c_out["oob_predictions"], dtype=np.float64)
        oob_se = np.asarray(c_out["oob_std_errors"], dtype=np.float64)
        true_tau = np.asarray(causal_dgp["true_tau"], dtype=np.float64)
        cate_corr = float(pearsonr(oob_tau, true_tau).statistic)
        cate_rmse = float(np.sqrt(np.mean((oob_tau - true_tau) ** 2)))
        blb_cov = float(np.mean(np.abs(true_tau - oob_tau) <= 1.96 * oob_se))

        iv_dgp = generate_iv_dgp(n=1200, p=4, seed=202)
        iv_dgp["x_test"] = iv_dgp["x"][:300]
        iv_in = tmp / "iv_val.json"
        iv_in.write_text(json.dumps(iv_dgp), encoding="utf-8")
        iv_raw = subprocess.run(
            [
                str(RUST_BIN),
                "instrumental",
                "--input",
                str(iv_in),
                "--trees",
                "300",
                "--min-node",
                "15",
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        iv_out = json.loads(iv_raw.stdout)
        iv_corr = float(
            pearsonr(
                np.asarray(iv_out["predictions"], dtype=np.float64),
                np.asarray(iv_dgp["true_tau"][:300], dtype=np.float64),
            ).statistic
        )

        surv_dgp = generate_survival_dgp(n=800, p=4, seed=303)
        surv_in = tmp / "surv_val.json"
        surv_in.write_text(json.dumps(surv_dgp), encoding="utf-8")
        surv_raw = subprocess.run(
            [
                str(RUST_BIN),
                "survival",
                "--input",
                str(surv_in),
                "--trees",
                "100",
                "--no-honesty",
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        surv_c_idx = float(json.loads(surv_raw.stdout)["oob_c_index"])

        q_dgp = generate_quantile_dgp(n=1000, p=3, seed=404)
        q_in = tmp / "q_val.json"
        q_in.write_text(json.dumps(q_dgp), encoding="utf-8")
        q_raw = subprocess.run(
            [
                str(RUST_BIN),
                "quantile",
                "--input",
                str(q_in),
                "--trees",
                "150",
                "--quantiles",
                "0.1,0.5,0.9",
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        q_preds = np.asarray(json.loads(q_raw.stdout)["predictions"], dtype=np.float64)
        y_q = np.asarray(q_dgp["y"], dtype=np.float64)
        q_cov = float(np.mean((y_q >= q_preds[:, 0]) & (y_q <= q_preds[:, 2])))

        if not (cate_corr >= 0.70 and iv_corr >= 0.65 and surv_c_idx >= 0.70):
            raise ValueError("statistical validation failed")
        return {
            "policy_abs": max_abs_diff,
            "policy_rel": max_rel_diff,
            "cate_oob_corr": cate_corr,
            "cate_rmse": cate_rmse,
            "blb_coverage": blb_cov,
            "iv_corr": iv_corr,
            "survival_c": surv_c_idx,
            "quantile_coverage": q_cov,
        }


HERE = Path(__file__).resolve().parent
DATA = REPO_ROOT / "data"
TARGET = REPO_ROOT / "target"
STATA = os.environ.get(
    "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
)
R = os.environ.get("RSCRIPT", "/opt/homebrew/bin/Rscript")
SIPP = DATA / "sipp1991_401k.csv"
FLIGHTS = DATA / "flights2013.csv"
RUNS = 7
FLAGS = ["-O3", "-mcpu=native"]
os.environ["R_LIBS_USER"] = str(TARGET / "rlib")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def reference(cells):
    # Independent rowwise implementation. Does not use score histograms.
    g, w, y = cells // 4, cells // 2 % 2, cells % 2
    scores = np.empty(len(cells))
    for f in range(5):
        test = np.arange(len(cells)) % 5 == f
        for group in np.unique(g):
            rows = g == group
            train = rows & ~test
            idx = rows & test
            p = w[train].mean()
            a = y[train & (w == 0)].mean()
            b = y[train & (w == 1)].mean()
            scores[idx] = (
                b - a + np.where(w[idx] == 1, (y[idx] - b) / p, (a - y[idx]) / (1 - p))
            )
    values = []
    for sample in [scores] + [scores[g == k] for k in np.unique(g)]:
        values.extend([sample.mean(), sample.std(ddof=1) / np.sqrt(len(sample))])
    return np.array(values)


def measure(engine, path, reps, forest):
    if forest:
        commands = {
            "Rust": [
                RUST_BIN,
                "cate",
                "--input",
                path,
                "--x",
                "age,inc,educ,fsize,marr,twoearn,db,pira,hown",
                "--w",
                "e401",
                "--y",
                "net_tfa",
                "--folds",
                "5",
                "--trees",
                "50",
                "--method",
                "dr",
                "--summary",
            ],
            "R": [R, HERE / "forest.R", path],
            "Python": [sys.executable, HERE / "forest.py", path],
        }
    else:
        commands = {
            "Rust": [TARGET / "release/examples/strata", path, str(reps)],
            "Clang": [TARGET / "strata", path, str(reps)],
            "R": [R, HERE / "strata.R", path, str(reps)],
            "Python": [sys.executable, HERE / "strata.py", path, str(reps)],
        }
    commands["Stata"] = [
        STATA,
        "-b",
        "do",
        HERE / "bench_stata.do",
        "forest" if forest else "cells",
        path,
        str(reps),
    ]
    with tempfile.TemporaryDirectory() as td:
        start = time.perf_counter_ns()
        result = subprocess.run(
            commands[engine],
            capture_output=True,
            cwd=td,
            text=True,
            check=True,
            timeout=120,
        )
        wall = (time.perf_counter_ns() - start) / 1e6
        line = result.stdout
        if engine == "Stata":
            log = next(Path(td).glob("*.log")).read_text()
            if (
                "StataNow 19.5" not in log
                or "SE—Standard Edition" not in log
                or re.search(r"^r\(\d+\);", log, re.MULTILINE)
            ):
                raise RuntimeError(
                    "check Stata version and batch status: " + log[-320:]
                )
            if forest:
                line = next(s[7:] for s in log.splitlines() if s.startswith("RESULT "))
            else:
                line = (Path(td) / "estimates.txt").read_text()
        if engine == "Rust" and forest:
            d = json.loads(line)
            if d["n"] != 9915:
                raise ValueError("SIPP row loss")
            return d["fit_ms"], wall, [d["ate"], d["ate_se"]]
        compute, *values = map(float, line.split())
        return compute, wall, values


def benchmark(path, reps, expected=None, check=False):
    forest = expected is None
    engines = (
        ["Rust", "R", "Python", "Stata"]
        if forest
        else ["Rust", "Clang", "R", "Python", "Stata"]
    )
    runs = {name: {"compute_ms": [], "wall_ms": []} for name in engines}
    for r in range(1 if check else RUNS):
        for name in engines[r % len(engines) :] + engines[: r % len(engines)]:
            t, wall, values = measure(name, path, reps, forest)
            entry = runs[name]
            if not (0 < t and 0 < wall and np.isfinite([t, wall, *values]).all()):
                raise ValueError((name, t, wall, values))
            if len(values) != (2 if forest else len(expected)):
                raise ValueError("wrong output shape")
            if not forest:
                _, single, single_values = measure(name, path, 1, False)
                np.testing.assert_allclose(single_values, expected, rtol=0, atol=1e-10)
                entry.setdefault("batch_ms", []).append(wall)
                wall = single
                delta = np.abs(expected - values)
                if np.max(delta) > 1e-10:
                    raise ValueError((name, delta))
                entry["max_abs_diff"] = float(np.max(delta))
            if "values" in entry and not np.allclose(
                values, entry["values"], atol=1e-10, rtol=0
            ):
                raise ValueError(f"nonreproducible {name} output")
            entry["values"] = values
            entry["compute_ms"].append(t)
            entry["wall_ms"].append(wall)
        print(path.name, r + 1, flush=True)
    for item in runs.values():
        for key in ("compute_ms", "wall_ms"):
            item["median_" + key] = statistics.median(item[key])
        if not forest:
            item["median_batch_ms"] = statistics.median(item["batch_ms"])
        item["vs_rust"] = item["median_compute_ms"] / runs["Rust"]["median_compute_ms"]
    return {"batch": reps, "engines": runs}


def inference_checks(s):
    import statsmodels.api as sm

    # Same design across methods. Integer age identifies clusters here solely
    # to exercise the covariance formulas, not as a survey design assumption.
    x = sm.add_constant(s[["e401", "educ", "fsize"]]).to_numpy()
    y = s.p401.to_numpy()
    group = s.age.to_numpy()
    fit = sm.OLS(y, x).fit()
    expected = {
        f"hc{i}": fit.get_robustcov_results(cov_type=f"HC{i}").cov_params()
        for i in range(4)
    }
    expected["hac:4"] = fit.get_robustcov_results(
        cov_type="HAC", maxlags=4, use_correction=False
    ).cov_params()
    expected["crv1"] = fit.get_robustcov_results(
        cov_type="cluster", groups=group
    ).cov_params()
    bread = np.linalg.inv(x.T @ x)
    v2 = np.zeros_like(bread)
    v3 = np.zeros_like(bread)
    for g in np.unique(group):
        mask = group == g
        xg = x[mask]
        # Thin SVD of the full cluster hat block factor, independent of the
        # Rust rank-space eigensolver.
        u, singular, _ = np.linalg.svd(
            xg @ np.linalg.cholesky(bread), full_matrices=False
        )
        adjusted = u @ ((u.T @ fit.resid[mask]) / np.sqrt(1 - singular**2))
        influence = bread @ xg.T @ adjusted
        v2 += np.outer(influence, influence)
        deleted = np.linalg.lstsq(x[~mask], y[~mask], rcond=None)[0] - fit.params
        v3 += np.outer(deleted, deleted)
    expected["crv2"] = v2
    expected["crv3"] = v3 * (1 - 1 / len(np.unique(group)))

    def project(method, cols):
        return json.loads(
            output(
                RUST_BIN,
                "blp",
                "--input",
                SIPP,
                "--x",
                cols,
                "--y",
                "p401",
                "--clusters",
                "age",
                "--covariance",
                method,
            )
        )

    errors = {}
    for method, cov in expected.items():
        result = project(method, "e401,educ,fsize")
        errors[method] = float(
            max(
                np.max(np.abs(fit.params - result["coef"])),
                np.max(np.abs(cov.ravel() - result["vcov"])),
            )
        )
    aliased = project("hc1", "e401,educ,fsize,educ")
    if (
        aliased["rank"] != 4
        or aliased["se"][-1] is not None
        or max(errors.values()) > 1e-10
    ):
        raise ValueError(("regression mismatch", errors, aliased["rank"]))
    wild = project("wild:999", "e401,educ,fsize")
    if not np.allclose(
        wild["se"], np.sqrt(expected["hc0"].diagonal()), rtol=0.15, atol=0
    ):
        raise ValueError("wild bootstrap differs from HC0 by over 15%")
    return errors


def sipp_diagnostics(s):
    fit = json.loads(
        output(
            RUST_BIN,
            "cate",
            "--input",
            SIPP,
            "--x",
            "age,inc,educ,fsize,marr,twoearn,db,pira,hown",
            "--y",
            "net_tfa",
            "--w",
            "e401",
            "--method",
            "dr",
            "--trees",
            "50",
            "--folds",
            "5",
        )
    )
    scores = np.array(fit.pop("dr_scores"))
    rank = np.argsort(fit.pop("cate_hat"), kind="stable")
    groups = [
        scores[rank[np.arange(len(rank)) * 4 // len(rank) == k]] for k in range(4)
    ]
    means = np.array([v.mean() for v in groups])
    n = len(scores)
    variance = np.array([v.var() * n / ((n - 4) * len(v)) for v in groups])
    contrast = 2 * norm.sf(
        abs(means[3] - means[0]) / np.sqrt(variance[3] + variance[0])
    )
    avg = np.average(means, weights=1 / variance)
    joint = chi2.sf(np.sum((means - avg) ** 2 / variance), 3)
    fit["gates_max_p_error"] = float(
        max(
            abs(contrast - fit["gates_most_minus_least_p"]),
            abs(joint - fit["gates_wald_p"]),
        )
    )
    if not fit["gates_max_p_error"] <= 1e-10:
        raise ValueError("GATES p-value mismatch")
    np.testing.assert_allclose(means, fit["gates_estimates"], rtol=1e-12)
    np.testing.assert_allclose(
        [scores.mean(), scores.std(ddof=1) / np.sqrt(len(s))],
        [fit["ate"], fit["ate_se"]],
        rtol=1e-12,
    )
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "sample.json"
        # Exact two-action assignment on a small real subset with repeated feature
        # values. Enumerate every allowed partition independently at depth four.
        x = s[["age", "educ"]].to_numpy()[:16]
        reward = scores[:16] / 1000
        path.write_text(json.dumps({"x": x.tolist(), "dr_scores": reward.tolist()}))
        policy = json.loads(
            output(
                RUST_BIN,
                "policy-tree",
                "--input",
                path,
                "--depth",
                "4",
                "--min-node",
                "2",
            )
        )

        def optimum(rows, depth):
            best = max(0.0, float(reward[rows].sum()))
            if depth and len(rows) >= 4:
                for col in x[rows].T:
                    for cut in np.unique(col)[:-1]:
                        left = col <= cut
                        if 2 <= left.sum() <= len(rows) - 2:
                            best = max(
                                best,
                                optimum(rows[left], depth - 1)
                                + optimum(rows[~left], depth - 1),
                            )
            return best

        diff = abs(optimum(np.arange(len(x)), 4) - np.dot(policy["actions"], reward))
        if diff > 1e-10:
            raise ValueError("depth four policy mismatch")
        fit["policy_depth4_abs"] = float(diff)
        features = s[["age", "inc", "educ", "fsize"]].to_numpy().tolist()
        fit["ij"] = {}
        for method in ("causal", "instrumental"):
            inputs = {
                "x": features,
                "y": (s.net_tfa / 1000).tolist(),
                "w": (s.p401 if method == "instrumental" else s.e401).tolist(),
                "z": s.e401.tolist(),
                "x_test": features[:8],
                "ci_group_size": 1,
            }
            path.write_text(json.dumps(inputs))
            result = json.loads(
                output(
                    RUST_BIN, method, "--input", path, "--trees", "300", "--variance"
                )
            )
            se = np.asarray(result["std_errors"], dtype=float)
            if len(se) != 8 or not np.isfinite(se).all() or not np.any(se > 0):
                raise ValueError("missing IJ output")
            fit["ij"][method] = {"se": se.tolist(), "zero_count": int((se == 0).sum())}
    return fit


def binary_inputs(s, f):
    return [
        ("sipp", 4 * (s.inc // 10000).clip(0, 9) + 2 * s.e401 + (s.net_tfa > 0), 1000),
        ("flights", 4 * (f.month - 1) + 2 * f.pm + f.late, 50),
    ]


def native_batches(receipt, s, f, check=False):
    """Collect longer native batches separately, retaining short runs and single-fit walls."""
    receipt["native_measured_at_utc"] = datetime.now(UTC).isoformat()
    for label, cells, _ in binary_inputs(s, f):
        reps = 50000 if label == "sipp" else 2000
        sample = receipt[label]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / (label + ".csv")
            cells.astype(int).to_csv(path, index=False, header=["cell"])
            if sha(path) != sample["encoded_sha256"]:
                raise ValueError("native input drift")
            for r in range(1 if check else RUNS):
                for name in ["Rust", "Clang"] if r % 2 == 0 else ["Clang", "Rust"]:
                    entry = sample["engines"][name]
                    t, wall, values = measure(name, path, reps, False)
                    np.testing.assert_allclose(
                        values, entry["values"], rtol=0, atol=1e-10
                    )
                    if r == 0:
                        entry["native_batch"] = reps
                        for key in ("compute_ms", "batch_ms"):
                            entry["short_" + key] = entry[key]
                            entry[key] = []
                    entry["compute_ms"].append(t)
                    entry["batch_ms"].append(wall)
                    for key in ("compute_ms", "batch_ms"):
                        entry["median_" + key] = statistics.median(entry[key])
            for entry in sample["engines"].values():
                entry["vs_rust"] = (
                    entry["median_compute_ms"]
                    / sample["engines"]["Rust"]["median_compute_ms"]
                )


def run(check=False):
    subprocess.run(
        ["cargo", "build", "--release", "--bins", "--examples"],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        ["clang", *FLAGS, HERE / "strata.c", "-o", TARGET / "strata"], check=True
    )
    receipt = {
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "runs": RUNS,
        "host": {
            "cpu": output("sysctl", "-n", "machdep.cpu.brand_string"),
            "threads": os.cpu_count(),
            "memory_bytes": int(output("sysctl", "-n", "hw.memsize")),
            "macOS": output("sw_vers", "-productVersion"),
            "arch": platform.machine(),
        },
        "versions": {
            "rust": output("rustc", "-V"),
            "clang": output("clang", "--version").splitlines()[0],
            "flags": FLAGS,
            "stata": "StataNow 19.5 SE",
            "R": output(R, "--version").splitlines()[0],
            "grf": output(R, "-e", 'cat(as.character(packageVersion("grf")))'),
            "data_table": output(
                R, "-e", 'cat(as.character(packageVersion("data.table")))'
            ),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "statsmodels": statsmodels.__version__,
            "sklearn": sklearn.__version__,
        },
        "sha256": {p.name: sha(p) for p in [SIPP, FLIGHTS]},
        "simulation": validation(),
    }
    s = pd.read_csv(SIPP)
    receipt["ols_max_abs"] = inference_checks(s)
    receipt["sipp_dr"] = sipp_diagnostics(s)
    f = pd.read_csv(FLIGHTS).dropna()
    receipt["sipp_raw"] = {
        str(w): {
            "count": len(d),
            "sum": float(d.net_tfa.sum()),
            "mean": float(d.net_tfa.mean()),
        }
        for w, d in s.groupby("e401")
    }
    for label, cells, batch in binary_inputs(s, f):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / (label + ".csv")
            cells = cells.astype(int)
            cells.to_csv(path, index=False, header=["cell"])
            expected = reference(cells.to_numpy())
            receipt[label] = dict(
                rows=len(cells),
                encoded_sha256=sha(path),
                reference=expected.tolist(),
                **benchmark(path, batch, expected, check),
            )
    native_batches(receipt, s, f, check)
    receipt["forest_measured_at_utc"] = datetime.now(UTC).isoformat()
    receipt["forest"] = benchmark(SIPP, 1, check=check)
    return receipt


def tables(d):
    raw = d["sipp_raw"]
    dr = d["sipp_dr"]
    lines = [
        "| SIPP 401(k) eligibility | Households | Mean net financial assets |",
        "|---|---:|---:|",
    ]
    for k, label in [("0", "Ineligible"), ("1", "Eligible")]:
        row = raw[k]
        lines.append(f"| {label} | {row['count']:,} | ${row['mean']:,.2f} |")
    lines.extend(
        [
            "",
            f"The raw difference was ${raw['1']['mean'] - raw['0']['mean']:,.2f}. The Rust DR learner estimated ${dr['ate']:,.2f} after adjustment (score SE ${dr['ate_se']:,.2f}).",
            "",
            "| Predicted effect quartile | Mean DR score |",
            "|---|---:|",
        ]
    )
    for i, estimate in enumerate(dr["gates_estimates"], 1):
        lines.append(f"| {i} | ${estimate:,.2f} |")
    lines.extend(
        [
            "",
            f"The top-minus-bottom contrast was ${dr['gates_most_minus_least']:,.2f} (p = {dr['gates_most_minus_least_p']:.4f}). The joint test of equal quartile means gave p = {dr['gates_wald_p']:.4f}. These results give little evidence for using the ranking to assign treatment.",
            "",
            "### Five-fold binary AIPW",
            "",
            "| Sample | Rows | Adjusted difference (pp) | IID score SE (pp) |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, desc in [
        ("sipp", "Positive net assets, eligible minus ineligible"),
        ("flights", "Late arrival, PM minus AM"),
    ]:
        est, se = d[label]["reference"][:2]
        lines.append(
            f"| {desc} | {d[label]['rows']:,} | {100 * est:.4f} | {100 * se:.4f} |"
        )
    lines.extend(
        [
            "",
            "### Matched kernel timings",
            "",
            "| Sample | Engine | Compute (ms) | One-fit wall (ms) | Compute / Rust | Max absolute error |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for label, desc in [("sipp", "SIPP"), ("flights", "Flights")]:
        for name, v in d[label]["engines"].items():
            engine = {"Stata": "Stata Mata", "Python": "NumPy"}.get(name, name)
            lines.append(
                f"| {desc} | {engine} | {v['median_compute_ms']:.6f} | {v['median_wall_ms']:.3f} | {v['vs_rust']:.3f}× | {v['max_abs_diff']:.3e} |"
            )
    lines.extend(
        [
            "",
            "### SIPP forest fits",
            "",
            "| Engine | Estimate ($) | SE ($) | Compute (ms) | Wall (ms) | Compute / Rust | Difference from Rust ($) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, v in d["forest"]["engines"].items():
        engine = {
            "R": "R grf",
            "Python": "Python scikit-learn",
            "Stata": "Stata cate aipw",
        }.get(name, name)
        est, se = v["values"]
        lines.append(
            f"| {engine} | {est:,.2f} | {se:,.2f} | {v['median_compute_ms']:.3f} | {v['median_wall_ms']:.3f} | {v['vs_rust']:.2f}× | {est - dr['ate']:+,.2f} |"
        )
    return "\n".join(lines)


def verify(d):
    if d["runs"] < 7 or d["sha256"] != {p.name: sha(p) for p in [SIPP, FLIGHTS]}:
        raise ValueError("input checksum or run count")
    manifest = (DATA / "MANIFEST.md").read_text()
    for path, shape in [(SIPP, (9915, 14)), (FLIGHTS, (336776, 3))]:
        if sha(path) not in manifest or pd.read_csv(path).shape != shape:
            raise ValueError(f"data manifest mismatch {path}")
    if tables(d) not in (REPO_ROOT / "README.md").read_text():
        raise ValueError("README table drift")
    live = run(check=True)
    for key in ["sipp_raw", "sipp_dr", "simulation", "ols_max_abs"]:
        if d[key] != live[key]:
            raise ValueError(f"stale {key} receipt")
    for key in ["sipp", "flights", "forest"]:
        saved = d[key]
        if key != "forest":
            for field in ["rows", "reference", "encoded_sha256"]:
                if live[key][field] != saved[field]:
                    raise ValueError(f"{key} {field} mismatch")
        for name, result in live[key]["engines"].items():
            item = saved["engines"][name]
            np.testing.assert_allclose(
                item["values"], result["values"], rtol=0, atol=1e-10
            )
            if key != "forest" and name in {"Rust", "Clang"}:
                if item["native_batch"] != result["native_batch"]:
                    raise ValueError("native batch size mismatch")
                for field in ("short_compute_ms", "short_batch_ms"):
                    if len(item[field]) != d["runs"] or not all(
                        t > 0 and np.isfinite(t) for t in item[field]
                    ):
                        raise ValueError("invalid short batch timing")
            if key != "forest":
                err = np.max(np.abs(np.array(item["values"]) - saved["reference"]))
                if err != item["max_abs_diff"] or err > 1e-10:
                    raise ValueError(f"{key} {name} parity mismatch")
            for metric in (
                ("compute_ms", "wall_ms", "batch_ms")
                if key != "forest"
                else ("compute_ms", "wall_ms")
            ):
                times = item[metric]
                if (
                    len(times) != d["runs"]
                    or not all(np.isfinite(times))
                    or min(times) <= 0
                    or statistics.median(times) != item["median_" + metric]
                ):
                    raise ValueError(f"{key} {name} invalid {metric}")
            if (
                item["vs_rust"]
                != item["median_compute_ms"]
                / saved["engines"]["Rust"]["median_compute_ms"]
            ):
                raise ValueError("speed ratio mismatch")
    print(
        "Verified empirical data, estimates, covariance, policy optimality, simulations, parity and timing medians."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    if args.check:
        verify(json.loads(args.out.read_text()))
        sys.exit()
    if args.tables:
        print(tables(json.loads(args.out.read_text())))
        sys.exit()
    data = run()
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
