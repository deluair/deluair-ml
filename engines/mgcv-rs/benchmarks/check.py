"""Compare the same first Bernoulli PIRLS linearization on one CPU thread."""

import hashlib
import json
import math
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

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import scipy
import sklearn
import statsmodels.api as sm
from scipy.interpolate import BSpline
from scipy.linalg.blas import dsyrk
from scipy.stats import rankdata
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parents[1]
RUNS = 9
BLOCK = 8192
CLI = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")) / "release/mgcv-cli"


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def measure(executable, n, p, path, *args):
    out = path.with_suffix(".out")
    times = command(executable, str(n), str(p), str(RUNS), path, out, str(BLOCK), *args)
    return list(map(int, times.splitlines())), out.read_bytes()


def model_parity(raw, labels):
    from io import StringIO

    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize_scalar
    from scipy.special import digamma, expit

    cli = CLI
    x = (raw[:, 0] - raw[:, 0].min()) / np.ptp(raw[:, 0])
    y = raw[:, 2]

    def fit(args, response=y, predictors=x, repeat=1):
        text = StringIO()
        np.savetxt(
            text, np.column_stack((response, predictors)), fmt="%.17g", delimiter=","
        )
        output = subprocess.check_output(
            [cli, *args.split()], input=text.getvalue() * repeat, text=True
        )
        return json.loads(output)

    # Natural cardinal splines. Integrate the piecewise linear second derivatives
    # by two-point Gaussian quadrature, independently of the Rust knot equations.
    unique = np.unique(x)
    knots = unique[np.arange(6) * (len(unique) - 1) // 5]
    basis = CubicSpline(knots, np.eye(6), bc_type="natural")
    sums = basis(x).sum(0)
    pivot = sums.argmax()
    transform = np.delete(np.eye(6), pivot, axis=1)
    transform[pivot] = -np.delete(sums, pivot) / sums[pivot]
    design = np.column_stack((np.ones(len(x)), basis(x) @ transform))
    penalty = np.zeros((6, 6))
    for t in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        width = np.diff(knots)
        d2 = basis(knots[:-1] + width * (1 + t) / 2, 2) @ transform
        penalty[1:, 1:] += d2.T @ (width[:, None] * d2) / 2
    gram = design.T @ design
    values, vectors = np.linalg.eigh(penalty)
    q = vectors[:, -4:]
    n = len(x)

    def reference(rho, method):
        s = np.exp(rho) * penalty
        h = gram + s
        b = np.linalg.solve(h, design.T @ y)
        edf = np.trace(np.linalg.solve(h, gram))
        rss = np.linalg.norm(y - design @ b) ** 2
        if method == "gcv":
            return n * rss / (n - edf) ** 2, b, edf
        df = n - 2 if method == "reml" else n
        variance = (rss + b @ s @ b) / df
        info = h if method == "reml" else q.T @ h @ q
        logdet = np.linalg.slogdet(info)[1] - np.log(values[-4:] * np.exp(rho)).sum()
        return (df * (1 + np.log(2 * np.pi * variance)) + logdet) / 2, b, edf

    for method in ("reml", "ml", "gcv"):
        opt = minimize_scalar(
            lambda r, method=method: reference(r, method)[0],
            bounds=(-12, 0),
            method="bounded",
            options={"xatol": 1e-9},
        )
        for solver in ("", " --bfgs"):
            result = fit(f"gaussian {method} cr:0:6{solver}")
            rho = np.log(result["lambda"][0])
            objective, coef, edf = reference(rho, method)
            np.testing.assert_allclose(rho, opt.x, rtol=0, atol=0.001)
            np.testing.assert_allclose(result["objective"], objective, rtol=1e-9)
            np.testing.assert_allclose(result["coefficients"], coef, atol=1e-9)
            np.testing.assert_allclose(result["edf"], edf, atol=1e-9)

        for factor in (1e-3, 1e2, 1e4):
            scaled = fit(f"gaussian {method} cr:0:6", y, x * factor)
            np.testing.assert_allclose(scaled["objective"], opt.fun, rtol=1e-9)
            np.testing.assert_allclose(
                scaled["lambda"][0] / factor**3, np.exp(opt.x), rtol=0.001
            )

    # Independent score equations, holding the penalty fixed. Labels are
    # nonnegative integer observations for both count-family checks.
    for family, response, score in (
        ("binomial", labels, lambda y, z: y - expit(z)),
        ("poisson", labels, lambda y, z: y - np.exp(z)),
        ("nb:2", labels, lambda y, z: 2 * (y - np.exp(z)) / (2 + np.exp(z))),
        ("gamma:2", y, lambda y, z: 2 * (y / np.exp(z) - 1)),
        ("tweedie:1.5:1", y, lambda y, z: (y - np.exp(z)) * np.exp(-z / 2)),
        ("quantile:0.5:1:0.3", y, lambda y, z: 0.5 - expit((z - y) / 0.3)),
        (
            "beta:10",
            raw[:, 4],
            lambda y, z: (
                10
                * expit(z)
                * expit(-z)
                * (
                    np.log(y / (1 - y))
                    - digamma(10 * expit(z))
                    + digamma(10 * expit(-z))
                )
            ),
        ),
    ):
        result = fit(f"{family} reml cr:0:6 --lambda=0.01", response)
        b = np.array(result["coefficients"])
        gradient = design.T @ score(response, design @ b) - 0.01 * penalty @ b
        np.testing.assert_allclose(gradient, 0, atol=1e-5, err_msg=family)

    pair = raw[:, :2] / raw[:, :2].max(0)
    for term in (
        "te=cr:0:4+cr:1:4",
        "ti=cr:0:4+cr:1:4",
        "tp:0,1:10",
        "cc:0:6",
        "bs:0:6",
    ):
        result = fit(f"gaussian reml {term}", raw[:, 5], pair)
        if not 0 < result["edf"] <= len(result["coefficients"]) + 1e-6:
            raise AssertionError(term)

    # The two-level graph penalty is the squared difference between means.
    graph = fit("gaussian reml mrf:0:2:0-1 --lambda=1", y, labels)
    indicator = np.eye(2)[labels]
    means = np.linalg.solve(
        indicator.T @ indicator + [[1, -1], [-1, 1]], indicator.T @ y
    )
    np.testing.assert_allclose(graph["coefficients"][0], y.mean(), atol=1e-9)
    small_group = np.bincount(labels).argmin()
    np.testing.assert_allclose(
        graph["coefficients"][1], means[small_group] - y.mean(), atol=1e-9
    )

    # Repeating the panel and penalty together must preserve the fitted mode.
    repeats = 1_000_000 // n + 1
    small = fit("binomial reml cr:0:6 --grid=0:64 --lambda=1", labels)
    large = fit(
        f"binomial reml cr:0:6 --grid=0:64 --lambda={repeats}", labels, x, repeats
    )
    np.testing.assert_allclose(small["coefficients"], large["coefficients"], atol=1e-8)
    print(f"Fit parity passed, including {n * repeats:,} discretized rows")


def empirical(data, names, path):
    records = []
    for name in ("Banks", "Insur", "Oil"):
        response = data[:, names.index(name)]
        x = data[:, names.index("Fin")]
        design = np.column_stack((np.ones(len(x)), x - x.mean()))
        base = sm.OLS(response, design).fit()
        args = [
            CLI,
            "gaussian",
            "reml",
            "linear:0",
            f"--input={path}",
            f"--columns={name},Fin",
        ]
        line = json.loads(command(*args, "--se=hac:5"))
        reference = base.get_robustcov_results(
            cov_type="HAC", maxlags=5, use_correction=False
        )
        np.testing.assert_allclose(
            line["coefficients"], reference.params, atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            line["standard_errors"], reference.bse, atol=1e-10, rtol=0
        )
        smooth = json.loads(
            command(*[("cr:0:10" if v == "linear:0" else v) for v in args])
        )
        if line["nobs"] != len(response) or smooth["omitted"] != 0:
            raise AssertionError("incomplete empirical sample")
        records.append(
            {
                "industry": name,
                "mean_daily_return": response.mean(),
                "slope": line["coefficients"][1],
                "hac5_se": line["standard_errors"][1],
                "reml_edf": smooth["edf"],
                "reml_lambda": smooth["lambda"][0],
            }
        )
    return records


def inference_parity(data, names, path):
    y = data[:, names.index("Banks")]
    x = data[:, names.index("Fin")]
    design = np.column_stack((np.ones(len(x)), x - x.mean()))
    base = sm.OLS(y, design).fit()
    args = [
        CLI,
        "gaussian",
        "reml",
        "linear:0",
        f"--input={path}",
        "--columns=Banks,Fin",
    ]
    for i in range(4):
        fit = json.loads(command(*args, f"--se=hc{i}"))
        np.testing.assert_allclose(
            fit["standard_errors"], getattr(base, f"HC{i}_se"), rtol=0, atol=1e-10
        )
    aliased = json.loads(command(*args, "linear:0", "--se=hc3"))
    assert aliased["rank"] == 2 and aliased["aliases"] == 1
    np.testing.assert_allclose(
        aliased["coefficients"], [*base.params, 0], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        aliased["standard_errors"], [*base.HC3_se, 0], atol=1e-10, rtol=0
    )
    years = (data[:, 0] // 10000).astype(int)
    groups = np.unique(years)
    bread = np.linalg.inv(design.T @ design)
    adjusted = [[], []]
    for year in groups:
        a = design[years == year]
        resid = base.resid[years == year]
        # Direct observation-space deletion adjustment, independent of Rust's
        # coefficient-space factorization.
        vals, vecs = np.linalg.eigh(np.eye(len(a)) - a @ bread @ a.T)
        for out, power in zip(adjusted, (-0.5, -1)):
            out.append(bread @ a.T @ vecs @ (vals**power * (vecs.T @ resid)))
    expected = [
        base.get_robustcov_results(cov_type="cluster", groups=years).bse,
        np.linalg.norm(adjusted[0], axis=0),
        np.linalg.norm(adjusted[1], axis=0) * np.sqrt((len(groups) - 1) / len(groups)),
    ]
    payload = json.dumps(
        [{"y": a, "x": b, "year": str(c)} for a, b, c in zip(y, x, years)]
        + [{"x": None}]
    )
    for i, se in enumerate(expected, 1):
        fit = json.loads(
            subprocess.check_output(
                [*args[:4], "--json", "--columns=y,x,year", f"--se=crv{i}"],
                input=payload,
                text=True,
            )
        )
        assert fit["omitted"] == 1 and fit["nobs"] == len(y)
        np.testing.assert_allclose(fit["standard_errors"], se, rtol=0, atol=1e-10)
    # Dense Gaussian random-intercept equations, one effect per calendar year.
    codes = np.searchsorted(groups, years)
    indicators = np.eye(len(groups))[codes]
    z = np.column_stack([design, indicators])
    target = np.linalg.solve(
        z.T @ z + np.diag([0.0, 0.0] + [1.0] * len(groups)), z.T @ y
    )
    payload = json.dumps(np.column_stack((y, x, codes)).tolist())
    re_fit = json.loads(
        subprocess.check_output(
            [*args[:4], f"re:1:{len(groups)}", "--lambda=1", "--json"],
            input=payload,
            text=True,
        )
    )
    np.testing.assert_allclose(re_fit["coefficients"], target, atol=1e-10, rtol=0)
    boot = json.loads(command(*args, "--se=bootstrap:999:42"))
    np.testing.assert_allclose(boot["standard_errors"], base.HC0_se, rtol=0.1)
    print(
        "Verified HC0–HC3, CRV1–CRV3, HAC, multiplier dispersion, JSON omissions and alias handling"
    )


def panel(data, p):
    lag = data[:-1, 1:].ravel()
    y = (data[1:, 1:].ravel() > 0).astype(float)
    ranks = rankdata(lag)
    x = (ranks - ranks.min()) / np.ptp(ranks)
    knots = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, p - 2), [1.0] * 3]
    design = BSpline.design_matrix(x, knots, 3)
    # Also fit the entire response through the public API. Check the converged
    # penalized score independently on the raw B-spline basis.
    payload = "".join(f"{int(b)},{v!r}\n" for b, v in zip(y, x.tolist()))
    fit = json.loads(
        subprocess.check_output(
            [CLI, "binomial", "reml", f"bs:0:{p}", "--lambda=0.01"],
            text=True,
            input=payload,
        )
    )
    assert fit["nobs"] == len(y) and fit["omitted"] == 0
    marginal = np.asarray(design.sum(axis=0)).ravel()
    pivot = marginal.argmax()
    b = np.array(fit["coefficients"])
    raw = (
        np.insert(b[1:], pivot, -np.delete(marginal, pivot) @ b[1:] / marginal[pivot])
        + b[0]
    )
    spline = BSpline(knots, np.eye(p), 3)
    rough = np.zeros((p, p))
    delta = np.diff(knots[3:-3])
    for sign in (-1, 1):
        d = spline(knots[3:-4] + delta * (1 + sign / np.sqrt(3)) / 2, 2)
        rough += d.T @ (delta[:, None] * d) / 2
    gradient = design.T @ (y - scipy.special.expit(design @ raw)) - 0.01 * rough @ raw
    np.testing.assert_allclose(gradient, 0.0, rtol=0, atol=1e-10)
    summary = {
        "rows": len(y),
        "columns": p,
        "positive": int(y.sum()),
        "fixed_lambda": fit["lambda"][0],
        "edf": fit["edf"],
        "max_abs_penalized_score": float(abs(gradient).max()),
    }
    return design, y, summary


def output(h, g):
    return np.tril(h).tobytes() + np.asarray(g).ravel().tobytes()


def timed(kernel):
    times = []
    for i in range(RUNS + 2):
        start = time.perf_counter_ns()
        h, g = kernel()
        elapsed = time.perf_counter_ns() - start
        if i >= 2:
            times.append(elapsed)
    return times, output(h, g)


def checksum_reference(values, offset, w, score, p):
    # math.fsum over all rows supporting each coefficient pair. No BLAS or
    # native partial sums enter the reference.
    h = np.zeros((p, p))
    g = np.zeros(p)
    order = offset.argsort(kind="stable")
    a = values[order]
    s = score[order]
    weights = w[order]
    ends = np.searchsorted(offset[order], np.arange(p + 1))
    for j in range(p):
        rows = np.arange(ends[max(0, j - 3)], ends[j + 1])
        idx = j - offset[order[rows]]
        col = a[rows, idx]
        g[j] = math.fsum(col * s[rows])
        for k in range(max(0, j - 3), j + 1):
            mask = idx >= j - k
            h[j, k] = math.fsum(
                (weights[rows] * col)[mask] * a[rows[mask], idx[mask] + k - j]
            )
    return output(h, g)


def benchmarks(design, y, tmp):
    n, p = design.shape
    values = design.data.reshape(n, 4)
    offset = design.indices.reshape(n, 4)[:, 0].astype(np.int64)
    assert np.all(design.indices.reshape(n, 4) == offset[:, None] + np.arange(4))
    w = np.full(n, 0.25)
    score = y - 0.5
    oracle = checksum_reference(values, offset, w, score, p)
    expected = np.frombuffer(oracle, "<f8")
    stats = {}
    outputs = []

    def record(key, label, times, out):
        if len(times) != RUNS or min(times) <= 0:
            raise ValueError("incomplete timing record")
        arr = np.frombuffer(out, "<f8")
        error = float(np.max(abs(arr - expected)))
        np.testing.assert_allclose(arr, expected, rtol=0, atol=1e-10, err_msg=key)
        outputs.append(arr)
        stats[key] = {
            "label": label,
            "runs_ns": times,
            "median_ms": statistics.median(times) / 1e6,
            "sha256": hashlib.sha256(out).hexdigest(),
            "max_abs_error": error,
        }

    path = tmp / "input"
    with path.open("wb") as f:
        for arr in (values, w, score, offset):
            arr.tofile(f)
    fixture_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    flags = [
        "-O3",
        "-mcpu=native"
        if platform.machine() in ("arm64", "aarch64")
        else "-march=native",
        "-std=c11",
    ]
    c = tmp / "reference"
    command("clang", *flags, ROOT / "benchmarks/reference.c", "-o", c, "-lm")
    rust = CLI.with_name("bench")
    record("rust", "Rust cubic spans", *measure(rust, n, p, path))
    record("clang", "Clang cubic spans", *measure(c, n, p, path))

    dense = design.toarray()
    wx = np.empty_like(dense[:BLOCK])
    h = np.empty((p, p))
    g = np.empty(p)
    slices = [slice(i, i + BLOCK) for i in range(0, n, BLOCK)]

    def matmul():
        h.fill(0.0)
        g.fill(0.0)
        for sl in slices:
            a = dense[sl]
            np.multiply(a, w[sl, None], out=wx[: len(a)])
            h[:] += a.T @ wx[: len(a)]
            g[:] += a.T @ score[sl]
        return h, g

    record("numpy", "NumPy dense matmul", *timed(matmul))
    root_w = np.empty_like(w)

    def symmetric():
        h.fill(0.0)
        g.fill(0.0)
        np.sqrt(w, out=root_w)
        for sl in slices:
            a = dense[sl]
            np.multiply(a, root_w[sl, None], out=wx[: len(a)])
            h[:] += dsyrk(1.0, wx[: len(a)].T, lower=1)
            g[:] += a.T @ score[sl]
        return h, g

    record("dsyrk", "SciPy dense DSYRK", *timed(symmetric))
    blocks = [design[sl] for sl in slices]

    def csr():
        h.fill(0.0)
        g.fill(0.0)
        for sl, a in zip(slices, blocks):
            h[:] += (a.T @ a.multiply(w[sl, None])).toarray()
            g[:] += a.T @ score[sl]
        return h, g

    record("scipy", "SciPy sparse CSR", *timed(csr))
    idx = np.arange(p - 3)

    def spans():
        h.fill(0.0)
        g.fill(0.0)
        for sl in slices:
            a = values[sl]
            for j in range(4):
                group = slice(j, j + p - 3)
                g[group] += np.bincount(
                    offset[sl], a[:, j] * score[sl], minlength=p - 3
                )
                wj = a[:, j] * w[sl]
                for k in range(j + 1):
                    h[j + idx, k + idx] += np.bincount(
                        offset[sl], wj * a[:, k], minlength=p - 3
                    )
        return h, g

    record("bincount", "NumPy cubic spans", *timed(spans))
    rscript = shutil.which("Rscript")
    if rscript:
        code = """
        a <- commandArgs(TRUE)
        x <- t(matrix(readBin(a[1], "double", as.integer(a[2])*as.integer(a[3])), nrow=as.integer(a[3])))
        n <- nrow(x)
        w <- rep(.25,n)
        s <- readBin(a[4], "double", n)
        blocks <- split(seq_len(n), (seq_len(n)-1)%/%as.integer(a[7]))
        xb <- lapply(blocks,function(rows) x[rows,])
        for(i in 1:(as.integer(a[5])+2)) {
          start <- proc.time()[3]
          h <- matrix(0,ncol(x),ncol(x))
          g <- numeric(ncol(x))
          for(j in seq_along(blocks)) {
            h <- h + crossprod(xb[[j]],w[blocks[[j]]]*xb[[j]])
            g <- g + crossprod(xb[[j]],s[blocks[[j]]])
          }
          elapsed <- proc.time()[3]-start
          if(i>2)cat(sprintf("%.0f\\n",elapsed*1e9))
        }
        h[upper.tri(h)] <- 0
        writeBin(c(t(h),g),a[6])
        """
        dense.tofile(tmp / "x")
        score.tofile(tmp / "s")
        times = command(
            rscript,
            "--vanilla",
            "-e",
            code,
            tmp / "x",
            str(n),
            str(p),
            tmp / "s",
            str(RUNS),
            tmp / "r",
            str(BLOCK),
        )
        record(
            "r",
            "R crossprod",
            list(map(int, times.splitlines())),
            (tmp / "r").read_bytes(),
        )
    pairwise = float(np.ptp(outputs, axis=0).max())
    if pairwise > 1e-10:
        raise AssertionError(f"pairwise difference {pairwise}")
    for r, arr in zip(stats.values(), outputs):
        r["rust_speedup"] = r["median_ms"] / stats["rust"]["median_ms"]
        r["max_abs_diff_vs_rust"] = float(np.max(abs(outputs[0] - arr)))
    # Signed weights also exercise both dense Accelerate paths and a tail block.
    count = 1537
    signed = w[:count].copy()
    signed[800:] *= -1
    with path.open("wb") as f:
        for arr in (dense[:count], signed, score[:count]):
            arr.tofile(f)
    _, mixed = measure(rust, count, p, path, "dense")
    contrast = dense[:count].T @ (signed[:, None] * dense[:count])
    rhs = dense[:count].T @ score[:count]
    np.testing.assert_allclose(
        np.frombuffer(mixed, "<f8"),
        np.frombuffer(output(contrast, rhs), "<f8"),
        rtol=0,
        atol=1e-10,
    )
    return {
        "results": stats,
        "max_pairwise_abs_diff": pairwise,
        "oracle_sha256": hashlib.sha256(oracle).hexdigest(),
        "fixture_sha256": fixture_hash,
        "c_flags": " ".join(flags),
    }


def render(report):
    host = report["host"]
    table = [
        "<!-- measurements -->",
        "## Daily industry returns",
        "",
        f"Each regression uses {report['data']['rows']:,} dates. The slope gives the change in the industry's daily return in percentage points associated with a one percentage point increase in the same day's `Fin` return. The last column comes from a separate natural cubic GAM with ten basis functions.",
        "",
        "| Response | Daily arithmetic mean (%) | Linear slope | HAC SE (5 lags) | REML GAM EDF |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["empirical"]:
        table.append(
            f"| {row['industry']} | {100 * row['mean_daily_return']:.5f} | {row['slope']:.6f} | {row['hac5_se']:.6f} | {row['reml_edf']:.4f} |"
        )
    panel = report["workloads"][0]
    table.extend(
        [
            "",
            "## Same-host kernel measurements",
            "",
            f"{host['cpu']} ({host['os']}, {host['arch']}). Each run processes {panel['rows']:,} industry-date pairs, including {panel['positive']:,} positive next-day returns. The table compares nine in-process calls per implementation after two warmups. Speedup is reference median divided by Rust median for the same basis width.",
            "",
            "| Columns | Engine | Median (ms) | Speedup | Max abs. diff vs Rust | Max abs. error vs fsum |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for work in report["workloads"]:
        for row in work["results"].values():
            table.append(
                f"| {work['columns']} | {row['label']} | {row['median_ms']:.6f} | {row['rust_speedup']:.2f}× | {row['max_abs_diff_vs_rust']:.4g} | {row['max_abs_error']:.4g} |"
            )
    diff = max(w["max_pairwise_abs_diff"] for w in report["workloads"])
    table.extend(
        [
            "",
            f"Maximum absolute difference across all engine pairs and entries was {diff:.6g}.",
        ]
    )
    if report["versions"]["R"] is None:
        table.append("R was unavailable on PATH during this run.")
    table.append("<!-- end measurements -->")
    return "\n".join(table)


def main():
    if sys.byteorder != "little":
        raise RuntimeError("C binary fixture requires little endian")
    path = ROOT / "data/ff49.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        digest != "3084c5fdceeb16c0f46186f32bcf0da7a391e52ccd288bf0f3620421e126ead3"
        or digest not in (path.parent / "MANIFEST.md").read_text()
    ):
        raise ValueError("unexpected FF49 file or manifest")
    with path.open() as f:
        names = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if (
        data.shape != (6748, 50)
        or len(set(names)) != 50
        or not np.isfinite(data).all()
        or not np.all(np.diff(data[:, 0]) > 0)
        or data[0, 0] != 20000103
        or data[-1, 0] != 20261030
    ):
        raise ValueError("invalid FF49 panel")
    model_parity(*load_breast_cancer(return_X_y=True))
    inference_parity(data, names, path)
    records = empirical(data, names, path)
    cpu = platform.processor()
    memory = None
    if sys.platform == "darwin":
        cpu = command("sysctl", "-n", "machdep.cpu.brand_string")
        memory = int(command("sysctl", "-n", "hw.memsize"))
    elif Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    report = {
        "measured_utc": datetime.now(UTC).isoformat(),
        "host": {
            "cpu": cpu,
            "os": platform.platform(),
            "arch": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "memory_bytes": memory,
        },
        "versions": {
            "rustc": command("rustc", "-V"),
            "cargo": command("cargo", "-V"),
            "clang": command("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "statsmodels": sm.__version__,
            "R": command("Rscript", "--version") if shutil.which("Rscript") else None,
        },
        "data": {
            "path": "data/ff49.csv",
            "sha256": digest,
            "rows": len(data),
            "columns": len(names),
            "first": int(data[0, 0]),
            "last": int(data[-1, 0]),
            "vintage": "CRSP 202610",
        },
        "empirical": records,
        "method": {
            "kernel": "first Bernoulli PIRLS lower X'WX and X's, eta=0, w=0.25, s=I(next return>0)-0.5",
            "predictor": "pooled same-day return midrank rescaled to [0,1], open uniform cubic B-splines",
            "layout": "date major, then source industry order; four active f64 values per row, weights, scores, uint64 offsets",
            "checksum": "SHA-256 of little-endian f64, row-major lower triangle in square matrix with zero upper, then score",
            "oracle": "math.fsum per active column and pair",
            "absolute_tolerance": 1e-10,
            "rust_profile": "release opt-level=3 fat LTO codegen-units=1",
            "rustflags": os.environ.get("RUSTFLAGS", ""),
            "block_rows": BLOCK,
            "blas_threads_requested": 1,
            "warmups": 2,
            "runs": RUNS,
        },
        "workloads": [],
    }
    for p in (32, 64):
        design, y, summary = panel(data, p)
        with tempfile.TemporaryDirectory() as tmp:
            summary.update(benchmarks(design, y, Path(tmp)))
        report["workloads"].append(summary)
        print(
            f"{p} columns, maximum pairwise error {summary['max_pairwise_abs_diff']:.4g}"
        )
        print({k: r["median_ms"] for k, r in summary["results"].items()})
    results = ROOT / "benchmarks/results.json"
    readme = ROOT / "README.md"
    before, rest = readme.read_text().split("<!-- measurements -->")
    _, after = rest.split("<!-- end measurements -->")
    results.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    readme.write_text(before + render(json.loads(results.read_text())) + after)


if __name__ == "__main__":
    main()
