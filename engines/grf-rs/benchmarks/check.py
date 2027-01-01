"""Estimator checks, empirical analysis, presorted CART and forest timing."""

import ctypes as ct
import hashlib
from datetime import datetime, timezone
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import math
import os
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac, cov_cluster

features = "age,inc,fsize,educ,db,marr,twoearn,pira,hown"
sipp = "data/sipp1991_401k.csv"
ff = "data/ff49_daily_2000_2026.csv.gz"


def digest(data):
    return hashlib.sha256(data).hexdigest()


import numpy as np
import scipy
from scipy import integrate, linalg

sys.path.insert(0, "bindings")
from grf import run

target = Path("target")
source = target / "trial.bin"
x, y, w = np.fromfile(source).reshape(3, -1)
n = len(x)
query = np.unique(x)[:, None]
one = np.ones(n)
e = one * w.mean()
m = one * y.mean()


def matrix(*cols):
    return np.asfortranarray(np.column_stack(cols))


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.PIPE).strip()


def estimators():
    def fit(op, *data, **kw):
        return run(op, matrix(x, *data), 1, query, trees=128, **kw)

    pred = fit(1, y, w, se=True)
    np.testing.assert_array_equal(pred.T.ravel(), np.fromfile(target / "r.bin"))
    query.tofile(target / "query.bin")
    cli = command(
        "target/release/grf",
        "1",
        str(n),
        "1",
        "0",
        "128",
        "1",
        "0",
        "1",
        "5",
        "6",
        str(source),
        "target/query.bin",
    )
    np.testing.assert_array_equal(pred.T.ravel(), np.fromstring(cli, sep=" "))
    base = fit(1, y, w, m, e, se=True)
    np.testing.assert_array_equal(fit(2, y, w, m, e, w, e, se=True), base)
    np.testing.assert_array_equal(fit(2, y, w, w, se=True), pred)
    np.testing.assert_array_equal(
        fit(5, y, w, m, e, one, one, y, one * 0, se=True), base
    )
    # Re-express the outcome as the observed-event part plus an imputed tail.
    uncensored = (y <= np.median(y)).astype(float)
    np.testing.assert_array_equal(
        fit(5, np.minimum(y, np.median(y)), w, m, e, uncensored, one, y, one * 0),
        base[:, :1],
    )
    np.testing.assert_allclose(
        fit(1, m + (w - e) * x.mean(), w, m, e).ravel(), x.mean(), atol=1e-12
    )
    arm = np.searchsorted(query.ravel(), x)
    p = one / 3
    design = np.column_stack([arm == j for j in (1, 2)]) - 1 / 3
    slopes = np.diff(query.ravel())
    multi = run(4, matrix(w, design @ slopes, arm, one * 0, p, p), 1, trees=128)
    np.testing.assert_allclose(multi, np.tile(slopes, (n, 1)))
    auto = run(4, matrix(w, y, arm), 1, trees=128)
    assert auto.shape == (n, 2) and np.isfinite(auto).all()
    med = fit(3, y, arg=0.5)
    assert np.isin(med, y).all()
    np.testing.assert_array_equal(fit(3, x, arg=0.5), query)
    mu0, mu1 = one * y[w == 0].mean(), one * y[w == 1].mean()
    scores = run(9, matrix(y, w, e, mu0, mu1), 1).ravel()
    rewards = run(10, matrix(y, w, mu0, mu1, 1 - e, e), 1)
    np.testing.assert_allclose(rewards[:, 1] - rewards[:, 0], scores)
    chosen = run(6, matrix(x, rewards), 1, query, arg=2)
    expected = [np.argmax(rewards[x == v].sum(axis=0)) for v in query.ravel()]
    np.testing.assert_array_equal(chosen.ravel(), expected)
    design = matrix(one, x)
    beta = linalg.lstsq(design, scores)[0]
    influence = linalg.pinv(design) * (scores - design @ beta)
    sums = np.array([influence[:, x == v].sum(axis=1) for v in query.ravel()])
    se = np.sqrt((sums * sums).sum(axis=0) * 3 / 2 * (n - 1) / (n - 2))
    np.testing.assert_allclose(
        run(7, matrix(design, scores, arm), 2, clustered=True),
        matrix(beta, se),
        atol=1e-12,
    )

    # Numerical integration of TOC with fractional inclusion inside dose ties.
    def rate(weights):
        mass = np.array([weights[x == v].sum() for v in query.ravel()[::-1]])
        values = np.array(
            [weights[x == v] @ scores[x == v] for v in query.ravel()[::-1]]
        )
        ranks = np.r_[0, mass.cumsum() / mass.sum()]
        totals = np.r_[0, values.cumsum() / mass.sum()]

        def toc(t):
            return np.interp(t, ranks, totals) / t - totals[-1]

        return np.array(
            [
                integrate.quad(lambda u: u**j * toc(u), 0, 1, points=ranks[1:-1])[0]
                for j in (0, 1)
            ]
        )

    delta = np.eye(n) * 1e-4
    deriv = np.array([(rate(one + h) - rate(one - h)) / 2e-4 for h in delta])
    expected = np.stack(
        [rate(one), linalg.norm(deriv, axis=0) * np.sqrt(n / (n - 1))], axis=1
    )
    np.testing.assert_allclose(
        run(8, matrix(x, scores), 1).ravel(), expected.ravel(), rtol=1e-8, atol=1e-9
    )


def check_inference():
    design = matrix(one, x)
    fit = sm.OLS(y, design).fit()
    for j in range(4):
        result = run(7, matrix(design, y), 2, arg=j + 1)
        np.testing.assert_allclose(
            result, matrix(fit.params, getattr(fit, f"HC{j}_se")), atol=1e-10, rtol=0
        )
    for j in (0, 1, 5):
        se = np.sqrt(cov_hac(fit, nlags=j, use_correction=False).diagonal())
        np.testing.assert_allclose(
            run(7, matrix(design, y), 2, arg=8, min_leaf=j)[:, 1],
            se,
            atol=1e-10,
            rtol=0,
        )
    ids = np.arange(n) % 8
    clustered = matrix(design, y, ids)
    se = np.sqrt(cov_cluster(fit, ids).diagonal())
    np.testing.assert_allclose(
        run(7, clustered, 2, clustered=True, arg=5)[:, 1], se, atol=1e-10, rtol=0
    )
    # Direct observation-space CR2/3 versus the smaller coefficient-space blocks.
    pinv = linalg.pinv(design)
    for kind in (2, 3):
        scores = []
        for g in np.unique(ids):
            i = ids == g
            block = np.eye(i.sum()) - design[i] @ pinv[:, i]
            adj = linalg.fractional_matrix_power(block, -0.5 if kind == 2 else -1)
            scores.append(pinv[:, i] @ adj @ fit.resid[i])
        se = linalg.norm(scores, axis=0)
        np.testing.assert_allclose(
            run(7, clustered, 2, clustered=True, arg=kind + 4)[:, 1],
            se,
            atol=1e-10,
            rtol=0,
        )
    boot = run(7, clustered, 2, clustered=True, arg=9, trees=20000)
    np.testing.assert_array_equal(
        boot, run(7, clustered, 2, clustered=True, arg=9, trees=20000)
    )
    np.testing.assert_allclose(
        boot[:, 1], np.sqrt(cov_cluster(fit, ids, False).diagonal()), rtol=0.04
    )
    alias = matrix(one, x, x)
    np.testing.assert_allclose(
        run(7, matrix(alias, y), 3)[:, 0], linalg.pinv(alias) @ y, atol=1e-10, rtol=0
    )


def timed(fn):
    times = []
    for i in range(12):
        start = perf_counter_ns()
        result = fn()
        elapsed = (perf_counter_ns() - start) / 1e6
        if i >= 3:
            times.append(elapsed)
    return times, result.ravel()


def r_time(*args):
    lines = command(
        "Rscript", "--vanilla", "benchmarks/time.R", *args, "target/r_time.bin"
    )
    return list(map(float, lines.split())), np.fromfile("target/r_time.bin")


def measurements(times, results, exact=True):
    assert all(len(v) == 9 and min(v) > 0 for v in times.values())
    med = {k: statistics.median(v) for k, v in times.items()}
    receipt = dict(
        samples_ms=times,
        median_ms=med,
        speedup_vs={k: v / med["rust"] for k, v in med.items() if k != "rust"},
        sha256={k: digest(v.astype("<f8").tobytes()) for k, v in results.items()},
        sums={k: math.fsum(v) for k, v in results.items()},
    )
    assert all(np.isfinite(v).all() for v in results.values())
    if exact:
        receipt["max_abs_error"] = {
            k: float(np.max(np.abs(v - results["rust"]))) for k, v in results.items()
        }
        receipt["sum_error"] = {
            k: abs(v - receipt["sums"]["rust"]) for k, v in receipt["sums"].items()
        }
        assert max(receipt["max_abs_error"].values()) <= 1e-10, receipt
        assert max(receipt["sum_error"].values()) <= 1e-10, receipt
    print(med, receipt.get("max_abs_error"), flush=True)
    return receipt


def node(feature, y, w):
    # Inverse-Jacobian scaled Robinson gradients, fixed across engines.
    slope = (w @ y) / (w @ w)
    labels = (w * (y - slope * w)) / np.mean(w * w)
    order = np.argsort(feature, kind="stable")
    return feature[order], labels[order], labels.mean()


def scan(nodes):
    meta = np.array([(len(x), a) for x, _, a in nodes], dtype=float)
    data = np.vstack([np.concatenate(cols) for cols in list(zip(*nodes))[:2]])
    data.tofile("target/scan.bin")
    meta.tofile("target/meta.bin")
    times, results = {}, {}
    lines = command(
        "target/release/kernel", "target/scan.bin", "target/meta.bin", "target/out.bin"
    )
    times["rust"] = [int(s) / 1e6 for s in lines.split()]
    results["rust"] = np.fromfile("target/out.bin")
    c = ct.CDLL(str((target / "reference.so").resolve())).solve
    c.argtypes = [ct.c_void_p] * 3 + [ct.c_size_t, ct.c_void_p]
    c.restype = ct.c_uint64
    out = np.empty(meta.size)
    args = (
        data[0].ctypes.data,
        data[1].ctypes.data,
        meta.ctypes.data,
        len(nodes),
        out.ctypes.data,
    )
    times["clang"] = [c(*args) / 1e6 for _ in range(12)][3:]
    results["clang"] = out.copy()

    def numpy_scan():
        for j, (x, y, mean) in enumerate(nodes):
            n = len(x)
            out[2 * j : 2 * j + 2] = 0
            if n < 20 or x[0] == x[-1]:
                continue
            k = np.flatnonzero(x[9 : n - 10] < x[10 : n - 9]) + 10
            if k.size:
                gain = (np.cumsum(y)[k - 1] - k * mean) ** 2 / (k * (n - k))
                best = gain.argmax()
                if gain[best] > 0:
                    out[2 * j : 2 * j + 2] = k[best], gain[best] * n
        return out

    times["numpy"], results["numpy"] = timed(numpy_scan)
    times["r"], results["r"] = r_time("target/scan.bin", "target/meta.bin")
    return dict(
        nodes=len(nodes),
        sorted_rows=data.shape[1],
        input_sha256=digest(data.tobytes() + meta.tobytes()),
        **measurements(times, results),
    )


def panel_nodes():
    df = pd.read_csv(ff)
    returns = df.iloc[:, 1:].to_numpy()
    years = df.date.to_numpy()[1:] // 10000
    market = returns[1:].mean(axis=1)
    for year in np.unique(years):
        idx = years == year
        w = market[idx]
        for series in returns.T:
            y = series[1:][idx]
            yield node(abs(series[:-1][idx]), y - y.mean(), w - w.mean())


def forest(data):
    data.T.tofile("target/forest.bin")
    times, results = {}, {}
    times["rust"], results["rust"] = timed(
        lambda: run(1, data, 9, trees=128, min_leaf=20, seed=2026)
    )
    times["grf"], results["grf"] = r_time("forest", "target/forest.bin")
    a, b = results.values()
    return dict(
        trees=128,
        threads=4,
        seed=2026,
        min_leaf=20,
        mtry=3,
        rows=len(a),
        mean_predictions={k: float(v.mean()) for k, v in results.items()},
        correlation=float(np.corrcoef(a, b)[0, 1]),
        rmse=float(np.mean((a - b) ** 2) ** 0.5),
        **measurements(times, results, False),
    )


def check_files():
    df = pd.read_csv(sipp).sample(300, random_state=42).reset_index(drop=True)
    df.loc[:2, "age"] = np.nan
    df["copy"] = df.age
    df["group"] = np.arange(len(df)) // 3
    df.to_json("target/rows.json", orient="records")
    df.to_csv("target/rows.csv.gz", index=False, na_rep="NaN")

    def analyze(path):
        return json.loads(
            command(
                "target/release/grf",
                "analyze",
                path,
                "net_tfa",
                "e401",
                "age,copy,inc",
                "64",
                "group",
            )
        )

    a = analyze("target/rows.csv.gz")
    assert a == analyze("target/rows.json")
    assert a["dropped"] == 3 and a["blp"]["rank"] == 3 and a["blp"]["units"] == 99
    Path("target/invalid.csv").write_text(
        "net_tfa,e401,age,copy,inc,group\n1,0,oops,23,2,42\n"
    )
    try:
        analyze("target/invalid.csv")
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError("malformed number accepted")


def empirical():
    info = json.loads(
        command(
            "target/release/grf", "analyze", sipp, "net_tfa", "e401", features, "256"
        )
    )
    df = pd.read_csv(sipp)
    p = info.pop("predictions")
    m, e, t = (np.array(p[k]) for k in ("m", "e", "tau"))
    x = df[features.split(",")].to_numpy(float)
    y, w = df.net_tfa.to_numpy(), df.e401.to_numpy()
    # Check against the residual form of the AIPW score.
    yr, wr = y - m, w - e
    score = t + wr * (yr - wr * t) / (e * (1 - e))
    np.testing.assert_allclose(
        [info["ate"], info["se"]],
        [score.mean(), score.std() * np.sqrt(len(y)) / (len(y) - 1)],
        rtol=1e-12,
    )
    ate = run(11, matrix(y, w, e, m - e * t, m + (1 - e) * t), 1, arg=4)
    np.testing.assert_allclose(
        ate[0], [info[k] for k in ("ate", "se", "min_overlap", "max_ipw")], rtol=1e-12
    )
    cal = sm.OLS(yr, matrix(wr * t.mean(), wr * (t - t.mean()))).fit(
        cov_type="HC3", use_t=True
    )
    np.testing.assert_allclose(
        run(12, matrix(yr, wr, t), 1, arg=4),
        matrix(cal.params, cal.bse, scipy.stats.t.sf(cal.tvalues, cal.df_resid)),
        atol=1e-10,
        rtol=0,
    )
    nodes = [
        node(col[i], yr[i] / 1000, wr[i])
        for age in np.unique(x[:, 0])
        for i in [x[:, 0] == age]
        for col in x.T[1:]
    ]
    return info, scan(nodes), forest(matrix(x, y, w, m, e))


def benchmark():
    sha = {k: digest(Path(k).read_bytes()) for k in [sipp, ff]}
    assert all(h in Path("data/MANIFEST.md").read_text() for h in sha.values())
    info, small, full = empirical()
    stress = scan(list(panel_nodes()))
    receipt = dict(
        measured_utc=datetime.now(timezone.utc).isoformat(),
        host=platform.platform(),
        cpu=command("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.processor(),
        cores=os.cpu_count(),
        rustc=command("rustc", "-V"),
        rustflags=os.environ["RUSTFLAGS"],
        clang=command("clang", "--version").splitlines()[0],
        clangflags=os.environ["CFLAGS"],
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        statsmodels=sm.__version__,
        pandas=pd.__version__,
        r=command("Rscript", "--version"),
        grf=command("Rscript", "-e", 'cat(as.character(packageVersion("grf")))'),
        data_sha256=sha,
        warmups=3,
        runs=9,
        kernel="presorted gradient CART best cut and gain, min_leaf=10, single thread",
        sipp=info,
        sipp_scan=small,
        ff49_scan=stress,
        sipp_forest=full,
    )
    path = Path(os.environ.get("RESULTS", "target/results.json"))
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    estimators()
    check_inference()
    check_files()
    benchmark()
