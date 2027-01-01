"""Rebuild split-kernel measurements and check model paths on bundled observations."""

import gzip
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy
import sklearn
import statsmodels.api as sm
from scipy.special import log1p
from sklearn.datasets import load_diabetes


def output(*args, **kw):
    return subprocess.check_output(args, **kw).decode().splitlines()


def models():
    x, y = load_diabetes(return_X_y=True)
    z = (x[:, 1] > 0).astype(int)
    group = np.unique(x[:, 0], return_inverse=True)[1]
    outcome = (y - y.mean()) / y.std()

    def run(mode, cols, *args):
        buf = io.StringIO()
        np.savetxt(buf, np.column_stack([*cols, x[:, 2:]]), delimiter=",", fmt="%.17g")
        raw = subprocess.check_output(
            ["target/release/bartbcf", mode, "--draws", "5", "--burn", "5", *args],
            input=buf.getvalue().encode(),
        )
        v = np.genfromtxt(io.BytesIO(raw), delimiter=",", skip_header=1)
        assert np.isfinite(v[:, [3, 5]]).all() and (v[:, 5] > 0).all()
        assert np.array_equal(
            v[:, 2].reshape(-1, len(y)),
            np.tile(np.arange(len(y)), (len(v) // len(y), 1)),
        )
        return v

    gaussian = run("gaussian", [outcome], "--variance-trees", "3")
    assert np.ptp(gaussian[: len(y), 5]) > 0
    assert np.corrcoef(outcome, gaussian[:, 3].reshape(5, -1).mean(0))[0, 1] > 0.3
    for mode in ["probit", "logit"]:
        v = run(mode, [z])
        assert (v[:, 5] == 1).all()
    # Exercise censoring arithmetic on positive scores capped at their median.
    cap = np.median(y)
    run("survival", [np.minimum(y, cap), (y <= cap).astype(int)], "--xbart")
    args = (
        "bcf",
        [outcome, z, np.full_like(y, z.mean()), group],
        "--cluster",
        "--chains",
        "2",
    )
    v = run(*args)
    assert np.array_equal(v, run(*args))
    assert np.isfinite(v[:, 4]).all() and len(v) == 10 * len(y)
    assert not np.array_equal(*np.split(v[:, 4], 2))


def workload():
    table = np.loadtxt("data/ff49_daily_2000_2026.csv.gz", delimiter=",", skiprows=1)
    assert table.shape == (6748, 50) and np.all(np.diff(table[:, 0]) > 0)
    bp = np.rint(table[:, 1:] * 10000)
    np.testing.assert_allclose(bp / 10000, table[:, 1:], rtol=0, atol=1e-15)
    # Window across trading days only. Each row belongs to one industry.
    windows = np.lib.stride_tricks.sliding_window_view(bp, 24, axis=0).reshape(-1, 24)
    y = np.ascontiguousarray(windows[:, 16:] / 256)
    x = windows[:, :16].T
    cuts = 32
    bins = []
    for feature in x:
        v = np.unique(feature)[:-1]
        grid = v[np.arange(1, cuts + 1) * len(v) // (cuts + 1)]
        bins.append(np.searchsorted(grid, feature))
    return np.stack(bins), y, cuts + 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bench():
    bins, y, b = workload()
    p, n = bins.shape
    data = y.tobytes() + bins.astype("u1").tobytes()
    prefix = np.stack([np.cumsum(np.bincount(col, minlength=b))[:-1] for col in bins])
    assert all(len(np.unique(col)) == b for col in bins)
    targets = y.T.copy()

    def scan():
        s = np.stack([np.bincount(col, weights=v, minlength=b) for col in bins for v in targets])
        s = s.reshape(p, len(targets), b).cumsum(axis=2)[:, :, :-1]
        r = targets.sum(axis=1)[None, :, None] - s
        l = prefix[:, None, :]
        m = n - l
        a = 0.5 * (s * s / (16 + l) - log1p(l / 16))
        a += 0.5 * (r * r / (16 + m) - log1p(m / 16))
        return np.where((l >= 5) & (m >= 5), a, -np.inf).transpose(0, 2, 1).ravel()

    timings = {}
    values = {}
    for name, binary in [("rust", "target/release/kernel"), ("clang", "target/reference")]:
        lines = output(binary, str(n), str(p), str(b), input=data)
        timings[name] = list(map(int, lines[:9]))
        values[name] = np.array(lines[9:], float)
    times = []
    for _ in range(10):
        start = time.perf_counter_ns()
        result = scan()
        times.append(time.perf_counter_ns() - start)
    timings["python"] = times[1:]
    values["python"] = result
    reference = values["rust"]
    assert len(reference) == p * (b - 1) * y.shape[1]
    finite = np.isfinite(reference)
    hashes, error = {}, {}
    for name, v in values.items():
        assert not np.isnan(v).any() and finite.any()
        np.testing.assert_allclose(v, reference, atol=1e-10, rtol=0)
        hashes[name] = digest(v.astype("<f8").tobytes())
        error[name] = float(np.max(np.abs(v[finite] - reference[finite])))
    assert all(len(v) == 9 and min(v) > 0 for v in timings.values())
    med = {k: int(np.median(v)) for k, v in timings.items()}
    return dict(
        kernel="unit-weight Gaussian root scores, 16 lag features, 8 forward daily responses",
        dataset="ff49_daily_2000_2026.csv.gz",
        rows=n, features=p, horizons=y.shape[1], cuts=b-1, precision=16, min_leaf=5,
        targets="daily value-weighted industry returns in basis points divided by 256",
        warmups=1, runs=9, threads=1, general_scan_bitwise_checked=True, scores=len(result), finite=int(finite.sum()),
        sha256_input=digest(data), sha256_float64_le=hashes, max_abs_diff_vs_rust=error,
        batch_ns=timings, median_ms={k:v/1e6 for k,v in med.items()},
        rust_speedup_over={k:v/med["rust"] for k,v in med.items()},
    )


def exact_coefficient(z, x, y):
    # Integer inputs permit an independent rational solution of the normal equations.
    a = np.column_stack([z, np.ones(len(y)), x, y])
    assert np.array_equal(a, np.rint(a))
    a = np.array([[int(v) for v in row] for row in a], dtype=object)
    system = [[Fraction(v) for v in row] for row in (a[:, :-1].T @ a)]
    for j, row in enumerate(system):
        pivot = row[j]
        system[j] = [v / pivot for v in row]
        for k, other in enumerate(system):
            if j != k:
                system[k] = [v - other[j] * w for v, w in zip(other, system[j])]
    return float(system[0][-1])


def empirical():
    data = np.genfromtxt("data/sipp1991_401k.csv", delimiter=",", names=True)
    assert len(data) == 9915 and len(data.dtype.names) == 14
    y, z = data["net_tfa"], data["e401"]
    groups = {}
    for arm in (0, 1):
        v = y[z == arm]
        groups[str(arm)] = dict(rows=len(v), total=int(v.sum()), mean=v.mean(), median=np.median(v))
    controls = "age,inc,educ,fsize,marr,twoearn,db,pira,hown"
    columns = "net_tfa,e401," + controls
    base = ["--input", "data/sipp1991_401k.csv", "--columns", columns]
    cli = "target/release/bartbcf"
    linear = json.loads(output(cli, "adjust", *base)[0])
    x = np.column_stack([data[c] for c in controls.split(",")])
    exact = exact_coefficient(z, x, y)
    x = sm.add_constant((x - x.mean(0)) / x.std(0))
    ols = sm.OLS(y, np.column_stack([z, x])).fit()
    diffs = np.abs(np.array([linear["coefficient"], *linear["hc0_to_hc3"]])
                   - [exact, *(ols.get_robustcov_results(cov_type=f"HC{i}").bse[0] for i in range(4))])
    assert diffs.max() <= 1e-10, diffs
    args = [cli, "bcf", *base, "--estimate-propensity", "--standardize", "--summary",
            "--chains", "4", "--burn", "200", "--draws", "400", "--seed", "1"]
    bcf = json.loads(output(*args)[0])
    pi = sm.Logit(z, x).fit(disp=False).predict()
    error = np.max(np.abs([pi.min() - bcf["propensity_min"], pi.max() - bcf["propensity_max"]]))
    assert error <= 1e-10 and bcf["rows"] == len(data) and not bcf["approximate"]
    assert bcf["lower95"] < bcf["ate"] < bcf["upper95"] and bcf["diagnostics"]["ess"] > 0
    return dict(arms=groups, unadjusted=groups["1"]["mean"] - groups["0"]["mean"],
                adjustment=linear, exact_ols=exact, abs_diff_exact_ols=diffs[0],
                abs_diff_statsmodels_ols=abs(ols.params[0] - linear["coefficient"]),
                max_abs_diff_statsmodels_hc=diffs[1:].max(), max_abs_diff_propensity_extrema=error,
                bcf_command=args, bcf=bcf)


def adjustment_checks():
    # Use age strata solely to check cluster arithmetic on real records.
    data = np.genfromtxt("data/sipp1991_401k.csv", delimiter=",", names=True)[::19][:512]
    z, g = data["e401"], data["age"]
    y = data["net_tfa"] / data["net_tfa"].std()
    a = np.column_stack([z, np.ones(len(z)), data["inc"] / data["inc"].std(), data["educ"]])
    rows = np.column_stack([y, z, g, a[:, 2:], a[:, 2]])
    args = ["target/release/bartbcf", "adjust", "--cluster", "--format", "json",
            "--hac", "4", "--bootstrap", "25", "--drop-missing"]
    raw = json.dumps(rows.tolist() + [[None, *rows[0, 1:]]]).encode()
    got = json.loads(output(*args, input=raw)[0])
    assert got["rank"] == a.shape[1] and got["rows"] == len(y) and got["bootstrap"] > 0
    model = sm.OLS(y, a).fit()
    hac = model.get_robustcov_results(cov_type="HAC", maxlags=4, use_correction=False).bse[0]
    cr1 = model.get_robustcov_results(cov_type="cluster", groups=g).bse[0]
    inv = np.linalg.pinv(a)
    cr2, cr3 = [], []
    for group in np.unique(g):
        idx = g == group
        mat = np.eye(idx.sum()) - a[idx] @ inv[:, idx]
        vals, vec = np.linalg.eigh(mat)
        corr = (vec / np.sqrt(vals)) @ vec.T
        cr2.append(inv[0, idx] @ corr @ model.resid[idx])
        cr3.append(np.linalg.lstsq(a[~idx], y[~idx], rcond=None)[0][0] - model.params[0])
    expected = [model.params[0], hac, cr1, np.linalg.norm(cr2),
                np.linalg.norm(cr3) * np.sqrt(1 - 1 / len(cr3))]
    actual = [got["coefficient"], got["hac"], *got["crv1_to_crv3"]]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    return float(np.max(np.abs(np.subtract(expected, actual))))


def main():
    files = ["data/sipp1991_401k.csv", "data/ff49_daily_2000_2026.csv.gz"]
    checksums = {f: digest(Path(f).read_bytes()) for f in files}
    manifest = Path("data/MANIFEST.md").read_text()
    assert all(h in manifest for h in checksums.values())
    assert digest(gzip.decompress(Path(files[1]).read_bytes())) in manifest
    models()
    report = dict(
        date_utc=datetime.now(timezone.utc).date().isoformat(),
        host=platform.platform(), machine=platform.machine(), cpu=platform.processor(),
        logical_cpus=os.cpu_count(), rustc=output("rustc", "-V")[0],
        clang=output("clang", "--version")[0], rustflags=os.environ.get("RUSTFLAGS", ""),
        cflags=os.environ["BENCH_CFLAGS"], python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
        statsmodels=sm.__version__, rscript=shutil.which("Rscript"),
        sha256=checksums, adjustment_check_max_abs_diff=adjustment_checks(),
        sipp=empirical(), root=bench(),
    )
    if platform.system() == "Darwin":
        report["cpu"] = output("sysctl", "-n", "machdep.cpu.brand_string")[0]
        report["physical_cpus"] = int(output("sysctl", "-n", "hw.physicalcpu")[0])
        report["memory_bytes"] = int(output("sysctl", "-n", "hw.memsize")[0])
    path = Path("benchmarks/results.json")
    if "--record" in sys.argv:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        snapshot = json.loads(path.read_text())
        assert snapshot["sha256"] == checksums
        root = snapshot["root"]
        assert root["sha256_input"] == report["root"]["sha256_input"]
        readme = Path("README.md").read_text()
        for name, samples in root["batch_ns"].items():
            assert len(samples) == 9
            ms = sorted(samples)[4] / 1e6
            ratio = ms / root["median_ms"]["rust"]
            assert ms == root["median_ms"][name]
            assert abs(ratio - root["rust_speedup_over"][name]) < 1e-12
            diff = root["max_abs_diff_vs_rust"][name]
            assert diff <= 1e-10
            assert f"| {ms:.6f} | {ratio:.4f}× | {diff:g} |" in readme
    print(report["root"]["median_ms"], report["root"]["max_abs_diff_vs_rust"])


if __name__ == "__main__":
    main()
