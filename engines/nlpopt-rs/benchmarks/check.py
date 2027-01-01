"""Cross-check the four CLI solves and benchmark the interior CG step."""

import datetime
import hashlib
import itertools
import json
import os
import platform
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
import statsmodels
from scipy import linalg, optimize, sparse
from statsmodels.regression.linear_model import OLS

RUNS = 9
WARMUP = 2


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def parity():
    records = {}
    for name, method in (
        ("ip", "SLSQP"),
        ("slsqp", "SLSQP"),
        ("trust", "trust-ncg"),
        ("lbfgsb", "L-BFGS-B"),
    ):
        status, it, value, res, *coords = output("target/release/nlpopt", name).split()
        assert status == "Converged" and float(res) <= 1e-11
        x = np.array(coords, dtype=float)
        kwargs = {}
        if name == "trust":
            kwargs["hess"] = optimize.rosen_hess
        elif name == "lbfgsb":
            kwargs["bounds"] = [(None, 0.8), (None, None)]
        else:
            kwargs["constraints"] = {
                "type": "ineq",
                "fun": lambda z: 1 - z @ z,
                "jac": lambda z: -2 * z,
            }
            assert x @ x <= 1 + 1e-10
        ref = optimize.minimize(
            optimize.rosen,
            np.zeros(2),
            method=method,
            jac=optimize.rosen_der,
            tol=1e-11,
            **kwargs,
        )
        assert ref.success, ref.message
        np.testing.assert_allclose(x, ref.x, atol=1e-10, rtol=0)
        np.testing.assert_allclose(float(value), optimize.rosen(x), atol=1e-13, rtol=0)
        records[name] = {
            "x": x.tolist(),
            "iterations": int(it),
            "residual": float(res),
            "scipy_method": method,
            "scipy_x": ref.x.tolist(),
            "max_abs_diff": float(np.max(np.abs(x - ref.x))),
        }
    return records


DATA = Path("data/ff49.csv")
DIGEST = "3084c5fdceeb16c0f46186f32bcf0da7a391e52ccd288bf0f3620421e126ead3"


def inputs():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DIGEST
    book = np.loadtxt(DATA, delimiter=",", skiprows=1)
    assert book.shape == (6748, 50) and np.isfinite(book).all()
    assert np.all(np.diff(book[:, 0]) > 0)
    years = book[:, 0].astype(int) // 10000
    windows = []
    # One log-variance path per calendar year and industry, in header order.
    for year in np.unique(years):
        panel = np.ascontiguousarray(book[years == year, 1:].T)
        for returns in panel:
            y = returns**2
            y /= y.mean()
            diag = y + 3
            diag[[0, -1]] -= 1
            g = 1 - y
            a = sparse.diags(
                [-1.0, diag, -1.0], [-1, 0, 1], shape=(y.size, y.size), format="csr"
            )
            windows.append((g, diag, a))
    return windows


def pack(windows):
    blocks = [struct.pack("=Q", len(windows))]
    for g, diag, _ in windows:
        blocks.extend((struct.pack("=Q", len(g)), g.tobytes(), diag.tobytes()))
    return b"".join(blocks)


def native(path, payload):
    data = np.frombuffer(subprocess.check_output([path], input=payload), dtype="=f8")
    return data[:RUNS].tolist(), data[RUNS:]


def timed(solve, windows):
    samples = []
    for i in range(WARMUP + RUNS):
        start = time.perf_counter_ns()
        results = [solve(*args) for args in windows]
        elapsed = time.perf_counter_ns() - start
        if i >= WARMUP:
            samples.append(elapsed / 1e6)
    return samples, np.concatenate(results)


def scipy_cg(g, diag, a):
    x, info = sparse.linalg.cg(a, -g, atol=1e-12, rtol=0.0)
    assert info == 0
    return x


def numpy_cg(g, diag, a):
    x = np.zeros_like(g)
    r = g.copy()
    d = -r
    rr = r @ r
    for _ in range(g.size):
        hd = diag * d
        hd[1:] -= d[:-1]
        hd[:-1] -= d[1:]
        curvature = d @ hd
        alpha = rr / curvature
        if curvature <= 0 or alpha * (2 * (x @ d) + alpha * (d @ d)) >= 10000 - x @ x:
            raise ArithmeticError("interior step expected")
        x += alpha * d
        r += alpha * hd
        nxt = r @ r
        if np.sqrt(nxt) <= 1e-12:
            return x
        d *= nxt / rr
        d -= r
        rr = nxt
    raise ArithmeticError("CG failed to converge")


def direct(g, diag, a):
    band = np.full((3, g.size), -1.0)
    band[1] = diag
    return linalg.solve_banded((1, 1), band, -g)


def metrics(windows):
    payload = pack(windows)
    data = {
        "rust": native("target/release/kernel", payload),
        "clang": native("target/reference", payload),
        "numpy": timed(numpy_cg, windows),
        "scipy": timed(scipy_cg, windows),
    }
    oracle = np.concatenate([direct(*args) for args in windows])
    report = {}
    for name, (samples, x) in data.items():
        assert len(samples) == RUNS and min(samples) > 0
        assert x.shape == oracle.shape and np.isfinite(x).all()
        diff = float(np.max(np.abs(x - data["rust"][1])))
        err = float(np.max(np.abs(x - oracle)))
        start = 0
        residual = radius = 0.0
        for g, _, a in windows:
            z = x[start : start + g.size]
            start += g.size
            residual = max(residual, float(np.linalg.norm(a @ z + g)))
            radius = max(radius, float(np.linalg.norm(z)))
        assert max(residual, err, diff) <= 1e-10 and radius < 100
        report[name] = {
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
            "sum": float(x.sum()),
            "sum_abs_diff": abs(float(x.sum() - data["rust"][1].sum())),
            "max_abs_diff": diff,
            "max_abs_vs_banded": err,
            "max_residual_l2": residual,
            "max_step_l2": radius,
            "sha256_f64le": hashlib.sha256(x.astype("<f8").tobytes()).hexdigest(),
        }
        assert report[name]["sum_abs_diff"] <= 1e-10
    np.testing.assert_array_equal(data["rust"][1], data["clang"][1])
    assert report["rust"]["sha256_f64le"] == report["clang"]["sha256_f64le"]
    for m in report.values():
        m["rust_speedup"] = m["median_ms"] / report["rust"]["median_ms"]
    return report, hashlib.sha256(payload).hexdigest()


def max_diff(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)
    return float(np.max(np.abs(np.asarray(x) - y)))


def simplex_oracle(x, y):
    # Enumerate all nonempty faces for this four-predictor problem.
    # Each free set has an equality-constrained least squares solution.
    best, loss = None, np.inf
    for size in range(1, x.shape[1] + 1):
        for cols in itertools.combinations(range(x.shape[1]), size):
            a = x[:, cols]
            kkt = np.ones((size + 1, size + 1))
            kkt[:-1, :-1] = a.T @ a
            kkt[-1, -1] = 0
            w = np.linalg.solve(kkt, np.r_[a.T @ y, 1])[:-1]
            value = np.linalg.norm(y - a @ w)
            if min(w) >= 0 and value < loss:
                best = np.zeros(x.shape[1])
                best[list(cols)] = w
                loss = value
    return best


def regression(book):
    predictors = ["Insur", "Fin", "RlEst", "Util"]
    x = book[predictors].to_numpy()
    design = np.column_stack((np.ones(len(x)), x))
    y = book.Banks.to_numpy()
    years = book.date.to_numpy() // 10000
    ols = OLS(y, design).fit()
    weights = simplex_oracle(x, y)
    references = {
        "trust": ols.params,
        "slsqp": weights,
        "ip": weights,
        "lbfgsb": optimize.nnls(x, y)[0],
    }

    def fit(method, se="none"):
        return json.loads(
            output(
                "target/release/nlpopt",
                "fit",
                method,
                DATA,
                "Banks",
                ",".join(predictors),
                se,
            )
        )

    fits = {}
    for method, ref in references.items():
        m = fit(method)
        assert m["rows"] == len(x) and m["dropped"] == 0
        assert m["rank"] == len(ref) and m["solver_residual"] <= 1e-11
        m["max_abs_diff"] = max_diff(m["coefficients"], ref)
        a = design if method == "trust" else x
        max_diff(m["rmse"], np.sqrt(np.mean((y - a @ ref) ** 2)))
        fits[method] = m

    # Compare against statsmodels and, for CR2/3, direct block leverage
    # corrections and actual leave-one-year-out estimates.
    se_ref = {f"hc{i}": getattr(ols, f"HC{i}_se") for i in range(4)}
    se_ref["hac:5"] = ols.get_robustcov_results(
        cov_type="HAC", maxlags=5, use_correction=False
    ).bse
    se_ref["crv1:date:4"] = ols.get_robustcov_results(
        cov_type="cluster", groups=years
    ).bse
    pinv = np.linalg.pinv(design)
    cr2, cr3 = [], []
    for year in np.unique(years):
        mask = years == year
        h = design[mask] @ pinv[:, mask]
        w, q = np.linalg.eigh(np.eye(len(h)) - h)
        adjusted = q @ ((q.T @ ols.resid[mask]) / np.sqrt(w))
        cr2.append(pinv[:, mask] @ adjusted)
        cr3.append(np.linalg.lstsq(design[~mask], y[~mask], rcond=None)[0] - ols.params)
    se_ref["crv2:date:4"] = np.linalg.norm(cr2, axis=0)
    se_ref["crv3:date:4"] = np.linalg.norm(cr3, axis=0) * np.sqrt(
        (len(cr3) - 1) / len(cr3)
    )
    errors = {}
    for method, ref in se_ref.items():
        se = fit("trust", method)["standard_errors"]
        errors[method] = {"se": se, "max_abs_diff": max_diff(se, ref)}
    boot = fit("trust", "bootstrap:199")["standard_errors"]
    assert boot == fit("trust", "bootstrap:199")["standard_errors"] and min(boot) > 0
    errors["bootstrap:199"] = {"se": boot, "seed": 0, "check": "reproducibility only"}

    # Project real records to JSON, leaving one field missing and aliasing
    # a predictor to exercise listwise deletion and minimum-norm SVD.
    rows = book[["Banks", "Fin"]].to_dict("records")
    for row in rows:
        row["alias"] = row["Fin"]
    del rows[0]["Fin"]
    rows[1]["alias"] = "NaN"
    rows[2]["Banks"] = None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "returns.json"
        path.write_text(json.dumps(rows))
        m = json.loads(
            output("target/release/nlpopt", "fit", "trust", path, "Banks", "Fin,alias")
        )
        assert m["rank"] == 2 and m["dropped"] == 3 and m["rows"] == len(book) - 3
        ref = np.linalg.lstsq(design[3:, [0, 2, 2]], y[3:], rcond=None)[0]
        m["max_abs_diff"] = max_diff(m["coefficients"], ref)
    return {"fits": fits, "standard_errors": errors, "rank_deficient_json": m}


def nonlinear(book, windows):
    # Check the final stationarity equations independently on every path.
    max_gradient = 0.0
    iterations = []
    years = np.unique(book.date.to_numpy() // 10000)
    for j, name in enumerate(book.columns[1:]):
        fit = json.loads(
            output("target/release/nlpopt", "variance", DATA, name, "date")
        )
        assert fit["dropped"] == 0 and len(fit["windows"]) == len(years)
        for i, row in enumerate(fit["windows"]):
            assert int(row["year"]) == years[i]
            g = windows[i * (len(book.columns) - 1) + j][0]
            z = np.array(row["log_variance_ratio"])
            assert z.shape == g.shape and np.isfinite(z).all()
            grad = 1 - (1 - g) * np.exp(-z) + z
            grad[1:] += np.diff(z)
            grad[:-1] -= np.diff(z)
            assert np.max(np.abs(grad)) <= 1e-10
            max_gradient = max(max_gradient, float(np.max(np.abs(grad))))
            iterations.append(row["iterations"])
    return {
        "paths": len(iterations),
        "max_gradient": max_gradient,
        "min_iterations": min(iterations),
        "max_iterations": max(iterations),
    }


def tables(report):
    rows = [
        "| Engine | Median ms | Time / Rust | Max abs. vs Rust | Max abs. vs banded | Max residual 2-norm | Sum diff. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in report["measurements"].items():
        label = {
            "rust": "Rust",
            "clang": "Clang C",
            "numpy": "NumPy",
            "scipy": "SciPy CG",
        }[name]
        rows.append(
            f"| {label} | {m['median_ms']:.3f} | {m['rust_speedup']:.3f}× | "
            f"{m['max_abs_diff']:.3e} | {m['max_abs_vs_banded']:.3e} | {m['max_residual_l2']:.3e} | {m['sum_abs_diff']:.3e} |"
        )
    fit_rows = [
        "| Solver | Intercept (bp) | Insur | Fin | RlEst | Util | RMSE (bp) | Max coefficient error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in report["regression"]["fits"].items():
        b = m["coefficients"]
        intercept = f"{1e4 * b[0]:.4f}" if name == "trust" else "fixed at 0"
        slopes = " | ".join(f"{v:.6f}" for v in b[-4:])
        fit_rows.append(
            f"| {m['method']} | {intercept} | {slopes} | {1e4 * m['rmse']:.4f} | {m['max_abs_diff']:.3e} |"
        )
    return {"fits": "\n".join(fit_rows), "kernel": "\n".join(rows)}


def main():
    import pandas as pd

    windows = inputs()
    book = pd.read_csv(DATA)
    rosenbrock = parity()
    regression_report = regression(book)
    paths = nonlinear(book, windows)
    measurements, digest = metrics(windows)
    mac = platform.system() == "Darwin"
    report = {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "host": platform.platform(),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
        if mac
        else platform.processor(),
        "physical_cores": int(output("sysctl", "-n", "hw.physicalcpu"))
        if mac
        else None,
        "memory_bytes": int(output("sysctl", "-n", "hw.memsize")) if mac else None,
        "rustc": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "rustflags": os.environ["RUSTFLAGS"],
        "cflags": os.environ["NLP_CFLAGS"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "pandas": pd.__version__,
        "rscript": shutil.which("Rscript"),
        "threads": 1,
        "data": {
            "path": str(DATA),
            "sha256": DIGEST,
            "rows": len(book),
            "columns": len(book.columns),
            "first": int(book.date.min()),
            "last": int(book.date.max()),
        },
        "kernel": "First log-variance Newton-CG step per year and industry, radius 100, atol 1e-12",
        "windows": len(windows),
        "coordinates": sum(len(g) for g, _, _ in windows),
        "kernel_input_sha256": digest,
        "runs": RUNS,
        "warmup": WARMUP,
        "measurements": measurements,
        "rosenbrock": rosenbrock,
        "regression": regression_report,
        "nonlinear": paths,
    }
    path = Path("benchmarks/results.json")
    readme = Path("README.md")
    record = os.getenv("NLP_RECORD") == "1"
    saved = report if record else json.loads(path.read_text())
    assert saved["data"] == report["data"] and saved["windows"] == report["windows"]
    assert saved["coordinates"] == report["coordinates"] == 330652
    assert set(saved["measurements"]) == set(report["measurements"])
    for method, entry in saved["regression"]["fits"].items():
        max_diff(
            entry["coefficients"], regression_report["fits"][method]["coefficients"]
        )
        max_diff(entry["rmse"], regression_report["fits"][method]["rmse"])
    for m in saved["measurements"].values():
        assert len(m["samples_ms"]) == saved["runs"] == RUNS
        assert statistics.median(m["samples_ms"]) == m["median_ms"]
        assert (
            m["rust_speedup"]
            == m["median_ms"] / saved["measurements"]["rust"]["median_ms"]
        )
        assert (
            max(
                m[k]
                for k in (
                    "max_abs_diff",
                    "max_abs_vs_banded",
                    "sum_abs_diff",
                    "max_residual_l2",
                )
            )
            <= 1e-10
        )
    doc = readme.read_text()
    for key, table in tables(saved).items():
        before, body = doc.split(f"<!-- {key} -->\n")
        old, after = body.split(f"\n<!-- /{key} -->")
        if record:
            doc = before + f"<!-- {key} -->\n" + table + f"\n<!-- /{key} -->" + after
        else:
            assert table == old, "README and results.json disagree"
    if record:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        readme.write_text(doc)
    print(tables(report)["fits"])
    print(tables(report)["kernel"])


if __name__ == "__main__":
    main()
