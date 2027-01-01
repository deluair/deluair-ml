"""Local regression checks and warmed same-host sparse solve measurements."""

import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import splu, spsolve

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release"
RUNS, BATCH = 9, 8


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def poisson(side):
    line = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(side, side))
    return sp.kronsum(line, line, format="csc")


def parity():
    a = poisson(10)
    # Equality-constrained quadratic with one constraint per grid row.
    constraint = sp.kron(sp.eye(10), np.ones((1, 10)))
    kkt = sp.bmat([[a, constraint.T], [constraint, None]], format="csc")
    # Upwind transport term and cyclic equation permutation force row pivoting.
    transport = a + sp.diags([0.75, -0.75], [0, -1], shape=a.shape)
    unsym = transport[np.roll(np.arange(a.shape[0]), 17), :].tocsc()
    cases = [(a, ("chol", "mixed")), (kkt, ("bk", "rook")), (unsym, ("gp", "mf"))]
    errors = {}
    for matrix, methods in cases:
        matrix.eliminate_zeros()
        coo = matrix.tocoo()
        b = np.cos(np.arange(matrix.shape[0]))
        ref = spsolve(matrix, b)
        coords = [f"{r} {c} {v:.17g}" for r, c, v in zip(coo.row, coo.col, coo.data)]
        data = "\n".join([f"{len(b)} {coo.nnz}", *coords, *(map(str, b))])
        for method in methods:
            worst = 0.0
            for order in ("natural", "amd", "colamd", "nd"):
                raw = subprocess.check_output(
                    [BIN / "sparsesolve", method, order], input=data, text=True
                )
                x = np.array(raw.split(), dtype=float)
                np.testing.assert_allclose(x, ref, rtol=0, atol=1e-10, equal_nan=False)
                residual = float(np.max(np.abs(matrix @ x - b)))
                if residual > 1e-10:
                    raise ValueError((method, order, residual))
                worst = max(worst, residual)
            errors[method] = worst
    return errors


def chains(data):
    stride = data.shape[1]
    b = data.ravel()
    e = -4 / (1 + (np.diff(data, axis=0).ravel() / 0.02) ** 2)
    d = np.ones_like(b)
    d[stride:] -= e
    d[:-stride] -= e
    a = sp.diags([e, d, e], [-stride, 0, stride], format="csc")
    return a, b, [np.array([b.size, stride], "<u4"), e, d, b]


def network(data):
    # Estimate edge weights only from the 252 preceding sessions.
    blocks, rhs = [], []
    for t in range(252, len(data) - 31, 32):
        corr = np.corrcoef(data[t - 252 : t].T)
        np.fill_diagonal(corr, 0.0)
        top = np.argsort(-np.abs(corr), axis=0, kind="stable")[:5]
        w = np.zeros_like(corr)
        cols = np.arange(len(w))
        w[top, cols] = corr[top, cols]
        w *= 0.65 / np.abs(w).sum(axis=0)
        blocks.append(sp.csc_matrix(np.eye(len(w)) - w))
        rhs.append(data[t : t + 32].T)
    a = sp.block_diag(blocks, format="csc")
    b = np.ascontiguousarray(np.vstack(rhs))
    return a, b, [np.array([len(b)], "<u4"), *csc_arrays(a), b]


def csc_arrays(a):
    a = a.tocsc()
    a.eliminate_zeros()
    a.sort_indices()
    return [
        np.array([a.nnz], "<u4"),
        a.indptr.astype("<u4"),
        a.indices.astype("<u4"),
        a.data,
    ]


def dump(path, arrays):
    with path.open("wb") as f:
        for arr in arrays:
            arr.tofile(f)
    return path


def time_python(solve):
    times = []
    for run in range(-2, RUNS):
        start = time.perf_counter_ns()
        for _ in range(BATCH):
            x = solve()
        elapsed = time.perf_counter_ns() - start
        if run >= 0:
            times.append(elapsed / (BATCH * 1e6))
    return times, x


def measure(build, data, tmp, numeric=False):
    name = "numeric" if numeric else build.__name__
    a, b, arrays = build(data)
    path = dump(tmp / "input.bin", arrays)
    lu = splu(a, permc_spec="NATURAL", options={"Equil": False})
    rhs = np.asfortranarray(b)
    times, outputs = {}, {}

    def scipy_kernel():
        factor = (
            splu(a, permc_spec="NATURAL", options={"Equil": False}) if numeric else lu
        )
        return factor.solve(rhs)

    times["scipy"], outputs["scipy"] = time_python(scipy_kernel)
    if name == "network":
        for perm in (lu.perm_r, lu.perm_c):
            np.testing.assert_array_equal(perm, np.arange(len(b)))
        # Only strict triangles are needed. Diagonal of L is one.
        cpath = dump(
            tmp / "factors.bin",
            [
                arrays[0],
                *csc_arrays(sp.tril(lu.L, -1)),
                *csc_arrays(sp.triu(lu.U, 1)),
                lu.U.diagonal(),
                b,
            ],
        )
    else:
        cpath = path
        # Also test the structure-specific LAPACK routine. Concatenate
        # independent chains with zero edges, outside the timed interval.
        from scipy.linalg.lapack import dpttrf, dpttrs

        d = arrays[2].reshape(data.shape).T.flatten()
        e = np.vstack(
            (arrays[1].reshape(-1, data.shape[1]), np.zeros(data.shape[1]))
        ).T.flatten()[:-1]
        df, ef, info = dpttrf(d, e)
        if info:
            raise ValueError(info)
        column = data.T.reshape(-1, 1)

        def lapack_kernel():
            if numeric:
                diag, off, status = dpttrf(d, e)
                if status:
                    raise ValueError(status)
                return dpttrs(diag, off, column)
            return dpttrs(df, ef, column)

        samples, (sol, info) = time_python(lapack_kernel)
        if info:
            raise ValueError(info)
        times["lapack"] = samples
        outputs["lapack"] = sol.reshape(data.T.shape).T.ravel()

    engines = {
        "rust": ([BIN / "kernel"], DATA if name != "network" else path),
        "clang": ([ROOT / "target/reference"], cpath),
    }
    if shutil.which("Rscript"):
        engines["r"] = (["Rscript", "--vanilla", ROOT / "benchmarks/reference.R"], path)
    for engine, (cmd, source) in engines.items():
        result = tmp / (engine + ".bin")
        raw = output(*cmd, name, source, str(RUNS), str(BATCH), result)
        times[engine] = list(map(float, raw.splitlines()))
        outputs[engine] = np.fromfile(result, "<f8").reshape(b.shape)
    if name == "network":
        for engine in ("rust", "clang"):
            cmd, source = engines[engine]
            result = tmp / (engine + "4.bin")
            raw = output(*cmd, "parallel", source, str(RUNS), str(BATCH), result)
            times[engine + "4"] = list(map(float, raw.splitlines()))
            outputs[engine + "4"] = np.fromfile(result, "<f8").reshape(b.shape)
    medians, checksums, errors, residuals = {}, {}, {}, {}
    for k, x in outputs.items():
        if (
            len(times[k]) != RUNS
            or min(times[k]) <= 0
            or not np.isfinite(times[k]).all()
        ):
            raise ValueError((k, times[k]))
        medians[k] = statistics.median(times[k])
        checksums[k] = math.fsum(x.ravel())
        errors[k] = float(np.max(np.abs(x - outputs["rust"])))
        residuals[k] = float(np.max(np.abs(a @ x - b)))
        if not np.isfinite(x).all() or max(errors[k], residuals[k]) > 1e-10:
            raise ValueError((name, k, errors, residuals))
    deltas = {k: abs(v - checksums["rust"]) for k, v in checksums.items()}
    if max(deltas.values()) > 1e-10:
        raise ValueError(deltas)
    result = {
        "n": len(b),
        "rhs": b.size // len(b),
        "nnz": a.nnz,
        "assembled_sha256": digest(path),
        "ms_per_solve": times,
        "median_ms": medians,
        "speedup_vs": {
            k: v / medians["rust"] for k, v in medians.items() if k != "rust"
        },
        "checksum": checksums,
        "checksum_abs_diff": deltas,
        "max_abs_diff": errors,
        "max_abs_residual": residuals,
    }
    if name == "network":
        result["speedup_vs_4_workers"] = {
            k: v / medians["rust4"] for k, v in medians.items() if k != "rust4"
        }
    print(name, medians, result["speedup_vs"], flush=True)
    return result, outputs["rust"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


DATA = ROOT / "data/ff49.csv"


def inference(tmp):
    """Independent dense projections and explicit cluster block powers."""
    raw = np.loadtxt(DATA, delimiter=",", skiprows=1, max_rows=96)
    y = raw[:, 1]
    x = np.column_stack([np.ones(len(y)), raw[:, 2:5]])
    pinv = np.linalg.pinv(x)
    beta = pinv @ y
    e = y - x @ beta
    m = np.eye(len(y)) - x @ pinv
    scores = pinv * e
    n, p = x.shape
    path = tmp / "fit.json"
    errors = {}

    def check(mode, expected):
        res = json.loads(output(BIN / "sparsesolve", "ols", path, mode))
        if res["terms"] != ["(intercept)", "a", "b", "c"] or res["response"] != "y":
            raise ValueError(res)
        errors[mode] = float(
            max(
                np.max(np.abs(beta - res["coefficients"])),
                np.max(np.abs(expected - res["se"])),
            )
        )
        if not np.isfinite(errors[mode]) or errors[mode] > 1e-10:
            raise ValueError((mode, errors[mode]))

    rows = np.column_stack([y, x[:, 1:]]).tolist()
    header = ["y", "a", "b", "c"]
    path.write_text(json.dumps([header, *rows]))
    for k, weight in enumerate(
        (1.0, n / (n - p), 1 / m.diagonal(), 1 / m.diagonal() ** 2)
    ):
        check("hc" + str(k), np.sqrt((scores**2 * weight).sum(axis=1)))
    weights = np.maximum(
        0, 1 - np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / 6
    )
    check("hac:5", np.sqrt(np.diag(scores @ weights @ scores.T)))
    state = 0x4D595DF4D0F33173

    def sign():
        nonlocal state
        mask = (1 << 64) - 1
        state ^= (state << 13) & mask
        state ^= state >> 7
        state ^= (state << 17) & mask
        return 1 if state >> 63 == 0 else -1

    draws = np.array([[sign() for _ in range(n)] for _ in range(100)])
    check("wild:100", (draws @ scores.T).std(axis=0, ddof=1))
    g = n // 8
    path.write_text(
        json.dumps([["group", *header], *([i // 8, *r] for i, r in enumerate(rows))])
    )
    for k, scale in enumerate((g / (g - 1) * (n - 1) / (n - p), 1.0, (g - 1) / g), 1):
        v = np.zeros(p)
        for group in np.array_split(np.arange(n), g):
            d, u = np.linalg.eigh(m[np.ix_(group, group)])
            adj = (u * d ** ((1 - k) / 2)) @ u.T
            v += (pinv[:, group] @ adj @ e[group]) ** 2
        check("crv" + str(k), np.sqrt(scale * v))

    # Duplicate predictor, missing records and a quoted CSV field.
    path = tmp / "aliased.csv"
    np.savetxt(
        path,
        np.column_stack([y, x[:, 1:], x[:, 1]]),
        delimiter=",",
        header='y,"a,1",b,c,duplicate',
        comments="",
    )
    with path.open("a") as f:
        f.write("NaN,1,2,3,1\n1,,2,3,1\n")
    res = json.loads(output(BIN / "sparsesolve", "ols", path))
    if res["rank"] != p or res["dropped"] != 2:
        raise ValueError(res)
    np.testing.assert_allclose(
        res["coefficients"],
        np.r_[beta[0], beta[1] / 2, beta[2:], beta[1] / 2],
        rtol=0,
        atol=1e-10,
    )
    return errors


def file_checks(tmp):
    cli = BIN / "sparsesolve"
    path = tmp / "system.csv"
    path.write_text(
        "row,column,value\n1,0,1\n0,1,1\n0,0,2\n0,0,2\n1,1,3\n1,rhs,7\n0,rhs,6\n"
    )
    np.testing.assert_allclose(
        np.fromstring(output(cli, "gp", "amd", path), sep=" "), [1, 2]
    )
    path = tmp / "panel.json"
    path.write_text(
        json.dumps([["time", "x", "y"], [1, 2, 4], [2, None, 4], [3, 4, "NA"]])
    )
    lines = output(cli, "smooth", path, "1", "0.1").splitlines()
    if lines[0] != "time,x,y":
        raise ValueError(lines)
    np.testing.assert_allclose(
        np.loadtxt(lines[1:], delimiter=","),
        [[1, 2.5, 4], [2, 3, 4], [3, 3.5, 4]],
        atol=1e-12,
    )
    path.write_text(json.dumps([["y"], [2], [4]]))
    fit = json.loads(output(cli, "ols", path, "hc1"))
    if fit["terms"] != ["(intercept)"]:
        raise ValueError(fit)
    np.testing.assert_allclose(fit["coefficients"], [3.0])
    for args, fixture in [
        (["smooth", path, "1", "1"], [["date", "x"], [1, None]]),
        (["ols", path, "hc3"], [["y", "x"], [1, 0], [2, 0], [1, 1]]),
        (
            ["ols", path, "crv2"],
            [["id", "y", "x"], ["a", 3, 0], ["a", 2, 0], ["b", 2, 1]],
        ),
        (
            ["chol", "amd", path],
            [["row", "column", "value"], [0, 0, 1], [0, "rhs", "NaN"]],
        ),
        (
            ["gp", "amd", path],
            [["row", "column", "value"], [0, 0, 1], [0, "rhs", 1], [0, "rhs", 2]],
        ),
    ]:
        path.write_text(json.dumps(fixture))
        proc = subprocess.run([cli, *args], capture_output=True, text=True)
        if proc.returncode != 1 or not proc.stderr.startswith("sparsesolve:"):
            raise ValueError((args, proc))


def main():
    if (
        digest(DATA)
        != "3f891229ebf4511f023b0f7610aa91f357a40b7650c0b67d4481cd2c3e9dd539"
    ):
        raise ValueError("unexpected data digest")
    raw = np.loadtxt(DATA, delimiter=",", skiprows=1)
    data = np.ascontiguousarray(raw[:, 1:])
    if (
        data.shape != (6748, 49)
        or not np.isfinite(data).all()
        or not np.all(np.diff(raw[:, 0]) > 0)
    ):
        raise ValueError("invalid panel")
    results = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.platform(),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "rustc": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "rustflags": os.environ.get("RUSTFLAGS"),
        "cflags": os.environ.get("CFLAGS"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "R": output(
            "Rscript",
            "--vanilla",
            "-e",
            'cat(R.version.string,"Matrix",as.character(packageVersion("Matrix")))',
        )
        if shutil.which("Rscript")
        else None,
        "kernel": "one warmed solve including RHS copy/output, excluding assembly and IO. Only numeric includes factorization",
        "runs": RUNS,
        "batch": BATCH,
        "warmup_batches": 2,
        "data": {
            "path": "data/ff49.csv",
            "sha256": digest(DATA),
            "dates": len(data),
            "series": data.shape[1],
            "start": int(raw[0, 0]),
            "end": int(raw[-1, 0]),
        },
        "cli_max_abs_residual": parity(),
    }
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        file_checks(tmp)
        results["chains"], fitted = measure(chains, data, tmp)
        results["network"], _ = measure(network, data, tmp)
        results["numeric"], refit = measure(chains, data, tmp, numeric=True)
        np.testing.assert_allclose(fitted, refit, atol=1e-10, rtol=0)
        results["inference_max_abs_diff"] = inference(tmp)
    fitted = fitted.reshape(data.shape)
    findings = {}
    names = DATA.open().readline().strip().split(",")[1:]
    for industry in ("Banks", "Chips", "Oil", "Util"):
        j = names.index(industry)
        i = int(data[:, j].argmin())
        findings[industry] = {
            "mean": float(data[:, j].mean()),
            "sd": float(data[:, j].std(ddof=1)),
            "min_date": int(raw[i, 0]),
            "min": float(data[i, j]),
            "fit_on_min_date": float(fitted[i, j]),
        }
    results["findings"] = findings
    (ROOT / "benchmarks/results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print("Parity passed.")


if __name__ == "__main__":
    main()
