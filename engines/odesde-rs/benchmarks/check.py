"""Same-host in-process differential equation benchmarks and parity gates."""

import csv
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
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
N = 131072
H = 1.0 / 8192
RUNS = 9


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def rhs(t, y):
    return -1000.0 * (y - math.cos(t)) - math.sin(t)


def ros2(initial, forcing):
    gamma = 1.0 - math.sqrt(0.5)
    z = -1000.0 * H
    d = 1.0 - gamma * z
    right = 0.5 * H / d
    left = right * (1.0 + (1.0 - 2.0 * gamma) * z / d)
    retain = 1.0 - 1000.0 * (left + right)
    y = initial
    checksum = 0.0
    for i in range(N):
        y = retain * y + (left * forcing[i] + right * forcing[i + 1])
        checksum += y
    return y, checksum


def radau():
    solution = solve_ivp(
        rhs, (0, N * H), [1.0], method="Radau", atol=1e-11, rtol=1e-9, t_eval=[N * H]
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return (solution.y[0, -1],)


def measure(kernel):
    result = []
    for _ in range(RUNS + 1):
        start = time.perf_counter()
        values = kernel()
        result.append((time.perf_counter() - start, *map(float, values)))
    return result


def compiled(*args, signals=None):
    output = subprocess.check_output(args, cwd=ROOT, input=signals)
    return [tuple(map(float, row.split())) for row in output.splitlines()]


SCALAR_ENDPOINT = math.cos(N * H)


def summarize(rows, exact=SCALAR_ENDPOINT):
    if len(rows) != RUNS + 1 or len({row[1:] for row in rows}) != 1:
        raise ValueError(f"non-repeatable results: {rows}")
    times = [row[0] for row in rows[1:]]
    if not all(math.isfinite(x) and x > 0 for x in times):
        raise ValueError(times)
    final = rows[0][1]
    error = abs(final - exact)
    if not error < (1e-6 if len(rows[0]) == 3 else 1e-9):
        raise ValueError(f"endpoint error: {error}")
    record = {
        "median_seconds": statistics.median(times),
        "seconds": times,
        "endpoint": final,
        "absolute_error": error,
    }
    if len(rows[0]) == 3:
        record["checksum_hex"] = rows[0][2].hex()
        record["checksum"] = rows[0][2]
    return record


def heat(rust, clang):
    h = 1.0 / 32768
    gamma = 1.0 - math.sqrt(0.5)
    rates = -(np.arange(1.0, 129.0) ** 2)
    initial = -1.0 / rates
    inverse = 1.0 / (1.0 - h * gamma * rates)
    k1 = h * rates * inverse
    k2 = (h * (rates * (1.0 + k1)) - 2.0 * h * gamma * rates * k1) * inverse
    factors = 1.0 + 0.5 * (k1 + k2)
    weights = factors.tolist()
    exact = initial * np.exp(rates / 32.0)

    def run(vector):
        rows = []
        for _ in range(RUNS + 1):
            state = initial.copy() if vector else initial.tolist()
            start = time.perf_counter()
            checksum = 0.0
            for _ in range(1024):
                if vector:
                    state *= factors
                    total = np.add.accumulate(state)[-1]
                else:
                    total = 0.0
                    for j in range(128):
                        state[j] *= weights[j]
                        total += state[j]
                checksum += total
            rows.append((time.perf_counter() - start, float(state[0]), float(checksum)))
            np.testing.assert_allclose(state, exact, atol=2e-9, rtol=0)
        return rows

    def scipy_heat():
        from scipy.sparse import diags

        result = solve_ivp(
            lambda t, y: rates * y,
            (0, 1 / 32),
            initial,
            method="Radau",
            jac=diags(rates, format="csc"),
            atol=1e-11,
            rtol=1e-9,
            t_eval=[1 / 32],
        )
        if not result.success:
            raise ValueError(result.message)
        return (result.y[0, -1],)

    kernels = {
        key: summarize(rows, float(exact[0]))
        for key, rows in [
            ("rust", rust),
            ("clang", clang),
            ("python", run(False)),
            ("numpy", run(True)),
        ]
    }
    if len({(x["endpoint"].hex(), x["checksum_hex"]) for x in kernels.values()}) != 1:
        raise ValueError(f"heat parity failed: {kernels}")
    kernels["scipy_radau"] = summarize(measure(scipy_heat), float(exact[0]))
    for result in kernels.values():
        result["rust_speedup"] = (
            result["median_seconds"] / kernels["rust"]["median_seconds"]
        )
    return {
        "problem": "Dirichlet heat equation on (0, pi), modes k=1..128, y'_k=-k^2 y_k, y_k(0)=1/k^2",
        "steps": 1024,
        "step": h,
        "endpoint_definition": "first mode at t=1/32",
        "checksum_definition": "Sum over steps of sequential modal sums, excluding initial state",
        "timing": "ROS2 excludes factor setup and initialization. SciPy includes adaptive solver setup.",
        "kernels": kernels,
    }


DATA = ROOT / "data/ff49_daily_2000_2026.csv"
DIGEST = "3f891229ebf4511f023b0f7610aa91f357a40b7650c0b67d4481cd2c3e9dd539"
TAU = 2.0 ** np.arange(8)
LIMIT = 1e-10


def data():
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if digest != DIGEST or digest not in (ROOT / "data/MANIFEST.md").read_text():
        raise ValueError("unverified data checksum")
    with DATA.open() as f:
        names = next(csv.reader(f))[1:]
    table = np.loadtxt(DATA, delimiter=",", skiprows=1)
    dates = table[:, 0].astype(int)
    returns = table[:, 1:].T.copy()
    if (
        table.shape != (6748, 50)
        or not np.isfinite(table).all()
        or not np.all(np.diff(dates) > 0)
    ):
        raise ValueError("invalid panel")
    x = np.square(returns)
    daily = np.array([sum(map(float, row)) / len(names) for row in x.T])
    peak = int(daily.argmax())
    base = sum(map(float, daily[:peak])) / peak
    info = dict(
        file=str(DATA.relative_to(ROOT)),
        sha256=digest,
        first=int(dates[0]),
        last=int(dates[-1]),
        sessions=len(dates),
        industries=len(names),
        observations=x.size,
        peak_mean_square_date=int(dates[peak]),
        peak_mean_square=float(daily[peak]),
        prior_mean_square=base,
        tau_sessions=TAU.tolist(),
        updates=x.size * len(TAU),
    )
    findings = []
    for i, name in enumerate(names):
        r = returns[i]
        low, high = int(r.argmin()), int(r.argmax())
        rms = math.sqrt(math.fsum(v * v for v in r) / len(r))
        np.testing.assert_allclose(
            rms, np.linalg.norm(r) / math.sqrt(len(r)), rtol=1e-13
        )
        findings.append(
            dict(
                series=name,
                min=float(r[low]),
                min_date=int(dates[low]),
                max=float(r[high]),
                max_date=int(dates[high]),
                rms=rms,
            )
        )
    info["industries_summary"] = findings
    return info, x


def compare(groups, exact=None):
    results = {}
    baseline = np.array(groups["rust"][0][1:])
    for name, rows in groups.items():
        if len(rows) != RUNS + 1 or len({tuple(r[1:]) for r in rows}) != 1:
            raise ValueError(f"{name}: wrong run count or unstable result")
        ms = [1000 * row[0] for row in rows[1:]]
        values = np.array(rows[0][1:])
        if (
            not all(math.isfinite(t) and t > 0 for t in ms)
            or not np.isfinite(values).all()
            or values.shape != baseline.shape
        ):
            raise ValueError(f"{name}: invalid timer or output")
        worst = float(np.max(abs(values - baseline)))
        checksum = math.fsum(values)
        diff = abs(checksum - math.fsum(baseline))
        error = 0.0 if exact is None else float(np.max(abs(values - exact)))
        if max(worst, diff, error) > LIMIT:
            raise ValueError(
                f"{name}: max diff {worst}, checksum diff {diff}, analytic error {error}"
            )
        item = dict(
            milliseconds=ms,
            median_ms=statistics.median(ms),
            checksum=checksum,
            checksum_hex=checksum.hex(),
            checksum_abs_diff=diff,
            max_abs_diff=worst,
        )
        if exact is not None:
            item.update(endpoint=values.tolist(), max_analytic_error=error)
        else:
            item.update(
                max_endpoint_diff=float(
                    abs((values - baseline).reshape(-1, 16)[:, :8]).max()
                ),
                max_sum_diff=float(
                    abs((values - baseline).reshape(-1, 16)[:, 8:]).max()
                ),
            )
        results[name] = item
    for item in results.values():
        item["rust_speedup"] = item["median_ms"] / results["rust"]["median_ms"]
    return results


def diagnostics(info, x, rows):
    ranks = []
    for days, rank, *values in rows:
        window = x[:, : int(days)]
        gram = window @ window.T
        if rank != np.linalg.matrix_rank(gram) or bool(values) != (rank == len(x)):
            raise ValueError("pivoted QR rank mismatch")
        item = dict(days=int(days), rank=int(rank))
        if values:
            rhs = window[:, -1]
            residual = np.linalg.norm(gram @ values - rhs) / np.linalg.norm(rhs)
            if not residual <= LIMIT:
                raise ValueError(f"QR residual {residual}")
            item["relative_residual"] = float(residual)
        ranks.append(item)
    if len(rows) != 2:
        raise ValueError("missing QR output")
    info["squared_returns_gram"] = ranks

    lag, draws, seed = 20, 999, 42
    records = list(
        csv.DictReader(
            command(
                "target/release/odesde-cli",
                "uncertainty",
                str(DATA),
                str(lag),
                str(draws),
                str(seed),
            ).splitlines()
        )
    )
    years = np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=0, dtype=int) // 10000
    _, starts, sizes = np.unique(years, return_index=True, return_counts=True)
    n = x.shape[1]
    g = len(sizes)

    # Compute all bootstrap means from uncentered yearly totals and draw counts.
    def indices():
        mask = (1 << 64) - 1
        for i in range(1, draws * g + 1):
            z = (seed + i * 0x9E3779B97F4A7C15) & mask
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            yield ((z ^ (z >> 31)) * g) >> 64

    ids = np.fromiter(indices(), dtype=int).reshape(draws, g)
    multiplicities = np.array([np.bincount(row, minlength=g) for row in ids])
    totals = np.add.reduceat(x, starts, axis=1)
    boot = (totals @ multiplicities.T) / (sizes @ multiplicities.T)
    largest = 0.0
    for i, (record, d) in enumerate(
        zip(records, info["industries_summary"], strict=True)
    ):
        if record["series"] != d["series"] or int(record["years"]) != g:
            raise ValueError("wrong industry or cluster count")
        series = x[i]
        mean = series.mean()
        u = series - mean
        hc0 = np.linalg.norm(u) / n
        hc1 = np.std(series, ddof=1) / math.sqrt(n)
        hc2 = np.linalg.norm(u / np.sqrt(1 - 1 / n)) / n
        hc3 = np.linalg.norm(u / (n - 1))
        leave_out = (series.sum() - totals[i]) / (n - sizes)
        crv1 = np.linalg.norm(totals[i] - mean * sizes) / n * math.sqrt(g / (g - 1))
        crv2 = np.linalg.norm((leave_out - mean) * np.sqrt(1 - sizes / n))
        crv3 = np.linalg.norm(leave_out - mean) * math.sqrt((g - 1) / g)
        hac = np.linalg.norm(np.convolve(u, np.ones(lag + 1))) / (
            math.sqrt(lag + 1) * n
        )
        ref = [mean, hc0, hc1, hc2, hc3, crv1, crv2, crv3, hac, np.std(boot[i], ddof=1)]
        values = {
            k: float(v) for k, v in record.items() if k not in ("series", "years")
        }
        np.testing.assert_allclose(list(values.values()), ref, rtol=1e-10, atol=1e-16)
        largest = max(
            largest, float(np.max(abs(np.array(list(values.values())) - ref)))
        )
        d["mean_square_estimate"] = values
    info["uncertainty"] = dict(
        years=g,
        bartlett_lag=lag,
        bootstrap_draws=draws,
        seed=seed,
        max_abs_diff=largest,
    )


def empirical(info, x, rust, clang):
    # Derive factors independently via the two ROS2 stages with unit forcing.
    gamma = 1 - math.sqrt(0.5)
    z = 1 / TAU
    k1 = z / (1 + gamma * z)
    k2 = (z * (1 - k1) + 2 * gamma * z * k1) / (1 + gamma * z)
    gains = (k1 + k2) * 0.5
    retain = 1 - gains
    signals = x.tolist()
    weights = list(zip(retain.tolist(), gains.tolist()))

    def scalar():
        out = []
        for signal in signals:
            sums = []
            for a, b in weights:
                state = total = 0.0
                for u in signal:
                    state = a * state + b * u
                    total += state
                out.append(state)
                sums.append(total)
            out.extend(sums)
        return out

    inputs = np.ascontiguousarray(x.T)

    def vector():
        state = np.zeros((len(x), len(TAU)))
        total = np.zeros_like(state)
        tmp = np.empty_like(state)
        for u in inputs:
            np.multiply(u[:, None], gains, out=tmp)
            state *= retain
            state += tmp
            total += state
        return np.column_stack((state, total)).ravel()

    def filtered():
        out = np.empty((len(x), 16))
        for j, (a, b) in enumerate(weights):
            path = lfilter([b], [1.0, -a], x, axis=1)
            out[:, j] = path[:, -1]
            out[:, 8 + j] = path.sum(axis=1)
        return out.ravel()

    groups = dict(
        rust=rust,
        clang=clang,
        python=measure(scalar),
        numpy=measure(vector),
        scipy_lfilter=measure(filtered),
    )
    if shutil.which("Rscript"):
        groups["R"] = compiled("Rscript", "--vanilla", "-e", R_KERNEL, str(DATA))
    results = compare(groups)
    # Compare the public CLI's named output to all compiled states and path sums.
    report = command("target/release/odesde-cli", "panel", str(DATA))
    records = list(csv.DictReader(report.splitlines()))
    with tempfile.TemporaryDirectory() as folder, DATA.open() as f:
        source = csv.reader(f)
        table = [next(source)]
        table.extend([int(d), *map(float, row)] for d, *row in source)
        path = Path(folder) / "returns.json"
        path.write_text(json.dumps(table, allow_nan=False))
        if report != command("target/release/odesde-cli", "panel", str(path)):
            raise ValueError("CSV and JSON disagree")
    if len(records) != len(x) * 8:
        raise ValueError("wrong CLI row count")
    for i, (details, row) in enumerate(
        zip(
            info["industries_summary"],
            np.array(rust[0][1:]).reshape(-1, 16),
            strict=True,
        )
    ):
        for j, tau in enumerate(TAU):
            rec = records[i * 8 + j]
            if (
                rec["series"] != details["series"]
                or int(rec["observed"]) != x.shape[1]
                or int(rec["missing"]) != 0
                or float(rec["tau_sessions"]) != tau
                or float(rec["terminal_second_moment"]) != row[j]
                or float(rec["sum_second_moments"]) != row[8 + j]
            ):
                raise ValueError(f"CLI mismatch at {i}, {j}")
        details["terminal_second_moments"] = row[:8].tolist()
        details["sum_second_moments"] = row[8:].tolist()
    return dict(
        problem="ROS2, h=1 session, zero initial second moments, squared daily returns held constant over each session",
        timing="Input arrays prepared before timing. Zero initialization, all recurrences and path sums timed. Output serialization excluded.",
        checksum_definition="math.fsum of all terminal values and post-step sums, series then horizon",
        kernels=results,
    )


R_KERNEL = """
x <- as.matrix(read.csv(commandArgs(TRUE)[1],check.names=FALSE)[,-1])^2
z <- 2^-(0:7)
gamma <- 1-sqrt(0.5)
q <- z/(1+gamma*z)
gain <- q*(1-(0.5-gamma)*q)
for (trial in 1:10) {
    start <- proc.time()[3]
    out <- matrix(0,ncol(x),16)
    for (j in 1:8) {
        path <- stats::filter(x*gain[j],1-gain[j],method="recursive")
        out[,j] <- path[nrow(x),]
        out[,j+8] <- colSums(path)
    }
    elapsed <- proc.time()[3]-start
    cat(sprintf("%.17g",c(elapsed,as.vector(t(out)))), "\\n")
}
"""


def shock(info, rust):
    peak = info["peak_mean_square"]
    base = info["prior_mean_square"]
    jac = np.diag(-1 / TAU)
    exact = base + (peak - base) * np.exp(-32 / TAU)

    def adaptive():
        path = solve_ivp(
            lambda t, y: (base - y) / TAU,
            (0.0, 32.0),
            np.full(8, peak),
            jac=jac,
            method="Radau",
            first_step=1e-3,
            rtol=1e-9,
            atol=1e-13,
            dense_output=True,
        )
        if not path.success:
            raise ValueError(path.message)
        return path.y[:, -1]

    return dict(
        problem="Relax peak cross-industry mean square toward pre-peak average, eight time constants, 32 sessions",
        timing="Adaptive Radau including solver setup and dense output, analytic Jacobian, first_step=1e-3, rtol=1e-9, atol=1e-13",
        exact=exact.tolist(),
        checksum_definition="math.fsum of eight terminal states",
        kernels=compare(dict(rust=rust, scipy_radau=measure(adaptive)), exact),
    )


def update_table(report):
    info = report["data"]
    rows = [
        "| Industry | Daily RMS | Minimum (date) | Maximum (date) | Final filtered RMS, τ = 16 | HAC SE of mean square |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def date(n):
        return datetime.strptime(str(n), "%Y%m%d").date()

    for d in sorted(info["industries_summary"], key=lambda d: d["rms"], reverse=True)[
        :5
    ]:
        rows.append(
            f"| {d['series']} | {d['rms']:.4%} | {d['min']:.2%} ({date(d['min_date'])}) | {d['max']:.2%} ({date(d['max_date'])}) | {math.sqrt(d['terminal_second_moments'][4]):.4%} | {d['mean_square_estimate']['hac']:.6g} |"
        )
    rows.extend(
        [
            "",
            f"The highest cross-industry mean squared return was {info['peak_mean_square']:.10f} on {date(info['peak_mean_square_date'])}. Its prior sample mean was {info['prior_mean_square']:.10f}. Both are in squared decimal returns.",
            "",
            "### Same-host medians",
            "",
            "| Problem | Engine | ms | Time / Rust | Max absolute difference | Checksum difference |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    names = dict(
        rust="Rust",
        clang="Clang",
        python="Python",
        numpy="NumPy",
        numpy_scalar="NumPy scalar",
        scipy_lfilter="SciPy lfilter",
        scipy_radau="SciPy Radau",
    )
    for name, group in [
        ("Panel ROS2", report["panel"]),
        ("Shock Radau", report["shock"]),
        ("Forced", report),
        ("Heat", report["heat"]),
    ]:
        for key, d in group["kernels"].items():
            diff = f"{d['max_abs_diff']:.3g}"
            check = (
                f"{d['checksum_abs_diff']:.3g}" if "checksum_abs_diff" in d else "n/a"
            )
            if check == "n/a":
                diff += " (analytic)"
            rows.append(
                f"| {name} | {names.get(key, key)} | {d['median_ms']:.5f} | {d['rust_speedup']:.2f}× | {diff} | {check} |"
            )
    rows.extend(
        [
            "",
            f"Measured {report['measured_at_utc'][:10]} UTC on {report['cpu']}, {report['machine']}. "
            + ("Rscript was absent from PATH." if not report["R"] else report["R"]),
        ]
    )
    path = ROOT / "README.md"
    before, rest = path.read_text().split("<!-- timings -->")
    _, after = rest.split("<!-- /timings -->")
    path.write_text(
        before
        + "<!-- timings -->\n\n"
        + "\n".join(rows)
        + "\n\n<!-- /timings -->"
        + after
    )


def legacy_metrics(group):
    ref = group["rust"]
    for d in group.values():
        d["median_ms"] = 1000 * d["median_seconds"]
        if "checksum" in d:
            d["checksum_abs_diff"] = abs(d["checksum"] - ref["checksum"])
            d["max_abs_diff"] = max(
                d["checksum_abs_diff"], abs(d["endpoint"] - ref["endpoint"])
            )
        else:
            d["max_abs_diff"] = d["absolute_error"]
        if d["max_abs_diff"] > LIMIT:
            raise ValueError("legacy parity failure")


def main():
    info, x = data()
    native = (
        "-mcpu=native"
        if platform.machine() in ("arm64", "aarch64")
        else "-march=native"
    )
    flags = [
        "-std=c11",
        "-O3",
        native,
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    command("clang", *flags, "benchmarks/reference.c", "-lm", "-o", "target/reference")
    rust = compiled("target/release/bench", str(DATA))
    clang = compiled("target/reference", *map(str, x.shape), signals=x.tobytes())
    cut = RUNS + 1
    forcing = [1000.0 * math.cos(i * H) - math.sin(i * H) for i in range(N + 1)]
    kernels = {
        "rust": summarize(rust[:cut]),
        "clang": summarize(clang[:cut]),
        "python": summarize(measure(lambda: ros2(1.0, forcing))),
        "numpy_scalar": summarize(measure(lambda: ros2(np.float64(1.0), forcing))),
    }
    if len({(x["endpoint"].hex(), x["checksum_hex"]) for x in kernels.values()}) != 1:
        raise ValueError(f"ROS2 parity failed: {kernels}")
    kernels["scipy_radau"] = summarize(measure(radau))
    for result in kernels.values():
        result["rust_speedup"] = (
            result["median_seconds"] / kernels["rust"]["median_seconds"]
        )
    diagnostics(info, x, rust[4 * cut :])
    report = {
        "heat": heat(rust[cut : 2 * cut], clang[cut : 2 * cut]),
        "data": info,
        "panel": empirical(info, x, rust[2 * cut : 3 * cut], clang[2 * cut :]),
        "shock": shock(info, rust[3 * cut : 4 * cut]),
        "R": command("Rscript", "--version") if shutil.which("Rscript") else None,
        "logical_cpus": os.cpu_count(),
        "memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "parity_limit": LIMIT,
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "machine": platform.machine(),
        "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine(),
        "rustc": command("rustc", "-Vv"),
        "clang": command("clang", "--version").splitlines()[0],
        "clang_flags": flags,
        "rust_profile": "release",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "warmups": 1,
        "runs": RUNS,
        "steps": N,
        "timing": "Precompute affine forcing samples outside all fixed-step timers. Adaptive SciPy evaluates the RHS during integration.",
        "step": H,
        "exact_endpoint": math.cos(N * H),
        "problem": "y'=-1000*(y-cos(t))-sin(t), y(0)=1, t in [0,16]",
        "checksum_definition": "Sum of all ROS2 step endpoints, excluding the initial value",
        "scipy_reference": "Independent adaptive Radau, rtol=1e-9, atol=1e-11, endpoint only",
        "kernels": kernels,
    }
    legacy_metrics(kernels)
    legacy_metrics(report["heat"]["kernels"])
    (ROOT / "benchmarks/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    update_table(json.loads((ROOT / "benchmarks/results.json").read_text()))
    for group in ("panel", "shock"):
        for key, d in report[group]["kernels"].items():
            print(group, key, d["median_ms"], "ms", d["max_abs_diff"], "max diff")


if __name__ == "__main__":
    main()
