"""Independent SIPP reference calculations for the local verification harness."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor

CLI = "target/release/conformal"
SIPP = Path("data/sipp1991_401k.csv")


def regression(
    path, se="hc3", predictors="age educ fsize marr e401", method="ols", n=5000, m=2500
):
    cmd = [CLI, method, ".1", path, str(n), str(m), se, "assets", *predictors.split()]
    return json.loads(subprocess.check_output(cmd, text=True))


def effect(x, y, t, n, stop):
    """Opposite-arm bounds for the first holdout observation."""
    logit = sm.Logit(t[:n], x[:n]).fit(disp=False)
    missing = 1 - t[stop]
    train = np.flatnonzero(t[:n] == missing)
    idx = n + np.flatnonzero(t[n:stop] == missing)
    model = sm.OLS(y[train], x[train]).fit()
    pred = model.predict(x)
    p = logit.predict(x)
    if missing == 0:
        p = 1 - p
    assert np.all((p > 0) & (p < 1))
    rows = "".join(f"{y[i]} {pred[i]} {pred[i]} {p[i]}\n" for i in idx)
    scores = abs(y[idx] - pred[idx])
    odds = (1 - p) / p
    intervals = {}
    for gamma in (1, 2):
        cmd = [
            CLI,
            "observed",
            "0.1",
            gamma,
            p[stop],
            pred[stop],
            pred[stop],
            y[stop],
            t[stop],
        ]
        result = subprocess.check_output(list(map(str, cmd)), input=rows, text=True)
        actual = np.fromstring(result, sep=" ")
        # Brute-force the robust CDF at each distinct score, including the test atom.
        radius = np.inf
        for q in np.unique(scores):
            lo = odds[idx[scores <= q]].sum() / gamma
            hi = (odds[idx[scores > q]].sum() + odds[stop]) * gamma
            if lo / (lo + hi) >= 0.9:
                radius = q
                break
        center = (2 * missing - 1) * (pred[stop] - y[stop])
        np.testing.assert_allclose(
            actual, [center - radius, center + radius], atol=1e-10, rtol=0
        )
        intervals[str(gamma)] = actual.tolist()
    return {
        "factual_e401": int(t[stop]),
        "opposite_arm_calibration": len(idx),
        "bounds_by_gamma": intervals,
    }


def cqr(path, x, y, n, stop):
    forecasts = []
    for tau in (0.05, 0.95):
        model = GradientBoostingRegressor(
            loss="quantile", alpha=tau, random_state=2021, n_estimators=100, max_depth=3
        )
        model.fit(x[:n], y[:n])
        forecasts.append(model.predict(x[n:]))
    lo, hi = np.sort(forecasts, axis=0)
    size = stop - n
    scores = np.maximum(lo[:size] - y[n:stop], y[n:stop] - hi[:size])
    correction = np.sort(scores)[int(np.ceil((size + 1) * 0.9)) - 1]
    expected = np.column_stack([lo[size:] - correction, hi[size:] + correction])
    np.savetxt(
        path,
        np.column_stack([y[n:], lo, hi]),
        delimiter=",",
        header="assets,lower,upper",
        comments="",
    )
    result = subprocess.check_output(
        [CLI, "--file", path, "assets,lower,upper", "cqr-batch", ".1", str(size)],
        text=True,
    )
    endpoints = np.fromstring(result, sep=" ").reshape(-1, 2)
    np.testing.assert_allclose(endpoints, expected, atol=1e-10, rtol=0)
    covered = (endpoints[:, 0] <= y[stop:]) & (y[stop:] <= endpoints[:, 1])
    return {
        "correction": float(correction),
        "covered": int(covered.sum()),
        "coverage": float(covered.mean()),
        "mean_width": float(np.mean(endpoints[:, 1] - endpoints[:, 0])),
        "max_abs_error": float(np.max(abs(expected - endpoints))),
    }


def evaluate():
    raw = np.genfromtxt(SIPP, names=True, delimiter=",")
    assert raw.shape == (9915,) and len(raw.dtype.names) == 14
    assert np.all(np.diff(raw["e401"]) >= 0)
    order = np.random.default_rng(2021).permutation(len(raw))
    d = raw[order]
    y = d["net_tfa"] / 1000
    t = d["e401"].astype(int)
    x = np.column_stack(
        [np.ones(len(d)), d["age"], d["educ"], d["fsize"], d["marr"], t]
    )
    assert np.isfinite(x).all() and np.isfinite(y).all()
    n, stop = 5000, 7500
    fit = sm.OLS(y[:n], x[:n]).fit()
    residuals = abs(y - fit.predict(x))
    q = np.sort(residuals[n:stop])[int(np.ceil((stop - n + 1) * 0.9)) - 1]
    errors = {}

    def compare(key, a, b):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, err_msg=key)
        errors[key] = float(np.max(np.abs(np.subtract(a, b))))

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "sipp.csv"
        table = np.column_stack([y, x[:, 1:]])
        header = "assets,age,educ,fsize,marr,e401"
        np.savetxt(path, table, delimiter=",", header=header, comments="")
        result = regression(path)
        assert result["rank"] == x.shape[1]
        compare("coefficients", result["coefficients"], fit.params)
        compare(
            "max_leverage",
            result["max_leverage"],
            max(fit.get_influence().hat_matrix_diag),
        )
        compare("split_radius", result["radius"], q)
        compare("split_mean_width", result["split"]["mean_width"], 2 * q)
        assert result["split"]["covered"] == (residuals[stop:] <= q).sum()
        for kind in ["hc0", "hc1", "hc2", "hc3", "hac:4", "crv1:age"]:
            cov = {
                "hac:4": ("HAC", {"maxlags": 4, "use_correction": False}),
                "crv1:age": (
                    "cluster",
                    {"groups": d["age"][:n], "use_correction": True},
                ),
            }
            name, opts = cov.get(kind, (kind.upper(), {}))
            compare(
                kind,
                regression(path, kind)["standard_errors"],
                fit.get_robustcov_results(cov_type=name, **opts).bse,
            )
        # Direct cluster-block eigendecomposition, independent of Rust's thin SVD.
        a = x[:500]
        pinv = np.linalg.pinv(a)
        e = y[:500] - a @ (pinv @ y[:500])
        for cr in (2, 3):
            meat = np.zeros(a.shape[1])
            for group in np.unique(a[:, 1]):
                ix = a[:, 1] == group
                vals, vecs = np.linalg.eigh(np.eye(ix.sum()) - a[ix] @ pinv[:, ix])
                adjusted = vecs @ ((vecs.T @ e[ix]) * vals ** (-(cr - 1) / 2))
                meat += (pinv[:, ix] @ adjusted) ** 2
            kind = f"crv{cr}:age"
            compare(
                kind, regression(path, kind, n=500)["standard_errors"], np.sqrt(meat)
            )
        boot = regression(path, "bootstrap:99")
        assert np.all(np.asarray(boot["standard_errors"]) > 0)
        json_path = Path(tmp) / "rows.json"
        records = [dict(zip(header.split(","), row)) for row in table]
        for missing in [None, "NaN", ""]:
            records.append({**records[0], "assets": missing})
        json_path.write_text(json.dumps(records))
        duplicate = regression(json_path, predictors="age educ fsize marr e401 age")
        assert duplicate["rank"] == 6 and duplicate["dropped"] == 3
        compare("aliased_radius", duplicate["radius"], q)
        # Refit each deletion on an actual subsample to verify PRESS and both intervals.
        k = 100
        loo = regression(path, method="loo", n=k, m=0)
        held, forecast = [], []
        for i in range(k):
            keep = np.arange(k) != i
            beta = np.linalg.lstsq(x[:k][keep], y[:k][keep], rcond=None)[0]
            held.append(abs(y[i] - x[i] @ beta))
            forecast.append(x[k] @ beta)
        rank = int(np.ceil((k + 1) * 0.9))
        f, r = np.array(forecast), np.array(held)
        compare(
            "jackknife_plus",
            loo["jackknife_plus"]["first_interval"],
            [np.sort(f - r)[-rank], np.sort(f + r)[rank - 1]],
        )
        radius = np.sort(r)[rank - 1]
        compare(
            "minmax",
            loo["minmax"]["first_interval"],
            [min(f) - radius, max(f) + radius],
        )
        bands = cqr(Path(tmp) / "quantiles.csv.gz", x, y, n, stop)
    return {
        "cqr": bands,
        "seed": 2021,
        "units": "USD thousands",
        "test_source_row_one_based": int(order[stop] + 1),
        "ols": result,
        "absolute_errors": errors,
        "bootstrap_se_99": boot["standard_errors"],
        "observed_ite": effect(x[:, :-1], y, t, n, stop),
    }
