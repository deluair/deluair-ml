"""Render and verify the README's empirical tables from the checked-in receipt."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- results:start -->"
END = "<!-- results:end -->"


def render(receipt):
    emp = receipt["empirical"]
    exact = emp["exact"]
    ols = emp["hc3"]
    rows = [
        "### SIPP 1991 household net financial assets",
        "",
        "All entries are dollars. Slopes correspond to a one-standard-deviation increase in a predictor.",
        "",
        "| Term | Posterior mean | Posterior SD | OLS | HC3 SE |",
        "|---|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(exact["names"]):
        rows.append(
            f"| {name} | {exact['mean'][i]:,.2f} | {exact['sd'][i]:,.2f} | {ols['coef'][i]:,.2f} | {ols['se'][i]:,.2f} |"
        )
    delta = exact["mean"][1] / exact["scales"][0]
    sd = exact["sd"][1] / exact["scales"][0]
    rows.extend(
        [
            "",
            f"Across {exact['n']:,} households, the fitted difference between eligible and ineligible households at the same age, income and education is ${delta:,.2f} (posterior SD ${sd:,.2f}). The exact log Bayes factor for including eligibility is {emp['log_bf_e401']:.4f}.",
            "",
            "### Posterior checks on SIPP",
            "",
            "For each coefficient, divide the absolute error in its estimated mean by its exact posterior SD. The last column reports the largest of those ratios.",
            "",
            "| Method | Eligibility slope ($ per SD) | Largest standardized error |",
            "|---|---:|---:|",
        ]
    )
    for key, label in [
        ("nuts", "Rust NUTS with Pathfinder initialization"),
        ("chees", "Rust ChEES"),
        ("smc", "Rust SMC with HMC"),
        ("advi", "Full-rank ADVI"),
        ("pathfinder", "Pathfinder"),
    ]:
        run = emp[key]
        rows.append(
            f"| {label} | {run['params'][1]['mean']:,.2f} | {run['max_mean_error_in_sd']:.4f} |"
        )
    for key, run in emp["metal"].items():
        label = {
            "chees": "ChEES",
            "nuts": "NUTS",
            "smc": "SMC with HMC",
            "smc_rwmh": "SMC with RWMH",
        }[key]
        rows.append(
            f"| Metal {label} | {run['mean'][1]:,.2f} | {run['max_mean_error_in_sd']:.4f} |"
        )
    nuts = emp["nuts"]
    loo = nuts["loo"]
    panel = receipt["panel_exact"]
    cluster = receipt["panel_crv1"]
    rows.extend(
        [
            "",
            f"Rust NUTS had {nuts['divergences']} divergences and maximum split R̂ {max(p['rhat'] for p in nuts['params']):.4f}. ChEES had {emp['chees']['divergences']} divergences and maximum split R̂ {emp['chees']['max_rhat']:.4f}. Rust SMC estimated log evidence at {emp['smc']['log_marginal_likelihood']:,.4f} against the analytic {exact['log_z']:,.4f}.",
            "",
            f"PSIS flagged {loo['high_k']} case with Pareto k above 0.7 (maximum {loo['max_k']:.3f}). Use exact Gaussian leave-one-out ELPD {exact['elpd_loo']:,.3f} here. The PSIS estimate is {loo['elpd']:,.3f}.",
            "",
            "### French industry returns",
            "",
            f"The pooled Gaussian fit uses {panel['n']:,} industry-days. Coefficients are basis points per predictor SD. The intercept is the fitted return at average predictor values. The OLS comparison clusters by trading date to allow arbitrary dependence among industries on the same day.",
            "",
            "| Term | Posterior mean (bp) | Model SD (bp) | OLS (bp) | Date CRV1 SE (bp) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for i, name in enumerate(panel["names"]):
        rows.append(
            f"| {name} | {panel['mean'][i] * 10000:.3f} | {panel['sd'][i] * 10000:.3f} | {cluster['coef'][i] * 10000:.3f} | {cluster['se'][i] * 10000:.3f} |"
        )
    rows.extend(
        [
            "",
            "### Same-host Student-t leapfrog timings",
            "",
            "Speedup equals the row median divided by the corresponding Rust median. Errors compare with Rust on ten threads. The checksum is the mean of all final coordinates and momenta.",
            "",
            "| Sample | Engine | Median ms | Rust 1T speedup | Rust 10T speedup | Checksum | Absolute checksum Δ | Max absolute Δ |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    names = {
        "rust1": "Rust 1T",
        "rust10": "Rust 10T",
        "clang1": "Clang 1T",
        "clang10": "Clang 10T",
        "R": "R",
        "numpy": "NumPy",
    }
    for sample, w in receipt["workloads"].items():
        for key, e in w["engines"].items():
            rows.append(
                f"| {sample} | {names[key]} | {e['median_ms']:.4f} | {e['speedup_rust1']:.2f}× | {e['speedup_rust10']:.2f}× | {e['mean_state']:.16g} | {e['checksum_abs_error']:.3g} | {e['max_abs_error']:.3g} |"
            )
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "README.md"
    text = path.read_text()
    left, tail = text.split(START)
    _, right = tail.split(END)
    receipt = json.loads((ROOT / "benchmarks/results.json").read_text())
    expected = left + START + "\n" + render(receipt) + "\n" + END + right
    if args.check:
        if text != expected:
            raise SystemExit("README is stale. Run python3 benchmarks/tables.py")
    else:
        path.write_text(expected)


if __name__ == "__main__":
    main()
