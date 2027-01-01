#!/usr/bin/env python3
"""Generate deterministic Bayesian inference benchmark workload JSON."""

import json
import math
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(12345)
    n_obs = 500
    n_features = 16

    beta_true = np.zeros(n_features, dtype=np.float64)
    for j in range(n_features):
        if j < 4:
            beta_true[j] = 0.7 if (j % 2 == 0) else -0.7
        else:
            beta_true[j] = 0.15 * rng.normal()
    alpha_true = -0.3

    x = rng.normal(size=(n_obs, n_features))
    eta = alpha_true + x @ beta_true
    probs = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.uniform(size=n_obs) < probs).astype(np.float64)

    parameters = [
        {
            "name": "alpha",
            "constraint": "real",
            "prior": {"dist": "normal", "mu": 0.0, "sigma": 5.0},
        }
    ]
    beta_names = []
    for j in range(n_features):
        name = f"beta[{j + 1}]"
        beta_names.append(name)
        parameters.append(
            {
                "name": name,
                "constraint": "real",
                "prior": {"dist": "normal", "mu": 0.0, "sigma": 2.5},
            }
        )

    # Conjugate Normal-Normal analytical workload for SMC marginal data density benchmark
    conj_y = [
        2.1, 1.4, 3.2, 0.8, 2.5, 1.9, 2.7, 1.1, 2.3, 1.6,
        2.8, 1.3, 2.0, 2.4, 1.7, 2.9, 1.5, 2.2, 1.8, 2.6,
    ]
    n_c = len(conj_y)
    mu0, sigma0, sigma_obs = 0.0, 2.0, 1.5
    y_bar = sum(conj_y) / n_c
    sse = sum((yi - y_bar) ** 2 for yi in conj_y)
    s2 = sigma_obs * sigma_obs
    s02 = sigma0 * sigma0
    exact_log_z = (
        -n_c * (0.5 * math.log(2.0 * math.pi) + math.log(sigma_obs))
        - 0.5 * math.log(1.0 + n_c * s02 / s2)
        - 0.5 * sse / s2
        - 0.5 * n_c * ((y_bar - mu0) ** 2) / (s2 + n_c * s02)
    )

    payload = {
        "name": "logistic_bench_500x16",
        "parameters": parameters,
        "likelihood": {
            "type": "logistic_regression",
            "intercept": "alpha",
            "betas": beta_names,
            "x": x.tolist(),
            "y": y.tolist(),
        },
        "conjugate_smc": {
            "mu0": mu0,
            "sigma0": sigma0,
            "sigma_obs": sigma_obs,
            "y": conj_y,
            "exact_log_marginal_likelihood": exact_log_z,
        },
    }

    out_path = BENCH_DIR / "workload_bench.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
