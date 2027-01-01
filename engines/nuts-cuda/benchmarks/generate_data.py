#!/usr/bin/env python3
"""Deterministic hierarchical GLMM workload generator for nuts-cuda benchmarks."""

import json
import math
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261231)
    n_groups = 20
    per_group = 30
    n = n_groups * per_group

    b0 = 1.25
    b1 = -0.85
    b2 = 0.45
    tau0 = 0.70
    tau1 = 0.50
    rho = 0.45
    sigma = 0.65

    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    groups = [f"grp_{g:02d}" for g in range(n_groups) for _ in range(per_group)]

    u0_raw = rng.normal(0.0, 1.0, size=n_groups)
    u1_raw = rng.normal(0.0, 1.0, size=n_groups)
    u0 = tau0 * u0_raw
    u1 = tau1 * (rho * u0_raw + math.sqrt(1.0 - rho * rho) * u1_raw)

    y = np.empty(n, dtype=np.float64)
    for g in range(n_groups):
        sl = slice(g * per_group, (g + 1) * per_group)
        eta = (b0 + u0[g]) + (b1 + u1[g]) * x1[sl] + b2 * x2[sl]
        y[sl] = eta + rng.normal(0.0, sigma, size=per_group)

    payload = {
        "formula": "y ~ 1 + x1 + x2 + (1 + x1 | group)",
        "likelihood": "gaussian",
        "parameterization": "non_centered",
        "priors": {
            "beta_sd": 5.0,
            "scale_sd": 2.5,
            "lkj_eta": 1.5,
        },
        "chains": 4,
        "warmup": 450,
        "samples": 1000,
        "pathfinder": True,
        "compute_loo": True,
        "seed": 2026,
        "data": {
            "numeric": {
                "x1": [round(float(v), 8) for v in x1],
                "x2": [round(float(v), 8) for v in x2],
                "y": [round(float(v), 8) for v in y],
            },
            "categorical": {
                "group": groups,
            },
        },
    }

    out_path = BENCH_DIR / "workload_glmm.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
