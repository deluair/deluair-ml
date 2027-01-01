#!/usr/bin/env python3
"""Deterministic synthetic DGP generator for causalforest-rs verification and scale benchmarks."""

from __future__ import annotations

import numpy as np


def generate_causal_dgp(n: int, p: int, seed: int) -> dict:
    """Nonlinear heterogeneous treatment-effect DGP with confounding."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, p))
    logit = 0.7 * x[:, 0] - 0.5 * x[:, 1]
    e = 1.0 / (1.0 + np.exp(-logit))
    w = (rng.uniform(0.0, 1.0, size=n) < e).astype(np.float64)
    mu0 = np.sin(2.0 * x[:, 0]) + 0.5 * (x[:, 1] ** 2) + 0.3 * x[:, 2]
    tau = np.where(x[:, 0] > 0.0, 1.5 * x[:, 0] + 0.5, 0.2) + 0.4 * x[:, 2]
    y = mu0 + w * tau + 0.4 * rng.normal(size=n)
    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "w": w.tolist(),
        "true_tau": tau.tolist(),
        "true_ate": float(np.mean(tau)),
    }


def generate_iv_dgp(n: int, p: int, seed: int) -> dict:
    """Endogenous treatment DGP with unobserved confounding and heterogeneous CLATE."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, p))
    u = rng.normal(size=n)
    z = (rng.uniform(0.0, 1.0, size=n) < 0.5).astype(np.float64)
    w = (1.8 * (z - 0.5) + 1.5 * u + 0.3 * x[:, 1] > 0.0).astype(np.float64)
    tau = 1.2 + 1.4 * x[:, 0]
    y = 0.5 * x[:, 2] + tau * w + 2.0 * u + 0.3 * rng.normal(size=n)
    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "w": w.tolist(),
        "z": z.tolist(),
        "true_tau": tau.tolist(),
    }


def generate_survival_dgp(n: int, p: int, seed: int) -> dict:
    """Right-censored exponential survival DGP."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, p))
    rate = np.exp(1.5 * x[:, 0] - 1.2 * x[:, 1])
    t_ev = rng.exponential(1.0 / rate)
    t_c = rng.exponential(1.0 / 0.35)
    time = np.minimum(t_ev, t_c)
    status = (t_ev <= t_c).astype(np.int64)
    return {
        "x": x.tolist(),
        "time": time.tolist(),
        "status": status.tolist(),
    }


def generate_quantile_dgp(n: int, p: int, seed: int) -> dict:
    """Heteroskedastic DGP for conditional quantile coverage verification."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, p))
    scale = 0.2 + 1.0 * np.abs(x[:, 1])
    y = 2.0 * x[:, 0] + scale * rng.normal(size=n)
    return {
        "x": x.tolist(),
        "y": y.tolist(),
    }


def generate_policy_dgp(n: int, p: int, k: int, seed: int) -> dict:
    """Small reward matrix DGP for exact brute-force depth-2 policy tree verification."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, p))
    gamma = np.zeros((n, k), dtype=np.float64)
    gamma[:, 0] = 0.4 * rng.normal(size=n)
    gamma[:, 1] = x[:, 0] + 0.3 * rng.normal(size=n)
    if k > 2:
        gamma[:, 2] = x[:, 1] - 0.5 * x[:, 0] + 0.3 * rng.normal(size=n)
    return {
        "x": x.tolist(),
        "gamma": gamma.tolist(),
    }
