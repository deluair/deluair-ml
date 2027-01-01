#!/usr/bin/env python3
"""Vectorized NumPy/SciPy reference Dynamic NUTS sampler for the hierarchical GLMM workload."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def build_model_arrays(payload: dict) -> dict:
    num = payload["data"]["numeric"]
    cat = payload["data"]["categorical"]
    x1 = np.asarray(num["x1"], dtype=np.float64)
    x2 = np.asarray(num["x2"], dtype=np.float64)
    y = np.asarray(num["y"], dtype=np.float64)
    groups_raw = cat["group"]
    levels = sorted(set(groups_raw))
    lvl_map = {k: i for i, k in enumerate(levels)}
    g_idx = np.asarray([lvl_map[g] for g in groups_raw], dtype=np.int64)
    n = len(y)
    g_count = len(levels)
    x_mat = np.column_stack([np.ones(n), x1, x2])
    priors = payload.get("priors", {})
    return {
        "x_mat": x_mat,
        "x1": x1,
        "y": y,
        "g_idx": g_idx,
        "n": n,
        "g_count": g_count,
        "beta_sd": float(priors.get("beta_sd", 5.0)),
        "scale_sd": float(priors.get("scale_sd", 2.5)),
        "lkj_eta": float(priors.get("lkj_eta", 1.5)),
        "dim": 3 + 2 + 1 + 2 * g_count + 1,
    }


def log_prob_and_grad(theta: np.ndarray, m: dict) -> tuple[float, np.ndarray]:
    if not np.all(np.isfinite(theta)):
        return float("-inf"), np.zeros_like(theta)
    g_count = m["g_count"]
    beta = theta[0:3]
    log_tau = theta[3:5]
    if np.any(np.abs(log_tau) > 20.0) or abs(theta[-1]) > 20.0:
        return float("-inf"), np.zeros_like(theta)
    tau = np.exp(log_tau)
    raw_lkj = theta[5]
    rho = math.tanh(raw_lkj)
    omr2 = 1.0 - rho * rho
    if omr2 <= 1e-15:
        return float("-inf"), np.zeros_like(theta)
    l11 = math.sqrt(omr2)

    z = theta[6 : 6 + 2 * g_count].reshape(g_count, 2)
    log_sigma = theta[-1]
    sigma = math.exp(log_sigma)

    z0 = z[:, 0]
    z1 = z[:, 1]
    u0 = tau[0] * z0
    u1 = tau[1] * (rho * z0 + l11 * z1)

    eta = m["x_mat"] @ beta + u0[m["g_idx"]] + u1[m["g_idx"]] * m["x1"]
    res = m["y"] - eta
    inv_s2 = 1.0 / (sigma * sigma)

    lp = (
        -0.5 * m["n"] * math.log(2.0 * math.pi)
        - m["n"] * log_sigma
        - 0.5 * inv_s2 * float(np.dot(res, res))
    )
    inv_bsd2 = 1.0 / (m["beta_sd"] * m["beta_sd"])
    inv_ssd2 = 1.0 / (m["scale_sd"] * m["scale_sd"])
    lp += -0.5 * inv_bsd2 * float(np.dot(beta, beta))
    lp += -0.5 * inv_ssd2 * float(np.dot(tau, tau)) + float(np.sum(log_tau))
    lp += (1.0 + (m["lkj_eta"] - 1.0)) * math.log(omr2)
    lp += -0.5 * float(np.sum(z * z))
    lp += -0.5 * inv_ssd2 * (sigma * sigma) + log_sigma

    d_eta = res * inv_s2
    g_beta = m["x_mat"].T @ d_eta - inv_bsd2 * beta
    g_u0 = np.bincount(m["g_idx"], weights=d_eta, minlength=g_count)
    g_u1 = np.bincount(m["g_idx"], weights=d_eta * m["x1"], minlength=g_count)

    g_log_tau0 = float(np.dot(g_u0, u0)) - inv_ssd2 * (tau[0] * tau[0]) + 1.0
    g_log_tau1 = float(np.dot(g_u1, u1)) - inv_ssd2 * (tau[1] * tau[1]) + 1.0

    d_rho = float(np.dot(g_u1, tau[1] * (z0 - (rho / l11) * z1)))
    d_log_omr2 = 1.0 + (m["lkj_eta"] - 1.0)
    g_raw_lkj = d_rho * omr2 - 2.0 * rho * d_log_omr2

    g_z0 = g_u0 * tau[0] + g_u1 * (tau[1] * rho) - z0
    g_z1 = g_u1 * (tau[1] * l11) - z1
    g_z = np.column_stack([g_z0, g_z1]).ravel()

    g_log_sigma = inv_s2 * float(np.dot(res, res)) - m["n"] - inv_ssd2 * (sigma * sigma) + 1.0

    grad = np.empty_like(theta)
    grad[0:3] = g_beta
    grad[3] = g_log_tau0
    grad[4] = g_log_tau1
    grad[5] = g_raw_lkj
    grad[6 : 6 + 2 * g_count] = g_z
    grad[-1] = g_log_sigma
    return lp, grad


def log_sum_exp2(a: float, b: float) -> float:
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def leapfrog(q: np.ndarray, g: np.ndarray, p: np.ndarray, eps: float, inv_mass: np.ndarray, m: dict):
    p_half = p + 0.5 * eps * g
    q_next = q + eps * p_half * inv_mass
    lp_next, g_next = log_prob_and_grad(q_next, m)
    if not math.isfinite(lp_next):
        return None
    p_next = p_half + 0.5 * eps * g_next
    return q_next, g_next, lp_next, p_next


def build_tree(q, g, lp, p, direction, depth, eps, h0, inv_mass, m, rng):
    if depth == 0:
        res = leapfrog(q, g, p, direction * eps, inv_mass, m)
        if res is None:
            return (q, g, lp, p, q, g, lp, p, q, g, lp, np.zeros_like(p), float("-inf"), False, True, 0.0, 1)
        q1, g1, lp1, p1 = res
        h1 = -lp1 + 0.5 * float(np.sum(p1 * p1 * inv_mass))
        div = (not math.isfinite(h1)) or (h1 - h0 > 1000.0)
        lsw = float("-inf") if div else (h0 - h1)
        acc = 0.0 if div else min(1.0, math.exp(min(0.0, h0 - h1)))
        return (q1, g1, lp1, p1, q1, g1, lp1, p1, q1, g1, lp1, p1, lsw, False, div, acc, 1)

    s1 = build_tree(q, g, lp, p, direction, depth - 1, eps, h0, inv_mass, m, rng)
    if s1[13] or s1[14]:
        return s1

    if direction > 0:
        s2 = build_tree(s1[4], s1[5], s1[6], s1[7], direction, depth - 1, eps, h0, inv_mass, m, rng)
        l_q, l_g, l_lp, l_p = s1[0], s1[1], s1[2], s1[3]
        r_q, r_g, r_lp, r_p = s2[4], s2[5], s2[6], s2[7]
    else:
        s2 = build_tree(s1[0], s1[1], s1[2], s1[3], direction, depth - 1, eps, h0, inv_mass, m, rng)
        l_q, l_g, l_lp, l_p = s2[0], s2[1], s2[2], s2[3]
        r_q, r_g, r_lp, r_p = s1[4], s1[5], s1[6], s1[7]

    total_lsw = log_sum_exp2(s1[12], s2[12])
    p_q, p_g, p_lp = s1[8], s1[9], s1[10]
    if (not s2[14]) and math.isfinite(total_lsw) and rng.uniform() < math.exp(s2[12] - total_lsw):
        p_q, p_g, p_lp = s2[8], s2[9], s2[10]
    rho = s1[11] + s2[11]
    turning = s2[13] or (float(np.dot(l_p * inv_mass, rho)) <= 0.0) or (float(np.dot(r_p * inv_mass, rho)) <= 0.0)
    return (l_q, l_g, l_lp, l_p, r_q, r_g, r_lp, r_p, p_q, p_g, p_lp, rho, total_lsw, turning, s1[14] or s2[14], s1[15] + s2[15], s1[16] + s2[16])


def run_nuts_chain(m: dict, init: np.ndarray, n_warmup: int, n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = m["dim"]
    q = init.copy()
    lp, g = log_prob_and_grad(q, m)
    eps = 0.08
    inv_mass = np.ones(d)
    sqrt_mass = np.ones(d)

    mu = math.log(10.0 * eps)
    h_bar = 0.0
    log_eps_bar = math.log(eps)
    target_accept = 0.8

    w_n = 0
    w_mean = np.zeros(d)
    w_m2 = np.zeros(d)
    draws = np.empty((n_samples, 3), dtype=np.float64)

    mass_start = int(0.15 * n_warmup)
    mass_end = int(0.85 * n_warmup)

    for it in range(n_warmup + n_samples):
        is_w = it < n_warmup
        cur_eps = eps if is_w else math.exp(log_eps_bar)
        p0 = sqrt_mass * rng.normal(size=d)
        h0 = -lp + 0.5 * float(np.sum(p0 * p0 * inv_mass))

        lq, lg, llp, lp_vec = q, g, lp, p0
        rq, rg, rlp, rp_vec = q, g, lp, p0
        rho = p0.copy()
        lsw = 0.0
        sum_acc = 0.0
        n_lf = 0

        for depth in range(8):
            direction = -1.0 if rng.uniform() < 0.5 else 1.0
            if direction > 0:
                sub = build_tree(rq, rg, rlp, rp_vec, 1.0, depth, cur_eps, h0, inv_mass, m, rng)
            else:
                sub = build_tree(lq, lg, llp, lp_vec, -1.0, depth, cur_eps, h0, inv_mass, m, rng)
            sum_acc += sub[15]
            n_lf += sub[16]
            if sub[14] or sub[13]:
                break
            if rng.uniform() < min(1.0, math.exp(min(0.0, sub[12] - lsw))):
                q, g, lp = sub[8], sub[9], sub[10]
            lsw = log_sum_exp2(lsw, sub[12])
            rho = rho + sub[11]
            if direction > 0:
                rq, rg, rlp, rp_vec = sub[4], sub[5], sub[6], sub[7]
            else:
                lq, lg, llp, lp_vec = sub[0], sub[1], sub[2], sub[3]
            if float(np.dot(lp_vec * inv_mass, rho)) <= 0.0 or float(np.dot(rp_vec * inv_mass, rho)) <= 0.0:
                break

        acc_stat = sum_acc / max(n_lf, 1)
        if is_w:
            mf = it + 1
            w = 1.0 / (mf + 10.0)
            h_bar = (1.0 - w) * h_bar + w * (target_accept - acc_stat)
            log_eps = mu - (math.sqrt(mf) / 0.05) * h_bar
            eta = mf ** (-0.75)
            log_eps_bar = (1.0 - eta) * log_eps_bar + eta * log_eps
            eps = math.exp(max(-12.0, min(1.0, log_eps)))
            if mass_start <= it < mass_end:
                w_n += 1
                d1 = q - w_mean
                w_mean += d1 / w_n
                w_m2 += d1 * (q - w_mean)
            if it + 1 == mass_end and w_n > 4:
                var = np.maximum(w_m2 / (w_n - 1), 1e-6)
                inv_mass = np.clip((w_n / (w_n + 5.0)) * var + (5.0 / (w_n + 5.0)) * 1e-3, 1e-5, 1e3)
                sqrt_mass = 1.0 / np.sqrt(inv_mass)
                mu = math.log(10.0 * eps)
                h_bar = 0.0
        else:
            draws[it - n_warmup] = q[0:3]
    return draws


def main() -> None:
    wl_path = Path(sys.argv[1])
    payload = json.loads(wl_path.read_text(encoding="utf-8"))
    m = build_model_arrays(payload)

    def neg_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = log_prob_and_grad(x, m)
        return -lp, -g

    opt = minimize(neg_obj, np.zeros(m["dim"]), jac=True, method="L-BFGS-B", options={"maxiter": 60})
    init_pt = opt.x

    n_chains = int(payload["chains"])
    n_warmup = int(payload["warmup"])
    n_samples = int(payload["samples"])

    chain_draws = [
        run_nuts_chain(m, init_pt + 0.05 * np.random.default_rng(100 + c).normal(size=m["dim"]), n_warmup, n_samples, 200 + c)
        for c in range(n_chains)
    ]
    pooled = np.concatenate(chain_draws, axis=0)
    means = pooled.mean(axis=0)
    sds = pooled.std(axis=0, ddof=1)
    print(
        json.dumps(
            {
                "b_Intercept_mean": float(means[0]),
                "b_x1_mean": float(means[1]),
                "b_x2_mean": float(means[2]),
                "b_Intercept_sd": float(sds[0]),
                "b_x1_sd": float(sds[1]),
                "b_x2_sd": float(sds[2]),
            }
        )
    )


if __name__ == "__main__":
    main()
