#!/usr/bin/env python3
"""Vectorized Python NumPy/SciPy reference for ChEES-HMC (1024 chains) & Tempered SMC (16384 particles)."""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit


def halton_1d(index: int, base: int = 2) -> float:
    n = index + 1
    f = 1.0
    r = 0.0
    while n > 0:
        f /= base
        r += f * (n % base)
        n //= base
    return min(max(r, 1e-6), 1.0 - 1e-6)


def run_python_chees_logistic(
    x: np.ndarray,
    y: np.ndarray,
    n_chains: int = 1024,
    n_warmup: int = 60,
    n_samples: int = 60,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    _n_obs, p = x.shape
    dim = 1 + p
    inv_sa2 = 1.0 / (5.0 * 5.0)
    inv_sb2 = 1.0 / (2.5 * 2.5)
    c_prior = (
        -0.5 * math.log(2.0 * math.pi) - math.log(5.0)
        + p * (-0.5 * math.log(2.0 * math.pi) - math.log(2.5))
    )

    def logp_and_grad(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # q: (dim, C)
        alpha = q[0:1, :]  # (1, C)
        beta = q[1:, :]    # (p, C)
        eta = x @ beta + alpha  # (n_obs, C)
        log1p_e = np.logaddexp(0.0, eta)
        ll = np.sum(y[:, None] * eta - log1p_e, axis=0)
        lp = c_prior - 0.5 * (q[0, :] ** 2) * inv_sa2 - 0.5 * np.sum(beta ** 2, axis=0) * inv_sb2

        prob = expit(eta)
        res = y[:, None] - prob  # (n_obs, C)
        g_alpha = np.sum(res, axis=0, keepdims=True) - alpha * inv_sa2
        g_beta = x.T @ res - beta * inv_sb2
        grad = np.vstack([g_alpha, g_beta])
        return lp + ll, grad

    q = 0.5 * rng.normal(size=(dim, n_chains))
    logp, grad = logp_and_grad(q)

    inv_diag = np.ones(dim, dtype=np.float64)
    sqrt_m_diag = np.ones(dim, dtype=np.float64)

    eps = 0.05
    mu_da = math.log(10.0 * eps)
    log_eps_bar = math.log(eps)
    h_bar = 0.0
    da_iter = 0
    target_accept = 0.651

    log_traj = math.log(0.5)
    log_traj_ema = log_traj
    adam_m = 0.0
    adam_v = 0.0
    adam_step = 0
    chees_lr = 0.05

    draws = np.empty((n_samples, dim, n_chains), dtype=np.float64)
    accept_sum = 0.0
    total_iters = n_warmup + n_samples
    metric_start = max(5, n_warmup // 8)
    metric_end = (3 * n_warmup) // 5

    for it in range(total_iters):
        cur_traj = math.exp(log_traj) if it < n_warmup else math.exp(log_traj_ema)
        cur_eps = eps if it < n_warmup else math.exp(log_eps_bar)
        t_k = halton_1d(it, 2) * cur_traj
        n_leapfrog = max(1, min(128, round(t_k / cur_eps)))

        p0 = rng.normal(size=(dim, n_chains)) * sqrt_m_diag[:, None]
        k0 = 0.5 * np.sum((p0 ** 2) * inv_diag[:, None], axis=0)
        h0 = -logp + k0

        q_prop = q.copy()
        g_prop = grad.copy()
        p_prop = p0 + 0.5 * cur_eps * g_prop
        lp_prop = logp.copy()

        for step in range(n_leapfrog):
            q_prop = q_prop + cur_eps * (inv_diag[:, None] * p_prop)
            lp_prop, g_prop = logp_and_grad(q_prop)
            if step + 1 < n_leapfrog:
                p_prop = p_prop + cur_eps * g_prop
            else:
                p_prop = p_prop + 0.5 * cur_eps * g_prop

        k1 = 0.5 * np.sum((p_prop ** 2) * inv_diag[:, None], axis=0)
        h1 = -lp_prop + k1
        dh = h1 - h0
        finite = np.isfinite(dh) & (dh <= 1000.0)
        log_a = np.where(finite, np.minimum(0.0, h0 - h1), -20.0)
        accept_prob = np.where(finite, np.exp(log_a), 0.0)

        if it < n_warmup:
            inv_a = np.exp(-np.maximum(log_a, -20.0))
            harm_accept = n_chains / float(np.sum(inv_a))
            da_iter += 1
            eta_da = 1.0 / (da_iter + 10.0)
            h_bar = (1.0 - eta_da) * h_bar + eta_da * (target_accept - harm_accept)
            log_eps = mu_da - (math.sqrt(da_iter) / 0.05) * h_bar
            w_da = da_iter ** (-0.75)
            log_eps_bar = w_da * log_eps + (1.0 - w_da) * log_eps_bar
            eps = math.exp(min(max(log_eps, -14.0), 4.0))

            if it >= metric_start:
                dq0 = q - np.mean(q, axis=1, keepdims=True)
                dq1 = q_prop - np.mean(q_prop, axis=1, keepdims=True)
                m_diag = (1.0 / inv_diag)[:, None]
                r2_0 = np.sum((dq0 ** 2) * m_diag, axis=0)
                r2_1 = np.sum((dq1 ** 2) * m_diag, axis=0)
                q_dot_p = np.sum(dq1 * p_prop, axis=0)
                w_sum = float(np.sum(accept_prob))
                if w_sum > 1e-12:
                    g_c = accept_prob * (r2_1 - r2_0) * q_dot_p * t_k
                    grad_lt = min(max(float(np.sum(g_c)) / w_sum, -1e4), 1e4)
                    adam_step += 1
                    adam_m = 0.9 * adam_m + 0.1 * grad_lt
                    adam_v = 0.999 * adam_v + 0.001 * (grad_lt ** 2)
                    m_hat = adam_m / (1.0 - 0.9 ** adam_step)
                    v_hat = adam_v / (1.0 - 0.999 ** adam_step)
                    log_traj = min(max(log_traj + chees_lr * m_hat / (math.sqrt(v_hat) + 1e-8), -3.0), 4.5)
                    log_traj_ema = 0.85 * log_traj_ema + 0.15 * log_traj

        u = rng.uniform(size=n_chains)
        acc = finite & (u < accept_prob)
        q[:, acc] = q_prop[:, acc]
        grad[:, acc] = g_prop[:, acc]
        logp[acc] = lp_prop[acc]

        if it >= n_warmup:
            accept_sum += float(np.sum(accept_prob))
            draws[it - n_warmup] = q
        elif metric_start <= it <= metric_end and (it == metric_end or (it - metric_start) % 20 == 0):
            var = np.var(q, axis=1, ddof=1)
            scale = n_chains / (n_chains + 5.0)
            floor = 1e-3 * (5.0 / (n_chains + 5.0))
            inv_diag = np.clip(scale * var + floor, 1e-8, 1e8)
            sqrt_m_diag = 1.0 / np.sqrt(inv_diag)
            mu_da = math.log(10.0 * eps)
            log_eps_bar = math.log(eps)
            h_bar = 0.0
            da_iter = 0

    return {
        "beta0_mean": float(np.mean(draws[:, 0, :])),
        "mean_accept": accept_sum / float(n_chains * n_samples),
    }


def run_python_smc_conjugate(
    mu0: float,
    sigma0: float,
    sigma_obs: float,
    y: np.ndarray,
    n_particles: int = 16384,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    theta = mu0 + sigma0 * rng.normal(size=n_particles)
    inv_s02 = 1.0 / (sigma0 * sigma0)
    inv_so2 = 1.0 / (sigma_obs * sigma_obs)
    c_lik = -len(y) * (0.5 * math.log(2.0 * math.pi) + math.log(sigma_obs))
    sum_y = float(np.sum(y))
    sum_y2 = float(np.sum(y * y))
    n_obs = float(len(y))

    def eval_ll(th: np.ndarray) -> np.ndarray:
        return c_lik - 0.5 * inv_so2 * (sum_y2 - 2.0 * sum_y * th + n_obs * th * th)

    def eval_grad(th: np.ndarray, phi_val: float) -> np.ndarray:
        return -(th - mu0) * inv_s02 + phi_val * inv_so2 * (sum_y - n_obs * th)

    ll = eval_ll(theta)
    lp = -0.5 * ((theta - mu0) ** 2) * inv_s02 - 0.5 * math.log(2.0 * math.pi) - math.log(sigma0)
    log_w = np.zeros(n_particles, dtype=np.float64)
    phi = 0.0
    log_z = 0.0
    target_ess = 0.5 * n_particles
    hmc_eps = 0.15

    for _ in range(200):
        if phi >= 1.0:
            break
        log_z_prev = float(np.max(log_w)) + math.log(float(np.sum(np.exp(log_w - np.max(log_w)))))

        def ess_at(
            p_cand: float,
            lw_base: np.ndarray = log_w - log_z_prev,
            phi_cur: float = phi,
            ll_vec: np.ndarray = ll,
        ) -> tuple[np.ndarray, float, float]:
            lw = lw_base + (p_cand - phi_cur) * ll_vec
            m = float(np.max(lw))
            inc = m + math.log(float(np.sum(np.exp(lw - m))))
            w = np.exp(lw - inc)
            ess = 1.0 / float(np.sum(w * w))
            return w, ess, inc

        w_full, ess_full, inc_full = ess_at(1.0)
        if ess_full >= target_ess or (1.0 - phi) < 1e-8:
            phi_next, w, lzi = 1.0, w_full, inc_full
        else:
            lo, hi = phi, 1.0
            for _b in range(45):
                mid = 0.5 * (lo + hi)
                _, ess_mid, _ = ess_at(mid)
                if ess_mid >= target_ess:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1e-10:
                    break
            phi_next = min(1.0, max(phi + 1e-7, lo))
            w, _, lzi = ess_at(phi_next)

        phi = phi_next
        log_z += lzi
        mean_w = float(np.sum(w * theta))
        var_w = max(float(np.sum(w * (theta - mean_w) ** 2)) + 1e-6, 1e-6)

        # Systematic resampling
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        cdf[-1] = 1.0
        u0 = rng.uniform() / n_particles
        targets = u0 + np.arange(n_particles) / n_particles
        idx = np.searchsorted(cdf, targets)
        theta = theta[idx]
        ll = ll[idx]
        lp = lp[idx]
        log_w.fill(0.0)

        # 2 HMC mutation steps x 5 leapfrogs
        acc_cnt = 0
        for _step in range(2):
            p_mom = rng.normal(size=n_particles) / math.sqrt(var_w)
            cur_t = lp + phi * ll
            h0 = -cur_t + 0.5 * var_w * p_mom * p_mom
            th_p = theta.copy()
            g_p = eval_grad(th_p, phi)
            pm = p_mom + 0.5 * hmc_eps * g_p
            for lf in range(5):
                th_p = th_p + hmc_eps * var_w * pm
                g_p = eval_grad(th_p, phi)
                pm = pm + (hmc_eps if lf < 4 else 0.5 * hmc_eps) * g_p
            ll_p = eval_ll(th_p)
            lp_p = -0.5 * ((th_p - mu0) ** 2) * inv_s02 - 0.5 * math.log(2.0 * math.pi) - math.log(sigma0)
            h1 = -(lp_p + phi * ll_p) + 0.5 * var_w * pm * pm
            accept = np.log(rng.uniform(size=n_particles)) < np.minimum(0.0, h0 - h1)
            theta[accept] = th_p[accept]
            ll[accept] = ll_p[accept]
            lp[accept] = lp_p[accept]
            acc_cnt += int(np.sum(accept))

        acc_rate = acc_cnt / (2.0 * n_particles)
        hmc_eps = min(max(hmc_eps * (0.9 + 0.2 * math.exp(12 * (acc_rate - 0.7)) / (1 + math.exp(12 * (acc_rate - 0.7)))), 1e-5), 2.0)

    return {
        "smc_log_z": float(log_z),
        "smc_mean": float(np.mean(theta)),
    }


def main() -> None:
    wl = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    x = np.array(wl["likelihood"]["x"], dtype=np.float64)
    y = np.array(wl["likelihood"]["y"], dtype=np.float64)

    t0 = time.perf_counter()
    chees_res = run_python_chees_logistic(x, y, n_chains=1024, n_warmup=120, n_samples=80, seed=42)
    chees_ms = (time.perf_counter() - t0) * 1000.0

    c_info = wl["conjugate_smc"]
    t1 = time.perf_counter()
    smc_res = run_python_smc_conjugate(
        c_info["mu0"],
        c_info["sigma0"],
        c_info["sigma_obs"],
        np.array(c_info["y"], dtype=np.float64),
        n_particles=16384,
        seed=42,
    )
    smc_ms = (time.perf_counter() - t1) * 1000.0

    out = {
        "chees_ms": chees_ms,
        "chees_beta0_mean": chees_res["beta0_mean"],
        "chees_mean_accept": chees_res["mean_accept"],
        "smc_ms": smc_ms,
        "smc_log_z": smc_res["smc_log_z"],
        "smc_mean": smc_res["smc_mean"],
        "total_ms": chees_ms + smc_ms,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
