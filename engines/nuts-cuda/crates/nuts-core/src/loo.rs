//! PSIS-LOO cross-validation and Generalized Pareto tail smoothing (Vehtari, Gelman & Gabry 2017).

use crate::error::{NutsError, Result};
use crate::math::log_sum_exp;

/// Result of Pareto-Smoothed Importance Sampling on a single vector of log weights.
#[derive(Debug, Clone)]
pub struct PsisWeights {
    /// Normalized smoothed log importance weights (summing in probability space to 1.0).
    pub log_weights: Vec<f64>,
    /// Estimated Pareto tail shape `k_hat` (`<= 0.5` good, `(0.5, 0.7]` ok, `> 0.7` unreliable).
    pub pareto_k: f64,
}

/// Pareto-k diagnostic bucket counts across observations.
#[derive(Debug, Clone, Default)]
pub struct ParetoKCounts {
    /// `k <= 0.5` (good)
    pub good: usize,
    /// `0.5 < k <= 0.7` (ok)
    pub ok: usize,
    /// `0.7 < k <= 1.0` (bad)
    pub bad: usize,
    /// `k > 1.0` (very bad)
    pub very_bad: usize,
}

/// Complete PSIS-LOO cross-validation summary (Vehtari et al. 2017).
#[derive(Debug, Clone)]
pub struct PsisLooResult {
    /// Pointwise expected log pointwise predictive density `elpd_loo_i`.
    pub pointwise_elpd: Vec<f64>,
    /// Pointwise effective number of parameters `p_loo_i = lppd_i - elpd_loo_i`.
    pub pointwise_p_loo: Vec<f64>,
    /// Pointwise Pareto `k_hat` diagnostics.
    pub pareto_k: Vec<f64>,
    /// Total expected log pointwise predictive density `sum_i elpd_loo_i`.
    pub elpd_loo: f64,
    /// Standard error `sqrt(N * var(elpd_loo_i))`.
    pub se_elpd_loo: f64,
    /// Total effective number of parameters `sum_i p_loo_i`.
    pub p_loo: f64,
    /// Standard error of `p_loo`.
    pub se_p_loo: f64,
    /// LOO information criterion `-2 * elpd_loo`.
    pub looic: f64,
    /// Standard error of `looic` (`2 * se_elpd_loo`).
    pub se_looic: f64,
    /// Summary counts of Pareto-k diagnostic categories.
    pub pareto_k_counts: ParetoKCounts,
}

/// Fits a Generalized Pareto Distribution (`k`, `sigma`) to sorted positive excesses `x`
/// using Zhang & Stephens (2009) empirical Bayes with Vehtari et al. (2017) small-sample shrinkage.
pub fn gpdfit_zhang_stephens(x_sorted: &[f64]) -> (f64, f64) {
    let n = x_sorted.len();
    if n < 5 {
        return (0.0, 1.0);
    }
    let x_max = x_sorted[n - 1];
    if !x_max.is_finite() || x_max <= 1e-15 {
        return (0.0, 1e-15);
    }
    let x25 = x_sorted[(n / 4).min(n - 1)].max(1e-15);

    let m = 30usize + ((n as f64).sqrt().floor() as usize);
    let mut b_grid = Vec::with_capacity(m);
    let mut l_grid = Vec::with_capacity(m);

    for j in 1..=m {
        let ratio = (m as f64) / ((j as f64) - 0.5);
        let b = (1.0 / x_max) + (1.0 - ratio.sqrt()) / (3.0 * x25);
        if !b.is_finite() || b * x_max >= 1.0 - 1e-12 {
            continue;
        }
        let mut sum_log = 0.0;
        let mut valid = true;
        for &xi in x_sorted {
            let term = 1.0 - b * xi;
            if term <= 0.0 || !term.is_finite() {
                valid = false;
                break;
            }
            sum_log += (-b * xi).ln_1p();
        }
        if !valid {
            continue;
        }
        let k_b = sum_log / (n as f64);
        let ll = if b.abs() < 1e-12 || k_b.abs() < 1e-12 {
            let mean_x: f64 = x_sorted.iter().sum::<f64>() / (n as f64);
            (n as f64) * (-mean_x.max(1e-15).ln() - 1.0)
        } else {
            let ratio_bk = -b / k_b;
            if ratio_bk <= 0.0 || !ratio_bk.is_finite() {
                continue;
            }
            (n as f64) * (ratio_bk.ln() - k_b - 1.0)
        };
        if ll.is_finite() {
            b_grid.push(b);
            l_grid.push(ll);
        }
    }

    if b_grid.is_empty() {
        return (0.0, x_sorted.iter().sum::<f64>() / (n as f64));
    }

    let lse = log_sum_exp(&l_grid);
    let mut b_hat = 0.0;
    for (&b, &ll) in b_grid.iter().zip(l_grid.iter()) {
        b_hat += b * (ll - lse).exp();
    }

    let mut k_hat = 0.0;
    for &xi in x_sorted {
        k_hat += (-b_hat * xi).ln_1p();
    }
    k_hat /= n as f64;

    let sigma_hat = if b_hat.abs() < 1e-12 || k_hat.abs() < 1e-12 {
        x_sorted.iter().sum::<f64>() / (n as f64)
    } else {
        (-k_hat / b_hat).max(1e-15)
    };

    // Empirical Bayes shrinkage toward k = 0.5 with prior weight 10 (Vehtari et al. 2017)
    let k_shrunk = ((n as f64) * k_hat + 10.0 * 0.5) / ((n as f64) + 10.0);
    (k_shrunk, sigma_hat)
}

/// Applies Pareto-Smoothed Importance Sampling (PSIS) to unnormalized log importance weights `log_w`.
pub fn psis_smooth_log_weights(log_w: &[f64]) -> Result<PsisWeights> {
    let s = log_w.len();
    if s == 0 {
        return Err(NutsError::InvalidInput(
            "cannot run PSIS on empty log weights".to_string(),
        ));
    }
    if log_w.iter().any(|v| !v.is_finite()) {
        return Err(NutsError::NumericalError(
            "non-finite log importance weight in PSIS".to_string(),
        ));
    }

    let max_lw = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lw: Vec<f64> = log_w.iter().map(|&v| v - max_lw).collect();

    if s < 25 {
        let lse = log_sum_exp(&lw);
        for v in &mut lw {
            *v -= lse;
        }
        return Ok(PsisWeights {
            log_weights: lw,
            pareto_k: f64::INFINITY,
        });
    }

    let mut indexed: Vec<(usize, f64)> = lw.iter().copied().enumerate().collect();
    let m_tail = (s / 5).min((3.0 * (s as f64).sqrt()) as usize);
    let cmp = |a: &(usize, f64), b: &(usize, f64)| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0));
    let (_, cut, tail) = indexed.select_nth_unstable_by(s - m_tail - 1, cmp);
    let cutoff_log = cut.1;
    tail.sort_unstable_by(cmp);
    let u = cutoff_log.exp();

    let excesses: Vec<f64> = indexed[s - m_tail..]
        .iter()
        .map(|&(_, v)| v.exp() * -(cutoff_log - v).exp_m1())
        .collect();

    let pareto_k = if excesses[m_tail - 1] == excesses[0] {
        f64::INFINITY
    } else {
        let (k_hat, sigma_hat) = gpdfit_zhang_stephens(&excesses);
        // Replace tail log weights with GPD quantiles
        for (j, &(orig_idx, _)) in indexed[s - m_tail..].iter().enumerate() {
            let p = ((j as f64) + 0.5) / (m_tail as f64);
            let q = if k_hat.abs() < 1e-8 {
                u - sigma_hat * (-p).ln_1p()
            } else {
                u + (sigma_hat / k_hat) * (-k_hat * (-p).ln_1p()).exp_m1()
            };
            lw[orig_idx] = q.max(1e-300).ln();
        }
        k_hat
    };

    // Cap smoothed weights at the largest raw weight in shifted log space.
    for v in &mut lw {
        *v = v.min(0.0);
    }

    let lse = log_sum_exp(&lw);
    for v in &mut lw {
        *v -= lse;
    }

    Ok(PsisWeights {
        log_weights: lw,
        pareto_k,
    })
}

/// Computes PSIS-LOO from a matrix of pointwise log-likelihoods `log_lik[draw_s][obs_i]`.
pub fn psis_loo(log_lik: &[Vec<f64>]) -> Result<PsisLooResult> {
    let s = log_lik.len();
    if s < 2 {
        return Err(NutsError::InvalidInput(
            "PSIS-LOO requires at least 2 posterior draws".to_string(),
        ));
    }
    let n = log_lik[0].len();
    if n == 0 {
        return Err(NutsError::InvalidInput(
            "PSIS-LOO requires at least 1 observation".to_string(),
        ));
    }
    for row in log_lik {
        if row.len() != n {
            return Err(NutsError::DimensionMismatch(
                "inconsistent observation count across draws in PSIS-LOO".to_string(),
            ));
        }
    }

    let ln_s = (s as f64).ln();
    let mut pointwise_elpd = Vec::with_capacity(n);
    let mut pointwise_p_loo = Vec::with_capacity(n);
    let mut pareto_k = Vec::with_capacity(n);

    let mut raw_lw = vec![0.0; s];
    let mut ll_i = vec![0.0; s];

    for i in 0..n {
        for (draw, row) in log_lik.iter().enumerate() {
            let v = row[i];
            ll_i[draw] = v;
            raw_lw[draw] = -v;
        }
        let psis = psis_smooth_log_weights(&raw_lw)?;
        // elpd_loo_i = log(sum_s w_s * p(y_i | theta_s)) = log_sum_exp(lw_s + ll_s)
        let prod: Vec<f64> = psis
            .log_weights
            .iter()
            .zip(ll_i.iter())
            .map(|(&lw, &ll)| lw + ll)
            .collect();
        let elpd_i = log_sum_exp(&prod);
        let lppd_i = log_sum_exp(&ll_i) - ln_s;
        let p_loo_i = lppd_i - elpd_i;

        pointwise_elpd.push(elpd_i);
        pointwise_p_loo.push(p_loo_i);
        pareto_k.push(psis.pareto_k);
    }
    Ok(summarize(pointwise_elpd, pointwise_p_loo, pareto_k))
}

pub(crate) fn blocked_loo<M: crate::LogPosterior>(
    model: &M,
    draws: &[Vec<Vec<f64>>],
) -> Result<PsisLooResult> {
    let n = model.num_obs();
    let s = draws.iter().map(Vec::len).sum::<usize>();
    // Limit the log-likelihood matrix to 64 MiB, with at least one column.
    let width = (8 * 1024 * 1024 / s.max(1)).max(1);
    let mut elpd = Vec::with_capacity(n);
    let mut p = Vec::with_capacity(n);
    let mut k = Vec::with_capacity(n);
    for start in (0..n).step_by(width) {
        let range = start..n.min(start + width);
        let block = draws
            .iter()
            .flatten()
            .map(|q| model.log_lik_block(q, range.clone()))
            .collect::<Result<Vec<_>>>()?;
        let part = psis_loo(&block)?;
        elpd.extend(part.pointwise_elpd);
        p.extend(part.pointwise_p_loo);
        k.extend(part.pareto_k);
    }
    Ok(summarize(elpd, p, k))
}

fn summarize(
    pointwise_elpd: Vec<f64>,
    pointwise_p_loo: Vec<f64>,
    pareto_k: Vec<f64>,
) -> PsisLooResult {
    let mut counts = ParetoKCounts::default();
    for &k in &pareto_k {
        if k <= 0.5 {
            counts.good += 1;
        } else if k <= 0.7 {
            counts.ok += 1;
        } else if k <= 1.0 {
            counts.bad += 1;
        } else {
            counts.very_bad += 1;
        }
    }
    let elpd_loo: f64 = pointwise_elpd.iter().sum();
    let p_loo: f64 = pointwise_p_loo.iter().sum();
    let looic = -2.0 * elpd_loo;

    let se_elpd_loo = sample_sum_se(&pointwise_elpd);
    let se_p_loo = sample_sum_se(&pointwise_p_loo);
    let se_looic = 2.0 * se_elpd_loo;

    PsisLooResult {
        pointwise_elpd,
        pointwise_p_loo,
        pareto_k,
        elpd_loo,
        se_elpd_loo,
        p_loo,
        se_p_loo,
        looic,
        se_looic,
        pareto_k_counts: counts,
    }
}

fn sample_sum_se(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n < 2 {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64);
    ((n as f64) * var).sqrt()
}
