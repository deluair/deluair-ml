//! Convergence diagnostics (Vehtari et al. 2021 rank-normalized Split-$\hat{R}$, Bulk-ESS,
//! Tail-ESS, E-BFMI) and predictive model comparison (Vehtari-Gelman-Gabry 2017 PSIS-LOO).

use crate::error::{HmcSmcError, HmcSmcResult};
use crate::math::{log_mean_exp, log_sum_exp, normal_inv_cdf};

/// Per-parameter posterior summary and convergence diagnostics.
#[derive(Debug, Clone)]
pub struct ParamDiag {
    /// Parameter name.
    pub name: String,
    /// Posterior mean.
    pub mean: f64,
    /// Posterior standard deviation.
    pub sd: f64,
    /// 5th percentile.
    pub q05: f64,
    /// Median (50th percentile).
    pub q50: f64,
    /// 95th percentile.
    pub q95: f64,
    /// Monte Carlo standard error of the mean ($\text{sd} / \sqrt{\text{ESS}_{\text{bulk}}}$).
    pub mcse_mean: f64,
    /// Vehtari et al. (2021) rank-normalized Split-$\hat{R}$ ($\max(\hat{R}_{\text{bulk}}, \hat{R}_{\text{tail}})$).
    pub rhat: f64,
    /// Bulk Effective Sample Size (rank-normalized).
    pub ess_bulk: f64,
    /// Tail Effective Sample Size ($\min(\text{ESS}_{5\%}, \text{ESS}_{95\%})$).
    pub ess_tail: f64,
}

/// Complete PSIS-LOO cross-validation diagnostic output.
#[derive(Debug, Clone)]
pub struct PsisLooResult {
    /// Expected log pointwise predictive density ($\sum_i \widehat{\text{elpd}}_{\text{loo},i}$).
    pub elpd_loo: f64,
    /// Standard error of `elpd_loo` ($\sqrt{N \cdot \operatorname{var}(\text{elpd}_i)}$).
    pub se_elpd_loo: f64,
    /// Effective number of parameters ($p_{\text{loo}} = \text{lppd} - \text{elpd}_{\text{loo}}$).
    pub p_loo: f64,
    /// LOO Information Criterion ($\text{LOOIC} = -2 \cdot \text{elpd}_{\text{loo}}$).
    pub looic: f64,
    /// Standard error of `looic` ($2 \cdot \text{se\_elpd\_loo}$).
    pub se_looic: f64,
    /// Pointwise $\widehat{\text{elpd}}_{\text{loo},i}$ values.
    pub pointwise_elpd: Vec<f64>,
    /// Per-observation fitted Pareto shape parameter $\hat{k}_i$.
    pub pareto_k: Vec<f64>,
    /// Count of observations with $\hat{k}_i > 0.7$ (unreliable importance sampling).
    pub n_high_pareto_k: usize,
}

/// Computes empirical quantile (`p in [0, 1]`) from a sorted slice using linear interpolation.
pub fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let q = p.clamp(0.0, 1.0);
    let pos = q * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Computes average ranks (1-based) and returns Blom normal scores $\Phi^{-1}\left(\frac{r_i - 3/8}{S + 1/4}\right)$.
fn rank_normalize(values: &[f64]) -> Vec<f64> {
    let s = values.len();
    if s == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

    let mut ranks = vec![0.0; s];
    let mut i = 0;
    while i < s {
        let mut j = i + 1;
        while j < s && values[order[j]] == values[order[i]] {
            j += 1;
        }
        // 1-based average rank for ties in [i, j)
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }

    let denom = (s as f64) + 0.25;
    let mut z = vec![0.0; s];
    for idx in 0..s {
        let p = ((ranks[idx] - 0.375) / denom).clamp(1e-12, 1.0 - 1e-12);
        z[idx] = normal_inv_cdf(p);
    }
    z
}

/// Computes split-$\hat{R}$ and ESS on a matrix of `m_chains` split chains, each of length `n_draws`.
fn rhat_and_ess_matrix(chains: &[&[f64]]) -> (f64, f64) {
    let m = chains.len();
    if m < 2 {
        return (1.0, 0.0);
    }
    let n = chains[0].len();
    if n < 4 || chains.iter().any(|c| c.len() != n) {
        return (f64::NAN, 0.0);
    }

    let mf = m as f64;
    let nf = n as f64;

    let mut chain_means = vec![0.0; m];
    let mut chain_vars = vec![0.0; m];
    for (c, ch) in chains.iter().enumerate() {
        let mean = ch.iter().sum::<f64>() / nf;
        chain_means[c] = mean;
        let var = ch.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (nf - 1.0);
        chain_vars[c] = var;
    }

    let grand_mean = chain_means.iter().sum::<f64>() / mf;
    let b = (nf / (mf - 1.0))
        * chain_means
            .iter()
            .map(|&cm| (cm - grand_mean) * (cm - grand_mean))
            .sum::<f64>();
    let w = chain_vars.iter().sum::<f64>() / mf;

    if w <= 1e-30 {
        if b <= 1e-30 {
            return (1.0, (m * n) as f64);
        }
        return (f64::INFINITY, 0.0);
    }

    let var_plus = ((nf - 1.0) / nf) * w + b / nf;
    let rhat = (var_plus / w).sqrt();

    // Compute combined autocorrelation via Geyer's Initial Monotone Sequence
    // Compute lags lazily. Well-mixed chains need only a few pairs.
    let rho = |lag: usize| {
        let mut acov = 0.;
        for (ch, &mean) in chains.iter().zip(&chain_means) {
            let mut sum = 0.;
            for (&a, &b) in ch.iter().zip(&ch[lag..]) {
                sum += (a - mean) * (b - mean);
            }
            acov += sum / (nf - 1.);
        }
        1. - (w - acov / mf) / var_plus
    };

    // Geyer's initial positive & monotone sequence over pairs P_k = rho_{2k} + rho_{2k+1}
    let mut p_prev = f64::INFINITY;
    let mut sum_pairs = 0.0;
    let mut k = 0;
    while 2 * k + 1 < n {
        let pair = rho(2 * k) + rho(2 * k + 1);
        if pair <= 0.0 {
            break;
        }
        let mono_pair = pair.min(p_prev);
        sum_pairs += mono_pair;
        p_prev = mono_pair;
        k += 1;
    }

    let total_draws = (m * n) as f64;
    let min_tau = 1.0 / total_draws.log10().max(1.0);
    let tau = (-1.0 + 2.0 * sum_pairs).max(min_tau);
    let ess = (total_draws / tau).min(total_draws * total_draws.log10().max(1.0));
    (rhat, ess)
}

/// Computes Vehtari et al. (2021) rank-normalized Split-$\hat{R}$, Bulk-ESS, Tail-ESS, and quantiles
/// for a single parameter across `chains` (`[n_chains][n_draws]`, requiring `n_draws >= 8`).
pub fn summarize_parameter(name: impl Into<String>, chains: &[&[f64]]) -> HmcSmcResult<ParamDiag> {
    let param_name = name.into();
    if chains.is_empty() || chains[0].len() < 8 {
        return Err(HmcSmcError::InvalidInput(
            "summarize_parameter requires >= 1 chain with >= 8 draws".to_string(),
        ));
    }
    let n_draws = chains[0].len();
    if chains.iter().any(|c| c.len() != n_draws) {
        return Err(HmcSmcError::DimensionMismatch(
            "all chains must have equal draw count".to_string(),
        ));
    }

    let mut all_draws = Vec::with_capacity(chains.len() * n_draws);
    for ch in chains {
        all_draws.extend_from_slice(ch);
    }
    if all_draws.iter().any(|v| !v.is_finite()) || all_draws.iter().all(|&v| v == all_draws[0]) {
        return Err(HmcSmcError::NumericalFailure(
            "nonfinite or constant draws: convergence undefined".into(),
        ));
    }
    let total = all_draws.len() as f64;
    let mean = all_draws.iter().sum::<f64>() / total;
    let var = all_draws
        .iter()
        .map(|&x| (x - mean) * (x - mean))
        .sum::<f64>()
        / (total - 1.0).max(1.0);
    let sd = var.sqrt();

    let mut sorted = all_draws.clone();
    sorted.sort_by(f64::total_cmp);
    let q05 = quantile_sorted(&sorted, 0.05);
    let q50 = quantile_sorted(&sorted, 0.50);
    let q95 = quantile_sorted(&sorted, 0.95);

    // Split each chain into two halves of length half_n
    let half_n = n_draws / 2;
    let mut split_raw: Vec<f64> = Vec::with_capacity(chains.len() * 2 * half_n);
    for ch in chains {
        split_raw.extend_from_slice(&ch[0..half_n]);
        split_raw.extend_from_slice(&ch[(n_draws - half_n)..n_draws]);
    }
    let m_split = chains.len() * 2;

    if m_split < 2 {
        return Ok(ParamDiag {
            name: param_name,
            mean,
            sd,
            q05,
            q50,
            q95,
            mcse_mean: sd / total.sqrt(),
            rhat: 1.0,
            ess_bulk: total,
            ess_tail: total,
        });
    }

    // 1. Bulk rank-normalized split-Rhat and Bulk-ESS
    let z_bulk = rank_normalize(&split_raw);
    let bulk_slices: Vec<&[f64]> = (0..m_split)
        .map(|c| &z_bulk[c * half_n..(c + 1) * half_n])
        .collect();
    let (rhat_bulk, ess_bulk) = rhat_and_ess_matrix(&bulk_slices);

    // 2. Folded rank-normalized split-Rhat for tail scale
    let split_med = {
        let mut tmp = split_raw.clone();
        tmp.sort_by(f64::total_cmp);
        quantile_sorted(&tmp, 0.5)
    };
    let folded_raw: Vec<f64> = split_raw.iter().map(|&x| (x - split_med).abs()).collect();
    let z_tail = rank_normalize(&folded_raw);
    let tail_slices: Vec<&[f64]> = (0..m_split)
        .map(|c| &z_tail[c * half_n..(c + 1) * half_n])
        .collect();
    let (rhat_tail, _) = rhat_and_ess_matrix(&tail_slices);

    // 3. Tail-ESS = min(ESS(I(x <= q05)), ESS(I(x <= q95)))
    let mut split_sorted = split_raw.clone();
    split_sorted.sort_by(f64::total_cmp);
    let split_q05 = quantile_sorted(&split_sorted, 0.05);
    let split_q95 = quantile_sorted(&split_sorted, 0.95);
    let ind05: Vec<f64> = split_raw
        .iter()
        .map(|&x| if x <= split_q05 { 1.0 } else { 0.0 })
        .collect();
    let ind95: Vec<f64> = split_raw
        .iter()
        .map(|&x| if x <= split_q95 { 1.0 } else { 0.0 })
        .collect();
    let ind05_slices: Vec<&[f64]> = (0..m_split)
        .map(|c| &ind05[c * half_n..(c + 1) * half_n])
        .collect();
    let ind95_slices: Vec<&[f64]> = (0..m_split)
        .map(|c| &ind95[c * half_n..(c + 1) * half_n])
        .collect();
    let (_, ess_q05) = rhat_and_ess_matrix(&ind05_slices);
    let (_, ess_q95) = rhat_and_ess_matrix(&ind95_slices);
    let ess_tail = ess_q05.min(ess_q95);

    let rhat = rhat_bulk.max(rhat_tail);
    let mcse_mean = if ess_bulk > 0.0 {
        sd / ess_bulk.sqrt()
    } else {
        f64::NAN
    };

    Ok(ParamDiag {
        name: param_name,
        mean,
        sd,
        q05,
        q50,
        q95,
        mcse_mean,
        rhat,
        ess_bulk,
        ess_tail,
    })
}

/// Computes Energy Bayesian Fraction of Missing Information (E-BFMI) for a chain of energies.
pub fn e_bfmi(energies: &[f64]) -> f64 {
    if energies.len() < 2 {
        return f64::NAN;
    }
    let n = energies.len() as f64;
    let mean = energies.iter().sum::<f64>() / n;
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 1e-30 {
        return f64::NAN;
    }
    let mut num = 0.0;
    for t in 1..energies.len() {
        let d = energies[t] - energies[t - 1];
        num += d * d;
    }
    num / denom
}

/// Fits Generalized Pareto Distribution `(k, sigma)` to sorted positive tail excesses `z_sorted`
/// using Zhang & Stephens (2009) empirical Bayes profile likelihood (Vehtari et al. 2017 `gpdfitnew`),
/// returning `(k_raw, sigma)` before optional weakly-informative shrinkage.
pub fn fit_gpd_zhang_stephens_raw(z_sorted: &[f64]) -> (f64, f64) {
    let n = z_sorted.len();
    if n < 5 {
        return (0.0, 1.0);
    }
    let nf = n as f64;
    let m = 30 + (nf.sqrt().floor() as usize);
    let z_max = z_sorted[n - 1];
    if z_max <= 1e-15 {
        return (0.0, 1e-15);
    }
    let q_idx = ((0.25 * nf + 0.5).floor() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let x_q25 = z_sorted[q_idx].max(1e-15);
    let z_mean = z_sorted.iter().sum::<f64>() / nf;

    let mut b_grid = Vec::with_capacity(m);
    let mut l_vals = Vec::with_capacity(m);
    let inv_max = 1.0 / z_max;
    for j in 1..=m {
        let p = (j as f64 - 0.5) / (m as f64);
        // Zhang & Stephens (2009): 1 - p^(-0.5) < 0, so b < 1/z_max covers both xi < 0 and xi > 0
        let b = inv_max + (1.0 - p.powf(-0.5)) / (3.0 * x_q25);
        if b.abs() < 1e-15 {
            b_grid.push(0.0);
            l_vals.push(nf * (-z_mean.max(1e-15).ln() - 1.0));
            continue;
        }
        let mut valid = true;
        let mut sum_log = 0.0;
        for &zi in z_sorted {
            let arg = 1.0 - b * zi;
            if arg <= 0.0 {
                valid = false;
                break;
            }
            sum_log += (-b * zi).ln_1p();
        }
        if !valid {
            continue;
        }
        let k_b = sum_log / nf;
        let sigma_b = -k_b / b;
        if sigma_b <= 0.0 || !sigma_b.is_finite() {
            continue;
        }
        let log_lik = nf * (-sigma_b.ln() - k_b - 1.0);
        b_grid.push(b);
        l_vals.push(log_lik);
    }

    if b_grid.is_empty() {
        return (0.5, z_mean.max(1e-6));
    }

    let l_max = l_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut w_sum = 0.0;
    let mut b_est = 0.0;
    for (b, lv) in b_grid.iter().zip(l_vals.iter()) {
        let w = (lv - l_max).exp();
        w_sum += w;
        b_est += w * b;
    }
    b_est /= w_sum.max(1e-30);

    if b_est.abs() < 1e-15 {
        return (0.0, z_mean.max(1e-12));
    }
    let mut sum_log = 0.0;
    for &zi in z_sorted {
        let prod = b_est * zi;
        sum_log += if prod >= 1.0 {
            1e-15_f64.ln()
        } else {
            (-prod).ln_1p()
        };
    }
    let k_hat = sum_log / nf;
    let sigma_hat = (-k_hat / b_est).max(1e-12);
    (k_hat, sigma_hat)
}

fn fit_gpd_zhang_stephens(z_sorted: &[f64]) -> (f64, f64) {
    let nf = z_sorted.len() as f64;
    let (mut k_hat, sigma_hat) = fit_gpd_zhang_stephens_raw(z_sorted);
    // Weakly informative shrinkage toward 0.5 as in Vehtari et al. (2017) / loo package
    k_hat = (nf * k_hat + 10.0 * 0.5) / (nf + 10.0);
    (k_hat, sigma_hat)
}

/// Applies Pareto-Smoothed Importance Sampling (PSIS) to raw log importance weights `log_r`,
/// returning `(smoothed_log_weights, pareto_k)`.
pub(crate) fn psis_smooth_log_weights(log_r: &[f64]) -> (Vec<f64>, f64) {
    let s = log_r.len();
    let max_lw = log_r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lw: Vec<f64> = log_r.iter().map(|&v| v - max_lw).collect();
    if s < 20 {
        return (lw, 0.0);
    }

    let m_tail = (s / 5)
        .min((3.0 * (s as f64).sqrt()).floor() as usize)
        .max(5);
    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| lw[a].total_cmp(&lw[b]));

    let cutoff_idx = s - m_tail;
    let u = if cutoff_idx > 0 {
        0.5 * (lw[order[cutoff_idx - 1]] + lw[order[cutoff_idx]])
    } else {
        lw[order[0]]
    };

    let u_exp = u.exp();
    let mut z_sorted = Vec::with_capacity(m_tail);
    for &idx in &order[cutoff_idx..] {
        z_sorted.push((lw[idx].exp() - u_exp).max(0.0));
    }

    let k_hat = if z_sorted.iter().all(|&z| z <= 1e-15) {
        0.0
    } else {
        let (k_est, sigma_est) = fit_gpd_zhang_stephens(&z_sorted);
        for (j, &idx) in order[cutoff_idx..].iter().enumerate() {
            let p = ((j as f64) + 0.5) / (m_tail as f64);
            let q_gpd = if k_est.abs() < 1e-6 {
                -sigma_est * (1.0 - p).ln()
            } else {
                (sigma_est / k_est) * ((1.0 - p).powf(-k_est) - 1.0)
            };
            lw[idx] = (u_exp + q_gpd).max(1e-300).ln();
        }
        k_est
    };

    // Truncate/Winsorize smoothed weights at S^(3/4) * w_bar (Vehtari et al. 2017)
    let log_w_bar = log_mean_exp(&lw);
    let log_cap = 0.75 * (s as f64).ln() + log_w_bar;
    for v in &mut lw {
        if *v > log_cap {
            *v = log_cap;
        }
    }
    (lw, k_hat)
}

/// Computes Vehtari-Gelman-Gabry (2017) PSIS-LOO diagnostics given a pointwise log-likelihood matrix
/// `log_lik` of shape `n_draws x n_obs` (row-major: `log_lik[draw * n_obs + obs]`).
pub fn psis_loo(log_lik: &[f64], n_draws: usize, n_obs: usize) -> HmcSmcResult<PsisLooResult> {
    if n_draws < 25 || n_obs == 0 || n_draws.checked_mul(n_obs) != Some(log_lik.len()) {
        return Err(HmcSmcError::InvalidInput(
            "psis_loo requires n_draws >= 25, n_obs > 0, and log_lik.len() == n_draws * n_obs"
                .to_string(),
        ));
    }

    let s = n_draws;
    let mut pointwise_elpd = Vec::with_capacity(n_obs);
    let mut pareto_k = Vec::with_capacity(n_obs);
    let mut p_loo_sum = 0.0;
    let mut n_high_k = 0usize;

    let mut col = vec![0.0; s];
    let mut lw_raw = vec![0.0; s];
    for i in 0..n_obs {
        for draw in 0..s {
            let v = log_lik[draw * n_obs + i];
            if !v.is_finite() {
                return Err(HmcSmcError::NumericalFailure(format!(
                    "non-finite log_lik at draw {draw}, obs {i}"
                )));
            }
            col[draw] = v;
            lw_raw[draw] = -v;
        }

        let (lw_final, k_hat) = psis_smooth_log_weights(&lw_raw);

        // elpd_loo_i = log(sum_s w_s * exp(ll_s)) - log(sum_s w_s)
        let mut num_terms = Vec::with_capacity(s);
        for draw in 0..s {
            num_terms.push(lw_final[draw] + col[draw]);
        }
        let elpd_i = log_sum_exp(&num_terms) - log_sum_exp(&lw_final);
        let lppd_i = log_mean_exp(&col);
        p_loo_sum += lppd_i - elpd_i;

        pointwise_elpd.push(elpd_i);
        pareto_k.push(k_hat);
        if k_hat > 0.7 {
            n_high_k += 1;
        }
    }

    Ok(loo_summary(pointwise_elpd, pareto_k, p_loo_sum, n_high_k))
}

/// Evaluate PSIS in bounded observation blocks, without a full draws by observations matrix.
pub fn model_loo(model: &dyn crate::ProbModel, draws: &[&[f64]]) -> HmcSmcResult<PsisLooResult> {
    let n = model.n_obs();
    let s = draws.len();
    if n == 0 || s < 25 {
        return Err(HmcSmcError::InvalidInput(
            "LOO requires observations and at least 25 draws".into(),
        ));
    }
    let block = (1_048_576 / s).max(1).min(n);
    let mut scratch = vec![0.; block * s];
    let mut elpd = Vec::with_capacity(n);
    let mut k = Vec::with_capacity(n);
    let mut p = 0.;
    let mut high = 0;
    for start in (0..n).step_by(block) {
        let width = block.min(n - start);
        let buf = &mut scratch[..width * s];
        for (row, q) in buf.chunks_exact_mut(width).zip(draws) {
            model.log_lik_block(q, start, row)?;
        }
        let res = psis_loo(buf, s, width)?;
        elpd.extend(res.pointwise_elpd);
        k.extend(res.pareto_k);
        p += res.p_loo;
        high += res.n_high_pareto_k;
    }
    Ok(loo_summary(elpd, k, p, high))
}
fn loo_summary(
    pointwise_elpd: Vec<f64>,
    pareto_k: Vec<f64>,
    p_loo_sum: f64,
    n_high_k: usize,
) -> PsisLooResult {
    let n_f = pointwise_elpd.len() as f64;
    let elpd_loo: f64 = pointwise_elpd.iter().sum();
    let mean_elpd = elpd_loo / n_f;
    let var_elpd = pointwise_elpd
        .iter()
        .map(|&e| (e - mean_elpd) * (e - mean_elpd))
        .sum::<f64>()
        / (n_f - 1.0).max(1.0);
    let se_elpd_loo = (n_f * var_elpd).sqrt();
    let looic = -2.0 * elpd_loo;
    let se_looic = 2.0 * se_elpd_loo;

    PsisLooResult {
        elpd_loo,
        se_elpd_loo,
        p_loo: p_loo_sum,
        looic,
        se_looic,
        pointwise_elpd,
        pareto_k,
        n_high_pareto_k: n_high_k,
    }
}
