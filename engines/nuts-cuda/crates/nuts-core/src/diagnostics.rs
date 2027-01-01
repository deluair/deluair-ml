//! Vehtari et al. (2021) rank-normalized split-Rhat, bulk-ESS, tail-ESS, MCSE, and E-BFMI diagnostics.

use crate::error::{NutsError, Result};
use crate::math::normal_inv_cdf;

/// Summary convergence diagnostics for a single parameter across chains.
#[derive(Debug, Clone)]
pub struct ParamDiagnostics {
    /// Parameter name.
    pub name: String,
    /// Posterior mean.
    pub mean: f64,
    /// Posterior standard deviation.
    pub sd: f64,
    /// Posterior 5% quantile.
    pub q05: f64,
    /// Posterior median (50% quantile).
    pub q50: f64,
    /// Posterior 95% quantile.
    pub q95: f64,
    /// Vehtari et al. (2021) rank-normalized folded split-Rhat (`< 1.01` ideal).
    pub split_rhat: f64,
    /// Rank-normalized Bulk Effective Sample Size.
    pub bulk_ess: f64,
    /// Tail Effective Sample Size (`min(ESS_q05, ESS_q95)`).
    pub tail_ess: f64,
    /// Monte Carlo Standard Error (`sd / sqrt(raw_split_ess)`).
    pub mcse: f64,
}

/// Computes rank-normalized values using average ranks and Blom normal scores.
pub fn rank_normalize(values: &[f64]) -> Vec<f64> {
    let s = values.len();
    if s == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

    let mut z = vec![0.0; s];
    let denom = (s as f64) + 0.25;
    let mut i = 0;
    while i < s {
        let mut j = i + 1;
        while j < s && values[order[j]] == values[order[i]] {
            j += 1;
        }
        // Average 1-based rank across [i, j)
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        let p = ((avg_rank - 0.375) / denom).clamp(1e-12, 1.0 - 1e-12);
        let score = normal_inv_cdf(p);
        for &idx in &order[i..j] {
            z[idx] = score;
        }
        i = j;
    }
    z
}

/// Computes quantile of a slice via linear interpolation (type 7).
pub fn quantile(values: &[f64], prob: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let h = prob.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Computes classical split-Rhat and Geyer ESS on `chains` (each slice is one chain of equal length).
fn rhat_and_ess_on_split(split_chains: &[Vec<f64>]) -> (f64, f64) {
    let m = split_chains.len();
    if m < 2 {
        return (1.0, 0.0);
    }
    let n = split_chains[0].len();
    if n < 2 {
        return (1.0, 0.0);
    }

    let mut chain_means = vec![0.0; m];
    let mut chain_vars = vec![0.0; m];
    for (c, ch) in split_chains.iter().enumerate() {
        let mean = ch.iter().sum::<f64>() / (n as f64);
        chain_means[c] = mean;
        let var = ch.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / ((n - 1) as f64);
        chain_vars[c] = var;
    }

    let grand_mean = chain_means.iter().sum::<f64>() / (m as f64);
    let b_var = (n as f64)
        * chain_means
            .iter()
            .map(|&cm| (cm - grand_mean) * (cm - grand_mean))
            .sum::<f64>()
        / ((m - 1) as f64);
    let w_var = chain_vars.iter().sum::<f64>() / (m as f64);

    if w_var == 0.0 && b_var == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if w_var == 0.0 {
        return (f64::INFINITY, 0.0);
    }

    let var_plus = (((n - 1) as f64) * w_var + b_var) / (n as f64);
    let rhat = (var_plus / w_var).sqrt();

    // Compute per-chain autocovariances via FFT, scaled so acov_m[0] = s_m^2
    let mut acov_mean = vec![0.0; n];
    for (c, ch) in split_chains.iter().enumerate() {
        let ac = autocovariance_fft(ch, chain_means[c]);
        let scale = if ac[0] > 0.0 {
            chain_vars[c] / ac[0]
        } else {
            0.0
        };
        for t in 0..n {
            acov_mean[t] += ac[t] * scale;
        }
    }
    for v in &mut acov_mean {
        *v /= m as f64;
    }

    let mut rho = vec![0.0; n];
    for t in 0..n {
        rho[t] = 1.0 - (w_var - acov_mean[t]) / var_plus;
    }

    // Geyer's initial positive sequence with monotone enforcement
    let mut p_hats = Vec::new();
    let mut k = 0usize;
    while 2 * k + 1 < n {
        let p_k = rho[2 * k] + rho[2 * k + 1];
        if k > 0 && p_k < 0.0 {
            break;
        }
        if let Some(&prev) = p_hats.last() {
            p_hats.push(p_k.min(prev));
        } else {
            p_hats.push(p_k);
        }
        k += 1;
    }

    let sum_p: f64 = p_hats.iter().sum();
    let s_total = (m * n) as f64;
    let tau_min = 1.0 / s_total.log10().max(1.0);
    let tau_hat = (-1.0 + 2.0 * sum_p).max(tau_min);
    let ess = (s_total / tau_hat).min(s_total * s_total.log10().max(1.0));
    (rhat, ess)
}

/// Computes biased autocovariance of `x` (with known mean) in `O(n log n)` using radix-2 FFT.
fn autocovariance_fft(x: &[f64], mean: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let m = (2 * n).next_power_of_two();
    let mut re = vec![0.0; m];
    let mut im = vec![0.0; m];
    for i in 0..n {
        re[i] = x[i] - mean;
    }
    fft_in_place(&mut re, &mut im, false);
    for i in 0..m {
        let p = re[i] * re[i] + im[i] * im[i];
        re[i] = p;
        im[i] = 0.0;
    }
    fft_in_place(&mut re, &mut im, true);
    let inv_n = 1.0 / (n as f64);
    (0..n).map(|t| re[t] * inv_n).collect()
}

fn fft_in_place(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * std::f64::consts::PI / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0;
            let mut w_im = 0.0;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let idx = i + k + half;
                let v_re = re[idx] * w_re - im[idx] * w_im;
                let v_im = re[idx] * w_im + im[idx] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[idx] = u_re - v_re;
                im[idx] = u_im - v_im;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

fn split_flat_to_chains(flat: &[f64], num_chains: usize, half_len: usize) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(num_chains * 2);
    let full_len = half_len * 2;
    for c in 0..num_chains {
        let base = c * full_len;
        out.push(flat[base..base + half_len].to_vec());
        out.push(flat[base + half_len..base + full_len].to_vec());
    }
    out
}

/// Computes Vehtari et al. (2021) diagnostics for a single parameter given `chains[chain][draw]`.
pub fn diagnose_parameter(
    name: impl Into<String>,
    chains: &[Vec<f64>],
) -> Result<ParamDiagnostics> {
    let name = name.into();
    let num_chains = chains.len();
    if num_chains < 2 {
        return Err(NutsError::InvalidInput(
            "diagnostics require at least 2 chains".to_string(),
        ));
    }
    let min_len = chains.iter().map(Vec::len).min().unwrap_or(0);
    if min_len < 4 {
        return Err(NutsError::InvalidInput(
            "diagnostics require at least 4 draws per chain".to_string(),
        ));
    }
    let half_len = min_len / 2;
    if chains
        .iter()
        .any(|ch| ch.len() != min_len || ch.iter().any(|v| !v.is_finite()))
    {
        return Err(NutsError::InvalidInput(
            "diagnostics require finite equal-length chains".into(),
        ));
    }

    let mut pooled = Vec::with_capacity(num_chains * min_len);
    for ch in chains {
        pooled.extend_from_slice(ch);
    }

    let s = pooled.len() as f64;
    let mean = pooled.iter().sum::<f64>() / s;
    let var = pooled.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (s - 1.0);
    let sd = var.sqrt();
    let q05 = quantile(&pooled, 0.05);
    let q50 = quantile(&pooled, 0.50);
    let q95 = quantile(&pooled, 0.95);

    let mut split = Vec::with_capacity(num_chains * 2 * half_len);
    for ch in chains {
        split.extend_from_slice(&ch[..half_len]);
        split.extend_from_slice(&ch[min_len - half_len..]);
    }
    let (_, mean_ess) = rhat_and_ess_on_split(&split_flat_to_chains(&split, num_chains, half_len));
    let center = quantile(&split, 0.5);
    // 1. Bulk rank-normalized split-Rhat and Bulk-ESS
    let z_bulk = rank_normalize(&split);
    let split_bulk = split_flat_to_chains(&z_bulk, num_chains, half_len);
    let (rhat_bulk, bulk_ess) = rhat_and_ess_on_split(&split_bulk);

    // 2. Folded rank-normalized split-Rhat
    let folded: Vec<f64> = split.iter().map(|&x| (x - center).abs()).collect();
    let z_folded = rank_normalize(&folded);
    let split_folded = split_flat_to_chains(&z_folded, num_chains, half_len);
    let (rhat_tail, _) = rhat_and_ess_on_split(&split_folded);

    let split_rhat = rhat_bulk.max(rhat_tail);

    // 3. Tail-ESS = min(ESS(I(x <= q05)), ESS(I(x <= q95)))
    let ind_lo: Vec<f64> = split
        .iter()
        .map(|&x| if x <= q05 { 1.0 } else { 0.0 })
        .collect();
    let ind_hi: Vec<f64> = split
        .iter()
        .map(|&x| if x <= q95 { 1.0 } else { 0.0 })
        .collect();
    let (_, ess_lo) = rhat_and_ess_on_split(&split_flat_to_chains(&ind_lo, num_chains, half_len));
    let (_, ess_hi) = rhat_and_ess_on_split(&split_flat_to_chains(&ind_hi, num_chains, half_len));
    let tail_ess = if ess_lo.is_nan() || ess_hi.is_nan() {
        f64::NAN
    } else {
        ess_lo.min(ess_hi)
    };

    let mcse = if mean_ess > 0.0 {
        sd / mean_ess.sqrt()
    } else {
        f64::NAN
    };

    Ok(ParamDiagnostics {
        name,
        mean,
        sd,
        q05,
        q50,
        q95,
        split_rhat,
        bulk_ess,
        tail_ess,
        mcse,
    })
}

/// Computes Energy Bayesian Fraction of Missing Information (E-BFMI) for one chain's Hamiltonian energies.
pub fn compute_ebfmi(energies: &[f64]) -> f64 {
    if energies.len() < 2 {
        return f64::NAN;
    }
    let mean = energies.iter().sum::<f64>() / (energies.len() as f64);
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom == 0.0 {
        return f64::NAN;
    }
    let num: f64 = energies
        .windows(2)
        .map(|w| (w[1] - w[0]) * (w[1] - w[0]))
        .sum();
    num / denom
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Rng;

    #[test]
    fn iid_chains_have_rhat_near_one_and_high_ess() {
        let mut rng = Rng::from_seed(42);
        let mut chains = Vec::new();
        for _ in 0..4 {
            let mut ch = Vec::with_capacity(500);
            for _ in 0..500 {
                ch.push(rng.normal01());
            }
            chains.push(ch);
        }
        let diag = diagnose_parameter("mu", &chains).unwrap_or_else(|e| unreachable!("{e}"));
        assert!(diag.split_rhat < 1.01, "rhat={}", diag.split_rhat);
        assert!(diag.bulk_ess > 1500.0, "bulk_ess={}", diag.bulk_ess);
        assert!(diag.tail_ess > 1000.0, "tail_ess={}", diag.tail_ess);
    }
}
