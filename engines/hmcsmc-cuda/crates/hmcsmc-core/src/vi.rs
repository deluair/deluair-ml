//! Stochastic Automatic Differentiation Variational Inference (ADVI: Mean-Field & Full-Rank)
//! and Multi-Path Quasi-Newton Pathfinder (Zhang et al. 2022) with Pareto Importance Resampling.

use crate::ad::Tape;
use crate::diag::{psis_smooth_log_weights, quantile_sorted};
use crate::error::{HmcSmcError, HmcSmcResult};
use crate::math::{cholesky_with_jitter, log_sum_exp, lower_mat_vec, resolve_threads, Rng, LN_2PI};
use crate::models::ProbModel;

/// Variational family for Stochastic ADVI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdviFamily {
    /// Factorized Gaussian $q(\theta) = \prod_i \mathcal{N}(\mu_i, e^{2\omega_i})$.
    MeanField,
    /// Full-rank Gaussian $q(\theta) = \mathcal{N}(\mu, L L^T)$ via Cholesky parameterization.
    FullRank,
}

/// First-order stochastic optimizer for ADVI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViOptimizer {
    /// Kingma & Ba (2015) Adam with bias correction.
    Adam,
    /// Tieleman & Hinton RMSProp.
    RmsProp,
}

/// Configuration for Stochastic ADVI.
#[derive(Debug, Clone)]
pub struct AdviConfig {
    /// Mean-field or Full-rank Gaussian family.
    pub family: AdviFamily,
    /// Optimization algorithm (`Adam` or `RmsProp`).
    pub optimizer: ViOptimizer,
    /// Number of optimization iterations (default `800`).
    pub n_iters: usize,
    /// Number of Monte Carlo gradient draws per iteration (default `8`).
    pub mc_draws: usize,
    /// Number of final posterior draws to sample from fitted $q(\theta)$ (default `1000`).
    pub n_output_draws: usize,
    /// Step size / learning rate (default `0.02`).
    pub lr: f64,
    /// Number of Monte Carlo draws for final ELBO evaluation (default `200`).
    pub eval_draws: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for AdviConfig {
    fn default() -> Self {
        Self {
            family: AdviFamily::MeanField,
            optimizer: ViOptimizer::Adam,
            n_iters: 800,
            mc_draws: 8,
            n_output_draws: 1000,
            lr: 0.02,
            eval_draws: 200,
            seed: 42,
        }
    }
}

/// Summary statistics for a single ADVI/Pathfinder parameter.
#[derive(Debug, Clone)]
pub struct ViParamSummary {
    /// Parameter name.
    pub name: String,
    /// Mean in constrained space.
    pub mean: f64,
    /// Standard deviation in constrained space.
    pub sd: f64,
    /// 5th percentile.
    pub q05: f64,
    /// Median.
    pub q50: f64,
    /// 95th percentile.
    pub q95: f64,
}

/// Result of Stochastic ADVI optimization.
#[derive(Debug, Clone)]
pub struct AdviResult {
    /// Variational mean in unconstrained space.
    pub mu: Vec<f64>,
    /// Lower-triangular Cholesky factor $L$ of variational covariance ($d \times d$).
    pub chol: Vec<f64>,
    /// Final Monte Carlo ELBO estimate.
    pub elbo: f64,
    /// ELBO trace recorded during optimization.
    pub elbo_history: Vec<f64>,
    /// Constrained posterior draws `[draw][dim]`.
    pub draws: Vec<Vec<f64>>,
    /// Unconstrained posterior draws `[draw][dim]`.
    pub unconstrained_draws: Vec<Vec<f64>>,
    /// Parameter summaries in constrained space.
    pub summaries: Vec<ViParamSummary>,
}

/// Runs Stochastic ADVI (Mean-Field or Full-Rank) using reparameterization gradients.
pub fn run_advi(model: &dyn ProbModel, config: &AdviConfig) -> HmcSmcResult<AdviResult> {
    if !config.lr.is_finite()
        || config.lr <= 0.
        || config.eval_draws == 0
        || config.n_iters == 0
        || config.mc_draws == 0
        || config.n_output_draws == 0
    {
        return Err(HmcSmcError::InvalidInput(
            "run_advi requires n_iters > 0, mc_draws > 0, and n_output_draws > 0".to_string(),
        ));
    }
    let d = model.dim();
    let mut rng = Rng::new(config.seed);
    let mut tape = Tape::with_capacity(d * 20 + 64);

    // Variational parameter vector:
    // MeanField: [mu (d), omega (d)] => len = 2*d
    // FullRank:  [mu (d), omega (d), offdiag L_{i,j} for i>j (d*(d-1)/2)]
    let n_offdiag = if config.family == AdviFamily::FullRank {
        d * d.saturating_sub(1) / 2
    } else {
        0
    };
    let n_vp = 2 * d + n_offdiag;
    let mut vp = vec![0.0; n_vp];
    for i in 0..d {
        vp[i] = 0.05 * rng.next_normal();
        vp[d + i] = -0.5; // initial std exp(-0.5) ~ 0.606
    }

    let mut m_opt = vec![0.0; n_vp];
    let mut v_opt = vec![0.0; n_vp];
    let mut grad_vp = vec![0.0; n_vp];
    let mut z = vec![0.0; d];
    let mut q = vec![0.0; d];
    let mut model_grad = vec![0.0; d];

    let mut elbo_history = Vec::with_capacity(config.n_iters / 20 + 2);

    let const_entropy = 0.5 * (d as f64) * (1.0 + LN_2PI);

    // Select checkpoints using an independent, fixed set of reparameterization draws.
    let mut best_vp = vp.clone();
    let mut best_elbo = f64::NEG_INFINITY;

    // Parameterize each Cholesky row relative to its diagonal so the same
    // optimizer step works for narrow and diffuse posteriors.
    let transform = |vp: &[f64], z: &[f64], q: &mut [f64]| {
        let mut off = 2 * d;
        for i in 0..d {
            let mut v = z[i];
            if config.family == AdviFamily::FullRank {
                for &zj in &z[..i] {
                    v += vp[off] * zj;
                    off += 1;
                }
            }
            q[i] = vp[i] + vp[d + i].exp() * v;
        }
    };
    for iter in 1..=config.n_iters {
        grad_vp.fill(0.0);
        let mut lp_sum = 0.0;
        let mut valid_draws = 0usize;

        // Antithetic pairs cancel the odd component of the reparameterized gradient.
        for draw in 0..config.mc_draws {
            if draw % 2 == 0 {
                rng.fill_normal(&mut z)
            } else {
                for v in &mut z {
                    *v = -*v
                }
            }
            transform(&vp, &z, &mut q);
            if let Ok(lp) = model.log_prob_grad(&mut tape, &q, &mut model_grad) {
                if lp.is_finite() && model_grad.iter().all(|g| g.is_finite()) {
                    lp_sum += lp;
                    valid_draws += 1;
                    for i in 0..d {
                        grad_vp[i] += model_grad[i];
                        grad_vp[d + i] += model_grad[i] * (q[i] - vp[i]);
                    }
                    if config.family == AdviFamily::FullRank {
                        let mut off = 2 * d;
                        for (i, &mgi) in model_grad.iter().enumerate().take(d) {
                            let row_grad = mgi * vp[d + i].exp();
                            for &zj in z.iter().take(i) {
                                grad_vp[off] += row_grad * zj;
                                off += 1;
                            }
                        }
                    }
                }
            }
        }

        if valid_draws == 0 {
            // Pull back toward origin & shrink scale if draws fell outside domain
            for i in 0..d {
                vp[i] *= 0.8;
                vp[d + i] = (vp[d + i] - 0.25).max(-6.0);
            }
            continue;
        }

        let inv_valid = 1.0 / (valid_draws as f64);
        for g in &mut grad_vp {
            *g *= inv_valid;
        }
        let mut entropy = const_entropy;
        for i in 0..d {
            let omega = vp[d + i].clamp(-12.0, 5.0);
            entropy += omega;
            grad_vp[d + i] += 1.0;
        }
        let cur_elbo = lp_sum * inv_valid + entropy;
        if iter == 1 || iter % 25 == 0 || iter == config.n_iters {
            elbo_history.push(cur_elbo);
        }
        if iter > config.n_iters / 4 && (iter % 25 == 0 || iter == config.n_iters) {
            let mut check = Rng::new(config.seed ^ 0xa021_859c);
            let mut estimate = entropy;
            let count = config.eval_draws.min(64);
            for draw in 0..count {
                if draw % 2 == 0 {
                    check.fill_normal(&mut z)
                } else {
                    for v in &mut z {
                        *v = -*v
                    }
                }
                transform(&vp, &z, &mut q);
                match model.log_prob_grad(&mut tape, &q, &mut model_grad) {
                    Ok(lp) if lp.is_finite() => estimate += lp / count as f64,
                    _ => {
                        estimate = f64::NEG_INFINITY;
                        break;
                    }
                }
            }
            if estimate > best_elbo {
                best_elbo = estimate;
                best_vp.copy_from_slice(&vp);
            }
        }

        // Gradient ascent step (with gradient norm clipping for stability)
        let g_norm = grad_vp.iter().map(|g| g * g).sum::<f64>().sqrt();
        let clip_scale = if g_norm > 50.0 { 50.0 / g_norm } else { 1.0 };

        let lr = config.lr * (2.0 * (1. - iter as f64 / config.n_iters as f64)).clamp(0.05, 1.);
        match config.optimizer {
            ViOptimizer::Adam => {
                let b1: f64 = 0.9;
                let b2: f64 = 0.999;
                let t = iter as i32;
                let bc1 = 1.0 - b1.powi(t);
                let bc2 = 1.0 - b2.powi(t);
                for k in 0..n_vp {
                    let g = grad_vp[k] * clip_scale;
                    m_opt[k] = b1 * m_opt[k] + (1.0 - b1) * g;
                    v_opt[k] = b2 * v_opt[k] + (1.0 - b2) * g * g;
                    let m_hat = m_opt[k] / bc1;
                    let v_hat = v_opt[k] / bc2;
                    vp[k] += lr * m_hat / (v_hat.sqrt() + 1e-8);
                }
            }
            ViOptimizer::RmsProp => {
                let rho = 0.9;
                for k in 0..n_vp {
                    let g = grad_vp[k] * clip_scale;
                    v_opt[k] = rho * v_opt[k] + (1.0 - rho) * g * g;
                    vp[k] += lr * g / (v_opt[k].sqrt() + 1e-8);
                }
            }
        }
        for i in 0..d {
            vp[d + i] = vp[d + i].clamp(-12.0, 5.0);
        }
    }

    // Use best_vp if strictly better and finite; otherwise final vp
    let final_vp = if best_elbo.is_finite() { best_vp } else { vp };
    let mu = final_vp[0..d].to_vec();
    let mut chol = vec![0.0; d * d];
    for i in 0..d {
        chol[i * d + i] = final_vp[d + i].exp();
    }
    if config.family == AdviFamily::FullRank {
        let mut off = 2 * d;
        for i in 0..d {
            for j in 0..i {
                chol[i * d + j] = final_vp[off] * chol[i * d + i];
                off += 1;
            }
        }
    }

    // Evaluate final ELBO with higher MC sample budget
    let mut eval_lp_sum = 0.0;
    let mut eval_valid = 0usize;
    let mut delta = vec![0.0; d];
    for _ in 0..config.eval_draws {
        rng.fill_normal(&mut z);
        lower_mat_vec(&chol, &z, d, &mut delta);
        for i in 0..d {
            q[i] = mu[i] + delta[i];
        }
        if let Ok(lp) = model.log_prob_grad(&mut tape, &q, &mut model_grad) {
            if lp.is_finite() {
                eval_lp_sum += lp;
                eval_valid += 1;
            }
        }
    }
    let mut final_entropy = const_entropy;
    for i in 0..d {
        final_entropy += final_vp[d + i];
    }
    if eval_valid == 0 || !eval_lp_sum.is_finite() {
        return Err(HmcSmcError::NumericalFailure(
            "ADVI has no finite evaluation".into(),
        ));
    }
    let final_elbo = eval_lp_sum / eval_valid as f64 + final_entropy;

    // Sample posterior draws from fitted variational distribution
    let mut unconstrained_draws = Vec::with_capacity(config.n_output_draws);
    let mut draws = Vec::with_capacity(config.n_output_draws);
    for _ in 0..config.n_output_draws {
        rng.fill_normal(&mut z);
        lower_mat_vec(&chol, &z, d, &mut delta);
        let mut q_draw = vec![0.0; d];
        for i in 0..d {
            q_draw[i] = mu[i] + delta[i];
        }
        draws.push(model.to_constrained(&q_draw));
        unconstrained_draws.push(q_draw);
    }

    let summaries = summarize_vi_draws(&model.param_names(), &draws);

    Ok(AdviResult {
        mu,
        chol,
        elbo: final_elbo,
        elbo_history,
        draws,
        unconstrained_draws,
        summaries,
    })
}

// ============================================================================
// Multi-Path Quasi-Newton Pathfinder (Zhang et al. 2022)
// ============================================================================

/// Configuration for Multi-Path Pathfinder variational inference & warm-starts.
#[derive(Debug, Clone)]
pub struct PathfinderConfig {
    /// Number of independent L-BFGS paths (default `8`).
    pub n_paths: usize,
    /// Maximum L-BFGS optimization iterations per path (default `150`).
    pub max_lbfgs_iters: usize,
    /// L-BFGS secant history window size $J$ (default `6`).
    pub history_size: usize,
    /// Number of ELBO evaluation draws per path iterate (default `8`).
    pub elbo_draws: usize,
    /// Number of draws sampled from each path's optimal Gaussian (default `250`).
    pub draws_per_path: usize,
    /// Number of resampled posterior / warm-start draws returned (default `500`).
    pub n_output_draws: usize,
    /// Initial random spread scale around origin (default `2.0`).
    pub init_scale: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Worker threads (`0` = `available_parallelism()`, `1` = single-threaded).
    pub threads: usize,
}

impl Default for PathfinderConfig {
    fn default() -> Self {
        Self {
            n_paths: 8,
            max_lbfgs_iters: 150,
            history_size: 6,
            elbo_draws: 8,
            draws_per_path: 250,
            n_output_draws: 500,
            init_scale: 2.0,
            seed: 42,
            threads: 0,
        }
    }
}

/// Complete output from Multi-Path Pathfinder.
#[derive(Debug, Clone)]
pub struct PathfinderResult {
    /// Best single-path ELBO achieved across paths.
    pub best_elbo: f64,
    /// Per-path optimal ELBO values.
    pub path_elbos: Vec<f64>,
    /// Fitted Pareto shape $\hat{k}$ from importance resampling across paths.
    pub pareto_k: f64,
    /// Mean unconstrained vector across resampled draws.
    pub mean_unconstrained: Vec<f64>,
    /// PSIS-resampled unconstrained draws `[draw][dim]` (ready as HMC/NUTS warm-starts!).
    pub unconstrained_draws: Vec<Vec<f64>>,
    /// PSIS-resampled constrained draws `[draw][dim]`.
    pub draws: Vec<Vec<f64>>,
    /// Parameter summaries in constrained space.
    pub summaries: Vec<ViParamSummary>,
}

/// Applies L-BFGS two-loop recursion to vector `v_in` using history `(s_hist, y_hist, rho_hist)`
/// and initial scalar inverse-Hessian scale `gamma`, computing `H_inv * v_in`.
fn lbfgs_two_loop(
    v_in: &[f64],
    s_hist: &[Vec<f64>],
    y_hist: &[Vec<f64>],
    rho_hist: &[f64],
    gamma: f64,
) -> Vec<f64> {
    let m = s_hist.len();
    let d = v_in.len();
    let mut q = v_in.to_vec();
    let mut alpha = vec![0.0; m];

    for i in (0..m).rev() {
        let mut dot_sq = 0.0;
        for j in 0..d {
            dot_sq += s_hist[i][j] * q[j];
        }
        alpha[i] = rho_hist[i] * dot_sq;
        for j in 0..d {
            q[j] -= alpha[i] * y_hist[i][j];
        }
    }

    let mut r = vec![0.0; d];
    for j in 0..d {
        r[j] = gamma * q[j];
    }

    for i in 0..m {
        let mut dot_yr = 0.0;
        for j in 0..d {
            dot_yr += y_hist[i][j] * r[j];
        }
        let beta = rho_hist[i] * dot_yr;
        let diff = alpha[i] - beta;
        for j in 0..d {
            r[j] += s_hist[i][j] * diff;
        }
    }
    r
}

fn build_lbfgs_cov_chol(
    d: usize,
    s_hist: &[Vec<f64>],
    y_hist: &[Vec<f64>],
    rho_hist: &[f64],
    gamma: f64,
) -> HmcSmcResult<Vec<f64>> {
    let mut cov = vec![0.0; d * d];
    let mut e = vec![0.0; d];
    for col in 0..d {
        e[col] = 1.0;
        let h_col = lbfgs_two_loop(&e, s_hist, y_hist, rho_hist, gamma);
        for row in 0..d {
            cov[row * d + col] = h_col[row];
        }
        e[col] = 0.0;
    }
    // Symmetrize numerically
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = 0.5 * (cov[i * d + j] + cov[j * d + i]);
            cov[i * d + j] = avg;
            cov[j * d + i] = avg;
        }
        cov[i * d + i] = cov[i * d + i].max(1e-8);
    }
    cholesky_with_jitter(&cov, d)
}

struct SinglePathOutput {
    best_elbo: f64,
    draws: Vec<Vec<f64>>,
    log_ratios: Vec<f64>,
}

fn run_single_pathfinder(
    model: &dyn ProbModel,
    config: &PathfinderConfig,
    seed: u64,
) -> HmcSmcResult<SinglePathOutput> {
    let d = model.dim();
    let mut rng = Rng::new(seed);
    let mut tape = Tape::with_capacity(d * 20 + 64);

    let mut q = vec![0.0; d];
    for val in &mut q {
        *val = config.init_scale * rng.next_normal();
    }
    let mut grad_lp = vec![0.0; d];
    let mut lp = match model.log_prob_grad(&mut tape, &q, &mut grad_lp) {
        Ok(v) => v,
        Err(_) => {
            q.fill(0.0);
            model.log_prob_grad(&mut tape, &q, &mut grad_lp)?
        }
    };

    // Minimize f(q) = -log_prob(q) -> grad_f = -grad_lp
    let mut f_val = -lp;
    let mut g_val: Vec<f64> = grad_lp.iter().map(|&g| -g).collect();

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(config.history_size);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(config.history_size);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(config.history_size);
    let mut gamma = 1.0_f64;

    let mut best_elbo = f64::NEG_INFINITY;
    let mut best_mu = q.clone();
    let mut best_chol = {
        let mut c = vec![0.0; d * d];
        for i in 0..d {
            c[i * d + i] = 1.0;
        }
        c
    };

    let const_entropy = 0.5 * (d as f64) * (1.0 + LN_2PI);
    let mut z = vec![0.0; d];
    let mut delta = vec![0.0; d];
    let mut q_sample = vec![0.0; d];
    let mut grad_tmp = vec![0.0; d];

    // Helper closure to evaluate Gaussian ELBO at current (q, chol)
    let eval_point_elbo = |mu: &[f64],
                           chol: &[f64],
                           tape_ref: &mut Tape,
                           rng_ref: &mut Rng,
                           z_buf: &mut [f64],
                           d_buf: &mut [f64],
                           qs_buf: &mut [f64],
                           gt_buf: &mut [f64]|
     -> f64 {
        let mut lp_acc = 0.0;
        let mut valid = 0usize;
        for _ in 0..config.elbo_draws {
            rng_ref.fill_normal(z_buf);
            lower_mat_vec(chol, z_buf, d, d_buf);
            for i in 0..d {
                qs_buf[i] = mu[i] + d_buf[i];
            }
            if let Ok(v) = model.log_prob_grad(tape_ref, qs_buf, gt_buf) {
                if v.is_finite() {
                    lp_acc += v;
                    valid += 1;
                }
            }
        }
        if valid == 0 {
            return f64::NEG_INFINITY;
        }
        let mut log_det_l = 0.0;
        for i in 0..d {
            log_det_l += chol[i * d + i].max(1e-15).ln();
        }
        (lp_acc / (valid as f64)) + const_entropy + log_det_l
    };

    for _iter in 0..config.max_lbfgs_iters {
        let g_norm2: f64 = g_val.iter().map(|&x| x * x).sum();
        if g_norm2.sqrt() < 1e-8 {
            break;
        }
        let dir_neg = lbfgs_two_loop(&g_val, &s_hist, &y_hist, &rho_hist, gamma);
        let mut dir: Vec<f64> = dir_neg.iter().map(|&v| -v).collect();
        let mut slope: f64 = g_val.iter().zip(dir.iter()).map(|(&g, &p)| g * p).sum();
        if slope >= 0.0 || !slope.is_finite() {
            dir = g_val.iter().map(|&g| -g).collect();
            slope = -g_norm2;
        }

        // Armijo backtracking line search
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut q_next = vec![0.0; d];
        let mut grad_lp_next = vec![0.0; d];
        let mut lp_next = f64::NEG_INFINITY;
        for _ls in 0..30 {
            for i in 0..d {
                q_next[i] = q[i] + alpha * dir[i];
            }
            if q_next.iter().all(|x| x.is_finite()) {
                if let Ok(v) = model.log_prob_grad(&mut tape, &q_next, &mut grad_lp_next) {
                    let f_next = -v;
                    if f_next.is_finite() && f_next <= f_val + 1e-4 * alpha * slope {
                        lp_next = v;
                        accepted = true;
                        break;
                    }
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }

        let g_next: Vec<f64> = grad_lp_next.iter().map(|&g| -g).collect();
        let s: Vec<f64> = (0..d).map(|i| q_next[i] - q[i]).collect();
        let y: Vec<f64> = (0..d).map(|i| g_next[i] - g_val[i]).collect();
        let sy: f64 = s.iter().zip(y.iter()).map(|(&si, &yi)| si * yi).sum();
        let yy: f64 = y.iter().map(|&yi| yi * yi).sum();
        let ss: f64 = s.iter().map(|&si| si * si).sum();

        if sy > 1e-12 * (ss * yy).sqrt() && yy > 1e-24 {
            if s_hist.len() == config.history_size {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
            gamma = (sy / yy).clamp(1e-6, 1e4);
        }

        q = q_next;
        g_val = g_next;
        lp = lp_next;
        f_val = -lp;

        if let Ok(chol_k) = build_lbfgs_cov_chol(d, &s_hist, &y_hist, &rho_hist, gamma) {
            // Mean of the local quadratic approximation, q - H grad(f).
            let h_grad = lbfgs_two_loop(&g_val, &s_hist, &y_hist, &rho_hist, gamma);
            let center: Vec<_> = q.iter().zip(h_grad).map(|(x, h)| x - h).collect();
            let elbo_k = eval_point_elbo(
                &center,
                &chol_k,
                &mut tape,
                &mut rng,
                &mut z,
                &mut delta,
                &mut q_sample,
                &mut grad_tmp,
            );
            if elbo_k > best_elbo {
                best_elbo = elbo_k;
                best_mu = center;
                best_chol = chol_k;
            }
        }
    }

    // Fallback if path converged at iter 0
    if !best_elbo.is_finite() {
        best_chol =
            build_lbfgs_cov_chol(d, &s_hist, &y_hist, &rho_hist, gamma).unwrap_or(best_chol);
        best_elbo = eval_point_elbo(
            &best_mu,
            &best_chol,
            &mut tape,
            &mut rng,
            &mut z,
            &mut delta,
            &mut q_sample,
            &mut grad_tmp,
        );
    }

    // Draw candidate samples from optimal Gaussian q* = N(best_mu, best_chol * best_chol^T)
    let mut log_det_l = 0.0;
    for i in 0..d {
        log_det_l += best_chol[i * d + i].max(1e-15).ln();
    }
    let log_q_norm = -0.5 * (d as f64) * LN_2PI - log_det_l;

    let mut draws = Vec::with_capacity(config.draws_per_path);
    let mut log_ratios = Vec::with_capacity(config.draws_per_path);
    for _ in 0..config.draws_per_path {
        rng.fill_normal(&mut z);
        lower_mat_vec(&best_chol, &z, d, &mut delta);
        let mut draw = vec![0.0; d];
        for i in 0..d {
            draw[i] = best_mu[i] + delta[i];
        }
        let z_norm2: f64 = z.iter().map(|&zi| zi * zi).sum();
        let log_q = log_q_norm - 0.5 * z_norm2;
        if let Ok(log_p) = model.log_prob_grad(&mut tape, &draw, &mut grad_tmp) {
            if log_p.is_finite() {
                draws.push(draw);
                log_ratios.push(log_p - log_q);
            }
        }
    }
    if draws.is_empty() {
        return Err(HmcSmcError::NumericalFailure(
            "no finite Pathfinder candidates".into(),
        ));
    }

    Ok(SinglePathOutput {
        best_elbo,
        draws,
        log_ratios,
    })
}

/// Fits Pareto tail smoothing to log importance ratios `log_r`, returning `(normalized_weights, pareto_k)`.
fn psis_smooth_ratios(log_r: &[f64]) -> (Vec<f64>, f64) {
    let (lw, k_hat) = psis_smooth_log_weights(log_r);
    let lse = log_sum_exp(&lw);
    let weights = lw.iter().map(|&v| (v - lse).exp()).collect();
    (weights, k_hat)
}

/// Runs Multi-Path Pathfinder in parallel (`std::thread::scope`) with PSIS importance resampling.
pub fn run_pathfinder(
    model: &dyn ProbModel,
    config: &PathfinderConfig,
) -> HmcSmcResult<PathfinderResult> {
    if config.history_size == 0
        || config.elbo_draws == 0
        || !config.init_scale.is_finite()
        || config.init_scale < 0.
        || config.n_paths == 0
        || config.draws_per_path == 0
        || config.n_output_draws == 0
    {
        return Err(HmcSmcError::InvalidInput(
            "run_pathfinder requires n_paths > 0, draws_per_path > 0, and n_output_draws > 0"
                .to_string(),
        ));
    }
    let d = model.dim();
    let n_threads = resolve_threads(config.threads).min(config.n_paths);
    let seeds: Vec<u64> = (0..config.n_paths)
        .map(|i| {
            config
                .seed
                .wrapping_add((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        })
        .collect();

    let mut path_outputs: Vec<SinglePathOutput> = Vec::with_capacity(config.n_paths);
    if n_threads <= 1 {
        for &s in &seeds {
            path_outputs.push(run_single_pathfinder(model, config, s)?);
        }
    } else {
        let chunk = config.n_paths.div_ceil(n_threads);
        let mut results: Vec<HmcSmcResult<Vec<SinglePathOutput>>> = Vec::with_capacity(n_threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for t in 0..n_threads {
                let start = t * chunk;
                if start >= config.n_paths {
                    break;
                }
                let end = (start + chunk).min(config.n_paths);
                let seed_slice = &seeds[start..end];
                handles.push(scope.spawn(move || -> HmcSmcResult<Vec<SinglePathOutput>> {
                    let mut out = Vec::with_capacity(end - start);
                    for &s in seed_slice {
                        out.push(run_single_pathfinder(model, config, s)?);
                    }
                    Ok(out)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(r) => results.push(r),
                    Err(_) => results.push(Err(HmcSmcError::NumericalFailure(
                        "Pathfinder worker thread panicked".to_string(),
                    ))),
                }
            }
        });
        for r in results {
            path_outputs.extend(r?);
        }
    }

    let mut path_elbos = Vec::with_capacity(path_outputs.len());
    let mut all_draws = Vec::new();
    let mut all_ratios = Vec::new();
    let mut best_elbo = f64::NEG_INFINITY;

    for po in path_outputs {
        if po.best_elbo > best_elbo {
            best_elbo = po.best_elbo;
        }
        path_elbos.push(po.best_elbo);
        all_draws.extend(po.draws);
        all_ratios.extend(po.log_ratios);
    }

    let (weights, pareto_k) = psis_smooth_ratios(&all_ratios);

    // Systematic importance resampling
    let mut cdf = Vec::with_capacity(weights.len());
    let mut acc = 0.0;
    for &w in &weights {
        acc += w;
        cdf.push(acc);
    }
    let tot = acc.max(1e-30);
    for c in &mut cdf {
        *c /= tot;
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }

    let mut rng = Rng::new(config.seed ^ 0xA5A5_5A5A);
    let n_out = config.n_output_draws;
    let u0 = rng.next_f64() / (n_out as f64);
    let mut j = 0usize;
    let mut unconstrained_draws = Vec::with_capacity(n_out);
    let mut draws = Vec::with_capacity(n_out);
    let mut mean_unconstrained = vec![0.0; d];

    for i in 0..n_out {
        let target = u0 + (i as f64) / (n_out as f64);
        while j + 1 < cdf.len() && cdf[j] < target {
            j += 1;
        }
        let q_draw = &all_draws[j];
        for k in 0..d {
            mean_unconstrained[k] += q_draw[k];
        }
        draws.push(model.to_constrained(q_draw));
        unconstrained_draws.push(q_draw.clone());
    }
    for m in &mut mean_unconstrained {
        *m /= n_out as f64;
    }

    let summaries = summarize_vi_draws(&model.param_names(), &draws);

    Ok(PathfinderResult {
        best_elbo,
        path_elbos,
        pareto_k,
        mean_unconstrained,
        unconstrained_draws,
        draws,
        summaries,
    })
}

fn summarize_vi_draws(names: &[String], draws: &[Vec<f64>]) -> Vec<ViParamSummary> {
    if draws.is_empty() {
        return Vec::new();
    }
    let n = draws.len() as f64;
    names
        .iter()
        .enumerate()
        .map(|(j, name)| {
            let mut vals: Vec<f64> = draws.iter().map(|r| r[j]).collect();
            let mean = vals.iter().sum::<f64>() / n;
            let var =
                vals.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0).max(1.0);
            vals.sort_by(f64::total_cmp);
            ViParamSummary {
                name: name.clone(),
                mean,
                sd: var.sqrt(),
                q05: quantile_sorted(&vals, 0.05),
                q50: quantile_sorted(&vals, 0.50),
                q95: quantile_sorted(&vals, 0.95),
            }
        })
        .collect()
}
