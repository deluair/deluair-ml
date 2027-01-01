//! Zhang et al. (2022) Pathfinder variational initialization with L-BFGS low-rank inverse Hessian and PSIS resampling.

use crate::ad::Tape;
use crate::error::{NutsError, Result};
use crate::loo::psis_smooth_log_weights;
use crate::math::{dot, sym_eig_jacobi, thin_qr, Rng};
use crate::model::LogPosterior;
use std::f64::consts::PI;

/// Configuration for Pathfinder variational initialization.
#[derive(Debug, Clone)]
pub struct PathfinderConfig {
    /// Number of independent parallel L-BFGS optimization paths.
    pub num_paths: usize,
    /// Maximum L-BFGS iterations per path.
    pub max_lbfgs_iters: usize,
    /// L-BFGS history window size `J` (low-rank curvature pairs).
    pub history_size: usize,
    /// Number of Monte Carlo draws used to estimate ELBO at each candidate trajectory step.
    pub num_elbo_draws: usize,
    /// Number of importance draws generated from the best variational Gaussian per path.
    pub draws_per_path: usize,
    /// Initial random spread `Uniform(-init_radius, init_radius)` for starting L-BFGS paths.
    pub init_radius: f64,
    /// Deterministic seed.
    pub seed: u64,
}

impl Default for PathfinderConfig {
    fn default() -> Self {
        Self {
            num_paths: 4,
            max_lbfgs_iters: 80,
            history_size: 6,
            num_elbo_draws: 5,
            draws_per_path: 100,
            init_radius: 1.5,
            seed: 2026,
        }
    }
}

/// Output of Pathfinder initialization.
#[derive(Debug, Clone)]
pub struct PathfinderResult {
    /// Resampled initial parameter vectors for downstream MCMC chains (`num_chains x dim`).
    pub initial_points: Vec<Vec<f64>>,
    /// Best ELBO achieved across paths.
    pub best_elbo: f64,
    /// Pareto `k_hat` from multi-path PSIS resampling.
    pub pareto_k: f64,
    /// Total log-posterior + gradient evaluations spent.
    pub grad_evals: usize,
}

struct LowRankGauss {
    dim: usize,
    mu: Vec<f64>,
    sqrt_alpha: Vec<f64>,
    q_mat: Vec<f64>,   // dim x rank
    eigvecs: Vec<f64>, // rank x rank
    eigvals: Vec<f64>, // length rank
    rank: usize,
    log_det: f64,
}

impl LowRankGauss {
    /// Builds factored Gaussian `N(x + H * grad_lp, H)` from L-BFGS history `(s_list, y_list)`
    /// where `y_k = grad_neg_lp(x_{k+1}) - grad_neg_lp(x_k)`.
    fn from_lbfgs(
        x: &[f64],
        grad_lp: &[f64],
        alpha: &[f64],
        s_list: &[Vec<f64>],
        y_list: &[Vec<f64>],
    ) -> Result<Self> {
        let d = x.len();
        let j_len = s_list.len();
        let sqrt_alpha: Vec<f64> = alpha.iter().map(|&a| a.clamp(1e-8, 1e6).sqrt()).collect();
        let clamped_alpha: Vec<f64> = sqrt_alpha.iter().map(|&s| s * s).collect();

        if j_len == 0 {
            let mut mu = Vec::with_capacity(d);
            let mut log_det = 0.0;
            for i in 0..d {
                mu.push(x[i] + clamped_alpha[i] * grad_lp[i]);
                log_det += clamped_alpha[i].ln();
            }
            return Ok(Self {
                dim: d,
                mu,
                sqrt_alpha,
                q_mat: Vec::new(),
                eigvecs: Vec::new(),
                eigvals: Vec::new(),
                rank: 0,
                log_det,
            });
        }

        // Build R_l (j_len x j_len upper triangular: R[i, j] = s_i^T y_j for i <= j)
        // and D_l = diag(s_i^T y_i)
        let mut r_mat = vec![0.0; j_len * j_len];
        let mut d_diag = vec![0.0; j_len];
        for i in 0..j_len {
            d_diag[i] = dot(&s_list[i], &y_list[i]).max(1e-10);
            for j in i..j_len {
                r_mat[i * j_len + j] = dot(&s_list[i], &y_list[j]);
            }
        }

        // Invert upper triangular R_l -> R_inv (j_len x j_len)
        let mut r_inv = vec![0.0; j_len * j_len];
        for col in 0..j_len {
            for row in (0..=col).rev() {
                let mut sum = if row == col { 1.0 } else { 0.0 };
                for k in (row + 1)..=col {
                    sum -= r_mat[row * j_len + k] * r_inv[k * j_len + col];
                }
                let diag = r_mat[row * j_len + row];
                let safe_diag = if diag.abs() < 1e-12 {
                    if diag >= 0.0 {
                        1e-12
                    } else {
                        -1e-12
                    }
                } else {
                    diag
                };
                r_inv[row * j_len + col] = sum / safe_diag;
            }
        }

        // Compute B = D_l + Y^T * diag(alpha) * Y (j_len x j_len)
        let mut b_mat = vec![0.0; j_len * j_len];
        for i in 0..j_len {
            for j in i..j_len {
                let mut acc = if i == j { d_diag[i] } else { 0.0 };
                for k in 0..d {
                    acc += y_list[i][k] * clamped_alpha[k] * y_list[j][k];
                }
                b_mat[i * j_len + j] = acc;
                b_mat[j * j_len + i] = acc;
            }
        }

        // Top-left block of K: M00 = R^{-T} * B * R^{-1}
        let mut br_inv = vec![0.0; j_len * j_len];
        for i in 0..j_len {
            for j in 0..j_len {
                let mut s = 0.0;
                for k in 0..j_len {
                    s += b_mat[i * j_len + k] * r_inv[k * j_len + j];
                }
                br_inv[i * j_len + j] = s;
            }
        }
        let mut m00 = vec![0.0; j_len * j_len];
        for i in 0..j_len {
            for j in 0..j_len {
                let mut s = 0.0;
                for k in 0..j_len {
                    // (R^{-T})[i, k] = R^{-1}[k, i]
                    s += r_inv[k * j_len + i] * br_inv[k * j_len + j];
                }
                m00[i * j_len + j] = s;
            }
        }

        // Assemble K_l (2*j_len x 2*j_len)
        let m2 = 2 * j_len;
        let mut k_mat = vec![0.0; m2 * m2];
        for i in 0..j_len {
            for j in 0..j_len {
                k_mat[i * m2 + j] = m00[i * j_len + j];
                k_mat[i * m2 + (j_len + j)] = -r_inv[j * j_len + i]; // -R^{-T}[i, j]
                k_mat[(j_len + i) * m2 + j] = -r_inv[i * j_len + j]; // -R^{-1}[i, j]
            }
        }

        // Assemble A_l = diag(alpha)^{-1/2} * [S_l, diag(alpha) * Y_l] (d x 2*j_len)
        let mut a_mat = vec![0.0; d * m2];
        for row in 0..d {
            let inv_sa = 1.0 / sqrt_alpha[row];
            let sa = sqrt_alpha[row];
            for j in 0..j_len {
                a_mat[row * m2 + j] = s_list[j][row] * inv_sa;
                a_mat[row * m2 + j_len + j] = y_list[j][row] * sa;
            }
        }

        let (q_mat, r_qr, rank) = thin_qr(&a_mat, d, m2);
        if rank == 0 {
            let mut mu = Vec::with_capacity(d);
            let mut log_det = 0.0;
            for i in 0..d {
                mu.push(x[i] + clamped_alpha[i] * grad_lp[i]);
                log_det += clamped_alpha[i].ln();
            }
            return Ok(Self {
                dim: d,
                mu,
                sqrt_alpha,
                q_mat: Vec::new(),
                eigvecs: Vec::new(),
                eigvals: Vec::new(),
                rank: 0,
                log_det,
            });
        }

        // C = I_rank + R_qr * K_l * R_qr^T (rank x rank)
        let mut rk = vec![0.0; rank * m2];
        for i in 0..rank {
            for j in 0..m2 {
                let mut s = 0.0;
                for p in 0..m2 {
                    s += r_qr[i * m2 + p] * k_mat[p * m2 + j];
                }
                rk[i * m2 + j] = s;
            }
        }
        let mut c_mat = vec![0.0; rank * rank];
        for i in 0..rank {
            for j in i..rank {
                let mut s = if i == j { 1.0 } else { 0.0 };
                for p in 0..m2 {
                    s += rk[i * m2 + p] * r_qr[j * m2 + p];
                }
                c_mat[i * rank + j] = s;
                c_mat[j * rank + i] = s;
            }
        }

        let (mut eigvals, eigvecs) = sym_eig_jacobi(&c_mat, rank)?;
        for ev in &mut eigvals {
            if !ev.is_finite() || *ev < 1e-6 {
                *ev = 1e-6;
            }
        }

        let mut log_det: f64 = clamped_alpha.iter().map(|&a| a.ln()).sum();
        for &ev in &eigvals {
            log_det += ev.ln();
        }

        // Compute mu = x + H * grad_lp = x + diag(alpha)^{1/2} (I + Q (C - I) Q^T) diag(alpha)^{1/2} grad_lp
        let mut g_scaled = vec![0.0; d];
        for i in 0..d {
            g_scaled[i] = sqrt_alpha[i] * grad_lp[i];
        }
        let h_g = apply_low_rank(&g_scaled, &q_mat, &eigvecs, &eigvals, d, rank, 1.0);
        let mut mu = Vec::with_capacity(d);
        for i in 0..d {
            let step = (sqrt_alpha[i] * h_g[i]).clamp(-10.0, 10.0);
            mu.push(x[i] + step);
        }

        Ok(Self {
            dim: d,
            mu,
            sqrt_alpha,
            q_mat,
            eigvecs,
            eigvals,
            rank,
            log_det,
        })
    }

    /// Draws a sample `theta` from `N(mu, H)` and returns `(theta, log_q(theta))`.
    fn sample_and_log_q(&self, rng: &mut Rng) -> (Vec<f64>, f64) {
        let d = self.dim;
        let mut u = Vec::with_capacity(d);
        let mut norm_u2 = 0.0;
        for _ in 0..d {
            let zi = rng.normal01();
            norm_u2 += zi * zi;
            u.push(zi);
        }

        let z = if self.rank > 0 {
            apply_low_rank(
                &u,
                &self.q_mat,
                &self.eigvecs,
                &self.eigvals,
                d,
                self.rank,
                0.5,
            )
        } else {
            u
        };

        let theta: Vec<f64> = (0..d)
            .map(|i| self.mu[i] + self.sqrt_alpha[i] * z[i])
            .collect();

        let log_q = -0.5 * (d as f64) * (2.0 * PI).ln() - 0.5 * self.log_det - 0.5 * norm_u2;
        (theta, log_q)
    }
}

/// Applies `(I + Q V (Lambda^power - I) V^T Q^T) v`.
fn apply_low_rank(
    v: &[f64],
    q_mat: &[f64],
    eigvecs: &[f64],
    eigvals: &[f64],
    d: usize,
    rank: usize,
    power: f64,
) -> Vec<f64> {
    if rank == 0 {
        return v.to_vec();
    }
    // qt_v = Q^T v (length rank)
    let mut qt_v = vec![0.0; rank];
    for r in 0..rank {
        let mut s = 0.0;
        for i in 0..d {
            s += q_mat[i * rank + r] * v[i];
        }
        qt_v[r] = s;
    }
    // w = V^T * qt_v (length rank)
    let mut w = vec![0.0; rank];
    for k in 0..rank {
        let mut s = 0.0;
        for r in 0..rank {
            s += eigvecs[r * rank + k] * qt_v[r];
        }
        w[k] = s * (eigvals[k].powf(power) - 1.0);
    }
    // u_rank = V * w (length rank)
    let mut u_rank = vec![0.0; rank];
    for r in 0..rank {
        let mut s = 0.0;
        for k in 0..rank {
            s += eigvecs[r * rank + k] * w[k];
        }
        u_rank[r] = s;
    }
    // out = v + Q * u_rank
    let mut out = v.to_vec();
    for i in 0..d {
        let mut s = 0.0;
        for r in 0..rank {
            s += q_mat[i * rank + r] * u_rank[r];
        }
        out[i] += s;
    }
    out
}

/// Runs multi-path Pathfinder variational initialization in parallel via `std::thread::scope`
/// and returns `num_chains` PSIS-resampled initial parameter vectors.
pub fn run_pathfinder<M: LogPosterior>(
    model: &M,
    num_chains: usize,
    config: &PathfinderConfig,
) -> Result<PathfinderResult> {
    let d = model.dim();
    if d == 0 {
        return Err(NutsError::InvalidInput(
            "model dimension must be > 0".to_string(),
        ));
    }
    if [
        num_chains,
        config.num_paths,
        config.max_lbfgs_iters,
        config.num_elbo_draws,
        config.draws_per_path,
        config.history_size,
    ]
    .contains(&0)
        || !config.init_radius.is_finite()
        || config.init_radius < 0.0
    {
        return Err(NutsError::InvalidInput(
            "Pathfinder counts must be positive and initial radius nonnegative".to_string(),
        ));
    }

    let path_results: Vec<Result<SinglePathOutput>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(config.num_paths);
        for p_idx in 0..config.num_paths {
            handles.push(scope.spawn(move || run_single_path(model, p_idx, config)));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| {
                    NutsError::ConvergenceError("pathfinder worker thread panicked".to_string())
                })?
            })
            .collect()
    });

    let mut all_draws: Vec<Vec<f64>> = Vec::with_capacity(config.num_paths * config.draws_per_path);
    let mut all_log_w: Vec<f64> = Vec::with_capacity(config.num_paths * config.draws_per_path);
    let mut best_elbo = f64::NEG_INFINITY;
    let mut total_evals = 0usize;

    for res in path_results {
        let out = res?;
        total_evals += out.grad_evals;
        if out.best_elbo > best_elbo {
            best_elbo = out.best_elbo;
        }
        all_draws.extend(out.draws);
        all_log_w.extend(out.log_weights);
    }

    if all_draws.is_empty() {
        return Err(NutsError::ConvergenceError(
            "Pathfinder produced zero valid draws".to_string(),
        ));
    }

    let psis = psis_smooth_log_weights(&all_log_w)?;
    let probs: Vec<f64> = psis.log_weights.iter().map(|&lw| lw.exp()).collect();

    // Systematic stratified resampling to select `num_chains` initial points
    let mut rng = Rng::from_seed(config.seed ^ 0xa5a5_5a5a_1234_5678);
    let mut cum = Vec::with_capacity(probs.len());
    let mut acc = 0.0;
    for &p in &probs {
        acc += p;
        cum.push(acc);
    }
    if let Some(last) = cum.last_mut() {
        *last = 1.0;
    }

    let mut initial_points = Vec::with_capacity(num_chains);
    let u0 = rng.uniform01() / (num_chains as f64);
    let mut idx = 0usize;
    for c in 0..num_chains {
        let target = u0 + (c as f64) / (num_chains as f64);
        while idx + 1 < cum.len() && cum[idx] < target {
            idx += 1;
        }
        initial_points.push(all_draws[idx].clone());
    }

    Ok(PathfinderResult {
        initial_points,
        best_elbo,
        pareto_k: psis.pareto_k,
        grad_evals: total_evals,
    })
}

struct SinglePathOutput {
    draws: Vec<Vec<f64>>,
    log_weights: Vec<f64>,
    best_elbo: f64,
    grad_evals: usize,
}

fn run_single_path<M: LogPosterior>(
    model: &M,
    path_idx: usize,
    config: &PathfinderConfig,
) -> Result<SinglePathOutput> {
    let d = model.dim();
    let mut rng = Rng::from_seed(
        (config.seed ^ 0xa901_b30c_d15e_ae31)
            .wrapping_add((path_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
    );
    let mut tape = Tape::with_capacity(1024);
    let mut grad_lp = vec![0.0; d];
    let mut grad_trial = vec![0.0; d];

    // Find a valid starting point with finite log-posterior and gradient
    let mut x = vec![0.0; d];
    let mut lp = f64::NEG_INFINITY;
    for attempt in 0..16 {
        let scale = if attempt == 0 {
            config.init_radius
        } else {
            config.init_radius * (0.5f64).powi(attempt / 2)
        };
        for xi in &mut x {
            *xi = (2.0 * rng.uniform01() - 1.0) * scale;
        }
        if let Ok(val) = model.log_prob_and_grad(&x, &mut tape, &mut grad_lp) {
            if val.is_finite() && grad_lp.iter().all(|g| g.is_finite()) {
                lp = val;
                break;
            }
        }
    }
    if !lp.is_finite() {
        x.fill(0.0);
        lp = model.log_prob_and_grad(&x, &mut tape, &mut grad_lp)?;
    }

    let mut grad_evals = 1usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(config.history_size);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(config.history_size);
    let mut alpha = vec![1.0; d];

    let mut best_elbo = f64::NEG_INFINITY;
    let mut best_gauss: Option<LowRankGauss> = None;

    for _iter in 0..config.max_lbfgs_iters {
        // Record candidate variational Gaussian and estimate ELBO
        if let Ok(gauss) = LowRankGauss::from_lbfgs(&x, &grad_lp, &alpha, &s_hist, &y_hist) {
            let mut elbo_sum = 0.0;
            let mut valid_k = 0usize;
            for _ in 0..config.num_elbo_draws {
                let (theta, log_q) = gauss.sample_and_log_q(&mut rng);
                if let Ok(lp_k) = model.log_prob_and_grad(&theta, &mut tape, &mut grad_trial) {
                    grad_evals += 1;
                    let diff = lp_k - log_q;
                    if diff.is_finite() {
                        elbo_sum += diff;
                        valid_k += 1;
                    }
                } else {
                    grad_evals += 1;
                }
            }
            if valid_k == config.num_elbo_draws {
                let elbo = elbo_sum / (valid_k as f64);
                if elbo > best_elbo {
                    best_elbo = elbo;
                    best_gauss = Some(gauss);
                }
            }
        }

        // L-BFGS two-loop recursion minimizing f(x) = -log_p(x), g_f = -grad_lp
        let g_neg: Vec<f64> = grad_lp.iter().map(|&g| -g).collect();
        let dir = lbfgs_direction(&g_neg, &alpha, &s_hist, &y_hist);
        let dir_dot_g = dot(&dir, &g_neg);
        let search_dir = if dir_dot_g < 0.0 && dir.iter().all(|v| v.is_finite()) {
            dir
        } else {
            grad_lp.clone()
        };

        let g_norm2 = dot(&grad_lp, &grad_lp);
        if g_norm2.sqrt() < 1e-6 {
            break;
        }

        // Backtracking Armijo line search on log_p (ascent along search_dir)
        let slope = dot(&grad_lp, &search_dir);
        // Bound the first change in any coordinate before Armijo backtracking.
        let mut step_size = 1.0 / search_dir.iter().map(|x| x.abs()).fold(1.0, f64::max);
        let mut accepted = false;
        let mut x_next = vec![0.0; d];
        let mut lp_next = lp;

        for _ in 0..20 {
            for i in 0..d {
                x_next[i] = x[i] + step_size * search_dir[i];
            }
            if let Ok(val) = model.log_prob_and_grad(&x_next, &mut tape, &mut grad_trial) {
                grad_evals += 1;
                if val.is_finite()
                    && grad_trial.iter().all(|g| g.is_finite())
                    && val >= lp + 1e-4 * step_size * slope.max(0.0)
                {
                    lp_next = val;
                    accepted = true;
                    break;
                }
            } else {
                grad_evals += 1;
            }
            step_size *= 0.5;
        }

        if !accepted {
            break;
        }

        let s_k: Vec<f64> = (0..d).map(|i| x_next[i] - x[i]).collect();
        let y_k: Vec<f64> = (0..d).map(|i| grad_lp[i] - grad_trial[i]).collect();
        let sy = dot(&s_k, &y_k);
        let yy = dot(&y_k, &y_k);

        if sy > 1e-10 * dot(&s_k, &s_k).sqrt() * yy.sqrt() && yy > 1e-20 {
            // Exact diagonal of BFGS inverse-Hessian update (guaranteed > 0 when sy > 0)
            let rho = 1.0 / sy;
            if s_hist.is_empty() {
                alpha.fill((sy / yy).clamp(1e-8, 1e4));
            }
            let y_alpha_y: f64 = (0..d).map(|i| y_k[i] * alpha[i] * y_k[i]).sum();
            let theta_diag = sy / yy;
            let mut next_alpha = vec![theta_diag; d];
            for i in 0..d {
                let s_i = s_k[i];
                let y_i = y_k[i];
                let a_i = alpha[i];
                let upd =
                    a_i - 2.0 * rho * s_i * y_i * a_i + rho * s_i * s_i * (1.0 + rho * y_alpha_y);
                if upd.is_finite() && upd > 0.0 {
                    next_alpha[i] = upd.clamp(1e-8, 1e4);
                }
            }
            alpha = next_alpha;

            if s_hist.len() >= config.history_size {
                s_hist.remove(0);
                y_hist.remove(0);
            }
            s_hist.push(s_k);
            y_hist.push(y_k);
        }

        x = x_next;
        lp = lp_next;
        grad_lp.copy_from_slice(&grad_trial);
    }

    // Fallback Gaussian at final iterate if no candidate ELBO succeeded
    let final_gauss = match best_gauss {
        Some(g) => g,
        None => LowRankGauss::from_lbfgs(&x, &grad_lp, &alpha, &s_hist, &y_hist)?,
    };

    let mut draws = Vec::with_capacity(config.draws_per_path);
    let mut log_weights = Vec::with_capacity(config.draws_per_path);
    for _ in 0..config.draws_per_path {
        let (theta, log_q) = final_gauss.sample_and_log_q(&mut rng);
        if let Ok(lp_d) = model.log_prob_and_grad(&theta, &mut tape, &mut grad_trial) {
            grad_evals += 1;
            let lw = lp_d - log_q;
            if lw.is_finite() {
                draws.push(theta);
                log_weights.push(lw);
            }
        } else {
            grad_evals += 1;
        }
    }

    Ok(SinglePathOutput {
        draws,
        log_weights,
        best_elbo,
        grad_evals,
    })
}

fn lbfgs_direction(
    g_neg: &[f64],
    alpha: &[f64],
    s_hist: &[Vec<f64>],
    y_hist: &[Vec<f64>],
) -> Vec<f64> {
    let m = s_hist.len();
    let d = g_neg.len();
    let mut q = g_neg.to_vec();
    let mut alphas = vec![0.0; m];
    let mut rhos = vec![0.0; m];

    for i in (0..m).rev() {
        let sy = dot(&s_hist[i], &y_hist[i]);
        let rho = if sy.abs() > 1e-14 { 1.0 / sy } else { 0.0 };
        rhos[i] = rho;
        let a = rho * dot(&s_hist[i], &q);
        alphas[i] = a;
        for j in 0..d {
            q[j] -= a * y_hist[i][j];
        }
    }

    let mut r = vec![0.0; d];
    for j in 0..d {
        r[j] = alpha[j] * q[j];
    }

    for i in 0..m {
        let b = rhos[i] * dot(&y_hist[i], &r);
        let diff = alphas[i] - b;
        for j in 0..d {
            r[j] += diff * s_hist[i][j];
        }
    }

    for v in &mut r {
        *v = -*v;
    }
    r
}
