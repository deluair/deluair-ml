//! Herbst-Schorfheide (2014/2015) Adaptive Tempered Sequential Monte Carlo (SMC).
//!
//! Features parallel particle clouds (`std::thread::scope`, 10k–100k+ particles),
//! ESS-targeted adaptive tempering schedule $\phi_n \in [0, 1]$, systematic and stratified
//! resampling, preconditioned HMC and adaptive-covariance Block-RWMH mutation kernels,
//! and estimated log marginal data density $\log p(Y)$ + Bayes factor computation.

use crate::ad::Tape;
use crate::diag::{model_loo, PsisLooResult};
use crate::error::{HmcSmcError, HmcSmcResult};
use crate::math::{
    cholesky_with_jitter, dense_mat_vec, log_sum_exp, lower_mat_vec, resolve_threads, Rng,
};
use crate::models::ProbModel;

/// Particle resampling strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResamplingMethod {
    /// Kitagawa (1996) systematic resampling with $O(M)$ variance reduction.
    Systematic,
    /// Stratified resampling with independent uniform draws per stratum.
    Stratified,
}

/// Particle mutation MCMC kernel at each tempering stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationKernel {
    /// Adaptive-covariance Block Random-Walk Metropolis-Hastings (Herbst-Schorfheide 2014/2015).
    Rwmh,
    /// Covariance-preconditioned Hamiltonian Monte Carlo using reverse-mode AD tempered gradients.
    Hmc,
}

/// Configuration for Herbst-Schorfheide Adaptive Tempered SMC.
#[derive(Debug, Clone)]
pub struct SmcConfig {
    /// Number of parallel particles (e.g. `4_096` to `100_000`).
    pub n_particles: usize,
    /// Target normalized Effective Sample Size ratio $\alpha_{\text{ESS}} \in (0, 1)$ (default `0.5`).
    pub ess_target_ratio: f64,
    /// Resample whenever $\text{ESS} / M < \text{resample\_threshold}$ (default `0.75`).
    pub resample_threshold: f64,
    /// Resampling algorithm (`Systematic` or `Stratified`).
    pub resampling: ResamplingMethod,
    /// Mutation kernel (`Hmc` or `Rwmh`).
    pub mutation_kernel: MutationKernel,
    /// Number of MCMC mutation steps per particle per tempering stage (default `2` for HMC, `3` for RWMH).
    pub n_mutation_steps: usize,
    /// Number of leapfrog steps per HMC mutation step (default `5`).
    pub n_leapfrog: usize,
    /// Number of parameter blocks for Block-RWMH (`1` = full covariance block).
    pub n_blocks: usize,
    /// Maximum tempering stages safety bound (default `200`).
    pub max_stages: usize,
    /// Initial RWMH proposal scale $c_0$ (default `0.5`).
    pub init_rwmh_scale: f64,
    /// Initial HMC mutation step size $\epsilon_0$ (default `0.15`).
    pub init_hmc_step_size: f64,
    /// Base deterministic PRNG seed.
    pub seed: u64,
    /// Worker threads (`0` = `available_parallelism()`, `1` = single-threaded).
    pub threads: usize,
    /// Whether to compute PSIS-LOO on final posterior particles.
    pub compute_loo: bool,
}

impl Default for SmcConfig {
    fn default() -> Self {
        Self {
            n_particles: 4096,
            ess_target_ratio: 0.5,
            resample_threshold: 0.75,
            resampling: ResamplingMethod::Systematic,
            mutation_kernel: MutationKernel::Hmc,
            n_mutation_steps: 2,
            n_leapfrog: 5,
            n_blocks: 1,
            max_stages: 200,
            init_rwmh_scale: 0.5,
            init_hmc_step_size: 0.15,
            seed: 42,
            threads: 0,
            compute_loo: false,
        }
    }
}

/// Summary diagnostics for a single SMC tempering stage.
#[derive(Debug, Clone)]
pub struct SmcStageInfo {
    /// Stage index (`0` = prior, `1..` = tempered stages).
    pub stage: usize,
    /// Tempering exponent $\phi_n \in [0, 1]$.
    pub phi: f64,
    /// Effective Sample Size before resampling at this stage.
    pub ess: f64,
    /// Whether resampling occurred at this stage.
    pub resampled: bool,
    /// Mutation acceptance rate during this stage.
    pub accept_rate: f64,
    /// Incremental log marginal likelihood contribution at this stage.
    pub log_z_increment: f64,
}

/// Posterior summary for a single parameter from weighted SMC particles.
#[derive(Debug, Clone)]
pub struct SmcParamSummary {
    /// Parameter name.
    pub name: String,
    /// Weighted posterior mean.
    pub mean: f64,
    /// Weighted posterior standard deviation.
    pub sd: f64,
    /// 5th percentile.
    pub q05: f64,
    /// Median (50th percentile).
    pub q50: f64,
    /// 95th percentile.
    pub q95: f64,
}

/// Complete output from Herbst-Schorfheide Adaptive Tempered SMC.
#[derive(Debug, Clone)]
pub struct SmcResult {
    /// Final constrained particle vectors `[particle][dim]`.
    pub particles: Vec<Vec<f64>>,
    /// Final unconstrained particle vectors `[particle][dim]`.
    pub unconstrained_particles: Vec<Vec<f64>>,
    /// Final normalized particle weights summing to `1.0`.
    pub weights: Vec<f64>,
    /// Final Effective Sample Size.
    pub final_ess: f64,
    /// Estimated Herbst-Schorfheide log marginal data density $\log \hat{p}(Y)$.
    pub log_marginal_likelihood: f64,
    /// Per-stage schedule and diagnostic trace.
    pub stages: Vec<SmcStageInfo>,
    /// Posterior summary per parameter.
    pub summaries: Vec<SmcParamSummary>,
    /// Optional PSIS-LOO result.
    pub psis_loo: Option<PsisLooResult>,
}

/// Computes log Bayes factor $\log \text{BF}_{12} = \log p(Y \mid M_1) - \log p(Y \mid M_2)$.
pub fn log_bayes_factor(model1: &SmcResult, model2: &SmcResult) -> f64 {
    model1.log_marginal_likelihood - model2.log_marginal_likelihood
}

// Subtract the maximum before exponentiation. Reuse the same buffer at every
// bisection point and normalize only the selected weights.
fn solve_next_phi(
    log_w: &[f64],
    ll: &[f64],
    prev: f64,
    target: f64,
) -> HmcSmcResult<(f64, Vec<f64>, f64, f64)> {
    let mut w = vec![0.; ll.len()];
    let old = log_sum_exp(log_w);
    let mut lo = prev;
    let mut hi = 1.;
    let mut phi = 1.;
    for _ in 0..1100 {
        let mut max = f64::NEG_INFINITY;
        for ((v, &a), &b) in w.iter_mut().zip(log_w).zip(ll) {
            *v = a + (phi - prev) * b;
            max = max.max(*v);
        }
        let (mut sum, mut sq) = (0., 0.);
        for v in &mut w {
            *v = (*v - max).exp();
            sum += *v;
            sq += *v * *v;
        }
        let ess = sum * sum / sq;
        let inc = max + (sum.ln() - old);
        if !ess.is_finite() || !inc.is_finite() {
            break;
        }
        if (phi == 1. && ess >= target) || (ess - target).abs() <= 1e-7 * target {
            for v in &mut w {
                *v /= sum
            }
            return Ok((phi, w, ess, inc));
        }
        if ess > target {
            lo = phi
        } else {
            hi = phi
        }
        let mid = lo + 0.5 * (hi - lo);
        if mid == lo || mid == hi {
            if lo == prev {
                break;
            }
            phi = lo;
            // The best representable temperature can miss the requested tolerance.
            if ess >= target {
                for v in &mut w {
                    *v /= sum
                }
                return Ok((phi, w, ess, inc));
            }
        } else {
            phi = mid
        }
    }
    Err(HmcSmcError::NumericalFailure(
        "nonfinite weights or no representable temperature increment".into(),
    ))
}

fn resample_indices(
    weights: &[f64],
    method: ResamplingMethod,
    rng: &mut Rng,
    count: usize,
) -> Vec<usize> {
    let m = weights.len();
    let mut indices = vec![0usize; count];
    if m == 0 {
        return indices;
    }
    let mut cdf = Vec::with_capacity(m);
    let mut acc = 0.0;
    for &w in weights {
        acc += w;
        cdf.push(acc);
    }
    let total = acc.max(1e-30);
    for v in &mut cdf {
        *v /= total;
    }
    cdf[m - 1] = 1.0;

    let mf = count as f64;
    match method {
        ResamplingMethod::Systematic => {
            let u0 = rng.next_f64() / mf;
            let mut j = 0usize;
            for (i, idx_out) in indices.iter_mut().enumerate() {
                let target = u0 + (i as f64) / mf;
                while j + 1 < m && cdf[j] <= target {
                    j += 1;
                }
                *idx_out = j;
            }
        }
        ResamplingMethod::Stratified => {
            let mut j = 0usize;
            for (i, idx_out) in indices.iter_mut().enumerate() {
                let target = ((i as f64) + rng.next_f64()) / mf;
                while j + 1 < m && cdf[j] <= target {
                    j += 1;
                }
                *idx_out = j;
            }
        }
    }
    indices
}

fn weighted_covariance_chol(
    particles: &[f64],
    weights: &[f64],
    m: usize,
    d: usize,
) -> HmcSmcResult<(Vec<f64>, Vec<f64>)> {
    let mut mean = vec![0.0; d];
    for p in 0..m {
        let wp = weights[p];
        let row = &particles[p * d..(p + 1) * d];
        for j in 0..d {
            mean[j] += wp * row[j];
        }
    }
    let mut cov = vec![0.0; d * d];
    for p in 0..m {
        let wp = weights[p];
        let row = &particles[p * d..(p + 1) * d];
        for i in 0..d {
            let di = row[i] - mean[i];
            for j in 0..=i {
                let v = wp * di * (row[j] - mean[j]);
                cov[i * d + j] += v;
                if i != j {
                    cov[j * d + i] += v;
                }
            }
        }
    }
    // Regularize toward small scaled identity to ensure strict positive-definiteness
    for i in 0..d {
        cov[i * d + i] = (cov[i * d + i] + 1e-6).max(1e-6);
    }
    let chol = cholesky_with_jitter(&cov, d)?;
    Ok((cov, chol))
}

fn solve_upper_t_into(l: &[f64], b: &[f64], n: usize, x_out: &mut [f64]) -> bool {
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= l[j * n + i] * x_out[j];
        }
        let diag = l[i * n + i];
        if diag.abs() < 1e-30 {
            return false;
        }
        x_out[i] = sum / diag;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn mutate_particle_chunk_hmc(
    model: &dyn ProbModel,
    particles_chunk: &mut [f64],
    lp_chunk: &mut [f64],
    ll_chunk: &mut [f64],
    d: usize,
    phi: f64,
    cov: &[f64],
    chol: &[f64],
    step_size: f64,
    n_leapfrog: usize,
    n_steps: usize,
    rngs: &mut [Rng],
) -> HmcSmcResult<usize> {
    let count = lp_chunk.len();
    let mut tape = Tape::with_capacity(d * 20 + 64);
    let mut accepted_total = 0usize;
    let mut z = vec![0.0; d];
    let mut p = vec![0.0; d];
    let mut p_cur = vec![0.0; d];
    let mut q_prop = vec![0.0; d];
    let mut grad = vec![0.0; d];
    let mut grad_prop = vec![0.0; d];
    let mut v = vec![0.0; d];
    let half_eps = 0.5 * step_size;

    let kinetic = |p_vec: &[f64]| -> f64 {
        let mut acc = 0.0;
        for j in 0..d {
            let mut s = 0.0;
            for i in j..d {
                s += chol[i * d + j] * p_vec[i];
            }
            acc += s * s;
        }
        0.5 * acc
    };

    for idx in 0..count {
        let rng = &mut rngs[idx];
        let q_slice = &mut particles_chunk[idx * d..(idx + 1) * d];
        let mut cur_lp = lp_chunk[idx];
        let mut cur_ll = ll_chunk[idx];

        let (mut cur_target, _, _) =
            match model.log_tempered_grad(&mut tape, q_slice, phi, &mut grad) {
                Ok(v) => v,
                Err(_) => continue,
            };

        for _ in 0..n_steps {
            rng.fill_normal(&mut z);
            if !solve_upper_t_into(chol, &z, d, &mut p) {
                break;
            }
            let h0 = -cur_target + kinetic(&p);
            q_prop.copy_from_slice(q_slice);
            grad_prop.copy_from_slice(&grad);
            p_cur.copy_from_slice(&p);

            for j in 0..d {
                p_cur[j] += half_eps * grad_prop[j];
            }

            let mut prop_lp = cur_lp;
            let mut prop_ll = cur_ll;
            let mut prop_target = cur_target;
            let mut ok = true;

            for step in 0..n_leapfrog {
                dense_mat_vec(cov, &p_cur, d, &mut v);
                for j in 0..d {
                    q_prop[j] += step_size * v[j];
                    if !q_prop[j].is_finite() {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                match model.log_tempered_grad(&mut tape, &q_prop, phi, &mut grad_prop) {
                    Ok((t, lp, ll)) if t.is_finite() => {
                        prop_target = t;
                        prop_lp = lp;
                        prop_ll = ll;
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
                if step + 1 < n_leapfrog {
                    for j in 0..d {
                        p_cur[j] += step_size * grad_prop[j];
                    }
                } else {
                    for j in 0..d {
                        p_cur[j] += half_eps * grad_prop[j];
                    }
                }
            }

            if ok && p_cur.iter().all(|x| x.is_finite()) {
                let h1 = -prop_target + kinetic(&p_cur);
                let log_alpha = h0 - h1;
                if log_alpha.is_finite() && rng.next_f64().ln() < log_alpha.min(0.0) {
                    q_slice.copy_from_slice(&q_prop);
                    grad.copy_from_slice(&grad_prop);
                    cur_lp = prop_lp;
                    cur_ll = prop_ll;
                    cur_target = prop_target;
                    accepted_total += 1;
                }
            }
        }
        lp_chunk[idx] = cur_lp;
        ll_chunk[idx] = cur_ll;
    }

    Ok(accepted_total)
}

#[allow(clippy::too_many_arguments)]
fn mutate_particle_chunk_rwmh(
    model: &dyn ProbModel,
    particles_chunk: &mut [f64],
    lp_chunk: &mut [f64],
    ll_chunk: &mut [f64],
    d: usize,
    phi: f64,
    chol: &[f64],
    scale: f64,
    n_blocks: usize,
    n_steps: usize,
    rngs: &mut [Rng],
) -> HmcSmcResult<(usize, usize)> {
    let count = lp_chunk.len();
    let mut tape = Tape::with_capacity(d * 12 + 32);
    let mut accepted = 0usize;
    let mut attempts = 0usize;
    let mut z = vec![0.0; d];
    let mut delta = vec![0.0; d];
    let mut q_prop = vec![0.0; d];
    let blocks = n_blocks.clamp(1, d);
    let block_size = d.div_ceil(blocks);

    for idx in 0..count {
        let rng = &mut rngs[idx];
        let q_slice = &mut particles_chunk[idx * d..(idx + 1) * d];
        let mut cur_lp = lp_chunk[idx];
        let mut cur_ll = ll_chunk[idx];
        let mut cur_target = cur_lp + phi * cur_ll;

        for _ in 0..n_steps {
            if blocks == 1 {
                rng.fill_normal(&mut z);
                lower_mat_vec(chol, &z, d, &mut delta);
                for j in 0..d {
                    q_prop[j] = q_slice[j] + scale * delta[j];
                }
                attempts += 1;
                if let Ok((prop_lp, prop_ll)) = model.log_prior_and_lik(&mut tape, &q_prop) {
                    let prop_target = prop_lp + phi * prop_ll;
                    let log_a = prop_target - cur_target;
                    if log_a.is_finite() && rng.next_f64().ln() < log_a.min(0.0) {
                        q_slice.copy_from_slice(&q_prop);
                        cur_lp = prop_lp;
                        cur_ll = prop_ll;
                        cur_target = prop_target;
                        accepted += 1;
                    }
                }
            } else {
                // Random permutation / sequential block updates with scaled covariance
                for b in 0..blocks {
                    let b_start = b * block_size;
                    let b_end = (b_start + block_size).min(d);
                    if b_start >= b_end {
                        break;
                    }
                    rng.fill_normal(&mut z);
                    lower_mat_vec(chol, &z, d, &mut delta);
                    q_prop.copy_from_slice(q_slice);
                    let block_scale = scale * ((d as f64) / ((b_end - b_start) as f64)).sqrt();
                    for j in b_start..b_end {
                        q_prop[j] += block_scale * delta[j];
                    }
                    attempts += 1;
                    if let Ok((prop_lp, prop_ll)) = model.log_prior_and_lik(&mut tape, &q_prop) {
                        let prop_target = prop_lp + phi * prop_ll;
                        let log_a = prop_target - cur_target;
                        if log_a.is_finite() && rng.next_f64().ln() < log_a.min(0.0) {
                            q_slice.copy_from_slice(&q_prop);
                            cur_lp = prop_lp;
                            cur_ll = prop_ll;
                            cur_target = prop_target;
                            accepted += 1;
                        }
                    }
                }
            }
        }
        lp_chunk[idx] = cur_lp;
        ll_chunk[idx] = cur_ll;
    }

    Ok((accepted, attempts))
}

/// Runs Herbst-Schorfheide Adaptive Tempered SMC on `model` in parallel (`std::thread::scope`).
pub fn run_smc(model: &dyn ProbModel, config: &SmcConfig) -> HmcSmcResult<SmcResult> {
    if model.dim() == 0
        || config.n_particles.checked_mul(model.dim()).is_none()
        || config.max_stages == 0
        || config.n_mutation_steps == 0
        || !(0.0..=1.0).contains(&config.resample_threshold)
        || match config.mutation_kernel {
            MutationKernel::Hmc => {
                config.n_leapfrog == 0
                    || !config.init_hmc_step_size.is_finite()
                    || config.init_hmc_step_size <= 0.
            }
            MutationKernel::Rwmh => {
                config.n_blocks == 0
                    || !config.init_rwmh_scale.is_finite()
                    || config.init_rwmh_scale <= 0.
            }
        }
    {
        return Err(HmcSmcError::InvalidInput(
            "invalid SMC size, threshold or mutation configuration".into(),
        ));
    }
    if config.n_particles < 16 {
        return Err(HmcSmcError::InvalidInput(
            "run_smc requires n_particles >= 16".to_string(),
        ));
    }
    if !(0.0 < config.ess_target_ratio && config.ess_target_ratio < 1.0) {
        return Err(HmcSmcError::InvalidInput(
            "ess_target_ratio must be in (0, 1)".to_string(),
        ));
    }
    let m = config.n_particles;
    let d = model.dim();
    let n_threads = resolve_threads(config.threads).min(m);
    let mut master_rng = Rng::new(config.seed);

    let mut particles = vec![0.0; m * d];
    let mut log_prior = vec![0.0; m];
    let mut log_lik = vec![0.0; m];
    let mut log_weights = vec![0.0; m];

    // Stage 0: sample directly from prior phi_0 = 0 and evaluate log_prior / log_lik in parallel
    for p in 0..m {
        model.sample_prior(&mut master_rng, &mut particles[p * d..(p + 1) * d])?;
    }

    if n_threads <= 1 {
        let mut tape = Tape::with_capacity(d * 16 + 32);
        for p in 0..m {
            let (lp, ll) = model.log_prior_and_lik(&mut tape, &particles[p * d..(p + 1) * d])?;
            log_prior[p] = lp;
            log_lik[p] = ll;
        }
    } else {
        let chunk = m.div_ceil(n_threads);
        let mut results: Vec<HmcSmcResult<()>> = Vec::with_capacity(n_threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut p_rest = particles.as_slice();
            let mut lp_rest = log_prior.as_mut_slice();
            let mut ll_rest = log_lik.as_mut_slice();
            while !lp_rest.is_empty() {
                let take = chunk.min(lp_rest.len());
                let (p_slice, p_tail) = p_rest.split_at(take * d);
                let (lp_slice, lp_tail) = lp_rest.split_at_mut(take);
                let (ll_slice, ll_tail) = ll_rest.split_at_mut(take);
                p_rest = p_tail;
                lp_rest = lp_tail;
                ll_rest = ll_tail;
                handles.push(scope.spawn(move || -> HmcSmcResult<()> {
                    let mut tape = Tape::with_capacity(d * 16 + 32);
                    for i in 0..take {
                        let (lp, ll) =
                            model.log_prior_and_lik(&mut tape, &p_slice[i * d..(i + 1) * d])?;
                        lp_slice[i] = lp;
                        ll_slice[i] = ll;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(r) => results.push(r),
                    Err(_) => results.push(Err(HmcSmcError::NumericalFailure(
                        "SMC prior eval thread panicked".to_string(),
                    ))),
                }
            }
        });
        for r in results {
            r?;
        }
    }

    let mut stages = Vec::new();
    stages.push(SmcStageInfo {
        stage: 0,
        phi: 0.0,
        ess: m as f64,
        resampled: false,
        accept_rate: 1.0,
        log_z_increment: 0.0,
    });

    let mut phi = 0.0;
    let mut log_marginal_likelihood = 0.0;
    let target_ess = config.ess_target_ratio * (m as f64);
    let resample_cutoff = config.resample_threshold * m as f64;
    let mut rwmh_scale = config.init_rwmh_scale;
    let mut hmc_eps = config.init_hmc_step_size;
    let mut final_weights = vec![1.0 / (m as f64); m];
    let mut final_ess = m as f64;

    let mut stage_idx = 0usize;
    while phi < 1.0 && stage_idx < config.max_stages {
        stage_idx += 1;
        // If previous stage did not resample, target ESS is relative to current ESS
        let cur_ess_prev = final_ess;
        let stage_target_ess = (config.ess_target_ratio * cur_ess_prev).min(target_ess);
        let (phi_next, weights, ess, log_z_inc) =
            solve_next_phi(&log_weights, &log_lik, phi, stage_target_ess)?;
        let delta_phi = phi_next - phi;
        phi = phi_next;
        log_marginal_likelihood += log_z_inc;
        if !log_marginal_likelihood.is_finite() {
            return Err(HmcSmcError::NumericalFailure("evidence overflow".into()));
        }

        // Compute weighted covariance BEFORE resampling for accurate mutation proposal geometry
        let (cov, chol) = weighted_covariance_chol(&particles, &weights, m, d)?;

        let mut resampled = false;
        if ess < resample_cutoff {
            resampled = true;
            let idx = resample_indices(&weights, config.resampling, &mut master_rng, m);
            let mut new_particles = vec![0.0; m * d];
            let mut new_lp = vec![0.0; m];
            let mut new_ll = vec![0.0; m];
            for (new_i, &old_i) in idx.iter().enumerate() {
                new_particles[new_i * d..(new_i + 1) * d]
                    .copy_from_slice(&particles[old_i * d..(old_i + 1) * d]);
                new_lp[new_i] = log_prior[old_i];
                new_ll[new_i] = log_lik[old_i];
            }
            particles = new_particles;
            log_prior = new_lp;
            log_lik = new_ll;
            log_weights.fill(0.0);
            final_weights.fill(1.0 / (m as f64));
            final_ess = m as f64;
        } else {
            let log_z_prev = log_sum_exp(&log_weights);
            for i in 0..m {
                log_weights[i] = (log_weights[i] - log_z_prev) + delta_phi * log_lik[i];
            }
            final_weights = weights;
            final_ess = ess;
        }

        // Parallel MCMC mutation step across particle cloud (deterministic per-particle RNG)
        let mut particle_rngs: Vec<Rng> = (0..m)
            .map(|p| master_rng.fork(((stage_idx as u64) << 24) + p as u64 + 1))
            .collect();

        let (accepted_cnt, attempt_cnt) = match config.mutation_kernel {
            MutationKernel::Hmc => {
                let mut acc_sum = 0usize;
                if n_threads <= 1 {
                    acc_sum += mutate_particle_chunk_hmc(
                        model,
                        &mut particles,
                        &mut log_prior,
                        &mut log_lik,
                        d,
                        phi,
                        &cov,
                        &chol,
                        hmc_eps,
                        config.n_leapfrog,
                        config.n_mutation_steps,
                        &mut particle_rngs,
                    )?;
                } else {
                    let chunk = m.div_ceil(n_threads);
                    let mut results: Vec<HmcSmcResult<usize>> = Vec::with_capacity(n_threads);
                    std::thread::scope(|scope| {
                        let mut handles = Vec::new();
                        let mut p_rest = particles.as_mut_slice();
                        let mut lp_rest = log_prior.as_mut_slice();
                        let mut ll_rest = log_lik.as_mut_slice();
                        let mut rng_rest = particle_rngs.as_mut_slice();
                        while !lp_rest.is_empty() {
                            let take = chunk.min(lp_rest.len());
                            let (p_slice, p_tail) = p_rest.split_at_mut(take * d);
                            let (lp_slice, lp_tail) = lp_rest.split_at_mut(take);
                            let (ll_slice, ll_tail) = ll_rest.split_at_mut(take);
                            let (rng_slice, rng_tail) = rng_rest.split_at_mut(take);
                            p_rest = p_tail;
                            lp_rest = lp_tail;
                            ll_rest = ll_tail;
                            rng_rest = rng_tail;
                            let cov_ref = &cov;
                            let chol_ref = &chol;
                            handles.push(scope.spawn(move || {
                                mutate_particle_chunk_hmc(
                                    model,
                                    p_slice,
                                    lp_slice,
                                    ll_slice,
                                    d,
                                    phi,
                                    cov_ref,
                                    chol_ref,
                                    hmc_eps,
                                    config.n_leapfrog,
                                    config.n_mutation_steps,
                                    rng_slice,
                                )
                            }));
                        }
                        for h in handles {
                            match h.join() {
                                Ok(r) => results.push(r),
                                Err(_) => results.push(Err(HmcSmcError::NumericalFailure(
                                    "SMC HMC mutation thread panicked".to_string(),
                                ))),
                            }
                        }
                    });
                    for r in results {
                        acc_sum += r?;
                    }
                }
                (acc_sum, m * config.n_mutation_steps)
            }
            MutationKernel::Rwmh => {
                let mut acc_sum = 0usize;
                let mut att_sum = 0usize;
                if n_threads <= 1 {
                    let (a, t) = mutate_particle_chunk_rwmh(
                        model,
                        &mut particles,
                        &mut log_prior,
                        &mut log_lik,
                        d,
                        phi,
                        &chol,
                        rwmh_scale,
                        config.n_blocks,
                        config.n_mutation_steps,
                        &mut particle_rngs,
                    )?;
                    acc_sum += a;
                    att_sum += t;
                } else {
                    let chunk = m.div_ceil(n_threads);
                    let mut results: Vec<HmcSmcResult<(usize, usize)>> =
                        Vec::with_capacity(n_threads);
                    std::thread::scope(|scope| {
                        let mut handles = Vec::new();
                        let mut p_rest = particles.as_mut_slice();
                        let mut lp_rest = log_prior.as_mut_slice();
                        let mut ll_rest = log_lik.as_mut_slice();
                        let mut rng_rest = particle_rngs.as_mut_slice();
                        while !lp_rest.is_empty() {
                            let take = chunk.min(lp_rest.len());
                            let (p_slice, p_tail) = p_rest.split_at_mut(take * d);
                            let (lp_slice, lp_tail) = lp_rest.split_at_mut(take);
                            let (ll_slice, ll_tail) = ll_rest.split_at_mut(take);
                            let (rng_slice, rng_tail) = rng_rest.split_at_mut(take);
                            p_rest = p_tail;
                            lp_rest = lp_tail;
                            ll_rest = ll_tail;
                            rng_rest = rng_tail;
                            let chol_ref = &chol;
                            handles.push(scope.spawn(move || {
                                mutate_particle_chunk_rwmh(
                                    model,
                                    p_slice,
                                    lp_slice,
                                    ll_slice,
                                    d,
                                    phi,
                                    chol_ref,
                                    rwmh_scale,
                                    config.n_blocks,
                                    config.n_mutation_steps,
                                    rng_slice,
                                )
                            }));
                        }
                        for h in handles {
                            match h.join() {
                                Ok(r) => results.push(r),
                                Err(_) => results.push(Err(HmcSmcError::NumericalFailure(
                                    "SMC RWMH mutation thread panicked".to_string(),
                                ))),
                            }
                        }
                    });
                    for r in results {
                        let (a, t) = r?;
                        acc_sum += a;
                        att_sum += t;
                    }
                }
                (acc_sum, att_sum)
            }
        };

        let accept_rate = if attempt_cnt > 0 {
            (accepted_cnt as f64) / (attempt_cnt as f64)
        } else {
            0.0
        };

        // Herbst-Schorfheide logistic adaptive proposal scaling for next stage
        match config.mutation_kernel {
            MutationKernel::Rwmh => {
                let target_a = 0.25;
                let adj = 0.95
                    + 0.10 * (16.0 * (accept_rate - target_a)).exp()
                        / (1.0 + (16.0 * (accept_rate - target_a)).exp());
                rwmh_scale = (rwmh_scale * adj).clamp(1e-4, 4.0);
            }
            MutationKernel::Hmc => {
                let target_a = 0.70;
                let adj = 0.90
                    + 0.20 * (12.0 * (accept_rate - target_a)).exp()
                        / (1.0 + (12.0 * (accept_rate - target_a)).exp());
                hmc_eps = (hmc_eps * adj).clamp(1e-5, 2.0);
            }
        }

        stages.push(SmcStageInfo {
            stage: stage_idx,
            phi,
            ess,
            resampled,
            accept_rate,
            log_z_increment: log_z_inc,
        });
    }

    if phi != 1.0 {
        return Err(HmcSmcError::ConvergenceFailure(format!(
            "SMC reached max_stages ({}) at phi={phi:.6}",
            config.max_stages
        )));
    }

    let mut unconstrained_particles = Vec::with_capacity(m);
    let mut constrained_particles = Vec::with_capacity(m);
    for p in 0..m {
        let row = particles[p * d..(p + 1) * d].to_vec();
        constrained_particles.push(model.to_constrained(&row));
        unconstrained_particles.push(row);
    }

    let names = model.param_names();
    let mut summaries = Vec::with_capacity(d);
    for (j, pname) in names.iter().enumerate() {
        let mut mean = 0.0;
        for p in 0..m {
            mean += final_weights[p] * constrained_particles[p][j];
        }
        let mut var = 0.0;
        for p in 0..m {
            let diff = constrained_particles[p][j] - mean;
            var += final_weights[p] * diff * diff;
        }
        // Inverse weighted empirical CDF, without an extra Monte Carlo draw.
        let mut order: Vec<_> = (0..m).collect();
        order.sort_unstable_by(|&a, &b| {
            constrained_particles[a][j].total_cmp(&constrained_particles[b][j])
        });
        let quantile = |p: f64| {
            let mut sum = 0.;
            for &k in &order {
                sum += final_weights[k];
                if sum >= p {
                    return constrained_particles[k][j];
                }
            }
            constrained_particles[order[m - 1]][j]
        };
        summaries.push(SmcParamSummary {
            name: pname.clone(),
            mean,
            sd: var.sqrt(),
            q05: quantile(0.05),
            q50: quantile(0.50),
            q95: quantile(0.95),
        });
    }

    let psis_loo_res = if config.compute_loo && model.n_obs() > 0 {
        let draw_cnt = m.min(2000);
        let idx = resample_indices(
            &final_weights,
            ResamplingMethod::Systematic,
            &mut master_rng,
            draw_cnt,
        );
        let refs: Vec<_> = idx
            .iter()
            .map(|&k| unconstrained_particles[k].as_slice())
            .collect();
        Some(model_loo(model, &refs)?)
    } else {
        None
    };

    Ok(SmcResult {
        particles: constrained_particles,
        unconstrained_particles,
        weights: final_weights,
        final_ess,
        log_marginal_likelihood,
        stages,
        summaries,
        psis_loo: psis_loo_res,
    })
}
