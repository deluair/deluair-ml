//! Batched ChEES-HMC (Hoffman, Radul & Sountsov 2021) for massively parallel multi-chain
//! Structure-of-Arrays (SoA) execution across 100s–1,000s of simultaneous chains.
//!
//! Combines Halton quasi-random trajectory jitter, harmonic-mean step-size dual averaging,
//! Adam-based ChEES (Change in Estimator of the Expected Square) trajectory-length optimization,
//! and ensemble diagonal/dense mass-matrix adaptation.

use crate::ad::Tape;
use crate::diag::{e_bfmi, model_loo, summarize_parameter, ParamDiag, PsisLooResult};
use crate::error::{HmcSmcError, HmcSmcResult};
use crate::hmc::MetricType;
use crate::math::{
    cholesky_with_jitter, dense_mat_vec, halton_1d, resolve_threads, solve_momentum, Rng,
};
use crate::models::ProbModel;

/// Configuration for batched ChEES-HMC sampling.
#[derive(Debug, Clone)]
pub struct CheesConfig {
    /// Number of simultaneous chains (typically `64`–`2048`).
    pub n_chains: usize,
    /// Warmup iterations for step-size, mass-matrix, and ChEES trajectory adaptation.
    pub n_warmup: usize,
    /// Post-warmup sampling iterations per chain.
    pub n_samples: usize,
    /// Initial leapfrog step size.
    pub init_step_size: f64,
    /// Initial total trajectory length $T_0$.
    pub init_trajectory_length: f64,
    /// Target harmonic-mean acceptance probability (default `0.651`).
    pub target_accept: f64,
    /// Maximum leapfrog steps per trajectory (safety cap, default `128`).
    pub max_leapfrog: usize,
    /// Adam learning rate for $\log T$ ChEES optimization (default `0.05`).
    pub chees_lr: f64,
    /// Mass-matrix adaptation structure (`Unit`, `Diagonal`, or `Dense`).
    pub metric: MetricType,
    /// Base deterministic PRNG seed.
    pub seed: u64,
    /// Number of worker threads (`0` = `available_parallelism()`, `1` = single-threaded).
    pub threads: usize,
    /// Whether to compute PSIS-LOO after sampling.
    pub compute_loo: bool,
}

impl Default for CheesConfig {
    fn default() -> Self {
        Self {
            n_chains: 128,
            n_warmup: 250,
            n_samples: 250,
            init_step_size: 0.05,
            init_trajectory_length: 0.5,
            target_accept: 0.651,
            max_leapfrog: 128,
            chees_lr: 0.05,
            metric: MetricType::Diagonal,
            seed: 42,
            threads: 0,
            compute_loo: false,
        }
    }
}

/// Complete output from batched ChEES-HMC sampling.
#[derive(Debug, Clone)]
pub struct CheesResult {
    /// Constrained posterior draws `[chain][sample][dim]`.
    pub draws: Vec<Vec<Vec<f64>>>,
    /// Unconstrained posterior draws `[chain][sample][dim]`.
    pub unconstrained_draws: Vec<Vec<Vec<f64>>>,
    /// Final adapted step size $\bar{\epsilon}$.
    pub step_size: f64,
    /// Final adapted trajectory length $\bar{T}$.
    pub trajectory_length: f64,
    /// Mean acceptance rate across chains and post-warmup iterations.
    pub mean_accept: f64,
    /// Total divergent proposals post-warmup.
    pub n_divergences: usize,
    /// Total leapfrog gradient evaluations across all chains (warmup + sampling).
    pub total_leapfrog_steps: usize,
    /// E-BFMI per chain.
    pub e_bfmi: Vec<f64>,
    /// Per-parameter convergence diagnostics (Split-$\hat{R}$, Bulk-ESS, Tail-ESS).
    pub diagnostics: Vec<ParamDiag>,
    /// Optional PSIS-LOO diagnostic output.
    pub psis_loo: Option<PsisLooResult>,
}

struct SoAMetric {
    dim: usize,
    kind: MetricType,
    inv_diag: Vec<f64>,
    sqrt_m_diag: Vec<f64>,
    dense_cov: Vec<f64>,
    dense_chol: Vec<f64>,
}

impl SoAMetric {
    fn new(dim: usize, kind: MetricType) -> Self {
        let mut dense_cov = Vec::new();
        let mut dense_chol = Vec::new();
        if kind == MetricType::Dense {
            dense_cov = vec![0.0; dim * dim];
            dense_chol = vec![0.0; dim * dim];
            for i in 0..dim {
                dense_cov[i * dim + i] = 1.0;
                dense_chol[i * dim + i] = 1.0;
            }
        }
        Self {
            dim,
            kind,
            inv_diag: vec![1.0; dim],
            sqrt_m_diag: vec![1.0; dim],
            dense_cov,
            dense_chol,
        }
    }

    fn update_from_soa(&mut self, q_soa: &[f64], n_chains: usize) -> HmcSmcResult<()> {
        if n_chains < 4 {
            return Ok(());
        }
        let d = self.dim;
        let nf = n_chains as f64;
        let mut means = vec![0.0; d];
        for i in 0..d {
            let row = &q_soa[i * n_chains..(i + 1) * n_chains];
            means[i] = row.iter().sum::<f64>() / nf;
        }
        let scale = nf / (nf + 5.0);
        let floor = 1e-3 * (5.0 / (nf + 5.0));

        match self.kind {
            MetricType::Unit => Ok(()),
            MetricType::Diagonal => {
                for i in 0..d {
                    let row = &q_soa[i * n_chains..(i + 1) * n_chains];
                    let mu = means[i];
                    let var = row.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / (nf - 1.0);
                    let reg = (scale * var + floor).clamp(1e-8, 1e8);
                    self.inv_diag[i] = reg;
                    self.sqrt_m_diag[i] = (1.0 / reg).sqrt();
                }
                Ok(())
            }
            MetricType::Dense => {
                let mut cov = vec![0.0; d * d];
                for i in 0..d {
                    let ri = &q_soa[i * n_chains..(i + 1) * n_chains];
                    let mi = means[i];
                    for j in 0..=i {
                        let rj = &q_soa[j * n_chains..(j + 1) * n_chains];
                        let mj = means[j];
                        let mut s = 0.0;
                        for c in 0..n_chains {
                            s += (ri[c] - mi) * (rj[c] - mj);
                        }
                        let c_ij = scale * (s / (nf - 1.0));
                        cov[i * d + j] = c_ij;
                        cov[j * d + i] = c_ij;
                    }
                    cov[i * d + i] = (cov[i * d + i] + floor).max(1e-8);
                }
                let chol = cholesky_with_jitter(&cov, d)?;
                self.dense_cov = cov;
                self.dense_chol = chol;
                Ok(())
            }
        }
    }

    fn kinetic(&self, p: &[f64]) -> f64 {
        match self.kind {
            MetricType::Unit => 0.5 * p.iter().map(|&x| x * x).sum::<f64>(),
            MetricType::Diagonal => {
                0.5 * p
                    .iter()
                    .zip(self.inv_diag.iter())
                    .map(|(&pi, &mi)| mi * pi * pi)
                    .sum::<f64>()
            }
            MetricType::Dense => {
                let d = self.dim;
                let mut acc = 0.0;
                for j in 0..d {
                    let mut lt_p = 0.0;
                    for (i, &pi) in p.iter().enumerate().take(d).skip(j) {
                        lt_p += self.dense_chol[i * d + j] * pi;
                    }
                    acc += lt_p * lt_p;
                }
                0.5 * acc
            }
        }
    }

    fn velocity(&self, p: &[f64], v_out: &mut [f64]) {
        match self.kind {
            MetricType::Unit => v_out.copy_from_slice(p),
            MetricType::Diagonal => {
                for i in 0..self.dim {
                    v_out[i] = self.inv_diag[i] * p[i];
                }
            }
            MetricType::Dense => {
                dense_mat_vec(&self.dense_cov, p, self.dim, v_out);
            }
        }
    }

    fn sample_momentum(&self, rng: &mut Rng, p_out: &mut [f64]) -> HmcSmcResult<()> {
        match self.kind {
            MetricType::Unit => {
                rng.fill_normal(p_out);
                Ok(())
            }
            MetricType::Diagonal => {
                rng.fill_normal(p_out);
                for (out_v, &sd_v) in p_out.iter_mut().zip(self.sqrt_m_diag.iter()) {
                    *out_v *= sd_v;
                }
                Ok(())
            }
            MetricType::Dense => {
                rng.fill_normal(p_out);
                solve_momentum(&self.dense_chol, p_out)
            }
        }
    }
}

#[derive(Default)]
struct ChainStepOutcome {
    chain_idx: usize,
    q_prop: Vec<f64>,
    grad_prop: Vec<f64>,
    logp_prop: f64,
    h0: f64,
    accept_prob: f64,
    divergent: bool,
    accepted: bool,
    p_prop: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn evolve_chain_chunk(
    model: &dyn ProbModel,
    metric: &SoAMetric,
    q_soa: &[f64],
    grad_soa: &[f64],
    logp_arr: &[f64],
    n_chains: usize,
    start: usize,
    outcomes: &mut [ChainStepOutcome],
    n_leapfrog: usize,
    step_size: f64,
    rngs: &mut [Rng],
) -> HmcSmcResult<()> {
    let d = model.dim();
    let mut tape = Tape::with_capacity(d * 20 + 64);
    let mut v = vec![0.0; d];
    let half_eps = 0.5 * step_size;

    for (local, (rng, o)) in rngs.iter_mut().zip(outcomes).enumerate() {
        let q_cur = &mut o.q_prop;
        let grad_cur = &mut o.grad_prop;
        let p = &mut o.p_prop;
        let c = start + local;
        for i in 0..d {
            q_cur[i] = q_soa[i * n_chains + c];
            grad_cur[i] = grad_soa[i * n_chains + c];
        }
        let logp0 = logp_arr[c];
        metric.sample_momentum(rng, p)?;
        let h0 = -logp0 + metric.kinetic(p);
        let mut logp_cur = logp0;
        let mut ok = true;

        // Leapfrog integration of length n_leapfrog
        for i in 0..d {
            p[i] += half_eps * grad_cur[i];
        }
        for step in 0..n_leapfrog {
            metric.velocity(p, &mut v);
            for i in 0..d {
                q_cur[i] += step_size * v[i];
                if !q_cur[i].is_finite() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            match model.log_prob_grad(&mut tape, q_cur, grad_cur) {
                Ok(lp) if lp.is_finite() => logp_cur = lp,
                _ => {
                    ok = false;
                    break;
                }
            }
            if step + 1 < n_leapfrog {
                for i in 0..d {
                    p[i] += step_size * grad_cur[i];
                }
            } else {
                for i in 0..d {
                    p[i] += half_eps * grad_cur[i];
                }
            }
        }

        let (h1, divergent) = if ok && p.iter().all(|x| x.is_finite()) {
            let h_prop = -logp_cur + metric.kinetic(p);
            let dh = h_prop - h0;
            let div = !dh.is_finite() || dh > 1000.0;
            (h_prop, div)
        } else {
            (f64::INFINITY, true)
        };

        let accept_prob = if divergent {
            0.0
        } else {
            (h0 - h1).min(0.0).exp()
        };
        let accepted = !divergent && rng.next_f64() < accept_prob;

        o.chain_idx = c;
        o.logp_prop = logp_cur;
        o.h0 = h0;
        o.accept_prob = accept_prob;
        o.divergent = divergent;
        o.accepted = accepted;
    }
    Ok(())
}

/// Runs batched multi-chain ChEES-HMC on `model` using `std::thread::scope`.
pub fn run_chees(
    model: &dyn ProbModel,
    config: &CheesConfig,
    init_positions: Option<&[Vec<f64>]>,
) -> HmcSmcResult<CheesResult> {
    if config.n_chains == 0 || config.n_samples < 8 {
        return Err(HmcSmcError::InvalidInput(
            "run_chees requires n_chains >= 1 and n_samples >= 8".to_string(),
        ));
    }
    if config.max_leapfrog == 0 || !config.chees_lr.is_finite() || config.chees_lr <= 0. {
        return Err(HmcSmcError::InvalidInput(
            "run_chees requires max_leapfrog >= 1".to_string(),
        ));
    }
    if config.target_accept <= 0.0
        || config.target_accept >= 1.0
        || config.init_step_size <= 0.0
        || config.init_trajectory_length <= 0.0
        || !config.target_accept.is_finite()
        || !config.init_step_size.is_finite()
        || !config.init_trajectory_length.is_finite()
    {
        return Err(HmcSmcError::InvalidInput(
            "run_chees requires valid target_accept, init_step_size > 0, and init_trajectory_length > 0"
                .to_string(),
        ));
    }

    let d = model.dim();
    let c_cnt = config.n_chains;
    let mut q_soa = vec![0.0; d * c_cnt];
    let mut grad_soa = vec![0.0; d * c_cnt];
    let mut logp_arr = vec![0.0; c_cnt];

    let mut master_rng = Rng::new(config.seed);
    if let Some(inits) = init_positions {
        if inits.len() != c_cnt {
            return Err(HmcSmcError::DimensionMismatch(
                "init_positions length must match n_chains".to_string(),
            ));
        }
        for (c, v) in inits.iter().enumerate() {
            if v.len() != d {
                return Err(HmcSmcError::DimensionMismatch(
                    "init_position dimension mismatch".to_string(),
                ));
            }
            for i in 0..d {
                q_soa[i * c_cnt + c] = v[i];
            }
        }
    } else {
        for c in 0..c_cnt {
            for i in 0..d {
                q_soa[i * c_cnt + c] = 0.5 * master_rng.next_normal();
            }
        }
    }

    // Initialize logp and grad in SoA layout
    {
        let mut tape = Tape::with_capacity(d * 20 + 64);
        let mut q = vec![0.0; d];
        let mut g = vec![0.0; d];
        for c in 0..c_cnt {
            for i in 0..d {
                q[i] = q_soa[i * c_cnt + c];
            }
            let lp = model.log_prob_grad(&mut tape, &q, &mut g)?;
            logp_arr[c] = lp;
            for i in 0..d {
                grad_soa[i * c_cnt + c] = g[i];
            }
        }
    }

    let n_threads = resolve_threads(config.threads).min(c_cnt);
    let mut chain_rngs: Vec<Rng> = (0..c_cnt).map(|c| master_rng.fork(c as u64 + 1)).collect();
    let mut metric = SoAMetric::new(d, config.metric);

    // Nesterov Dual Averaging for harmonic-mean step size
    let mut eps = config.init_step_size;
    let mut mu_da = (10.0 * eps).ln();
    let mut log_eps_bar = eps.ln();
    let mut h_bar = 0.0;
    let mut da_iter = 0usize;

    // Adam state for ChEES log(T) optimization
    let mut log_traj = config.init_trajectory_length.ln();
    let mut log_traj_ema = log_traj;
    let mut adam_m = 0.0;
    let mut adam_v = 0.0;
    let mut adam_step = 0usize;

    let mut draws_unconstrained: Vec<Vec<Vec<f64>>> =
        vec![Vec::with_capacity(config.n_samples); c_cnt];
    let mut draws_constrained: Vec<Vec<Vec<f64>>> =
        vec![Vec::with_capacity(config.n_samples); c_cnt];
    let mut energies: Vec<Vec<f64>> = vec![Vec::with_capacity(config.n_samples); c_cnt];

    let mut accept_sum = 0.0;
    let mut n_divergences = 0usize;
    let mut total_leapfrog_steps = 0usize;

    let total_iters = config.n_warmup + config.n_samples;
    let metric_adapt_start = (config.n_warmup / 8).max(5);
    let metric_adapt_end = (3 * config.n_warmup) / 5;

    let mut all_outcomes: Vec<_> = (0..c_cnt)
        .map(|_| ChainStepOutcome {
            q_prop: vec![0.; d],
            grad_prop: vec![0.; d],
            p_prop: vec![0.; d],
            ..Default::default()
        })
        .collect();
    let mut velocity = vec![0.; d];
    for iter in 0..total_iters {
        let cur_traj = if iter < config.n_warmup {
            log_traj.exp()
        } else {
            log_traj_ema.exp()
        };
        let cur_eps = if iter < config.n_warmup {
            eps
        } else {
            log_eps_bar.exp()
        };

        let jitter = halton_1d(iter, 2);
        let t_k = jitter * cur_traj;
        let n_leapfrog = ((t_k / cur_eps).round() as usize).clamp(1, config.max_leapfrog);
        total_leapfrog_steps += n_leapfrog * c_cnt;

        let evolve = |start: usize, out: &mut [ChainStepOutcome], rngs: &mut [Rng]| {
            evolve_chain_chunk(
                model, &metric, &q_soa, &grad_soa, &logp_arr, c_cnt, start, out, n_leapfrog,
                cur_eps, rngs,
            )
        };
        if n_threads <= 1 {
            evolve(0, &mut all_outcomes, &mut chain_rngs)?;
        } else {
            let chunk = c_cnt.div_ceil(n_threads);
            std::thread::scope(|scope| -> HmcSmcResult<()> {
                let handles: Vec<_> = all_outcomes
                    .chunks_mut(chunk)
                    .zip(chain_rngs.chunks_mut(chunk))
                    .enumerate()
                    .map(|(i, (out, rng))| scope.spawn(move || evolve(i * chunk, out, rng)))
                    .collect();
                for h in handles {
                    h.join().map_err(|_| {
                        HmcSmcError::NumericalFailure("ChEES worker failed".into())
                    })??;
                }
                Ok(())
            })?;
        }

        if iter < config.n_warmup {
            // 1. Harmonic-mean acceptance dual averaging
            let mut inv_a_sum = 0.0;
            for o in &all_outcomes {
                let a = if o.divergent {
                    (-20.0_f64).exp()
                } else {
                    o.accept_prob.max((-20.0_f64).exp())
                };
                inv_a_sum += 1.0 / a;
            }
            let harm_accept = (c_cnt as f64) / inv_a_sum.max(1e-12);
            da_iter += 1;
            let m = da_iter as f64;
            let eta = 1.0 / (m + 10.0);
            h_bar = (1.0 - eta) * h_bar + eta * (config.target_accept - harm_accept);
            let log_eps = mu_da - (m.sqrt() / 0.05) * h_bar;
            let w = m.powf(-0.75);
            log_eps_bar = w * log_eps + (1.0 - w) * log_eps_bar;
            eps = log_eps.clamp(-14.0, 4.0).exp();

            // 2. ChEES gradient update for log(T)
            let mut mean_q = vec![0.0; d];
            let mut mean_qp = vec![0.0; d];
            let mut valid_cnt = 0.0;
            for o in &all_outcomes {
                let c = o.chain_idx;
                for i in 0..d {
                    mean_q[i] += q_soa[i * c_cnt + c];
                }
                if !o.divergent {
                    valid_cnt += 1.0;
                    for (mqp, &qp) in mean_qp.iter_mut().zip(o.q_prop.iter()) {
                        *mqp += qp;
                    }
                }
            }
            for i in 0..d {
                mean_q[i] /= c_cnt as f64;
                if valid_cnt > 0.0 {
                    mean_qp[i] /= valid_cnt;
                } else {
                    mean_qp[i] = mean_q[i];
                }
            }

            if iter >= metric_adapt_start {
                let mut chees_grad_sum = 0.0;
                let mut weight_sum = 0.0;
                for o in &all_outcomes {
                    if o.divergent || o.accept_prob <= 1e-12 {
                        continue;
                    }
                    let c = o.chain_idx;
                    let mut r2_cur = 0.0;
                    let mut r2_prop = 0.0;
                    let mut q_dot_p = 0.0;
                    metric.velocity(&o.p_prop, &mut velocity);
                    for i in 0..d {
                        let dq0 = q_soa[i * c_cnt + c] - mean_q[i];
                        let dq1 = o.q_prop[i] - mean_qp[i];
                        let m_diag = match metric.kind {
                            MetricType::Unit => 1.0,
                            MetricType::Diagonal => 1.0 / metric.inv_diag[i],
                            MetricType::Dense => 1.0 / metric.dense_cov[i * d + i].max(1e-8),
                        };
                        r2_cur += dq0 * dq0 * m_diag;
                        r2_prop += dq1 * dq1 * m_diag;
                        q_dot_p += dq1 * velocity[i] * m_diag;
                    }
                    let g_c = o.accept_prob * (r2_prop - r2_cur) * q_dot_p * t_k;
                    if g_c.is_finite() {
                        chees_grad_sum += g_c;
                        weight_sum += o.accept_prob;
                    }
                }
                if weight_sum > 1e-12 {
                    let grad_log_t = (chees_grad_sum / weight_sum).clamp(-1e4, 1e4);
                    adam_step += 1;
                    let b1 = 0.9;
                    let b2 = 0.999;
                    adam_m = b1 * adam_m + (1.0 - b1) * grad_log_t;
                    adam_v = b2 * adam_v + (1.0 - b2) * grad_log_t * grad_log_t;
                    let m_hat = adam_m / (1.0 - b1.powi(adam_step as i32));
                    let v_hat = adam_v / (1.0 - b2.powi(adam_step as i32));
                    let step = config.chees_lr * m_hat / (v_hat.sqrt() + 1e-8);
                    log_traj = (log_traj + step).clamp(-3.0, 4.5);
                    log_traj_ema = 0.85 * log_traj_ema + 0.15 * log_traj;
                }
            }
        }

        // Apply Metropolis accept/reject updates into SoA state
        for o in &all_outcomes {
            let c = o.chain_idx;
            if o.accepted {
                for i in 0..d {
                    q_soa[i * c_cnt + c] = o.q_prop[i];
                    grad_soa[i * c_cnt + c] = o.grad_prop[i];
                }
                logp_arr[c] = o.logp_prop;
            }
            if iter >= config.n_warmup {
                accept_sum += o.accept_prob;
                if o.divergent {
                    n_divergences += 1;
                }
                energies[c].push(o.h0);
                let mut q_c = Vec::with_capacity(d);
                for i in 0..d {
                    q_c.push(q_soa[i * c_cnt + c]);
                }
                draws_constrained[c].push(model.to_constrained(&q_c));
                draws_unconstrained[c].push(q_c);
            }
        }

        // Periodic ensemble mass-matrix adaptation during middle of warmup
        if iter < config.n_warmup
            && config.metric != MetricType::Unit
            && iter >= metric_adapt_start
            && iter <= metric_adapt_end
            && (iter == metric_adapt_end || (iter - metric_adapt_start).is_multiple_of(20))
        {
            metric.update_from_soa(&q_soa, c_cnt)?;
            // Reset dual averaging baseline cleanly after metric rescaling
            mu_da = (10.0 * eps).ln();
            log_eps_bar = eps.ln();
            h_bar = 0.0;
            da_iter = 0;
        }
    }

    let final_eps = log_eps_bar.exp();
    let final_traj = log_traj_ema.exp();
    let mean_accept = accept_sum / ((c_cnt * config.n_samples) as f64);
    let e_bfmi_vec: Vec<f64> = energies.iter().map(|e| e_bfmi(e)).collect();

    let names = model.param_names();
    let mut diagnostics = Vec::with_capacity(d);
    for (p_idx, pname) in names.iter().enumerate() {
        let mut chain_series: Vec<Vec<f64>> = Vec::with_capacity(c_cnt);
        for ch in draws_constrained.iter().take(c_cnt) {
            chain_series.push(ch.iter().map(|row| row[p_idx]).collect());
        }
        let slices: Vec<&[f64]> = chain_series.iter().map(Vec::as_slice).collect();
        diagnostics.push(summarize_parameter(pname.clone(), &slices)?);
    }

    let psis_loo_res = if config.compute_loo && model.n_obs() > 0 {
        let refs: Vec<_> = draws_unconstrained
            .iter()
            .flatten()
            .map(Vec::as_slice)
            .collect();
        Some(model_loo(model, &refs)?)
    } else {
        None
    };

    Ok(CheesResult {
        draws: draws_constrained,
        unconstrained_draws: draws_unconstrained,
        step_size: final_eps,
        trajectory_length: final_traj,
        mean_accept,
        n_divergences,
        total_leapfrog_steps,
        e_bfmi: e_bfmi_vec,
        diagnostics,
        psis_loo: psis_loo_res,
    })
}
