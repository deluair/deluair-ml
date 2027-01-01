//! Multi-chain Batched Dynamic NUTS (Betancourt 2017 multinomial Dynamic HMC) with Nesterov
//! dual averaging and Stan windowed diagonal/dense mass-matrix adaptation.

use crate::ad::Tape;
use crate::diag::{e_bfmi, model_loo, summarize_parameter, ParamDiag, PsisLooResult};
use crate::error::{HmcSmcError, HmcSmcResult};
use crate::math::{
    cholesky_with_jitter, dense_mat_vec, log_sum_exp, resolve_threads, solve_momentum, Rng,
    WelfordCov,
};
use crate::models::ProbModel;

/// Mass matrix (inverse metric) adaptation structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricType {
    /// Unit identity metric $M = I$ (no metric adaptation).
    Unit,
    /// Diagonal inverse mass matrix $M^{-1} = \operatorname{diag}(d_1, \dots, d_D)$.
    Diagonal,
    /// Dense inverse mass matrix $M^{-1} = \hat{\Sigma}$.
    Dense,
}

/// Configuration for batched Dynamic NUTS sampling.
#[derive(Debug, Clone)]
pub struct NutsConfig {
    /// Number of parallel MCMC chains (scales from 1 to 1,000+).
    pub n_chains: usize,
    /// Warmup adaptation iterations per chain.
    pub n_warmup: usize,
    /// Post-warmup sampling iterations per chain.
    pub n_samples: usize,
    /// Initial leapfrog step size (if `<= 0.0`, automatically found via heuristic).
    pub init_step_size: f64,
    /// Target Metropolis acceptance statistic $\delta \in (0, 1)$ (default `0.8`).
    pub target_accept: f64,
    /// Maximum tree depth ($2^{\text{max\_treedepth}}$ max leapfrog steps, default `10`).
    pub max_treedepth: usize,
    /// Inverse mass matrix metric type (`Diagonal` or `Dense`).
    pub metric: MetricType,
    /// Base deterministic PRNG seed.
    pub seed: u64,
    /// Number of worker threads (`0` = `available_parallelism()`, `1` = single-threaded).
    pub threads: usize,
    /// Whether to compute pointwise log-likelihoods and PSIS-LOO after sampling.
    pub compute_loo: bool,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 500,
            n_samples: 500,
            init_step_size: 0.0,
            target_accept: 0.8,
            max_treedepth: 10,
            metric: MetricType::Diagonal,
            seed: 42,
            threads: 0,
            compute_loo: false,
        }
    }
}

/// Complete output from batched Dynamic NUTS sampling.
#[derive(Debug, Clone)]
pub struct NutsResult {
    /// Constrained posterior draws `[chain][sample][dim]`.
    pub draws: Vec<Vec<Vec<f64>>>,
    /// Unconstrained posterior draws `[chain][sample][dim]`.
    pub unconstrained_draws: Vec<Vec<Vec<f64>>>,
    /// Final adapted step size per chain.
    pub step_sizes: Vec<f64>,
    /// Mean acceptance statistic per chain.
    pub accept_stats: Vec<f64>,
    /// Number of divergent transitions per chain (post-warmup).
    pub divergences: Vec<usize>,
    /// Mean tree depth per chain (post-warmup).
    pub mean_treedepths: Vec<f64>,
    /// Total leapfrog gradient evaluations across all chains (warmup + sampling).
    pub total_leapfrog_steps: usize,
    /// E-BFMI per chain.
    pub e_bfmi: Vec<f64>,
    /// Convergence diagnostics and summary statistics per parameter.
    pub diagnostics: Vec<ParamDiag>,
    /// Optional PSIS-LOO diagnostic result.
    pub psis_loo: Option<PsisLooResult>,
}

#[derive(Debug, Clone)]
struct Metric {
    dim: usize,
    kind: MetricType,
    inv_diag: Vec<f64>,
    sqrt_m_diag: Vec<f64>,
    dense_cov: Vec<f64>,
    dense_chol: Vec<f64>,
}

impl Metric {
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

    fn update_diag(&mut self, inv_cov: &[f64]) {
        for (i, &ic) in inv_cov.iter().enumerate().take(self.dim) {
            let v = ic.clamp(1e-8, 1e8);
            self.inv_diag[i] = v;
            self.sqrt_m_diag[i] = (1.0 / v).sqrt();
        }
    }

    fn update_dense(&mut self, cov: &[f64]) -> HmcSmcResult<()> {
        let chol = cholesky_with_jitter(cov, self.dim)?;
        self.dense_cov = cov.to_vec();
        self.dense_chol = chol;
        Ok(())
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

    fn kinetic_energy(&self, p: &[f64]) -> f64 {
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
                // 0.5 * p^T Sigma p = 0.5 * || L^T p ||^2
                let mut acc = 0.0;
                let d = self.dim;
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
}

/// Stan windowed adaptation schedule boundaries (init_buffer, slow windows, term_buffer).
fn build_adapt_windows(n_warmup: usize) -> Vec<usize> {
    if n_warmup < 20 {
        return Vec::new();
    }
    let init_buf = (75).min(n_warmup / 5);
    let term_buf = (50).min(n_warmup / 5);
    let slow_total = n_warmup.saturating_sub(init_buf + term_buf);
    if slow_total < 15 {
        return Vec::new();
    }
    let mut ends = Vec::new();
    let mut cur = init_buf;
    let mut win = 25usize.min(slow_total);
    while cur + win < n_warmup - term_buf {
        let next_end = cur + win;
        let remaining = (n_warmup - term_buf).saturating_sub(next_end);
        if remaining < 2 * win {
            ends.push(n_warmup - term_buf);
            cur = n_warmup - term_buf;
            break;
        }
        ends.push(next_end);
        cur = next_end;
        win *= 2;
    }
    if cur < n_warmup - term_buf {
        ends.push(n_warmup - term_buf);
    }
    ends
}

struct DualAveraging {
    mu: f64,
    log_eps_bar: f64,
    h_bar: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    iter: usize,
}

impl DualAveraging {
    fn new(init_eps: f64) -> Self {
        let eps = init_eps.max(1e-7);
        Self {
            mu: (10.0 * eps).ln(),
            log_eps_bar: 0.0,
            h_bar: 0.0,
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            iter: 0,
        }
    }

    fn restart(&mut self, eps: f64) {
        let safe = eps.max(1e-7);
        self.mu = (10.0 * safe).ln();
        self.log_eps_bar = 0.0;
        self.h_bar = 0.0;
        self.iter = 0;
    }

    fn update(&mut self, target_accept: f64, accept_stat: f64) -> f64 {
        self.iter += 1;
        let m = self.iter as f64;
        let eta = 1.0 / (m + self.t0);
        self.h_bar = (1.0 - eta) * self.h_bar + eta * (target_accept - accept_stat);
        let log_eps = self.mu - (m.sqrt() / self.gamma) * self.h_bar;
        let w = m.powf(-self.kappa);
        self.log_eps_bar = w * log_eps + (1.0 - w) * self.log_eps_bar;
        log_eps.clamp(-16.0, 5.0).exp()
    }

    fn final_step_size(&self) -> f64 {
        self.log_eps_bar.clamp(-16.0, 5.0).exp()
    }
}

#[derive(Clone)]
struct PhaseState {
    q: Vec<f64>,
    p: Vec<f64>,
    grad: Vec<f64>,
    logp: f64,
}

fn leapfrog_step(
    model: &dyn ProbModel,
    tape: &mut Tape,
    metric: &Metric,
    state: &PhaseState,
    step_size: f64,
) -> Option<PhaseState> {
    let d = state.q.len();
    let half_eps = 0.5 * step_size;
    let mut p_mid = vec![0.0; d];
    for (i, pm) in p_mid.iter_mut().enumerate().take(d) {
        *pm = state.p[i] + half_eps * state.grad[i];
    }
    let mut q_new = vec![0.; d];
    metric.velocity(&p_mid, &mut q_new);
    for i in 0..d {
        q_new[i] = state.q[i] + step_size * q_new[i];
        if !q_new[i].is_finite() {
            return None;
        }
    }
    let mut grad_new = vec![0.0; d];
    let logp_new = match model.log_prob_grad(tape, &q_new, &mut grad_new) {
        Ok(lp) if lp.is_finite() => lp,
        _ => return None,
    };
    let mut p_new = p_mid;
    for i in 0..d {
        p_new[i] += half_eps * grad_new[i];
        if !p_new[i].is_finite() {
            return None;
        }
    }
    Some(PhaseState {
        q: q_new,
        p: p_new,
        grad: grad_new,
        logp: logp_new,
    })
}

fn find_reasonable_step_size(
    model: &dyn ProbModel,
    tape: &mut Tape,
    metric: &Metric,
    q: &[f64],
    logp: f64,
    grad: &[f64],
    rng: &mut Rng,
) -> f64 {
    let d = q.len();
    let mut eps = 0.5;
    let mut p = vec![0.0; d];
    if metric.sample_momentum(rng, &mut p).is_err() {
        return 0.05;
    }
    let init = PhaseState {
        q: q.to_vec(),
        p,
        grad: grad.to_vec(),
        logp,
    };
    let h0 = -init.logp + metric.kinetic_energy(&init.p);
    let target_log_prob = (-0.8_f64).ln(); // ~ -0.223

    let first_prob = match leapfrog_step(model, tape, metric, &init, eps) {
        Some(next) => {
            let h1 = -next.logp + metric.kinetic_energy(&next.p);
            h0 - h1
        }
        None => f64::NEG_INFINITY,
    };
    let direction: f64 = if first_prob > target_log_prob {
        1.0
    } else {
        -1.0
    };

    for _ in 0..40 {
        let log_r = match leapfrog_step(model, tape, metric, &init, eps) {
            Some(next) => {
                let h1 = -next.logp + metric.kinetic_energy(&next.p);
                h0 - h1
            }
            None => f64::NEG_INFINITY,
        };
        if direction > 0.0 {
            if log_r <= target_log_prob || eps > 10.0 {
                break;
            }
            eps *= 2.0;
        } else {
            if log_r >= target_log_prob && log_r.is_finite() {
                break;
            }
            eps *= 0.5;
            if eps < 1e-7 {
                break;
            }
        }
    }
    eps.clamp(1e-6, 5.0)
}

fn check_no_uturn(metric: &Metric, p_minus: &[f64], p_plus: &[f64], rho: &[f64]) -> bool {
    let dot = |p: &[f64]| {
        rho.iter()
            .enumerate()
            .map(|(i, &r)| {
                r * match metric.kind {
                    MetricType::Unit => p[i],
                    MetricType::Diagonal => metric.inv_diag[i] * p[i],
                    MetricType::Dense => metric.dense_cov[i * metric.dim..(i + 1) * metric.dim]
                        .iter()
                        .zip(p)
                        .map(|(a, b)| a * b)
                        .sum(),
                }
            })
            .sum::<f64>()
    };
    let (dot_minus, dot_plus) = (dot(p_minus), dot(p_plus));
    dot_minus > 0.0 && dot_plus > 0.0
}

struct TreeNode {
    left: PhaseState,
    right: PhaseState,
    proposal: PhaseState,
    rho: Vec<f64>,
    log_sum_weight: f64,
    n_leapfrog: usize,
    divergent: bool,
    turning: bool,
    accept_sum: f64,
    n_evals: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_tree(
    model: &dyn ProbModel,
    tape: &mut Tape,
    metric: &Metric,
    start: &PhaseState,
    dir: f64,
    depth: usize,
    step_size: f64,
    h0: f64,
    rng: &mut Rng,
) -> TreeNode {
    let d = start.q.len();
    if depth == 0 {
        return match leapfrog_step(model, tape, metric, start, dir * step_size) {
            Some(next) => {
                let h = -next.logp + metric.kinetic_energy(&next.p);
                let delta_h = h - h0;
                let divergent = !delta_h.is_finite() || delta_h > 1000.0;
                let log_w = if divergent { -1000.0 } else { -delta_h };
                let accept = if divergent {
                    0.0
                } else {
                    (-delta_h).min(0.0).exp()
                };
                TreeNode {
                    rho: next.p.clone(),
                    left: next.clone(),
                    right: next.clone(),
                    proposal: next,
                    log_sum_weight: log_w,
                    n_leapfrog: 1,
                    divergent,
                    turning: false,
                    accept_sum: accept,
                    n_evals: 1,
                }
            }
            None => TreeNode {
                rho: vec![0.0; d],
                left: start.clone(),
                right: start.clone(),
                proposal: start.clone(),
                log_sum_weight: f64::NEG_INFINITY,
                n_leapfrog: 1,
                divergent: true,
                turning: true,
                accept_sum: 0.0,
                n_evals: 1,
            },
        };
    }

    let t1 = build_tree(
        model,
        tape,
        metric,
        start,
        dir,
        depth - 1,
        step_size,
        h0,
        rng,
    );
    if t1.divergent || t1.turning {
        return t1;
    }

    let next_start = if dir < 0.0 { &t1.left } else { &t1.right };
    let t2 = build_tree(
        model,
        tape,
        metric,
        next_start,
        dir,
        depth - 1,
        step_size,
        h0,
        rng,
    );

    let mut rho = vec![0.0; d];
    for (i, rv) in rho.iter_mut().enumerate().take(d) {
        *rv = t1.rho[i] + t2.rho[i];
    }

    let log_sum_weight = log_sum_exp(&[t1.log_sum_weight, t2.log_sum_weight]);
    let prob2 = if log_sum_weight.is_finite() && t2.log_sum_weight.is_finite() {
        (t2.log_sum_weight - log_sum_weight).exp()
    } else {
        0.0
    };
    let proposal = if !t2.divergent && rng.next_f64() < prob2 {
        t2.proposal
    } else {
        t1.proposal
    };

    let (left, right) = if dir < 0.0 {
        (t2.left, t1.right)
    } else {
        (t1.left, t2.right)
    };
    let turning = t1.turning || t2.turning || !check_no_uturn(metric, &left.p, &right.p, &rho);

    TreeNode {
        left,
        right,
        proposal,
        rho,
        log_sum_weight,
        n_leapfrog: t1.n_leapfrog + t2.n_leapfrog,
        divergent: t1.divergent || t2.divergent,
        turning,
        accept_sum: t1.accept_sum + t2.accept_sum,
        n_evals: t1.n_evals + t2.n_evals,
    }
}

struct ChainOutput {
    unconstrained: Vec<Vec<f64>>,
    constrained: Vec<Vec<f64>>,
    final_step_size: f64,
    mean_accept: f64,
    divergences: usize,
    mean_treedepth: f64,
    total_leapfrogs: usize,
    energies: Vec<f64>,
}

fn run_single_chain(
    model: &dyn ProbModel,
    config: &NutsConfig,
    init_q: &[f64],
    chain_seed: u64,
) -> HmcSmcResult<ChainOutput> {
    let d = model.dim();
    let mut rng = Rng::new(chain_seed);
    let mut tape = Tape::with_capacity(d * 20 + 64);
    let mut metric = Metric::new(d, config.metric);

    let mut q = init_q.to_vec();
    let mut grad = vec![0.0; d];
    let mut logp = model.log_prob_grad(&mut tape, &q, &mut grad)?;

    let init_eps = if config.init_step_size > 0.0 {
        config.init_step_size
    } else {
        find_reasonable_step_size(model, &mut tape, &metric, &q, logp, &grad, &mut rng)
    };
    let mut eps = init_eps;
    let mut da = DualAveraging::new(eps);

    let windows = build_adapt_windows(config.n_warmup);
    let mut win_idx = 0usize;
    let mut welford = WelfordCov::new(d, config.metric == MetricType::Dense);
    let adapt_metric_start = windows.first().copied().unwrap_or(usize::MAX);
    let adapt_metric_end = windows.last().copied().unwrap_or(0);

    let total_iters = config.n_warmup + config.n_samples;
    let mut unconstrained = Vec::with_capacity(config.n_samples);
    let mut constrained = Vec::with_capacity(config.n_samples);
    let mut energies = Vec::with_capacity(config.n_samples);
    let mut accept_total = 0.0;
    let mut divergences = 0usize;
    let mut treedepth_sum = 0usize;
    let mut total_leapfrogs = 0usize;

    let mut p0 = vec![0.0; d];

    for iter in 0..total_iters {
        metric.sample_momentum(&mut rng, &mut p0)?;
        let h0 = -logp + metric.kinetic_energy(&p0);

        let cur = PhaseState {
            q: q.clone(),
            p: p0.clone(),
            grad: grad.clone(),
            logp,
        };
        let mut left = cur.clone();
        let mut right = cur.clone();
        let mut proposal = cur;
        let mut rho = p0.clone();
        let mut log_sum_weight = 0.0_f64; // - (H0 - H0) = 0
        let mut depth = 0usize;
        let mut iter_accept_sum = 0.0;
        let mut iter_evals = 0usize;
        let mut iter_divergent = false;

        while depth < config.max_treedepth {
            let dir = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
            let branch_start = if dir < 0.0 { &left } else { &right };
            let sub = build_tree(
                model,
                &mut tape,
                &metric,
                branch_start,
                dir,
                depth,
                eps,
                h0,
                &mut rng,
            );
            total_leapfrogs += sub.n_leapfrog;
            iter_accept_sum += sub.accept_sum;
            iter_evals += sub.n_evals;

            if sub.divergent {
                iter_divergent = true;
            }
            if !sub.divergent && !sub.turning {
                // Biased progressive multinomial acceptance
                let accept_prob = if sub.log_sum_weight >= log_sum_weight {
                    1.0
                } else {
                    (sub.log_sum_weight - log_sum_weight).exp()
                };
                if rng.next_f64() < accept_prob {
                    proposal = sub.proposal;
                }
            }

            if dir < 0.0 {
                left = sub.left;
            } else {
                right = sub.right;
            }
            for (rv, &srv) in rho.iter_mut().zip(sub.rho.iter()) {
                *rv += srv;
            }
            log_sum_weight = log_sum_exp(&[log_sum_weight, sub.log_sum_weight]);
            depth += 1;

            if sub.divergent || sub.turning || !check_no_uturn(&metric, &left.p, &right.p, &rho) {
                break;
            }
        }

        q = proposal.q;
        grad = proposal.grad;
        logp = proposal.logp;

        let mean_iter_accept = if iter_evals > 0 {
            (iter_accept_sum / (iter_evals as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if iter < config.n_warmup {
            eps = da.update(config.target_accept, mean_iter_accept);
            if config.metric != MetricType::Unit
                && iter >= adapt_metric_start
                && iter < adapt_metric_end
            {
                welford.update(&q);
            }
            if win_idx < windows.len() && iter + 1 == windows[win_idx] {
                if win_idx > 0 && welford.count() >= 5 {
                    match config.metric {
                        MetricType::Unit => {}
                        MetricType::Diagonal => {
                            let cov = welford.regularized_diag_cov();
                            metric.update_diag(&cov);
                        }
                        MetricType::Dense => {
                            let cov = welford.regularized_dense_cov();
                            let _ = metric.update_dense(&cov);
                        }
                    }
                    let new_eps = find_reasonable_step_size(
                        model, &mut tape, &metric, &q, logp, &grad, &mut rng,
                    );
                    eps = new_eps;
                    da.restart(eps);
                }
                welford.reset();
                win_idx += 1;
            }
            if iter + 1 == config.n_warmup {
                eps = da.final_step_size();
            }
        } else {
            accept_total += mean_iter_accept;
            if iter_divergent {
                divergences += 1;
            }
            treedepth_sum += depth;
            // Energy after resampling momentum is equivalent to potential + fresh kinetic;
            // Betancourt E-BFMI tracks H at trajectory start (-logp + K(p0)).
            energies.push(h0);
            constrained.push(model.to_constrained(&q));
            unconstrained.push(q.clone());
        }
    }

    let ns = config.n_samples.max(1) as f64;
    Ok(ChainOutput {
        unconstrained,
        constrained,
        final_step_size: eps,
        mean_accept: accept_total / ns,
        divergences,
        mean_treedepth: (treedepth_sum as f64) / ns,
        total_leapfrogs,
        energies,
    })
}

/// Runs batched multi-chain Dynamic NUTS on `model` using `std::thread::scope`.
pub fn run_nuts(
    model: &dyn ProbModel,
    config: &NutsConfig,
    init_positions: Option<&[Vec<f64>]>,
) -> HmcSmcResult<NutsResult> {
    if config.n_chains == 0 || config.n_samples < 8 {
        return Err(HmcSmcError::InvalidInput(
            "run_nuts requires n_chains >= 1 and n_samples >= 8".to_string(),
        ));
    }
    if config.max_treedepth == 0 || config.max_treedepth > 30 || !config.init_step_size.is_finite()
    {
        return Err(HmcSmcError::InvalidInput(
            "expected finite step size and tree depth 1..30".into(),
        ));
    }
    if !(0.0 < config.target_accept && config.target_accept < 1.0) {
        return Err(HmcSmcError::InvalidInput(
            "target_accept must be in (0, 1)".to_string(),
        ));
    }
    let d = model.dim();
    let mut inits = Vec::with_capacity(config.n_chains);
    let mut master_rng = Rng::new(config.seed);
    if let Some(provided) = init_positions {
        if provided.len() != config.n_chains {
            return Err(HmcSmcError::DimensionMismatch(
                "init_positions length must match n_chains".to_string(),
            ));
        }
        for v in provided {
            if v.len() != d {
                return Err(HmcSmcError::DimensionMismatch(
                    "init_position dimension mismatch".to_string(),
                ));
            }
            inits.push(v.clone());
        }
    } else {
        for _ in 0..config.n_chains {
            let mut q0 = vec![0.0; d];
            // Small jitter around origin or prior draw scaled down for safe initial energy
            for val in &mut q0 {
                *val = 0.5 * master_rng.next_normal();
            }
            inits.push(q0);
        }
    }

    let seeds: Vec<u64> = (0..config.n_chains)
        .map(|c| {
            config
                .seed
                .wrapping_add((c as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        })
        .collect();

    let n_threads = resolve_threads(config.threads).min(config.n_chains);
    let mut chain_outputs: Vec<Option<ChainOutput>> = (0..config.n_chains).map(|_| None).collect();

    if n_threads <= 1 {
        for c in 0..config.n_chains {
            chain_outputs[c] = Some(run_single_chain(model, config, &inits[c], seeds[c])?);
        }
    } else {
        let chunk = config.n_chains.div_ceil(n_threads);
        let mut results: Vec<HmcSmcResult<Vec<(usize, ChainOutput)>>> =
            Vec::with_capacity(n_threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for t in 0..n_threads {
                let start = t * chunk;
                if start >= config.n_chains {
                    break;
                }
                let end = (start + chunk).min(config.n_chains);
                let inits_slice = &inits[start..end];
                let seeds_slice = &seeds[start..end];
                handles.push(
                    scope.spawn(move || -> HmcSmcResult<Vec<(usize, ChainOutput)>> {
                        let mut out = Vec::with_capacity(end - start);
                        for local in 0..(end - start) {
                            let res = run_single_chain(
                                model,
                                config,
                                &inits_slice[local],
                                seeds_slice[local],
                            )?;
                            out.push((start + local, res));
                        }
                        Ok(out)
                    }),
                );
            }
            for h in handles {
                match h.join() {
                    Ok(r) => results.push(r),
                    Err(_) => results.push(Err(HmcSmcError::NumericalFailure(
                        "NUTS worker thread panicked".to_string(),
                    ))),
                }
            }
        });
        for res in results {
            for (idx, out) in res? {
                chain_outputs[idx] = Some(out);
            }
        }
    }

    let mut draws = Vec::with_capacity(config.n_chains);
    let mut unconstrained_draws = Vec::with_capacity(config.n_chains);
    let mut step_sizes = Vec::with_capacity(config.n_chains);
    let mut accept_stats = Vec::with_capacity(config.n_chains);
    let mut divergences = Vec::with_capacity(config.n_chains);
    let mut mean_treedepths = Vec::with_capacity(config.n_chains);
    let mut e_bfmi_vec = Vec::with_capacity(config.n_chains);
    let mut total_leapfrog_steps = 0usize;

    for opt in chain_outputs {
        let ch = opt.ok_or_else(|| {
            HmcSmcError::NumericalFailure("missing chain output in run_nuts".to_string())
        })?;
        e_bfmi_vec.push(e_bfmi(&ch.energies));
        total_leapfrog_steps += ch.total_leapfrogs;
        step_sizes.push(ch.final_step_size);
        accept_stats.push(ch.mean_accept);
        divergences.push(ch.divergences);
        mean_treedepths.push(ch.mean_treedepth);
        draws.push(ch.constrained);
        unconstrained_draws.push(ch.unconstrained);
    }

    let names = model.param_names();
    let mut diagnostics = Vec::with_capacity(d);
    for (p_idx, pname) in names.iter().enumerate() {
        let mut chain_series: Vec<Vec<f64>> = Vec::with_capacity(config.n_chains);
        for ch in draws.iter().take(config.n_chains) {
            let s: Vec<f64> = ch.iter().map(|row| row[p_idx]).collect();
            chain_series.push(s);
        }
        let slices: Vec<&[f64]> = chain_series.iter().map(Vec::as_slice).collect();
        diagnostics.push(summarize_parameter(pname.clone(), &slices)?);
    }

    let psis_loo_res = if config.compute_loo && model.n_obs() > 0 {
        let refs: Vec<_> = unconstrained_draws
            .iter()
            .flatten()
            .map(Vec::as_slice)
            .collect();
        Some(model_loo(model, &refs)?)
    } else {
        None
    };

    Ok(NutsResult {
        draws,
        unconstrained_draws,
        step_sizes,
        accept_stats,
        divergences,
        mean_treedepths,
        total_leapfrog_steps,
        e_bfmi: e_bfmi_vec,
        diagnostics,
        psis_loo: psis_loo_res,
    })
}
