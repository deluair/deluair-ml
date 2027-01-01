//! Dynamic NUTS (Betancourt 2017) with Nesterov dual averaging and Stan-style windowed diagonal/dense mass matrix adaptation.

use crate::ad::Tape;
use crate::diagnostics::{compute_ebfmi, diagnose_parameter, ParamDiagnostics};
use crate::error::{NutsError, Result};
use crate::loo::{blocked_loo, PsisLooResult};
use crate::math::{cholesky, dot, invert_spd_from_chol, mul_lower, Rng};
use crate::model::LogPosterior;
use crate::pathfinder::{run_pathfinder, PathfinderConfig};

/// Mass matrix geometry for HMC/NUTS momentum preconditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    /// Diagonal inverse mass matrix (`O(d)` per leapfrog step).
    Diagonal,
    /// Full dense symmetric positive-definite inverse mass matrix (`O(d^2)` per step).
    Dense,
}

/// Configuration for Dynamic NUTS sampling.
#[derive(Debug, Clone)]
pub struct NutsConfig {
    /// Number of independent Markov chains.
    pub num_chains: usize,
    /// Number of warmup (adaptation) iterations per chain.
    pub num_warmup: usize,
    /// Number of retained post-warmup draws per chain.
    pub num_samples: usize,
    /// Maximum binary tree depth (`2^max_treedepth` max leapfrogs per iteration).
    pub max_treedepth: usize,
    /// Target Metropolis acceptance statistic for Nesterov dual averaging (default `0.8`).
    pub target_accept: f64,
    /// Initial step-size guess before `find_reasonable_epsilon`.
    pub init_step_size: f64,
    /// Mass matrix structure (`Diagonal` or `Dense`).
    pub metric: MetricKind,
    /// Whether to initialize chains via Zhang et al. (2022) Pathfinder.
    pub use_pathfinder: bool,
    /// Pathfinder settings when `use_pathfinder = true`.
    pub pathfinder: PathfinderConfig,
    /// Number of worker threads (`0` = auto `available_parallelism()`, `1` = sequential).
    pub num_threads: usize,
    /// Whether to compute pointwise log-likelihoods for PSIS-LOO.
    pub compute_loo: bool,
    /// Deterministic base seed.
    pub seed: u64,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            num_chains: 4,
            num_warmup: 500,
            num_samples: 500,
            max_treedepth: 10,
            target_accept: 0.8,
            init_step_size: 0.1,
            metric: MetricKind::Diagonal,
            use_pathfinder: true,
            pathfinder: PathfinderConfig::default(),
            num_threads: 0,
            compute_loo: true,
            seed: 12345,
        }
    }
}

/// Full posterior output from multi-chain NUTS or ChEES-HMC sampling.
#[derive(Debug, Clone)]
pub struct SamplerResult {
    /// Unconstrained parameter names.
    pub unconstrained_names: Vec<String>,
    /// Constrained parameter names (for interpretable summaries).
    pub param_names: Vec<String>,
    /// Constrained draws indexed as `draws[chain][draw_idx][param_idx]`.
    pub draws: Vec<Vec<Vec<f64>>>,
    /// Unconstrained draws indexed as `unconstrained_draws[chain][draw_idx][param_idx]`.
    pub unconstrained_draws: Vec<Vec<Vec<f64>>>,
    /// Adapted step size per chain.
    pub step_sizes: Vec<f64>,
    /// Divergent transition count per chain.
    pub divergences: Vec<usize>,
    /// Max-treedepth hits per chain.
    pub max_treedepth_hits: Vec<usize>,
    /// Mean acceptance statistic per chain.
    pub mean_accept_probs: Vec<f64>,
    /// Total leapfrog gradient evaluations per chain.
    pub leapfrog_evals: Vec<usize>,
    /// Energy Bayesian Fraction of Missing Information (E-BFMI) per chain.
    pub ebfmi: Vec<f64>,
    /// Vehtari et al. (2021) diagnostics per constrained parameter.
    pub diagnostics: Vec<ParamDiagnostics>,
    /// Optional PSIS-LOO cross-validation summary.
    pub loo: Option<PsisLooResult>,
    /// Optional Pathfinder ELBO achieved during initialization.
    pub pathfinder_elbo: Option<f64>,
}

#[derive(Debug, Clone)]
enum Metric {
    Diagonal {
        inv_mass: Vec<f64>,
        sqrt_mass: Vec<f64>,
    },
    Dense {
        dim: usize,
        inv_mass: Vec<f64>,
        chol_mass: Vec<f64>, // L such that M = L L^T
    },
}

impl Metric {
    fn new(kind: MetricKind, dim: usize) -> Self {
        match kind {
            MetricKind::Diagonal => Self::Diagonal {
                inv_mass: vec![1.0; dim],
                sqrt_mass: vec![1.0; dim],
            },
            MetricKind::Dense => {
                let mut inv_mass = vec![0.0; dim * dim];
                let mut chol_mass = vec![0.0; dim * dim];
                for i in 0..dim {
                    inv_mass[i * dim + i] = 1.0;
                    chol_mass[i * dim + i] = 1.0;
                }
                Self::Dense {
                    dim,
                    inv_mass,
                    chol_mass,
                }
            }
        }
    }

    fn sample_momentum(&self, rng: &mut Rng) -> Vec<f64> {
        match self {
            Self::Diagonal { sqrt_mass, .. } => {
                sqrt_mass.iter().map(|&s| s * rng.normal01()).collect()
            }
            Self::Dense { dim, chol_mass, .. } => {
                let z: Vec<f64> = (0..*dim).map(|_| rng.normal01()).collect();
                mul_lower(chol_mass, &z, *dim)
            }
        }
    }

    fn velocity(&self, p: &[f64]) -> Vec<f64> {
        match self {
            Self::Diagonal { inv_mass, .. } => p
                .iter()
                .zip(inv_mass.iter())
                .map(|(&pi, &mi)| pi * mi)
                .collect(),
            Self::Dense { dim, inv_mass, .. } => {
                let mut v = vec![0.0; *dim];
                for i in 0..*dim {
                    let mut s = 0.0;
                    let row = &inv_mass[i * (*dim)..(i + 1) * (*dim)];
                    for j in 0..*dim {
                        s += row[j] * p[j];
                    }
                    v[i] = s;
                }
                v
            }
        }
    }

    fn velocity_dot(&self, p: &[f64], rhs: &[f64]) -> f64 {
        match self {
            Self::Diagonal { inv_mass, .. } => p
                .iter()
                .zip(inv_mass)
                .zip(rhs)
                .map(|((&x, &m), &r)| x * m * r)
                .sum(),
            Self::Dense { dim, inv_mass, .. } => inv_mass
                .chunks_exact(*dim)
                .zip(rhs)
                .map(|(row, &r)| dot(row, p) * r)
                .sum(),
        }
    }

    fn kinetic(&self, p: &[f64]) -> f64 {
        0.5 * self.velocity_dot(p, p)
    }

    fn is_turning(&self, p_left: &[f64], p_right: &[f64], rho: &[f64]) -> bool {
        self.velocity_dot(p_left, rho) <= 0.0 || self.velocity_dot(p_right, rho) <= 0.0
    }
}

struct WelfordMetric {
    kind: MetricKind,
    dim: usize,
    count: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl WelfordMetric {
    fn new(kind: MetricKind, dim: usize) -> Self {
        let m2_len = match kind {
            MetricKind::Diagonal => dim,
            MetricKind::Dense => dim * dim,
        };
        Self {
            kind,
            dim,
            count: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; m2_len],
        }
    }

    fn reset(&mut self) {
        self.count = 0;
        self.mean.fill(0.0);
        self.m2.fill(0.0);
    }

    fn update(&mut self, x: &[f64]) {
        self.count += 1;
        let c = self.count as f64;
        match self.kind {
            MetricKind::Diagonal => {
                for (i, &xi) in x.iter().enumerate() {
                    let delta = xi - self.mean[i];
                    self.mean[i] += delta / c;
                    let delta2 = xi - self.mean[i];
                    self.m2[i] += delta * delta2;
                }
            }
            MetricKind::Dense => {
                let mut delta = vec![0.0; self.dim];
                let mut delta2 = vec![0.0; self.dim];
                for (i, &xi) in x.iter().enumerate() {
                    delta[i] = xi - self.mean[i];
                    self.mean[i] += delta[i] / c;
                    delta2[i] = xi - self.mean[i];
                }
                for (i, &di) in delta.iter().enumerate() {
                    for (j, &dj) in delta2.iter().enumerate().skip(i) {
                        let upd = di * dj;
                        self.m2[i * self.dim + j] += upd;
                        if i != j {
                            self.m2[j * self.dim + i] += upd;
                        }
                    }
                }
            }
        }
    }

    fn finalize_metric(&self) -> Metric {
        let n = self.count as f64;
        if self.count < 3 {
            return Metric::new(self.kind, self.dim);
        }
        // Stan regularized shrinkage: (n / (n + 5)) * cov + (5 / (n + 5)) * 1e-3 * I
        let w_sample = n / (n + 5.0);
        let w_prior = (5.0 / (n + 5.0)) * 1e-3;
        match self.kind {
            MetricKind::Diagonal => {
                let mut inv_mass = vec![1.0; self.dim];
                let mut sqrt_mass = vec![1.0; self.dim];
                for i in 0..self.dim {
                    let var = (self.m2[i] / (n - 1.0)).max(1e-12);
                    let reg = (w_sample * var + w_prior).clamp(1e-8, 1e6);
                    inv_mass[i] = reg;
                    sqrt_mass[i] = 1.0 / reg.sqrt();
                }
                Metric::Diagonal {
                    inv_mass,
                    sqrt_mass,
                }
            }
            MetricKind::Dense => {
                let mut cov = vec![0.0; self.dim * self.dim];
                for i in 0..self.dim {
                    for j in 0..self.dim {
                        let sample_ij = self.m2[i * self.dim + j] / (n - 1.0);
                        cov[i * self.dim + j] =
                            w_sample * sample_ij + if i == j { w_prior } else { 0.0 };
                    }
                }
                if let Ok(chol_cov) = cholesky(&cov, self.dim) {
                    let mass = invert_spd_from_chol(&chol_cov, self.dim);
                    if let Ok(chol_mass) = cholesky(&mass, self.dim) {
                        return Metric::Dense {
                            dim: self.dim,
                            inv_mass: cov,
                            chol_mass,
                        };
                    }
                }
                Metric::new(MetricKind::Dense, self.dim)
            }
        }
    }
}

struct DualAveraging {
    mu: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    target_accept: f64,
    m: usize,
    h_bar: f64,
    log_eps_bar: f64,
}

impl DualAveraging {
    fn new(init_eps: f64, target_accept: f64) -> Self {
        Self {
            mu: (10.0 * init_eps).ln(),
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            target_accept,
            m: 0,
            h_bar: 0.0,
            log_eps_bar: init_eps.ln(),
        }
    }

    fn update(&mut self, accept_stat: f64) -> f64 {
        self.m += 1;
        let mf = self.m as f64;
        let w = 1.0 / (mf + self.t0);
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target_accept - accept_stat);
        let log_eps = self.mu - (mf.sqrt() / self.gamma) * self.h_bar;
        let eta = mf.powf(-self.kappa);
        self.log_eps_bar = (1.0 - eta) * self.log_eps_bar + eta * log_eps;
        log_eps.clamp(-20.0, 4.0).exp()
    }

    fn final_eps(&self) -> f64 {
        self.log_eps_bar.clamp(-20.0, 4.0).exp()
    }
}

#[derive(Debug, Clone)]
struct State {
    theta: Vec<f64>,
    grad: Vec<f64>,
    lp: f64,
}

#[derive(Debug, Clone)]
struct TreeResult {
    left_theta: Vec<f64>,
    left_grad: Vec<f64>,
    left_lp: f64,
    left_p: Vec<f64>,
    right_theta: Vec<f64>,
    right_grad: Vec<f64>,
    right_lp: f64,
    right_p: Vec<f64>,
    prop_theta: Vec<f64>,
    prop_grad: Vec<f64>,
    prop_lp: f64,
    rho: Vec<f64>,
    log_sum_weight: f64,
    turning: bool,
    divergent: bool,
    sum_accept_prob: f64,
    n_leapfrog: usize,
}

type LeapfrogNext = (Vec<f64>, Vec<f64>, f64, Vec<f64>);

fn leapfrog_step<M: LogPosterior>(
    model: &M,
    theta: &[f64],
    grad: &[f64],
    p: &[f64],
    eps: f64,
    metric: &Metric,
    tape: &mut Tape,
) -> Option<LeapfrogNext> {
    let d = theta.len();
    let mut p_half = vec![0.0; d];
    for i in 0..d {
        p_half[i] = p[i] + 0.5 * eps * grad[i];
    }
    let mut theta_next = metric.velocity(&p_half);
    for i in 0..d {
        theta_next[i] = theta[i] + eps * theta_next[i];
    }
    let mut grad_next = vec![0.0; d];
    let lp_next = model
        .log_prob_and_grad(&theta_next, tape, &mut grad_next)
        .ok()?;
    if !lp_next.is_finite() || grad_next.iter().any(|g| !g.is_finite()) {
        return None;
    }
    let mut p_next = p_half;
    for i in 0..d {
        p_next[i] += 0.5 * eps * grad_next[i];
    }
    Some((theta_next, grad_next, lp_next, p_next))
}

fn find_reasonable_epsilon<M: LogPosterior>(
    model: &M,
    state: &State,
    metric: &Metric,
    init_eps: f64,
    rng: &mut Rng,
    tape: &mut Tape,
) -> f64 {
    let mut eps = init_eps.clamp(1e-5, 2.0);
    let p = metric.sample_momentum(rng);
    let h0 = -state.lp + metric.kinetic(&p);
    let log_half = (0.5f64).ln();

    let accept_prob = |eps_try: f64, tape_ref: &mut Tape| -> f64 {
        if let Some((_, _, lp1, p1)) = leapfrog_step(
            model,
            &state.theta,
            &state.grad,
            &p,
            eps_try,
            metric,
            tape_ref,
        ) {
            let h1 = -lp1 + metric.kinetic(&p1);
            if h1.is_finite() {
                h0 - h1
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NEG_INFINITY
        }
    };

    let mut log_a = accept_prob(eps, tape);
    let a: f64 = if log_a > log_half { 1.0 } else { -1.0 };

    for _ in 0..40 {
        if a * log_a <= a * log_half {
            break;
        }
        eps *= (2.0f64).powf(a);
        if !(1e-7..=10.0).contains(&eps) {
            eps = eps.clamp(1e-7, 10.0);
            break;
        }
        log_a = accept_prob(eps, tape);
    }
    eps
}

#[allow(clippy::too_many_arguments)]
fn build_tree<M: LogPosterior>(
    model: &M,
    theta: &[f64],
    grad: &[f64],
    lp: f64,
    p: &[f64],
    dir: f64,
    depth: usize,
    eps: f64,
    h0: f64,
    metric: &Metric,
    rng: &mut Rng,
    tape: &mut Tape,
) -> TreeResult {
    let d = theta.len();
    if depth == 0 {
        return match leapfrog_step(model, theta, grad, p, dir * eps, metric, tape) {
            Some((th1, g1, lp1, p1)) => {
                let h1 = -lp1 + metric.kinetic(&p1);
                let delta_h = h1 - h0;
                let divergent = !delta_h.is_finite() || delta_h > 1000.0;
                let log_w = if divergent {
                    f64::NEG_INFINITY
                } else {
                    h0 - h1
                };
                let accept = if divergent {
                    0.0
                } else {
                    (h0 - h1).exp().min(1.0)
                };
                TreeResult {
                    left_theta: th1.clone(),
                    left_grad: g1.clone(),
                    left_lp: lp1,
                    left_p: p1.clone(),
                    right_theta: th1.clone(),
                    right_grad: g1.clone(),
                    right_lp: lp1,
                    right_p: p1.clone(),
                    prop_theta: th1,
                    prop_grad: g1,
                    prop_lp: lp1,
                    rho: p1,
                    log_sum_weight: log_w,
                    turning: false,
                    divergent,
                    sum_accept_prob: accept,
                    n_leapfrog: 1,
                }
            }
            None => TreeResult {
                left_theta: theta.to_vec(),
                left_grad: grad.to_vec(),
                left_lp: lp,
                left_p: p.to_vec(),
                right_theta: theta.to_vec(),
                right_grad: grad.to_vec(),
                right_lp: lp,
                right_p: p.to_vec(),
                prop_theta: theta.to_vec(),
                prop_grad: grad.to_vec(),
                prop_lp: lp,
                rho: vec![0.0; d],
                log_sum_weight: f64::NEG_INFINITY,
                turning: false,
                divergent: true,
                sum_accept_prob: 0.0,
                n_leapfrog: 1,
            },
        };
    }

    let s1 = build_tree(
        model,
        theta,
        grad,
        lp,
        p,
        dir,
        depth - 1,
        eps,
        h0,
        metric,
        rng,
        tape,
    );
    if s1.turning || s1.divergent {
        return s1;
    }

    let (front_th, front_g, front_lp, front_p) = if dir > 0.0 {
        (&s1.right_theta, &s1.right_grad, s1.right_lp, &s1.right_p)
    } else {
        (&s1.left_theta, &s1.left_grad, s1.left_lp, &s1.left_p)
    };

    let s2 = build_tree(
        model,
        front_th,
        front_g,
        front_lp,
        front_p,
        dir,
        depth - 1,
        eps,
        h0,
        metric,
        rng,
        tape,
    );

    let total_lsw = log_sum_exp2(s1.log_sum_weight, s2.log_sum_weight);
    let mut prop_theta = s1.prop_theta;
    let mut prop_grad = s1.prop_grad;
    let mut prop_lp = s1.prop_lp;

    if !s2.divergent && total_lsw.is_finite() {
        let p_s2 = (s2.log_sum_weight - total_lsw).exp();
        if rng.uniform01() < p_s2 {
            prop_theta = s2.prop_theta;
            prop_grad = s2.prop_grad;
            prop_lp = s2.prop_lp;
        }
    }

    let rho: Vec<f64> = s1
        .rho
        .iter()
        .zip(s2.rho.iter())
        .map(|(&a, &b)| a + b)
        .collect();

    let (
        l_th,
        l_g,
        l_lp,
        l_p,
        r_th,
        r_g,
        r_lp,
        r_p,
        rho_b1,
        p_b1_l,
        p_b1_r,
        rho_b2,
        p_b2_l,
        p_b2_r,
    ) = if dir > 0.0 {
        let mut r1 = vec![0.0; d];
        let mut r2 = vec![0.0; d];
        for i in 0..d {
            r1[i] = s1.rho[i] + s2.left_p[i];
            r2[i] = s1.right_p[i] + s2.rho[i];
        }
        let p_b1_l = s1.left_p.clone();
        let p_b1_r = s2.left_p.clone();
        let p_b2_l = s1.right_p.clone();
        let p_b2_r = s2.right_p.clone();
        (
            s1.left_theta,
            s1.left_grad,
            s1.left_lp,
            s1.left_p,
            s2.right_theta,
            s2.right_grad,
            s2.right_lp,
            s2.right_p,
            r1,
            p_b1_l,
            p_b1_r,
            r2,
            p_b2_l,
            p_b2_r,
        )
    } else {
        let mut r1 = vec![0.0; d];
        let mut r2 = vec![0.0; d];
        for i in 0..d {
            r1[i] = s2.rho[i] + s1.left_p[i];
            r2[i] = s2.right_p[i] + s1.rho[i];
        }
        let p_b1_l = s2.left_p.clone();
        let p_b1_r = s1.left_p.clone();
        let p_b2_l = s2.right_p.clone();
        let p_b2_r = s1.right_p.clone();
        (
            s2.left_theta,
            s2.left_grad,
            s2.left_lp,
            s2.left_p,
            s1.right_theta,
            s1.right_grad,
            s1.right_lp,
            s1.right_p,
            r1,
            p_b1_l,
            p_b1_r,
            r2,
            p_b2_l,
            p_b2_r,
        )
    };

    let turning = s2.turning
        || metric.is_turning(&l_p, &r_p, &rho)
        || metric.is_turning(&p_b1_l, &p_b1_r, &rho_b1)
        || metric.is_turning(&p_b2_l, &p_b2_r, &rho_b2);

    TreeResult {
        left_theta: l_th,
        left_grad: l_g,
        left_lp: l_lp,
        left_p: l_p,
        right_theta: r_th,
        right_grad: r_g,
        right_lp: r_lp,
        right_p: r_p,
        prop_theta,
        prop_grad,
        prop_lp,
        rho,
        log_sum_weight: total_lsw,
        turning,
        divergent: s1.divergent || s2.divergent,
        sum_accept_prob: s1.sum_accept_prob + s2.sum_accept_prob,
        n_leapfrog: s1.n_leapfrog + s2.n_leapfrog,
    }
}

#[inline]
fn log_sum_exp2(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

#[allow(clippy::too_many_arguments)]
fn nuts_transition<M: LogPosterior>(
    model: &M,
    state: &mut State,
    eps: f64,
    metric: &Metric,
    max_treedepth: usize,
    rng: &mut Rng,
    tape: &mut Tape,
) -> (f64, bool, bool, usize, f64) {
    let d = state.theta.len();
    let p0 = metric.sample_momentum(rng);
    let h0 = -state.lp + metric.kinetic(&p0);

    let mut left_th = state.theta.clone();
    let mut left_g = state.grad.clone();
    let mut left_lp = state.lp;
    let mut left_p = p0.clone();

    let mut right_th = state.theta.clone();
    let mut right_g = state.grad.clone();
    let mut right_lp = state.lp;
    let mut right_p = p0.clone();

    let mut rho = p0;
    let mut log_sum_weight = 0.0;
    let mut sum_accept = 0.0;
    let mut n_leapfrog = 0usize;
    let mut divergent = false;
    let mut hit_max_depth = false;

    for depth in 0..max_treedepth {
        let dir = if rng.uniform01() < 0.5 { -1.0 } else { 1.0 };
        let sub = if dir > 0.0 {
            build_tree(
                model, &right_th, &right_g, right_lp, &right_p, 1.0, depth, eps, h0, metric, rng,
                tape,
            )
        } else {
            build_tree(
                model, &left_th, &left_g, left_lp, &left_p, -1.0, depth, eps, h0, metric, rng, tape,
            )
        };

        sum_accept += sub.sum_accept_prob;
        n_leapfrog += sub.n_leapfrog;

        if sub.divergent {
            divergent = true;
            break;
        }
        if sub.turning {
            break;
        }

        // Biased progressive multinomial acceptance across doubling levels
        let accept_sub = (sub.log_sum_weight - log_sum_weight).exp().min(1.0);
        if rng.uniform01() < accept_sub {
            state.theta = sub.prop_theta;
            state.grad = sub.prop_grad;
            state.lp = sub.prop_lp;
        }
        log_sum_weight = log_sum_exp2(log_sum_weight, sub.log_sum_weight);

        let mut rho_new = vec![0.0; d];
        for i in 0..d {
            rho_new[i] = rho[i] + sub.rho[i];
        }

        let sub_turn = if dir > 0.0 {
            let mut r_b1 = vec![0.0; d];
            let mut r_b2 = vec![0.0; d];
            for i in 0..d {
                r_b1[i] = rho[i] + sub.left_p[i];
                r_b2[i] = right_p[i] + sub.rho[i];
            }
            let t = metric.is_turning(&left_p, &sub.right_p, &rho_new)
                || metric.is_turning(&left_p, &sub.left_p, &r_b1)
                || metric.is_turning(&right_p, &sub.right_p, &r_b2);
            right_th = sub.right_theta;
            right_g = sub.right_grad;
            right_lp = sub.right_lp;
            right_p = sub.right_p;
            t
        } else {
            let mut r_b1 = vec![0.0; d];
            let mut r_b2 = vec![0.0; d];
            for i in 0..d {
                r_b1[i] = sub.rho[i] + left_p[i];
                r_b2[i] = sub.right_p[i] + rho[i];
            }
            let t = metric.is_turning(&sub.left_p, &right_p, &rho_new)
                || metric.is_turning(&sub.left_p, &left_p, &r_b1)
                || metric.is_turning(&sub.right_p, &right_p, &r_b2);
            left_th = sub.left_theta;
            left_g = sub.left_grad;
            left_lp = sub.left_lp;
            left_p = sub.left_p;
            t
        };

        rho = rho_new;
        if sub_turn {
            break;
        }
        if depth + 1 == max_treedepth {
            hit_max_depth = true;
        }
    }

    let mean_accept = if n_leapfrog > 0 {
        sum_accept / (n_leapfrog as f64)
    } else {
        0.0
    };
    let energy = h0;
    (mean_accept, divergent, hit_max_depth, n_leapfrog, energy)
}

fn build_warmup_windows(num_warmup: usize) -> Vec<bool> {
    // Returns boolean per warmup step: `true` if step triggers mass-matrix update at end
    let mut flags = vec![false; num_warmup];
    if num_warmup < 20 {
        return flags;
    }
    let (init_buf, term_buf, base_win) = if num_warmup >= 150 {
        (75usize, 50usize, 25usize)
    } else {
        let init = num_warmup / 5;
        let term = num_warmup / 5;
        (init, term, (num_warmup - init - term).max(10))
    };

    let mut cur = init_buf;
    let mut win = base_win;
    let end_slow = num_warmup.saturating_sub(term_buf);
    while cur < end_slow {
        let next_end = if cur + 2 * win + win > end_slow {
            end_slow
        } else {
            (cur + win).min(end_slow)
        };
        if next_end > cur {
            flags[next_end - 1] = true;
        }
        cur = next_end;
        win *= 2;
    }
    flags
}

struct ChainOutput {
    metric: Metric,
    unconstrained_draws: Vec<Vec<f64>>,
    constrained_draws: Vec<Vec<f64>>,
    step_size: f64,
    divergences: usize,
    max_treedepth_hits: usize,
    mean_accept_prob: f64,
    leapfrog_evals: usize,
    energies: Vec<f64>,
}

fn run_single_chain<M: LogPosterior>(
    model: &M,
    init_theta: &[f64],
    chain_idx: usize,
    config: &NutsConfig,
) -> Result<ChainOutput> {
    let d = model.dim();
    let mut rng = Rng::from_seed(
        config
            .seed
            .wrapping_add((chain_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
    );
    let mut tape = Tape::with_capacity(1024);

    let theta = init_theta.to_vec();
    let mut grad = vec![0.0; d];
    let lp = model.log_prob_and_grad(&theta, &mut tape, &mut grad)?;
    let mut state = State { theta, grad, lp };

    let mut metric = Metric::new(config.metric, d);
    let mut eps = find_reasonable_epsilon(
        model,
        &state,
        &metric,
        config.init_step_size,
        &mut rng,
        &mut tape,
    );
    let mut da = DualAveraging::new(eps, config.target_accept);
    let mut welford = WelfordMetric::new(config.metric, d);
    let window_ends = build_warmup_windows(config.num_warmup);
    let init_buf = if config.num_warmup >= 150 {
        75usize
    } else {
        config.num_warmup / 5
    };
    let term_buf = if config.num_warmup >= 150 {
        50usize
    } else {
        config.num_warmup / 5
    };
    let slow_end = config.num_warmup.saturating_sub(term_buf);

    let mut total_evals = 0usize;
    for (step, &end_window) in window_ends.iter().enumerate() {
        let (accept_stat, _, _, evals, _) = nuts_transition(
            model,
            &mut state,
            eps,
            &metric,
            config.max_treedepth,
            &mut rng,
            &mut tape,
        );
        total_evals += evals;
        eps = da.update(accept_stat);

        if step >= init_buf && step < slow_end {
            welford.update(&state.theta);
        }
        if end_window {
            metric = welford.finalize_metric();
            welford.reset();
            eps = find_reasonable_epsilon(model, &state, &metric, eps, &mut rng, &mut tape);
            da = DualAveraging::new(eps, config.target_accept);
        }
    }

    let final_eps = da.final_eps();
    let mut unconstrained_draws = Vec::with_capacity(config.num_samples);
    let mut constrained_draws = Vec::with_capacity(config.num_samples);
    let mut energies = Vec::with_capacity(config.num_samples);
    let mut divergences = 0usize;
    let mut max_treedepth_hits = 0usize;
    let mut accept_sum = 0.0;

    for _ in 0..config.num_samples {
        let (accept_stat, div, hit_max, evals, energy) = nuts_transition(
            model,
            &mut state,
            final_eps,
            &metric,
            config.max_treedepth,
            &mut rng,
            &mut tape,
        );
        total_evals += evals;
        if div {
            divergences += 1;
        }
        if hit_max {
            max_treedepth_hits += 1;
        }
        accept_sum += accept_stat;
        energies.push(energy);
        unconstrained_draws.push(state.theta.clone());
        let (_, cvals) = model.constrained_names_and_values(&state.theta)?;
        constrained_draws.push(cvals);
    }

    Ok(ChainOutput {
        metric,
        unconstrained_draws,
        constrained_draws,
        step_size: final_eps,
        divergences,
        max_treedepth_hits,
        mean_accept_prob: if config.num_samples > 0 {
            accept_sum / (config.num_samples as f64)
        } else {
            0.0
        },
        leapfrog_evals: total_evals,
        energies,
    })
}

/// Runs multi-chain Dynamic NUTS sampling (with optional Pathfinder warm-start) in parallel via `std::thread::scope`.
pub fn run_nuts<M: LogPosterior>(model: &M, config: &NutsConfig) -> Result<SamplerResult> {
    let (chains, pathfinder_elbo) = sample_chains(model, config)?;
    let outputs = chains.into_iter().map(ChainOutputData::from).collect();
    finalize_sampler_result(model, outputs, pathfinder_elbo, config.compute_loo)
}

fn sample_chains<M: LogPosterior>(
    model: &M,
    config: &NutsConfig,
) -> Result<(Vec<ChainOutput>, Option<f64>)> {
    if config.max_treedepth == 0
        || !config.init_step_size.is_finite()
        || config.init_step_size <= 0.0
        || !(config.target_accept > 0.0 && config.target_accept < 1.0)
    {
        return Err(NutsError::InvalidInput(
            "invalid tree depth, step size or target acceptance".into(),
        ));
    }
    if config.num_chains < 1 || config.num_samples < 1 {
        return Err(NutsError::InvalidInput(
            "num_chains and num_samples must be >= 1".to_string(),
        ));
    }
    let d = model.dim();
    if d == 0 {
        return Err(NutsError::InvalidInput(
            "model dimension must be > 0".to_string(),
        ));
    }

    let (init_points, pathfinder_elbo) = if config.use_pathfinder {
        let pf = run_pathfinder(model, config.num_chains, &config.pathfinder)?;
        (pf.initial_points, Some(pf.best_elbo))
    } else {
        let mut rng = Rng::from_seed(config.seed ^ 0x5555_aaaa_3333_cccc);
        let mut tape = Tape::new();
        let mut g = vec![0.0; d];
        let mut pts = Vec::with_capacity(config.num_chains);
        for _ in 0..config.num_chains {
            let mut x = vec![0.0; d];
            let mut ok = false;
            for attempt in 0..12 {
                let scale = 1.0 * (0.5f64).powi(attempt / 2);
                for xi in &mut x {
                    *xi = (2.0 * rng.uniform01() - 1.0) * scale;
                }
                if let Ok(lp) = model.log_prob_and_grad(&x, &mut tape, &mut g) {
                    if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                        ok = true;
                        break;
                    }
                }
            }
            if !ok {
                x.fill(0.0);
            }
            pts.push(x);
        }
        (pts, None)
    };

    let workers = if config.num_threads == 1 {
        1
    } else if config.num_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(config.num_chains)
    } else {
        config.num_threads.min(config.num_chains)
    };

    let chain_outputs: Vec<Result<ChainOutput>> = if workers <= 1 {
        init_points
            .iter()
            .enumerate()
            .map(|(c, pt)| run_single_chain(model, pt, c, config))
            .collect()
    } else {
        std::thread::scope(|scope| {
            let chunk = config.num_chains.div_ceil(workers);
            let handles = init_points
                .chunks(chunk)
                .enumerate()
                .map(|(i, pts)| {
                    scope.spawn(move || {
                        pts.iter()
                            .enumerate()
                            .map(|(j, pt)| run_single_chain(model, pt, i * chunk + j, config))
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .flat_map(|h| {
                    h.join().unwrap_or_else(|_| {
                        vec![Err(NutsError::ConvergenceError(
                            "NUTS chain worker panicked".into(),
                        ))]
                    })
                })
                .collect()
        })
    };

    let mut outputs = Vec::with_capacity(config.num_chains);
    for res in chain_outputs {
        outputs.push(res?);
    }

    Ok((outputs, pathfinder_elbo))
}

#[path = "metal.rs"]
mod metal;
pub use metal::run_metal_hmc;

pub(crate) fn finalize_sampler_result<M: LogPosterior>(
    model: &M,
    outputs: Vec<ChainOutputData>,
    pathfinder_elbo: Option<f64>,
    compute_loo: bool,
) -> Result<SamplerResult> {
    let (param_names, _) =
        model.constrained_names_and_values(&outputs[0].unconstrained_draws[0])?;
    let p_dim = param_names.len();
    let num_chains = outputs.len();

    let mut unconstrained_draws = Vec::with_capacity(num_chains);
    let mut draws = Vec::with_capacity(num_chains);
    let mut step_sizes = Vec::with_capacity(num_chains);
    let mut divergences = Vec::with_capacity(num_chains);
    let mut max_treedepth_hits = Vec::with_capacity(num_chains);
    let mut mean_accept_probs = Vec::with_capacity(num_chains);
    let mut leapfrog_evals = Vec::with_capacity(num_chains);
    let mut ebfmi = Vec::with_capacity(num_chains);

    for o in outputs {
        ebfmi.push(compute_ebfmi(&o.energies));
        unconstrained_draws.push(o.unconstrained_draws);
        draws.push(o.constrained_draws);
        step_sizes.push(o.step_size);
        divergences.push(o.divergences);
        max_treedepth_hits.push(o.max_treedepth_hits);
        mean_accept_probs.push(o.mean_accept_prob);
        leapfrog_evals.push(o.leapfrog_evals);
    }

    let mut diagnostics = Vec::with_capacity(p_dim);
    if num_chains >= 2 && draws[0].len() >= 4 {
        for j in 0..p_dim {
            let param_chains: Vec<Vec<f64>> = draws
                .iter()
                .map(|ch| ch.iter().map(|row| row[j]).collect())
                .collect();
            diagnostics.push(diagnose_parameter(&param_names[j], &param_chains)?);
        }
    }

    let loo = if compute_loo
        && model.num_obs() > 0
        && unconstrained_draws.iter().map(Vec::len).sum::<usize>() >= 2
    {
        Some(blocked_loo(model, &unconstrained_draws)?)
    } else {
        None
    };

    Ok(SamplerResult {
        unconstrained_names: model.param_names().to_vec(),
        param_names,
        draws,
        unconstrained_draws,
        step_sizes,
        divergences,
        max_treedepth_hits,
        mean_accept_probs,
        leapfrog_evals,
        ebfmi,
        diagnostics,
        loo,
        pathfinder_elbo,
    })
}

pub(crate) struct ChainOutputData {
    pub unconstrained_draws: Vec<Vec<f64>>,
    pub constrained_draws: Vec<Vec<f64>>,
    pub step_size: f64,
    pub divergences: usize,
    pub max_treedepth_hits: usize,
    pub mean_accept_prob: f64,
    pub leapfrog_evals: usize,
    pub energies: Vec<f64>,
}

impl From<ChainOutput> for ChainOutputData {
    fn from(o: ChainOutput) -> Self {
        Self {
            unconstrained_draws: o.unconstrained_draws,
            constrained_draws: o.constrained_draws,
            step_size: o.step_size,
            divergences: o.divergences,
            max_treedepth_hits: o.max_treedepth_hits,
            mean_accept_prob: o.mean_accept_prob,
            leapfrog_evals: o.leapfrog_evals,
            energies: o.energies,
        }
    }
}
