//! Batched Multi-Chain ChEES-HMC (Hoffman & Sountsov 2021) with Halton quasi-random trajectory jittering.

use crate::ad::Tape;
use crate::error::{NutsError, Result};
use crate::math::{halton, Rng};
use crate::model::LogPosterior;
use crate::nuts::{finalize_sampler_result, ChainOutputData, SamplerResult};
use crate::pathfinder::{run_pathfinder, PathfinderConfig};

/// Configuration for batched multi-chain ChEES-HMC sampling.
#[derive(Debug, Clone)]
pub struct CheesConfig {
    /// Number of parallel chains in the batch (recommended `>= 4`, e.g. `8` or `16`).
    pub num_chains: usize,
    /// Number of warmup iterations.
    pub num_warmup: usize,
    /// Number of retained post-warmup draws per chain.
    pub num_samples: usize,
    /// Target Metropolis acceptance rate (default `0.651` for HMC).
    pub target_accept: f64,
    /// Initial leapfrog step size.
    pub init_step_size: f64,
    /// Initial integration time `T_max` before ChEES adaptation.
    pub init_trajectory_length: f64,
    /// Maximum leapfrog steps per trajectory guard.
    pub max_leapfrog_steps: usize,
    /// Whether to initialize chains via Pathfinder.
    pub use_pathfinder: bool,
    /// Pathfinder settings when `use_pathfinder = true`.
    pub pathfinder: PathfinderConfig,
    /// Worker threads (`0` = auto `available_parallelism()`, `1` = sequential).
    pub num_threads: usize,
    /// Whether to compute pointwise log-likelihoods for PSIS-LOO.
    pub compute_loo: bool,
    /// Deterministic base seed.
    pub seed: u64,
}

impl Default for CheesConfig {
    fn default() -> Self {
        Self {
            num_chains: 8,
            num_warmup: 500,
            num_samples: 500,
            target_accept: 0.651,
            init_step_size: 0.05,
            init_trajectory_length: 0.5,
            max_leapfrog_steps: 256,
            use_pathfinder: true,
            pathfinder: PathfinderConfig::default(),
            num_threads: 0,
            compute_loo: true,
            seed: 54321,
        }
    }
}

#[derive(Debug, Clone)]
struct ChainState {
    theta: Vec<f64>,
    grad: Vec<f64>,
    lp: f64,
}

struct StepOutcome {
    prop_theta: Vec<f64>,
    prop_grad: Vec<f64>,
    prop_lp: f64,
    prop_p: Vec<f64>,
    accept_prob: f64,
    accepted: bool,
    divergent: bool,
    energy: f64,
    steps: usize,
}

#[allow(clippy::too_many_arguments)]
fn batch_leapfrog_chain<M: LogPosterior>(
    model: &M,
    state: &ChainState,
    inv_mass: &[f64],
    sqrt_mass: &[f64],
    eps: f64,
    num_steps: usize,
    rng: &mut Rng,
    tape: &mut Tape,
) -> StepOutcome {
    let d = state.theta.len();
    let p0: Vec<f64> = sqrt_mass.iter().map(|&s| s * rng.normal01()).collect();
    let mut kin0 = 0.0;
    for i in 0..d {
        kin0 += 0.5 * p0[i] * p0[i] * inv_mass[i];
    }
    let h0 = -state.lp + kin0;

    let mut q = state.theta.clone();
    let mut g = state.grad.clone();
    let mut p = p0;
    let mut lp = state.lp;
    let mut diverged = false;

    let mut steps = 0;
    for _ in 0..num_steps {
        steps += 1;
        for i in 0..d {
            p[i] += 0.5 * eps * g[i];
        }
        for i in 0..d {
            q[i] += eps * p[i] * inv_mass[i];
        }
        let ok = match model.log_prob_and_grad(&q, tape, &mut g) {
            Ok(val) if val.is_finite() && g.iter().all(|v| v.is_finite()) => {
                lp = val;
                true
            }
            _ => false,
        };
        if !ok {
            diverged = true;
            break;
        }
        for i in 0..d {
            p[i] += 0.5 * eps * g[i];
        }
    }

    if diverged {
        return StepOutcome {
            prop_theta: state.theta.clone(),
            prop_grad: state.grad.clone(),
            prop_lp: state.lp,
            prop_p: vec![0.0; d],
            accept_prob: 0.0,
            accepted: false,
            divergent: true,
            energy: h0,
            steps,
        };
    }

    let mut kin1 = 0.0;
    for i in 0..d {
        kin1 += 0.5 * p[i] * p[i] * inv_mass[i];
    }
    let h1 = -lp + kin1;
    let delta_h = h1 - h0;
    let divergent = !delta_h.is_finite() || delta_h > 1000.0;
    let accept_prob = if divergent {
        0.0
    } else {
        (h0 - h1).exp().min(1.0)
    };
    let accepted = !divergent && rng.uniform01() < accept_prob;
    let energy = h0;

    StepOutcome {
        prop_theta: q,
        prop_grad: g,
        prop_lp: lp,
        prop_p: p,
        accept_prob,
        accepted,
        divergent,
        energy,
        steps,
    }
}

/// Runs batched multi-chain ChEES-HMC sampling in parallel via `std::thread::scope`.
pub fn run_chees_hmc<M: LogPosterior>(model: &M, config: &CheesConfig) -> Result<SamplerResult> {
    if config.max_leapfrog_steps == 0
        || !config.init_trajectory_length.is_finite()
        || config.init_trajectory_length <= 0.0
        || !config.init_step_size.is_finite()
        || config.init_step_size <= 0.0
        || !(config.target_accept > 0.0 && config.target_accept < 1.0)
    {
        return Err(NutsError::InvalidInput(
            "invalid trajectory length, step size or target acceptance".into(),
        ));
    }
    if config.num_chains < 2 || config.num_samples < 1 {
        return Err(NutsError::InvalidInput(
            "ChEES-HMC requires num_chains >= 2 and num_samples >= 1".to_string(),
        ));
    }
    let d = model.dim();
    if d == 0 {
        return Err(NutsError::InvalidInput(
            "model dimension must be > 0".to_string(),
        ));
    }

    let c_num = config.num_chains;
    let (init_points, pathfinder_elbo) = if config.use_pathfinder {
        let pf = run_pathfinder(model, c_num, &config.pathfinder)?;
        (pf.initial_points, Some(pf.best_elbo))
    } else {
        let mut rng = Rng::from_seed(config.seed ^ 0x2468_ace0_1357_9bdf);
        let mut tape = Tape::new();
        let mut g = vec![0.0; d];
        let mut pts = Vec::with_capacity(c_num);
        for _ in 0..c_num {
            let mut x = vec![0.0; d];
            let mut ok = false;
            for attempt in 0..10 {
                let s = 0.5 * (0.5f64).powi(attempt / 2);
                for xi in &mut x {
                    *xi = (2.0 * rng.uniform01() - 1.0) * s;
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
            .min(c_num)
    } else {
        config.num_threads.min(c_num)
    };

    let mut states = Vec::with_capacity(c_num);
    let mut rngs = Vec::with_capacity(c_num);
    let mut tapes = Vec::with_capacity(c_num);
    {
        let mut init_tape = Tape::with_capacity(1024);
        for (c, pt) in init_points.into_iter().enumerate() {
            let mut g = vec![0.0; d];
            let lp = model.log_prob_and_grad(&pt, &mut init_tape, &mut g)?;
            states.push(ChainState {
                theta: pt,
                grad: g,
                lp,
            });
            rngs.push(Rng::from_seed(
                config
                    .seed
                    .wrapping_add((c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            ));
            tapes.push(Tape::with_capacity(1024));
        }
    }

    let mut inv_mass = vec![1.0; d];
    let mut sqrt_mass = vec![1.0; d];

    // Step-size dual averaging state
    let mut eps = config.init_step_size.clamp(1e-5, 1.0);
    let mut mu = (10.0 * eps).ln();
    let mut h_bar = 0.0;
    let mut log_eps_bar = eps.ln();
    let mut da_start = 0;
    let gamma = 0.05;
    let t0 = 10.0;
    let kappa = 0.75;

    // Trajectory length ChEES Adam state
    let mut log_t_max = config.init_trajectory_length.max(1e-3).ln();
    let mut log_t_bar = log_t_max;
    let mut adam_v = 0.0;
    let mut adam_m = 0.0;
    let adam_lr = 0.05;
    let beta1 = 0.0;
    let beta2 = 0.95;

    // Pooled online Welford variance across chains for diagonal mass matrix
    let mut w_count = 0usize;
    let mut w_mean = vec![0.0; d];
    let mut w_m2 = vec![0.0; d];
    let mass_start = (config.num_warmup as f64 * 0.15) as usize;
    let mass_end = (config.num_warmup as f64 * 0.85) as usize;

    let mut total_evals = vec![0usize; c_num];
    let mut divergences = vec![0usize; c_num];
    let mut accept_sums = vec![0.0; c_num];
    let mut unconstrained_draws = vec![Vec::with_capacity(config.num_samples); c_num];
    let mut constrained_draws = vec![Vec::with_capacity(config.num_samples); c_num];
    let mut energies = vec![Vec::with_capacity(config.num_samples); c_num];

    let total_iters = config.num_warmup + config.num_samples;
    for iter in 0..total_iters {
        let is_warmup = iter < config.num_warmup;
        let cur_eps = if is_warmup {
            eps
        } else {
            log_eps_bar.clamp(-14.0, 2.0).exp()
        };
        let cur_t_max = if is_warmup {
            log_t_max.exp()
        } else {
            log_t_bar.exp()
        };

        // Halton quasi-random trajectory length jittering in (0, cur_t_max]
        let u_halton = halton((iter + 1) as u64, 2).max(0.05);
        let traj_time = u_halton * cur_t_max.min(cur_eps * config.max_leapfrog_steps as f64);
        let num_steps = ((traj_time / cur_eps).round() as usize)
            .max(1)
            .min(config.max_leapfrog_steps);

        let outcomes: Vec<StepOutcome> = if workers <= 1 {
            states
                .iter()
                .zip(rngs.iter_mut())
                .zip(tapes.iter_mut())
                .map(|((st, rng), tape)| {
                    batch_leapfrog_chain(
                        model, st, &inv_mass, &sqrt_mass, cur_eps, num_steps, rng, tape,
                    )
                })
                .collect()
        } else {
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(c_num);
                let states_ref = &states;
                let inv_ref = &inv_mass;
                let sqrt_ref = &sqrt_mass;
                let chunk = c_num.div_ceil(workers);
                for ((sts, rs), ts) in states_ref
                    .chunks(chunk)
                    .zip(rngs.chunks_mut(chunk))
                    .zip(tapes.chunks_mut(chunk))
                {
                    handles.push(scope.spawn(move || {
                        sts.iter()
                            .zip(rs)
                            .zip(ts)
                            .map(|((st, rng), tape)| {
                                batch_leapfrog_chain(
                                    model, st, inv_ref, sqrt_ref, cur_eps, num_steps, rng, tape,
                                )
                            })
                            .collect::<Vec<_>>()
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map(|parts| parts.into_iter().flatten().collect())
            })
            .map_err(|_| {
                NutsError::ConvergenceError("ChEES-HMC worker thread panicked".to_string())
            })?
        };

        for (te, out) in total_evals.iter_mut().zip(&outcomes) {
            *te += out.steps;
        }

        if is_warmup {
            // Compute ChEES gradient wrt log(T_max)
            let mut mean_cur = vec![0.0; d];
            let mut mean_prop = vec![0.0; d];
            for c in 0..c_num {
                for j in 0..d {
                    mean_cur[j] += states[c].theta[j];
                    mean_prop[j] += outcomes[c].prop_theta[j];
                }
            }
            for j in 0..d {
                mean_cur[j] /= c_num as f64;
                mean_prop[j] /= c_num as f64;
            }

            let mut chees_grad_sum = 0.0;
            let mut accept_sum = 0.0;
            let mut valid_chains = 0usize;
            for c in 0..c_num {
                accept_sum += outcomes[c].accept_prob;
                if outcomes[c].divergent {
                    continue;
                }
                let (mut cur, mut prop, mut proj) = (0.0, 0.0, 0.0);
                for j in 0..d {
                    let x = states[c].theta[j] - mean_cur[j];
                    let y = outcomes[c].prop_theta[j] - mean_prop[j];
                    cur += x * x;
                    prop += y * y;
                    proj += y * (outcomes[c].prop_p[j] * inv_mass[j]);
                }
                let sq_diff = prop - cur;
                let g_c = outcomes[c].accept_prob * sq_diff * proj * (num_steps as f64 * cur_eps);
                if g_c.is_finite() {
                    chees_grad_sum += g_c;
                    valid_chains += 1;
                }
            }

            let mean_accept = accept_sum / (c_num as f64);
            // Update step size via dual averaging
            let mf = (iter + 1 - da_start) as f64;
            let w = 1.0 / (mf + t0);
            h_bar = (1.0 - w) * h_bar + w * (config.target_accept - mean_accept);
            let log_eps = mu - (mf.sqrt() / gamma) * h_bar;
            let eta = mf.powf(-kappa);
            log_eps_bar = (1.0 - eta) * log_eps_bar + eta * log_eps;
            eps = log_eps.clamp(-14.0, 2.0).exp();

            // Update log(T_max) via Adam ascent on ChEES gradient
            if valid_chains > 0 {
                let g_chees = chees_grad_sum / (valid_chains as f64);
                adam_m = beta1 * adam_m + (1.0 - beta1) * g_chees;
                adam_v = beta2 * adam_v + (1.0 - beta2) * g_chees * g_chees;
                let step_t = (adam_m / (1.0 - beta1.powi((iter + 1) as i32)))
                    / ((adam_v / (1.0 - beta2.powi((iter + 1) as i32))).sqrt() + 1e-8);
                if step_t.is_finite() {
                    log_t_max = (log_t_max + adam_lr * step_t).clamp(-4.0, 5.0);
                    log_t_bar = (1.0 - eta) * log_t_bar + eta * log_t_max;
                }
            }

            // Accept/reject states
            for (c, out) in outcomes.into_iter().enumerate() {
                if out.accepted {
                    states[c].theta = out.prop_theta;
                    states[c].grad = out.prop_grad;
                    states[c].lp = out.prop_lp;
                }
                if iter >= mass_start && iter < mass_end {
                    w_count += 1;
                    let fc = w_count as f64;
                    for j in 0..d {
                        let d1 = states[c].theta[j] - w_mean[j];
                        w_mean[j] += d1 / fc;
                        let d2 = states[c].theta[j] - w_mean[j];
                        w_m2[j] += d1 * d2;
                    }
                }
            }

            if iter + 1 == mass_end && w_count > 4 {
                let n_f = w_count as f64;
                let ws = n_f / (n_f + 5.0);
                let wp = (5.0 / (n_f + 5.0)) * 1e-3;
                for j in 0..d {
                    let var = (w_m2[j] / (n_f - 1.0)).max(1e-12);
                    let reg = (ws * var + wp).clamp(1e-6, 1e4);
                    inv_mass[j] = reg;
                    sqrt_mass[j] = 1.0 / reg.sqrt();
                }
                // Reset dual averaging mu around current eps after mass adaptation
                mu = (10.0 * eps).ln();
                h_bar = 0.0;
                log_eps_bar = eps.ln();
                da_start = iter + 1;
            }
        } else {
            for (c, out) in outcomes.into_iter().enumerate() {
                if out.divergent {
                    divergences[c] += 1;
                }
                accept_sums[c] += out.accept_prob;
                energies[c].push(out.energy);
                if out.accepted {
                    states[c].theta = out.prop_theta;
                    states[c].grad = out.prop_grad;
                    states[c].lp = out.prop_lp;
                }
                unconstrained_draws[c].push(states[c].theta.clone());
                let (_, cvals) = model.constrained_names_and_values(&states[c].theta)?;
                constrained_draws[c].push(cvals);
            }
        }
    }

    let final_eps = log_eps_bar.clamp(-14.0, 2.0).exp();
    let mut outputs = Vec::with_capacity(c_num);
    for c in 0..c_num {
        outputs.push(ChainOutputData {
            unconstrained_draws: std::mem::take(&mut unconstrained_draws[c]),
            constrained_draws: std::mem::take(&mut constrained_draws[c]),
            step_size: final_eps,
            divergences: divergences[c],
            max_treedepth_hits: 0,
            mean_accept_prob: accept_sums[c] / (config.num_samples as f64),
            leapfrog_evals: total_evals[c],
            energies: std::mem::take(&mut energies[c]),
        });
    }

    finalize_sampler_result(model, outputs, pathfinder_elbo, config.compute_loo)
}
