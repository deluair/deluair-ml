//! Batched diagonal HMC. CPU NUTS supplies the adapted metric and starting
//! point. Metal evolves whitened momentum and position for every chain in one dispatch.

use super::*;
use crate::GlmmModel;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

fn io_error(err: std::io::Error) -> NutsError {
    NutsError::InvalidInput(format!(
        "Metal worker: {err}. Build nuts-metal beside nuts with swiftc."
    ))
}

fn encode(dst: &mut Vec<u8>, v: f64) {
    dst.extend_from_slice(&(v as f32).to_le_bytes());
}

/// Run randomized-length HMC using the companion Metal executable on macOS.
/// Supports the correlated non-centered Gaussian intercept and slope model.
/// Proposals use single precision. Metropolis energies and diagnostics use f64.
pub fn run_metal_hmc(
    model: &GlmmModel,
    config: &NutsConfig,
    worker: &Path,
) -> Result<SamplerResult> {
    if !matches!(config.metric, MetricKind::Diagonal) || config.num_samples == 0 {
        return Err(NutsError::InvalidInput(
            "Metal requires a diagonal metric and positive sample count".into(),
        ));
    }
    let moments = model.metal_moments()?;
    let d = model.dim();
    let c = config.num_chains;
    let mut pilot = config.clone();
    pilot.num_samples = 1;
    let (chains, elbo) = sample_chains(model, &pilot)?;
    let mut child = Command::new(worker)
        .args([d.to_string(), c.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(io_error)?;
    let result = (|| {
        let mut input = child
            .stdin
            .take()
            .ok_or_else(|| NutsError::InvalidInput("Metal stdin unavailable".into()))?;
        let mut output = child
            .stdout
            .take()
            .ok_or_else(|| NutsError::InvalidInput("Metal stdout unavailable".into()))?;
        for v in moments {
            input
                .write_all(&(v as f32).to_le_bytes())
                .map_err(io_error)?;
        }
        let mut tape = Tape::new();
        let mut grad = vec![0.0; d];
        let mut current = Vec::with_capacity(c);
        let mut lp = Vec::with_capacity(c);
        let mut increments = Vec::with_capacity(c);
        let mut draws = Vec::with_capacity(c);
        for chain in chains {
            let q = &chain.unconstrained_draws[0];
            lp.push(model.log_prob_and_grad(q, &mut tape, &mut grad)?);
            current.push(q.clone());
            if let Metric::Diagonal { inv_mass, .. } = &chain.metric {
                increments.push(
                    inv_mass
                        .iter()
                        .map(|m| chain.step_size * m.sqrt())
                        .collect::<Vec<_>>(),
                );
            }
            draws.push(ChainOutputData {
                unconstrained_draws: Vec::with_capacity(config.num_samples),
                constrained_draws: Vec::with_capacity(config.num_samples),
                energies: Vec::with_capacity(config.num_samples),
                step_size: chain.step_size,
                divergences: 0,
                max_treedepth_hits: 0,
                mean_accept_prob: 0.0,
                leapfrog_evals: chain.leapfrog_evals,
            });
        }
        let mut rng = Rng::from_seed(config.seed ^ 0x348b_75ae_241f_eda1);
        let stride = 4 * (1 + 3 * d);
        let mut packet = Vec::with_capacity(c * stride);
        let mut proposal = vec![0.0; d];
        // A zero-step dispatch validates the device gradient against the AD
        // tape at each pilot endpoint before any proposals can be retained.
        for iter in 0..=config.num_samples {
            packet.clear();
            for i in 0..c {
                let chain = &mut draws[i];
                let limit = (std::f64::consts::TAU / chain.step_size)
                    .ceil()
                    .clamp(1.0, 256.0) as usize;
                let steps = if iter == 0 {
                    0
                } else {
                    1 + rng.gen_index(limit)
                };
                chain.leapfrog_evals += steps;
                encode(&mut packet, steps as f64);
                for &q in &current[i] {
                    encode(&mut packet, q);
                }
                let mut energy = -lp[i];
                for _ in 0..d {
                    let p = rng.normal01();
                    energy += 0.5 * p * p;
                    encode(&mut packet, p);
                }
                if iter > 0 {
                    chain.energies.push(energy);
                }
                for &h in &increments[i] {
                    encode(&mut packet, h);
                }
            }
            input.write_all(&packet).map_err(io_error)?;
            output.read_exact(&mut packet).map_err(io_error)?;
            for (i, row) in packet.chunks_exact(stride).enumerate() {
                let words = row.as_chunks::<4>().0;
                let get = |j: usize| f32::from_le_bytes(words[j + 1]) as f64;
                for (j, q) in proposal.iter_mut().enumerate() {
                    *q = get(j);
                }
                let proposed = model.log_prob_and_grad(&proposal, &mut tape, &mut grad);
                if iter == 0 {
                    proposed?;
                    for (j, &cpu) in grad.iter().enumerate() {
                        let gpu = get(2 * d + j);
                        if !gpu.is_finite() || (cpu - gpu).abs() > 0.05 + 0.001 * cpu.abs() {
                            return Err(NutsError::NumericalError(format!(
                                "Metal gradient mismatch at {j}: {gpu} vs {cpu}"
                            )));
                        }
                    }
                    continue;
                }
                let chain = &mut draws[i];
                let next = proposed.unwrap_or(f64::NEG_INFINITY);
                let kinetic: f64 = (0..d).map(|j| 0.5 * get(d + j).powi(2)).sum();
                let delta = kinetic - next - chain.energies[iter - 1];
                if !delta.is_finite() || delta > 1000.0 {
                    chain.divergences += 1;
                } else {
                    let accept = (-delta).exp().min(1.0);
                    chain.mean_accept_prob += accept / config.num_samples as f64;
                    if rng.uniform01() < accept {
                        lp[i] = next;
                        current[i].copy_from_slice(&proposal);
                    }
                }
                chain.unconstrained_draws.push(current[i].clone());
                chain
                    .constrained_draws
                    .push(model.constrained_names_and_values(&current[i])?.1);
            }
        }
        Ok(draws)
    })();
    let status = child.wait().map_err(io_error)?;
    let draws = result?;
    if !status.success() {
        return Err(NutsError::ConvergenceError(format!(
            "Metal worker exited with {status}"
        )));
    }
    finalize_sampler_result(model, draws, elbo, config.compute_loo)
}
