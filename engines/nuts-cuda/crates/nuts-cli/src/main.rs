//! CLI runner for `nuts-core` hierarchical Bayesian GLMM sampling, Pathfinder, ChEES-HMC, diagnostics, and PSIS-LOO.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use nuts_core::ad::Tape;
use nuts_core::chees::{run_chees_hmc, CheesConfig};
use nuts_core::error::{NutsError, Result};
use nuts_core::formula::Parameterization;
use nuts_core::json::JsonValue;
use nuts_core::loo::psis_loo;
use nuts_core::math::Rng;
use nuts_core::model::{GlmmModel, GlmmSpec, Likelihood, LogPosterior, PriorConfig};
use nuts_core::nuts::{run_nuts, MetricKind, NutsConfig, SamplerResult};
use nuts_core::pathfinder::PathfinderConfig;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

struct CliArgs {
    mode: String,
    input: Option<String>,
    threads: Option<usize>,
    sampler: Option<String>,
    chains: Option<usize>,
    warmup: Option<usize>,
    samples: Option<usize>,
    metric: Option<String>,
    pathfinder: Option<bool>,
    seed: Option<u64>,
}

fn parse_args() -> std::result::Result<CliArgs, String> {
    let args: Vec<String> = env::args().collect();
    let mut out = CliArgs {
        mode: "sample".to_string(),
        input: None,
        threads: None,
        sampler: None,
        chains: None,
        warmup: None,
        samples: None,
        metric: None,
        pathfinder: None,
        seed: None,
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: nuts --mode <sample|grad-check|loo-check> --input <path.json> [--sampler nuts|chees|metal] [--metric diagonal|dense] [--threads N] [--chains N] [--warmup N] [--samples N] [--pathfinder true|false] [--seed N]"
                );
                process::exit(0);
            }
            "--mode" => {
                i += 1;
                out.mode = args.get(i).cloned().ok_or("missing --mode value")?;
            }
            "--input" => {
                i += 1;
                out.input = Some(args.get(i).cloned().ok_or("missing --input value")?);
            }
            "--threads" => {
                i += 1;
                let s = args.get(i).ok_or("missing --threads value")?;
                out.threads = Some(s.parse().map_err(|_| format!("invalid --threads: {s}"))?);
            }
            "--sampler" => {
                i += 1;
                out.sampler = Some(args.get(i).cloned().ok_or("missing --sampler value")?);
            }
            "--chains" => {
                i += 1;
                let s = args.get(i).ok_or("missing --chains value")?;
                out.chains = Some(s.parse().map_err(|_| format!("invalid --chains: {s}"))?);
            }
            "--warmup" => {
                i += 1;
                let s = args.get(i).ok_or("missing --warmup value")?;
                out.warmup = Some(s.parse().map_err(|_| format!("invalid --warmup: {s}"))?);
            }
            "--samples" => {
                i += 1;
                let s = args.get(i).ok_or("missing --samples value")?;
                out.samples = Some(s.parse().map_err(|_| format!("invalid --samples: {s}"))?);
            }
            "--metric" => {
                i += 1;
                out.metric = Some(args.get(i).cloned().ok_or("missing --metric value")?);
            }
            "--pathfinder" => {
                i += 1;
                let s = args.get(i).ok_or("missing --pathfinder value")?;
                out.pathfinder = Some(match s.as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => return Err(format!("invalid --pathfinder: {s}")),
                });
            }
            "--seed" => {
                i += 1;
                let s = args.get(i).ok_or("missing --seed value")?;
                out.seed = Some(s.parse().map_err(|_| format!("invalid --seed: {s}"))?);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }
    Ok(out)
}

fn parse_likelihood(name: &str, obj: &BTreeMap<String, JsonValue>) -> Result<Likelihood> {
    match name {
        "gaussian" => Ok(Likelihood::Gaussian),
        "student_t" => Ok(Likelihood::StudentT),
        "bernoulli_logit" => Ok(Likelihood::BernoulliLogit),
        "bernoulli_probit" => Ok(Likelihood::BernoulliProbit),
        "binomial_logit" => Ok(Likelihood::BinomialLogit),
        "poisson_log" => Ok(Likelihood::PoissonLog),
        "neg_binomial" | "negative_binomial" => Ok(Likelihood::NegativeBinomialLog),
        "cumulative_ordinal" => {
            let k = obj
                .get("num_categories")
                .ok_or_else(|| NutsError::InvalidInput("missing num_categories".to_string()))?
                .as_f64()?;
            if k.fract() != 0.0 || k < 2.0 {
                return Err(NutsError::InvalidInput(
                    "expected integral num_categories >= 2".into(),
                ));
            }
            Ok(Likelihood::CumulativeOrdinal {
                num_categories: k as usize,
            })
        }
        "zip" | "zero_inflated_poisson" => Ok(Likelihood::ZeroInflatedPoisson),
        "zinb" | "zero_inflated_neg_binomial" => Ok(Likelihood::ZeroInflatedNegBinomial),
        "hurdle_poisson" => Ok(Likelihood::HurdlePoisson),
        "hurdle_neg_binomial" => Ok(Likelihood::HurdleNegBinomial),
        "exponential_survival" => Ok(Likelihood::ExponentialSurvival),
        "weibull_survival" => Ok(Likelihood::WeibullSurvival),
        "cox_ph" => Ok(Likelihood::CoxPH),
        other => Err(NutsError::InvalidInput(format!(
            "unknown likelihood '{other}'"
        ))),
    }
}

fn load_model_from_json(
    root: &BTreeMap<String, JsonValue>,
    path: &str,
) -> Result<(GlmmModel, usize)> {
    let formula = root
        .get("formula")
        .ok_or_else(|| NutsError::InvalidInput("missing 'formula'".to_string()))?
        .as_str()?
        .to_string();
    let aux_formula = match root.get("aux_formula") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_str()?.to_string()),
    };
    let lik_name = root
        .get("likelihood")
        .ok_or_else(|| NutsError::InvalidInput("missing 'likelihood'".to_string()))?
        .as_str()?;
    let likelihood = parse_likelihood(lik_name, root)?;

    let param_mode = match root
        .get("parameterization")
        .map(JsonValue::as_str)
        .transpose()?
    {
        Some("centered") => Parameterization::Centered,
        Some("non_centered") => Parameterization::NonCentered,
        None | Some("auto") => Parameterization::Auto,
        Some(v) => {
            return Err(NutsError::InvalidInput(format!(
                "unknown parameterization {v}"
            )))
        }
    };

    let mut priors = PriorConfig::default();
    if let Some(p_val) = root.get("priors") {
        let po = p_val.as_object()?;
        if let Some(v) = po.get("beta_sd") {
            priors.beta_sd = v.as_f64()?;
        }
        if let Some(v) = po.get("scale_sd") {
            priors.scale_sd = v.as_f64()?;
        }
        if let Some(v) = po.get("lkj_eta") {
            priors.lkj_eta = v.as_f64()?;
        }
        if let Some(v) = po.get("pos_shape") {
            priors.pos_shape = v.as_f64()?;
        }
        if let Some(v) = po.get("pos_rate") {
            priors.pos_rate = v.as_f64()?;
        }
    }

    let spec = GlmmSpec {
        formula,
        aux_formula,
        likelihood,
        parameterization: param_mode,
        priors,
    };
    let data = root
        .get("data")
        .ok_or_else(|| NutsError::InvalidInput("missing data".into()))?;
    let (df, dropped) = spec.read_data(
        data,
        std::path::Path::new(path)
            .parent()
            .unwrap_or(std::path::Path::new(".")),
    )?;
    Ok((GlmmModel::from_spec(&spec, &df)?, dropped))
}

fn sampler_result_to_json(
    res: &SamplerResult,
    dim: usize,
    elapsed_ms: f64,
    threads_used: usize,
) -> JsonValue {
    let mut root = BTreeMap::new();
    root.insert("dim".to_string(), JsonValue::Number(dim as f64));
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    root.insert(
        "threads_used".to_string(),
        JsonValue::Number(threads_used as f64),
    );
    if let Some(elbo) = res.pathfinder_elbo {
        root.insert("pathfinder_elbo".to_string(), JsonValue::Number(elbo));
    }
    root.insert(
        "step_sizes".to_string(),
        JsonValue::Array(
            res.step_sizes
                .iter()
                .map(|&v| JsonValue::Number(v))
                .collect(),
        ),
    );
    root.insert(
        "divergences".to_string(),
        JsonValue::Array(
            res.divergences
                .iter()
                .map(|&v| JsonValue::Number(v as f64))
                .collect(),
        ),
    );
    root.insert(
        "max_treedepth_hits".to_string(),
        JsonValue::Array(
            res.max_treedepth_hits
                .iter()
                .map(|&v| JsonValue::Number(v as f64))
                .collect(),
        ),
    );
    root.insert(
        "mean_accept_probs".to_string(),
        JsonValue::Array(
            res.mean_accept_probs
                .iter()
                .map(|&v| JsonValue::Number(v))
                .collect(),
        ),
    );
    root.insert(
        "leapfrog_evals".to_string(),
        JsonValue::Array(
            res.leapfrog_evals
                .iter()
                .map(|&v| JsonValue::Number(v as f64))
                .collect(),
        ),
    );
    root.insert(
        "ebfmi".to_string(),
        JsonValue::Array(res.ebfmi.iter().map(|&v| JsonValue::Number(v)).collect()),
    );

    let diag_arr: Vec<JsonValue> = res
        .diagnostics
        .iter()
        .map(|d| {
            let mut m = BTreeMap::new();
            m.insert("name".to_string(), JsonValue::String(d.name.clone()));
            m.insert("mean".to_string(), JsonValue::Number(d.mean));
            m.insert("sd".to_string(), JsonValue::Number(d.sd));
            m.insert("q05".to_string(), JsonValue::Number(d.q05));
            m.insert("q50".to_string(), JsonValue::Number(d.q50));
            m.insert("q95".to_string(), JsonValue::Number(d.q95));
            m.insert("split_rhat".to_string(), JsonValue::Number(d.split_rhat));
            m.insert("bulk_ess".to_string(), JsonValue::Number(d.bulk_ess));
            m.insert("tail_ess".to_string(), JsonValue::Number(d.tail_ess));
            m.insert("mcse".to_string(), JsonValue::Number(d.mcse));
            JsonValue::Object(m)
        })
        .collect();
    root.insert("diagnostics".to_string(), JsonValue::Array(diag_arr));

    if let Some(ref loo) = res.loo {
        let mut lm = BTreeMap::new();
        lm.insert("elpd_loo".to_string(), JsonValue::Number(loo.elpd_loo));
        lm.insert(
            "se_elpd_loo".to_string(),
            JsonValue::Number(loo.se_elpd_loo),
        );
        lm.insert("p_loo".to_string(), JsonValue::Number(loo.p_loo));
        lm.insert("se_p_loo".to_string(), JsonValue::Number(loo.se_p_loo));
        lm.insert("looic".to_string(), JsonValue::Number(loo.looic));
        lm.insert("se_looic".to_string(), JsonValue::Number(loo.se_looic));
        let mut kc = BTreeMap::new();
        kc.insert(
            "good".to_string(),
            JsonValue::Number(loo.pareto_k_counts.good as f64),
        );
        kc.insert(
            "ok".to_string(),
            JsonValue::Number(loo.pareto_k_counts.ok as f64),
        );
        kc.insert(
            "bad".to_string(),
            JsonValue::Number(loo.pareto_k_counts.bad as f64),
        );
        kc.insert(
            "very_bad".to_string(),
            JsonValue::Number(loo.pareto_k_counts.very_bad as f64),
        );
        lm.insert("pareto_k_counts".to_string(), JsonValue::Object(kc));
        root.insert("loo".to_string(), JsonValue::Object(lm));
    }

    JsonValue::Object(root)
}

fn run_cli(args: CliArgs) -> Result<String> {
    let input_path = args
        .input
        .ok_or_else(|| NutsError::InvalidInput("missing --input <path.json>".to_string()))?;
    let raw = fs::read_to_string(&input_path)
        .map_err(|e| NutsError::InvalidInput(format!("failed to read {input_path}: {e}")))?;
    let parsed = JsonValue::parse(&raw)?;
    let root = parsed.as_object()?;

    match args.mode.as_str() {
        "sample" => {
            let (model, dropped) = load_model_from_json(root, &input_path)?;
            let sampler = args
                .sampler
                .as_deref()
                .or_else(|| root.get("sampler").and_then(|v| v.as_str().ok()))
                .unwrap_or("nuts");
            if !matches!(sampler, "chees" | "nuts" | "metal") {
                return Err(NutsError::InvalidInput(format!(
                    "unknown sampler {sampler}"
                )));
            }
            for key in ["chains", "warmup", "threads", "samples", "seed"] {
                if let Some(value) = root.get(key) {
                    let n = value.as_f64()?;
                    if n.fract() != 0.0 || !(0.0..=9_007_199_254_740_991.0).contains(&n) {
                        return Err(NutsError::InvalidInput(format!("invalid integer {key}")));
                    }
                }
            }
            for key in ["pathfinder", "compute_loo"] {
                if let Some(value) = root.get(key) {
                    value.as_bool()?;
                }
            }
            for key in ["sampler", "metric"] {
                if let Some(value) = root.get(key) {
                    value.as_str()?;
                }
            }
            let chains = args
                .chains
                .or_else(|| {
                    root.get("chains")
                        .and_then(|v| v.as_f64().ok())
                        .map(|n| n as usize)
                })
                .unwrap_or(4);
            let warmup = args
                .warmup
                .or_else(|| {
                    root.get("warmup")
                        .and_then(|v| v.as_f64().ok())
                        .map(|n| n as usize)
                })
                .unwrap_or(500);
            let samples = args
                .samples
                .or_else(|| {
                    root.get("samples")
                        .and_then(|v| v.as_f64().ok())
                        .map(|n| n as usize)
                })
                .unwrap_or(500);
            let threads = args
                .threads
                .or_else(|| {
                    root.get("threads")
                        .and_then(|v| v.as_f64().ok())
                        .map(|n| n as usize)
                })
                .unwrap_or(0);
            let target_accept = root
                .get("target_accept")
                .map(JsonValue::as_f64)
                .transpose()?;
            let use_pf = args
                .pathfinder
                .or_else(|| root.get("pathfinder").and_then(|v| v.as_bool().ok()))
                .unwrap_or(true);
            let compute_loo = root
                .get("compute_loo")
                .and_then(|v| v.as_bool().ok())
                .unwrap_or(true);
            if compute_loo && model.likelihood == Likelihood::CoxPH {
                return Err(NutsError::InvalidInput(
                    "Cox risk sets couple observations. Set compute_loo to false".into(),
                ));
            }
            let seed = args
                .seed
                .or_else(|| {
                    root.get("seed")
                        .and_then(|v| v.as_f64().ok())
                        .map(|n| n as u64)
                })
                .unwrap_or(2026);

            let effective_threads = if threads == 1 {
                1
            } else if threads == 0 {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(chains)
            } else {
                threads.min(chains)
            };

            let t0 = Instant::now();
            let res = if sampler == "chees" {
                let mut cfg = CheesConfig {
                    num_chains: chains,
                    num_warmup: warmup,
                    num_samples: samples,
                    use_pathfinder: use_pf,
                    num_threads: threads,
                    compute_loo,
                    seed,
                    ..CheesConfig::default()
                };
                if let Some(t) = target_accept {
                    cfg.target_accept = t;
                }
                cfg.pathfinder.seed = seed;
                run_chees_hmc(&model, &cfg)?
            } else {
                let metric_str = args
                    .metric
                    .as_deref()
                    .or_else(|| root.get("metric").and_then(|v| v.as_str().ok()))
                    .unwrap_or("diagonal");
                if !matches!(metric_str, "dense" | "diagonal") {
                    return Err(NutsError::InvalidInput(format!(
                        "unknown metric {metric_str}"
                    )));
                }
                let metric = if metric_str == "dense" {
                    MetricKind::Dense
                } else {
                    MetricKind::Diagonal
                };
                let mut cfg = NutsConfig {
                    num_chains: chains,
                    num_warmup: warmup,
                    num_samples: samples,
                    metric,
                    use_pathfinder: use_pf,
                    num_threads: threads,
                    compute_loo,
                    seed,
                    pathfinder: PathfinderConfig {
                        seed,
                        ..PathfinderConfig::default()
                    },
                    ..NutsConfig::default()
                };
                if let Some(t) = target_accept {
                    cfg.target_accept = t;
                }
                cfg.pathfinder.num_paths = chains.clamp(2, 4);
                if sampler == "metal" {
                    let exe = env::current_exe()
                        .map_err(|e| NutsError::InvalidInput(e.to_string()))?
                        .with_file_name("nuts-metal");
                    nuts_core::nuts::run_metal_hmc(&model, &cfg, &exe)?
                } else {
                    run_nuts(&model, &cfg)?
                }
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut out = sampler_result_to_json(&res, model.dim(), elapsed_ms, effective_threads);
            if let JsonValue::Object(ref mut m) = out {
                m.insert(
                    "observations".into(),
                    JsonValue::Number(model.num_obs() as f64),
                );
                m.insert("dropped".into(), JsonValue::Number(dropped as f64));
            }
            Ok(out.to_json_string())
        }
        "grad-check" => {
            let (model, dropped) = load_model_from_json(root, &input_path)?;
            let d = model.dim();
            let mut rng = Rng::from_seed(args.seed.unwrap_or(99));
            let theta: Vec<f64> = (0..d).map(|_| (rng.uniform01() - 0.5) * 0.6).collect();
            let mut tape = Tape::new();
            let mut grad_ad = vec![0.0; d];
            let lp = model.log_prob_and_grad(&theta, &mut tape, &mut grad_ad)?;

            let h = 1e-6;
            let mut max_abs = 0.0f64;
            let mut max_rel = 0.0f64;
            let mut g_tmp = vec![0.0; d];
            for i in 0..d {
                let mut xp = theta.clone();
                xp[i] += h;
                let fp = model.log_prob_and_grad(&xp, &mut tape, &mut g_tmp)?;
                let mut xm = theta.clone();
                xm[i] -= h;
                let fm = model.log_prob_and_grad(&xm, &mut tape, &mut g_tmp)?;
                let fd = (fp - fm) / (2.0 * h);
                let ad = (grad_ad[i] - fd).abs();
                let rd = ad / fd.abs().max(1.0);
                max_abs = max_abs.max(ad);
                max_rel = max_rel.max(rd);
            }
            let mut m = BTreeMap::new();
            m.insert(
                "observations".into(),
                JsonValue::Number(model.num_obs() as f64),
            );
            m.insert("dropped".into(), JsonValue::Number(dropped as f64));
            m.insert("dim".to_string(), JsonValue::Number(d as f64));
            m.insert("log_prob".to_string(), JsonValue::Number(lp));
            m.insert("max_abs_diff".to_string(), JsonValue::Number(max_abs));
            m.insert("max_rel_diff".to_string(), JsonValue::Number(max_rel));
            Ok(JsonValue::Object(m).to_json_string())
        }
        "loo-check" => {
            let ll_arr = root
                .get("log_lik")
                .ok_or_else(|| NutsError::InvalidInput("missing 'log_lik'".to_string()))?
                .as_array()?;
            let mut mat = Vec::with_capacity(ll_arr.len());
            for row_val in ll_arr {
                let row = row_val.as_array()?;
                let mut vec_r = Vec::with_capacity(row.len());
                for item in row {
                    vec_r.push(item.as_f64()?);
                }
                mat.push(vec_r);
            }
            let loo = psis_loo(&mat)?;
            let mut m = BTreeMap::new();
            m.insert("elpd_loo".to_string(), JsonValue::Number(loo.elpd_loo));
            m.insert(
                "se_elpd_loo".to_string(),
                JsonValue::Number(loo.se_elpd_loo),
            );
            m.insert("p_loo".to_string(), JsonValue::Number(loo.p_loo));
            m.insert("looic".to_string(), JsonValue::Number(loo.looic));
            m.insert(
                "pareto_k".to_string(),
                JsonValue::Array(loo.pareto_k.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            Ok(JsonValue::Object(m).to_json_string())
        }
        other => Err(NutsError::InvalidInput(format!("unknown mode '{other}'"))),
    }
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("argument error: {msg}");
            process::exit(2);
        }
    };
    match run_cli(args) {
        Ok(out) => println!("{out}"),
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(1);
        }
    }
}
