//! CLI entry point for `hmcsmc` Bayesian inference engine.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use hmcsmc_core::diag::psis_loo;
use hmcsmc_core::error::{HmcSmcError, HmcSmcResult};
use hmcsmc_core::json::{fmt_f64, json_escape};
use hmcsmc_core::{
    empirical::{Design, Variance},
    regression::{Family, Regression},
};
use hmcsmc_core::{
    log_bayes_factor, run_advi, run_chees, run_nuts, run_pathfinder, run_smc, AdviConfig,
    AdviFamily, BayesianLogisticModel, BimodalMixtureModel, CheesConfig, ConjugateNormalModel,
    EightSchoolsModel, GraphModel, HorseshoeRegressionModel, MetricType, MutationKernel,
    MvNormalLkjModel, NutsConfig, PathfinderConfig, ProbModel, ResamplingMethod, SmcConfig, Tape,
    ViOptimizer,
};
use serde_json::json;
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

struct CliArgs {
    data: Option<String>,
    response: String,
    predictors: String,
    cluster: Option<String>,
    variance: String,
    sigma: f64,
    mode: String,
    model: String,
    spec_path: Option<String>,
    n_chains: usize,
    n_warmup: usize,
    n_samples: usize,
    n_particles: usize,
    n_iters: usize,
    n_paths: usize,
    n_obs: usize,
    n_features: usize,
    threads: usize,
    seed: u64,
    metric: MetricType,
    mutation: MutationKernel,
    resampling: ResamplingMethod,
    family: AdviFamily,
    optimizer: ViOptimizer,
    compute_loo: bool,
    warmstart: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            data: None,
            response: String::new(),
            predictors: String::new(),
            cluster: None,
            variance: "hc3".into(),
            sigma: 1.,
            mode: "nuts".to_string(),
            model: "eight_schools_nc".to_string(),
            spec_path: None,
            n_chains: 4,
            n_warmup: 400,
            n_samples: 400,
            n_particles: 4096,
            n_iters: 800,
            n_paths: 8,
            n_obs: 500,
            n_features: 16,
            threads: 0,
            seed: 42,
            metric: MetricType::Diagonal,
            mutation: MutationKernel::Hmc,
            resampling: ResamplingMethod::Systematic,
            family: AdviFamily::MeanField,
            optimizer: ViOptimizer::Adam,
            compute_loo: false,
            warmstart: false,
        }
    }
}

fn parse_usize_arg(flag: &str, val: Option<String>) -> HmcSmcResult<usize> {
    let s = val.ok_or_else(|| HmcSmcError::InvalidInput(format!("missing value for {flag}")))?;
    s.parse::<usize>()
        .map_err(|_| HmcSmcError::InvalidInput(format!("invalid integer '{s}' for {flag}")))
}

fn parse_u64_arg(flag: &str, val: Option<String>) -> HmcSmcResult<u64> {
    let s = val.ok_or_else(|| HmcSmcError::InvalidInput(format!("missing value for {flag}")))?;
    s.parse::<u64>()
        .map_err(|_| HmcSmcError::InvalidInput(format!("invalid u64 '{s}' for {flag}")))
}

fn parse_args() -> HmcSmcResult<CliArgs> {
    let mut cfg = CliArgs::default();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--data" | "--y" | "--x" | "--cluster" | "--se" | "--sigma" => {
                let bad = || HmcSmcError::InvalidInput(format!("missing or invalid {arg}"));
                let v = args.next().ok_or_else(bad)?;
                match arg.as_str() {
                    "--data" => cfg.data = Some(v),
                    "--y" => cfg.response = v,
                    "--x" => cfg.predictors = v,
                    "--cluster" => cfg.cluster = Some(v),
                    "--se" => cfg.variance = v,
                    _ => cfg.sigma = v.parse().map_err(|_| bad())?,
                }
            }
            "--mode" => {
                cfg.mode = args
                    .next()
                    .ok_or_else(|| HmcSmcError::InvalidInput("missing --mode value".to_string()))?;
            }
            "--model" => {
                cfg.model = args.next().ok_or_else(|| {
                    HmcSmcError::InvalidInput("missing --model value".to_string())
                })?;
            }
            "--spec" => {
                cfg.spec_path =
                    Some(args.next().ok_or_else(|| {
                        HmcSmcError::InvalidInput("missing --spec path".to_string())
                    })?);
            }
            "--chains" => cfg.n_chains = parse_usize_arg("--chains", args.next())?,
            "--warmup" => cfg.n_warmup = parse_usize_arg("--warmup", args.next())?,
            "--samples" => cfg.n_samples = parse_usize_arg("--samples", args.next())?,
            "--particles" => cfg.n_particles = parse_usize_arg("--particles", args.next())?,
            "--iters" => cfg.n_iters = parse_usize_arg("--iters", args.next())?,
            "--paths" => cfg.n_paths = parse_usize_arg("--paths", args.next())?,
            "--n-obs" => cfg.n_obs = parse_usize_arg("--n-obs", args.next())?,
            "--n-features" => cfg.n_features = parse_usize_arg("--n-features", args.next())?,
            "--threads" => cfg.threads = parse_usize_arg("--threads", args.next())?,
            "--seed" => cfg.seed = parse_u64_arg("--seed", args.next())?,
            "--metric" => {
                let v = args.next().ok_or_else(|| {
                    HmcSmcError::InvalidInput("missing --metric value".to_string())
                })?;
                cfg.metric = match v.as_str() {
                    "unit" => MetricType::Unit,
                    "diagonal" | "diag" => MetricType::Diagonal,
                    "dense" => MetricType::Dense,
                    _ => return Err(HmcSmcError::InvalidInput(format!("unknown --metric '{v}'"))),
                };
            }
            "--mutation" => {
                let v = args.next().ok_or_else(|| {
                    HmcSmcError::InvalidInput("missing --mutation value".to_string())
                })?;
                cfg.mutation = match v.as_str() {
                    "hmc" => MutationKernel::Hmc,
                    "rwmh" => MutationKernel::Rwmh,
                    _ => {
                        return Err(HmcSmcError::InvalidInput(format!(
                            "unknown --mutation '{v}'"
                        )))
                    }
                };
            }
            "--resampling" => {
                let v = args.next().ok_or_else(|| {
                    HmcSmcError::InvalidInput("missing --resampling value".to_string())
                })?;
                cfg.resampling = match v.as_str() {
                    "systematic" => ResamplingMethod::Systematic,
                    "stratified" => ResamplingMethod::Stratified,
                    _ => {
                        return Err(HmcSmcError::InvalidInput(format!(
                            "unknown --resampling '{v}'"
                        )))
                    }
                };
            }
            "--family" => {
                let v = args.next().ok_or_else(|| {
                    HmcSmcError::InvalidInput("missing --family value".to_string())
                })?;
                cfg.family = match v.as_str() {
                    "meanfield" | "mean_field" => AdviFamily::MeanField,
                    "fullrank" | "full_rank" => AdviFamily::FullRank,
                    _ => return Err(HmcSmcError::InvalidInput(format!("unknown --family '{v}'"))),
                };
            }
            "--optimizer" => {
                let v = args.next().ok_or_else(|| {
                    HmcSmcError::InvalidInput("missing --optimizer value".to_string())
                })?;
                cfg.optimizer = match v.as_str() {
                    "adam" => ViOptimizer::Adam,
                    "rmsprop" => ViOptimizer::RmsProp,
                    _ => {
                        return Err(HmcSmcError::InvalidInput(format!(
                            "unknown --optimizer '{v}'"
                        )))
                    }
                };
            }
            "--loo" => cfg.compute_loo = true,
            "--warmstart" => cfg.warmstart = true,
            "--help" | "-h" => {
                println!(
                    "hmcsmc - Pure Rust Reverse-Mode AD Bayesian Inference Engine\n\
                     Usage: hmcsmc --mode <nuts|chees|smc|advi|pathfinder|parity|bench|exact|ols|compact> [options]\n\
                     Options:\n\
                       --model <conjugate|eight_schools_nc|eight_schools_c|logistic|horseshoe|mvnormal_lkj|bimodal>\n\
                       --data <csv|json[.gz]> --y NAME --x A,B --model gaussian|student|logistic --sigma SCALE\n\
                       --se hc0..hc3|crv1..crv3|hac:L|bootstrap:B --cluster NAME  (OLS)\n\
                       --spec <model.json>       JSON probabilistic model graph\n\
                       --chains <N>              Parallel MCMC chains\n\
                       --warmup <N>              Warmup iterations\n\
                       --samples <N>             Sampling iterations\n\
                       --particles <N>           SMC particle count\n\
                       --mutation <hmc|rwmh>     SMC mutation kernel\n\
                       --resampling <systematic|stratified>\n\
                       --metric <unit|diagonal|dense>\n\
                       --family <meanfield|fullrank>\n\
                       --optimizer <adam|rmsprop>\n\
                       --iters <N>               ADVI iterations\n\
                       --paths <N>               Pathfinder paths\n\
                       --n-obs <N> --n-features <P>  Synthetic logistic/horseshoe dims\n\
                       --threads <N>             Threads (0=auto, 1=single)\n\
                       --seed <u64>              PRNG seed\n\
                       --loo                     Compute PSIS-LOO or Gaussian exact LOO\n\
                       --warmstart               Initialize NUTS/ChEES from Pathfinder"
                );
                process::exit(0);
            }
            other => {
                return Err(HmcSmcError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )));
            }
        }
    }
    if cfg.data.is_none()
        && (!cfg.predictors.is_empty() || !cfg.response.is_empty() || cfg.cluster.is_some())
    {
        return Err(HmcSmcError::InvalidInput(
            "--x, --y, --cluster require --data".into(),
        ));
    }
    if cfg.cluster.is_some() && (cfg.mode != "ols" || !cfg.variance.starts_with("crv")) {
        return Err(HmcSmcError::InvalidInput(
            "--cluster requires --mode ols --se crv1, crv2 or crv3".into(),
        ));
    }
    Ok(cfg)
}

fn design(args: &CliArgs) -> HmcSmcResult<Design> {
    let path = args
        .data
        .as_ref()
        .ok_or_else(|| HmcSmcError::InvalidInput("missing --data".into()))?;
    Design::read(
        path,
        &args.response,
        &args
            .predictors
            .split(',')
            .map(str::trim)
            .collect::<Vec<_>>(),
        args.cluster.as_deref(),
    )
}
fn empirical(args: &CliArgs) -> HmcSmcResult<String> {
    let d = design(args)?;
    let mut output = json!({"mode":args.mode,"n":d.rows(),"dropped":d.dropped,"rank":d.rank,"names":d.names,"centers":d.centers,"scales":d.scales});
    if args.mode == "ols" {
        let bad = || HmcSmcError::InvalidInput("invalid --se".into());
        let method = match args.variance.split_once(':') {
            Some(("hac", s)) => Variance::Hac(s.parse().map_err(|_| bad())?),
            Some(("bootstrap", s)) => Variance::Bootstrap(s.parse().map_err(|_| bad())?, args.seed),
            _ => {
                if let Some(k) = args.variance.strip_prefix("hc") {
                    Variance::Hc(k.parse().map_err(|_| bad())?)
                } else {
                    Variance::Cluster(
                        args.variance
                            .strip_prefix("crv")
                            .ok_or_else(bad)?
                            .parse()
                            .map_err(|_| bad())?,
                    )
                }
            }
        };
        let (b, se) = d.ols(method)?;
        output["coef"] = json!(b);
        output["se"] = json!(se);
        output["method"] = json!(args.variance);
    } else {
        if args.model != "gaussian" {
            return Err(HmcSmcError::InvalidInput("use --model gaussian".into()));
        }
        let m = Regression::new(d, Family::Gaussian, args.sigma)?;
        let (mu, sd, z) = m.exact()?;
        output["mean"] = json!(mu);
        output["sd"] = json!(sd);
        output["log_z"] = json!(z);
        if args.compute_loo {
            let pointwise = m.exact_loo()?;
            output["elpd_loo"] = json!(pointwise.iter().sum::<f64>());
        }
        if args.mode == "compact" {
            output["operator"] = json!(m.compact()?);
            output["sigma"] = json!(args.sigma);
        }
    }
    Ok(output.to_string())
}
fn build_model(args: &CliArgs) -> HmcSmcResult<Box<dyn ProbModel>> {
    if args.data.is_some() {
        let d = design(args)?;
        eprintln!(
            "{}",
            json!({"n":d.rows(),"dropped":d.dropped,"rank":d.rank,"names":d.names,"centers":d.centers,"scales":d.scales})
        );
        return match args.model.as_str() {
            "gaussian" => Ok(Box::new(Regression::new(d, Family::Gaussian, args.sigma)?)),
            "student" => Ok(Box::new(Regression::new(d, Family::Student, args.sigma)?)),
            "logistic" => Ok(Box::new(d.logistic()?)),
            _ => Err(HmcSmcError::InvalidInput(
                "data requires --model gaussian, student or logistic".into(),
            )),
        };
    }
    if let Some(ref path) = args.spec_path {
        let raw = fs::read_to_string(path)
            .map_err(|e| HmcSmcError::ParseError(format!("failed to read spec '{path}': {e}")))?;
        return Ok(Box::new(GraphModel::from_json_str(&raw)?));
    }
    match args.model.as_str() {
        "conjugate" => Ok(Box::new(ConjugateNormalModel::default_instance())),
        "eight_schools_nc" => Ok(Box::new(EightSchoolsModel::classic(false))),
        "eight_schools_c" => Ok(Box::new(EightSchoolsModel::classic(true))),
        "logistic" => Ok(Box::new(BayesianLogisticModel::synthetic(
            args.n_obs,
            args.n_features,
            12345,
        )?)),
        "horseshoe" => Ok(Box::new(HorseshoeRegressionModel::synthetic(
            args.n_obs.min(120),
            args.n_features.min(20),
            67890,
        )?)),
        "mvnormal_lkj" => Ok(Box::new(MvNormalLkjModel::synthetic(60, 3, 24680)?)),
        "bimodal" => Ok(Box::new(BimodalMixtureModel::default_instance())),
        other => Err(HmcSmcError::InvalidInput(format!(
            "unknown model '{other}'"
        ))),
    }
}

fn run_parity_suite() -> HmcSmcResult<String> {
    // 1. Reverse-mode AD vs central finite differences across all preset models
    let mut max_ad_fd_err = 0.0_f64;
    let models: Vec<Box<dyn ProbModel>> = vec![
        Box::new(ConjugateNormalModel::default_instance()),
        Box::new(EightSchoolsModel::classic(false)),
        Box::new(BayesianLogisticModel::synthetic(40, 4, 11)?),
        Box::new(HorseshoeRegressionModel::synthetic(30, 5, 22)?),
        Box::new(MvNormalLkjModel::synthetic(25, 3, 33)?),
        Box::new(BimodalMixtureModel::default_instance()),
    ];

    let eps = 1e-6;
    for m in &models {
        let d = m.dim();
        let mut tape = Tape::with_capacity(d * 32 + 128);
        let q: Vec<f64> = (0..d).map(|i| 0.15 * ((i as f64) - 0.5) * 0.3).collect();
        let mut grad = vec![0.0; d];
        let _ = m.log_prob_grad(&mut tape, &q, &mut grad)?;
        let mut dummy = vec![0.0; d];
        for j in 0..d {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[j] += eps;
            qm[j] -= eps;
            let fp = m.log_prob_grad(&mut tape, &qp, &mut dummy)?;
            let fm = m.log_prob_grad(&mut tape, &qm, &mut dummy)?;
            let fd = (fp - fm) / (2.0 * eps);
            let err = (grad[j] - fd).abs();
            if err > max_ad_fd_err {
                max_ad_fd_err = err;
            }
        }
    }

    // 2. Conjugate Normal-Normal analytical posterior & marginal data density match
    let conj = ConjugateNormalModel::default_instance();
    let exact_mean = conj.exact_posterior_mean();
    let exact_sd = conj.exact_posterior_sd();
    let exact_log_z = conj.exact_log_marginal_likelihood();

    let nuts_conj = run_nuts(
        &conj,
        &NutsConfig {
            n_chains: 4,
            n_warmup: 500,
            n_samples: 1000,
            seed: 101,
            threads: 0,
            ..NutsConfig::default()
        },
        None,
    )?;
    let nuts_mean_err = (nuts_conj.diagnostics[0].mean - exact_mean).abs();
    let nuts_sd_err = (nuts_conj.diagnostics[0].sd - exact_sd).abs();

    let smc_conj = run_smc(
        &conj,
        &SmcConfig {
            n_particles: 8192,
            mutation_kernel: MutationKernel::Hmc,
            seed: 202,
            threads: 0,
            ..SmcConfig::default()
        },
    )?;
    let smc_log_z_err = (smc_conj.log_marginal_likelihood - exact_log_z).abs();
    let smc_mean_err = (smc_conj.summaries[0].mean - exact_mean).abs();

    // Bayes factor check against alternative broad-prior Conjugate model
    let conj_alt = ConjugateNormalModel::new(0.0, 5.0, conj.sigma_obs, conj.y.clone())?;
    let exact_log_bf = exact_log_z - conj_alt.exact_log_marginal_likelihood();
    let smc_alt = run_smc(
        &conj_alt,
        &SmcConfig {
            n_particles: 8192,
            mutation_kernel: MutationKernel::Rwmh,
            seed: 303,
            threads: 0,
            ..SmcConfig::default()
        },
    )?;
    let smc_log_bf = log_bayes_factor(&smc_conj, &smc_alt);
    let log_bf_err = (smc_log_bf - exact_log_bf).abs();

    // 3. Eight Schools non-centered HMC vs Tempered SMC recovery
    let es_nc = EightSchoolsModel::classic(false);
    let es_nuts = run_nuts(
        &es_nc,
        &NutsConfig {
            n_chains: 4,
            n_warmup: 600,
            n_samples: 600,
            metric: MetricType::Dense,
            seed: 404,
            threads: 0,
            compute_loo: true,
            ..NutsConfig::default()
        },
        None,
    )?;
    let es_smc = run_smc(
        &es_nc,
        &SmcConfig {
            n_particles: 4096,
            mutation_kernel: MutationKernel::Hmc,
            seed: 505,
            threads: 0,
            ..SmcConfig::default()
        },
    )?;
    let es_mu_diff = (es_nuts.diagnostics[0].mean - es_smc.summaries[0].mean).abs();
    let es_max_rhat = es_nuts
        .diagnostics
        .iter()
        .map(|d| d.rhat)
        .fold(0.0_f64, f64::max);

    // 4. PSIS-LOO vs exact analytical LOO on Conjugate Normal-Normal
    let n_obs = conj.n_obs();
    let mut exact_loo_elpd = 0.0;
    for i in 0..n_obs {
        let mut y_minus = Vec::with_capacity(n_obs - 1);
        for (j, &yv) in conj.y.iter().enumerate() {
            if i != j {
                y_minus.push(yv);
            }
        }
        let sub_m = ConjugateNormalModel::new(conj.mu0, conj.sigma0, conj.sigma_obs, y_minus)?;
        let post_m = sub_m.exact_posterior_mean();
        let post_sd = sub_m.exact_posterior_sd();
        let pred_var = post_sd * post_sd + conj.sigma_obs * conj.sigma_obs;
        let z = (conj.y[i] - post_m) / pred_var.sqrt();
        exact_loo_elpd += -0.5 * (2.0 * std::f64::consts::PI * pred_var).ln() - 0.5 * z * z;
    }
    let total_draws = nuts_conj.unconstrained_draws.len() * nuts_conj.unconstrained_draws[0].len();
    let mut ll_mat = vec![0.0; total_draws * n_obs];
    let mut row = 0;
    for ch in &nuts_conj.unconstrained_draws {
        for dr in ch {
            conj.log_lik_pointwise(dr, &mut ll_mat[row * n_obs..(row + 1) * n_obs])?;
            row += 1;
        }
    }
    let psis_res = psis_loo(&ll_mat, total_draws, n_obs)?;
    let psis_loo_err = (psis_res.elpd_loo - exact_loo_elpd).abs();

    // 5. Pathfinder & ADVI ELBO ordering on MVN-LKJ correlated model
    let lkj = MvNormalLkjModel::synthetic(60, 3, 24680)?;
    let advi_mf = run_advi(
        &lkj,
        &AdviConfig {
            family: AdviFamily::MeanField,
            n_iters: 600,
            seed: 707,
            ..AdviConfig::default()
        },
    )?;
    let advi_fr = run_advi(
        &lkj,
        &AdviConfig {
            family: AdviFamily::FullRank,
            n_iters: 600,
            seed: 707,
            ..AdviConfig::default()
        },
    )?;
    let pf = run_pathfinder(
        &lkj,
        &PathfinderConfig {
            n_paths: 4,
            seed: 808,
            ..PathfinderConfig::default()
        },
    )?;

    Ok(format!(
        "{{\n\
           \"max_ad_fd_abs_err\": {},\n\
           \"conjugate_nuts_mean_abs_err\": {},\n\
           \"conjugate_nuts_sd_abs_err\": {},\n\
           \"conjugate_smc_mean_abs_err\": {},\n\
           \"conjugate_smc_log_z_abs_err\": {},\n\
           \"conjugate_smc_log_bf_abs_err\": {},\n\
           \"eight_schools_nuts_smc_mu_diff\": {},\n\
           \"eight_schools_max_rhat\": {},\n\
           \"psis_loo_vs_exact_abs_err\": {},\n\
           \"advi_meanfield_elbo\": {},\n\
           \"advi_fullrank_elbo\": {},\n\
           \"pathfinder_best_elbo\": {}\n\
         }}",
        fmt_f64(max_ad_fd_err),
        fmt_f64(nuts_mean_err),
        fmt_f64(nuts_sd_err),
        fmt_f64(smc_mean_err),
        fmt_f64(smc_log_z_err),
        fmt_f64(log_bf_err),
        fmt_f64(es_mu_diff),
        fmt_f64(es_max_rhat),
        fmt_f64(psis_loo_err),
        fmt_f64(advi_mf.elbo),
        fmt_f64(advi_fr.elbo),
        fmt_f64(pf.best_elbo),
    ))
}

fn format_param_diags(diags: &[hmcsmc_core::ParamDiag]) -> serde_json::Value {
    json!(diags.iter().map(|d|json!({"name":d.name,"mean":d.mean,"sd":d.sd,"q05":d.q05,"q50":d.q50,"q95":d.q95,"rhat":d.rhat,"ess_bulk":d.ess_bulk,"ess_tail":d.ess_tail,"mcse_mean":d.mcse_mean})).collect::<Vec<_>>())
}
fn loo(result: &Option<hmcsmc_core::PsisLooResult>) -> serde_json::Value {
    json!(result.as_ref().map(|r|json!({"elpd":r.elpd_loo,"se":r.se_elpd_loo,"looic":r.looic,"p_loo":r.p_loo,"high_k":r.n_high_pareto_k,"max_k":r.pareto_k.iter().copied().fold(f64::NEG_INFINITY,f64::max)})))
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };

    let result: HmcSmcResult<String> = (|| {
        if args.data.is_some()
            && (args.spec_path.is_some() || matches!(args.mode.as_str(), "bench" | "parity"))
        {
            return Err(HmcSmcError::InvalidInput(
                "incompatible --data option".into(),
            ));
        }
        match args.mode.as_str() {
            "exact" | "compact" | "ols" => empirical(&args),
            "parity" => run_parity_suite(),
            "nuts" => {
                let model = build_model(&args)?;
                let inits = if args.warmstart {
                    let pf = run_pathfinder(
                        model.as_ref(),
                        &PathfinderConfig {
                            n_paths: args.n_paths,
                            n_output_draws: args.n_chains,
                            seed: args.seed,
                            threads: args.threads,
                            ..PathfinderConfig::default()
                        },
                    )?;
                    Some(pf.unconstrained_draws)
                } else {
                    None
                };
                let t0 = Instant::now();
                let res = run_nuts(
                    model.as_ref(),
                    &NutsConfig {
                        n_chains: args.n_chains,
                        n_warmup: args.n_warmup,
                        n_samples: args.n_samples,
                        metric: args.metric,
                        seed: args.seed,
                        threads: args.threads,
                        compute_loo: args.compute_loo,
                        ..NutsConfig::default()
                    },
                    inits.as_deref(),
                )?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let total_div: usize = res.divergences.iter().sum();
                let min_ebfmi = res.e_bfmi.iter().copied().fold(f64::INFINITY, f64::min);
                let loo_elpd = res
                    .psis_loo
                    .as_ref()
                    .map(|l| fmt_f64(l.elpd_loo))
                    .unwrap_or_else(|| "null".to_string());
                Ok(format!(
                    "{{\"mode\": \"nuts\", \"model\": {}, \"dim\": {}, \"chains\": {}, \"samples\": {}, \"elapsed_ms\": {}, \"total_leapfrog_steps\": {}, \"divergences\": {}, \"min_ebfmi\": {}, \"elpd_loo\": {}, \"loo\": {}, \"params\": {}}}",
                    json_escape(model.name()),
                    model.dim(),
                    args.n_chains,
                    args.n_samples,
                    fmt_f64(elapsed_ms),
                    res.total_leapfrog_steps,
                    total_div,
                    fmt_f64(min_ebfmi),
                    loo_elpd,
                    loo(&res.psis_loo),
                    format_param_diags(&res.diagnostics)
                ))
            }
            "chees" => {
                let model = build_model(&args)?;
                let inits = if args.warmstart {
                    let pf = run_pathfinder(
                        model.as_ref(),
                        &PathfinderConfig {
                            n_paths: args.n_paths,
                            n_output_draws: args.n_chains,
                            seed: args.seed,
                            threads: args.threads,
                            ..PathfinderConfig::default()
                        },
                    )?;
                    Some(pf.unconstrained_draws)
                } else {
                    None
                };
                let t0 = Instant::now();
                let res = run_chees(
                    model.as_ref(),
                    &CheesConfig {
                        n_chains: args.n_chains,
                        n_warmup: args.n_warmup,
                        n_samples: args.n_samples,
                        metric: args.metric,
                        seed: args.seed,
                        threads: args.threads,
                        compute_loo: args.compute_loo,
                        ..CheesConfig::default()
                    },
                    inits.as_deref(),
                )?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let max_rhat = res
                    .diagnostics
                    .iter()
                    .map(|d| d.rhat)
                    .fold(0.0_f64, f64::max);
                let min_ess_bulk = res
                    .diagnostics
                    .iter()
                    .map(|d| d.ess_bulk)
                    .fold(f64::INFINITY, f64::min);
                Ok(format!(
                    "{{\"mode\": \"chees\", \"model\": {}, \"dim\": {}, \"chains\": {}, \"samples\": {}, \"threads\": {}, \"elapsed_ms\": {}, \"step_size\": {}, \"trajectory_length\": {}, \"mean_accept\": {}, \"divergences\": {}, \"total_leapfrog_steps\": {}, \"max_rhat\": {}, \"min_ess_bulk\": {}, \"loo\": {}, \"params\": {}}}",
                    json_escape(model.name()),
                    model.dim(),
                    args.n_chains,
                    args.n_samples,
                    args.threads,
                    fmt_f64(elapsed_ms),
                    fmt_f64(res.step_size),
                    fmt_f64(res.trajectory_length),
                    fmt_f64(res.mean_accept),
                    res.n_divergences,
                    res.total_leapfrog_steps,
                    fmt_f64(max_rhat),
                    fmt_f64(min_ess_bulk),
                    loo(&res.psis_loo),
                    format_param_diags(&res.diagnostics)
                ))
            }
            "smc" => {
                let model = build_model(&args)?;
                let t0 = Instant::now();
                let res = run_smc(
                    model.as_ref(),
                    &SmcConfig {
                        n_particles: args.n_particles,
                        mutation_kernel: args.mutation,
                        resampling: args.resampling,
                        seed: args.seed,
                        threads: args.threads,
                        compute_loo: args.compute_loo,
                        ..SmcConfig::default()
                    },
                )?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut sum_items = Vec::with_capacity(res.summaries.len());
                for s in &res.summaries {
                    sum_items.push(format!(
                        "{{\"name\": {}, \"mean\": {}, \"sd\": {}, \"q05\": {}, \"q50\": {}, \"q95\": {}}}",
                        json_escape(&s.name),
                        fmt_f64(s.mean),
                        fmt_f64(s.sd),
                        fmt_f64(s.q05),
                        fmt_f64(s.q50),
                        fmt_f64(s.q95),
                    ));
                }
                Ok(format!(
                    "{{\"mode\": \"smc\", \"model\": {}, \"dim\": {}, \"particles\": {}, \"threads\": {}, \"elapsed_ms\": {}, \"n_stages\": {}, \"final_ess\": {}, \"log_marginal_likelihood\": {}, \"loo\": {}, \"stages\": {}, \"params\": [{}]}}",
                    json_escape(model.name()),
                    model.dim(),
                    args.n_particles,
                    args.threads,
                    fmt_f64(elapsed_ms),
                    res.stages.len(),
                    fmt_f64(res.final_ess),
                    fmt_f64(res.log_marginal_likelihood),
                    loo(&res.psis_loo),
                    json!(res.stages.iter().map(|s|json!({"phi":s.phi,"ess":s.ess,"resampled":s.resampled,"accept":s.accept_rate,"log_z_increment":s.log_z_increment})).collect::<Vec<_>>()),
                    sum_items.join(", ")
                ))
            }
            "advi" => {
                let model = build_model(&args)?;
                let t0 = Instant::now();
                let res = run_advi(
                    model.as_ref(),
                    &AdviConfig {
                        family: args.family,
                        optimizer: args.optimizer,
                        n_iters: args.n_iters,
                        seed: args.seed,
                        ..AdviConfig::default()
                    },
                )?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut sum_items = Vec::with_capacity(res.summaries.len());
                for s in &res.summaries {
                    sum_items.push(format!(
                        "{{\"name\": {}, \"mean\": {}, \"sd\": {}, \"q05\": {}, \"q50\": {}, \"q95\": {}}}",
                        json_escape(&s.name),
                        fmt_f64(s.mean),
                        fmt_f64(s.sd),
                        fmt_f64(s.q05),
                        fmt_f64(s.q50),
                        fmt_f64(s.q95),
                    ));
                }
                Ok(format!(
                    "{{\"mode\": \"advi\", \"model\": {}, \"dim\": {}, \"elapsed_ms\": {}, \"elbo\": {}, \"params\": [{}]}}",
                    json_escape(model.name()),
                    model.dim(),
                    fmt_f64(elapsed_ms),
                    fmt_f64(res.elbo),
                    sum_items.join(", ")
                ))
            }
            "pathfinder" => {
                let model = build_model(&args)?;
                let t0 = Instant::now();
                let res = run_pathfinder(
                    model.as_ref(),
                    &PathfinderConfig {
                        n_paths: args.n_paths,
                        seed: args.seed,
                        threads: args.threads,
                        ..PathfinderConfig::default()
                    },
                )?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut sum_items = Vec::with_capacity(res.summaries.len());
                for s in &res.summaries {
                    sum_items.push(format!(
                        "{{\"name\": {}, \"mean\": {}, \"sd\": {}, \"q05\": {}, \"q50\": {}, \"q95\": {}}}",
                        json_escape(&s.name),
                        fmt_f64(s.mean),
                        fmt_f64(s.sd),
                        fmt_f64(s.q05),
                        fmt_f64(s.q50),
                        fmt_f64(s.q95),
                    ));
                }
                Ok(format!(
                    "{{\"mode\": \"pathfinder\", \"model\": {}, \"dim\": {}, \"n_paths\": {}, \"elapsed_ms\": {}, \"best_elbo\": {}, \"pareto_k\": {}, \"params\": [{}]}}",
                    json_escape(model.name()),
                    model.dim(),
                    args.n_paths,
                    fmt_f64(elapsed_ms),
                    fmt_f64(res.best_elbo),
                    fmt_f64(res.pareto_k),
                    sum_items.join(", ")
                ))
            }
            "bench" => {
                // High-throughput dual workload: 1024-chain ChEES-HMC on Logistic + 16384-particle SMC on Conjugate
                let (log_model, conj) = if let Some(ref spec_path) = args.spec_path {
                    let raw = fs::read_to_string(spec_path).map_err(|e| {
                        HmcSmcError::ParseError(format!("failed to read spec '{spec_path}': {e}"))
                    })?;
                    let j = hmcsmc_core::json::JsonValue::parse(&raw)?;
                    let lik = j.get("likelihood").ok_or_else(|| {
                        HmcSmcError::ParseError("bench spec missing 'likelihood'".to_string())
                    })?;
                    let y_arr = lik.get("y").and_then(|v| v.as_array()).ok_or_else(|| {
                        HmcSmcError::ParseError("missing likelihood.y".to_string())
                    })?;
                    let x_arr = lik.get("x").and_then(|v| v.as_array()).ok_or_else(|| {
                        HmcSmcError::ParseError("missing likelihood.x".to_string())
                    })?;
                    let n_obs = y_arr.len();
                    let n_feat = x_arr
                        .first()
                        .and_then(|r| r.as_array())
                        .map(|r| r.len())
                        .unwrap_or(0);
                    let mut x_flat = Vec::with_capacity(n_obs * n_feat);
                    for row in x_arr {
                        for val in row.as_array().unwrap_or(&[]) {
                            x_flat.push(val.as_f64().unwrap_or(0.0));
                        }
                    }
                    let y_vec: Vec<f64> = y_arr.iter().filter_map(|v| v.as_f64()).collect();
                    let lm = BayesianLogisticModel::new(x_flat, y_vec, n_obs, n_feat, 5.0, 2.5)?;

                    let c_obj = j.get("conjugate_smc").ok_or_else(|| {
                        HmcSmcError::ParseError("bench spec missing 'conjugate_smc'".to_string())
                    })?;
                    let cy: Vec<f64> = c_obj
                        .get("y")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                        .unwrap_or_default();
                    let cm = ConjugateNormalModel::new(
                        c_obj.get("mu0").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        c_obj.get("sigma0").and_then(|v| v.as_f64()).unwrap_or(2.0),
                        c_obj
                            .get("sigma_obs")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(1.5),
                        cy,
                    )?;
                    (lm, cm)
                } else {
                    (
                        BayesianLogisticModel::synthetic(args.n_obs, args.n_features, 12345)?,
                        ConjugateNormalModel::default_instance(),
                    )
                };
                let t0_chees = Instant::now();
                let chees_res = run_chees(
                    &log_model,
                    &CheesConfig {
                        n_chains: args.n_chains,
                        n_warmup: args.n_warmup,
                        n_samples: args.n_samples,
                        metric: MetricType::Diagonal,
                        seed: args.seed,
                        threads: args.threads,
                        ..CheesConfig::default()
                    },
                    None,
                )?;
                let chees_ms = t0_chees.elapsed().as_secs_f64() * 1000.0;
                let chees_max_rhat = chees_res
                    .diagnostics
                    .iter()
                    .map(|d| d.rhat)
                    .fold(0.0_f64, f64::max);
                let chees_min_ess = chees_res
                    .diagnostics
                    .iter()
                    .map(|d| d.ess_bulk)
                    .fold(f64::INFINITY, f64::min);

                let t0_smc = Instant::now();
                let smc_res = run_smc(
                    &conj,
                    &SmcConfig {
                        n_particles: args.n_particles,
                        mutation_kernel: MutationKernel::Hmc,
                        seed: args.seed,
                        threads: args.threads,
                        ..SmcConfig::default()
                    },
                )?;
                let smc_ms = t0_smc.elapsed().as_secs_f64() * 1000.0;
                let smc_logz_err =
                    (smc_res.log_marginal_likelihood - conj.exact_log_marginal_likelihood()).abs();

                Ok(format!(
                    "{{\"mode\": \"bench\", \"threads\": {}, \"chees_chains\": {}, \"chees_ms\": {}, \"chees_max_rhat\": {}, \"chees_min_ess_bulk\": {}, \"chees_mean_accept\": {}, \"chees_beta0_mean\": {}, \"smc_particles\": {}, \"smc_ms\": {}, \"smc_log_z\": {}, \"smc_log_z_err\": {}, \"smc_mean\": {}}}",
                    args.threads,
                    args.n_chains,
                    fmt_f64(chees_ms),
                    fmt_f64(chees_max_rhat),
                    fmt_f64(chees_min_ess),
                    fmt_f64(chees_res.mean_accept),
                    fmt_f64(chees_res.diagnostics[0].mean),
                    args.n_particles,
                    fmt_f64(smc_ms),
                    fmt_f64(smc_res.log_marginal_likelihood),
                    fmt_f64(smc_logz_err),
                    fmt_f64(smc_res.summaries[0].mean),
                ))
            }
            other => Err(HmcSmcError::InvalidInput(format!(
                "unknown --mode '{other}'"
            ))),
        }
    })();

    match result {
        Ok(json_out) => println!("{json_out}"),
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    }
}
