//! Zero-dependency CLI for `causalforest-rs`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use causalforest_core::{
    best_linear_projection, binary_rewards_from_dr, fit_cate, fit_policy_tree, gates,
    rank_average_treatment_effect, test_calibration, CateConfig, CateMethod, CausalForest,
    CausalForestError, CausalForestOptions, CausalSurvivalForest, CausalSurvivalTarget,
    ClassificationForest, ColumnTable, ForestConfig, InstrumentalForest, JsonValue,
    LocalLinearForest, MultiArmCausalForest, PolicyNode, PolicyTreeConfig, QuantileForest,
    RateTarget, RegressionForest, Result, SurvivalForest, SurvivalSplitRule, TargetSample,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }
    let cmd = args[1].as_str();
    let opts = parse_flags(&args[2..])?;

    match cmd {
        "causal" => cmd_causal(&opts),
        "multi-arm" => cmd_multi_arm(&opts),
        "instrumental" => cmd_instrumental(&opts),
        "quantile" => cmd_quantile(&opts),
        "survival" => cmd_survival(&opts),
        "causal-survival" => cmd_causal_survival(&opts),
        "local-linear" => cmd_local_linear(&opts),
        "regression" => cmd_regression(&opts),
        "classification" => cmd_classification(&opts),
        "blp" => cmd_blp(&opts),
        "cate" => cmd_cate(&opts),
        "policy-tree" => cmd_policy_tree(&opts),
        "ingest" => cmd_ingest(&opts),
        "bench" => cmd_bench(&opts),
        other => Err(CausalForestError::InvalidInput(format!(
            "unknown subcommand '{other}'"
        ))),
    }
}

fn print_usage() {
    println!(
        "causalforest 0.1.0, Pure std Rust GRF, ranger, Stata 19 cate & Policy Trees\n\
         CSV inputs: --x a,b --y outcome [--w treatment] [--z instrument] [--clusters id]\n\
         Subcommands:\n\
         \tcausal          Fit Honest Causal Forest (ATE/ATT/ATO, BLB/IJ SEs, BLP, GATES, CLAN, RATE)\n\
         \tmulti-arm       Fit Multi-Arm Causal Forest\n\
         \tinstrumental    Fit Instrumental Forest (CLATE)\n\
         \tquantile        Fit Quantile Regression Forest\n\
         \tsurvival        Fit Log-Rank / C-Index Survival Forest\n\
         \tcausal-survival Fit Doubly-Robust Causal Survival Forest (RMST / Survival Prob)\n\
         \tlocal-linear    Fit Friedberg et al. Local Linear Forest\n\
         \tregression      Fit Honest / Standard Regression Forest\n\
         \tclassification  Fit Classification / Probability Forest\n\
         \tblp             Project scores (--y) onto features with --covariance hc1\n\
         \tcate            Fit Stata 19 cross-fitted cate (po, aipw, dr, r) + GATES/BLP/CLAN/RATE\n\
         \tpolicy-tree     Fit Athey-Wager (2021) exact depth-k Optimal Policy Tree\n\
         \tingest          Inspect CSV / Arrow IPC / Parquet file and optionally export Arrow IPC\n\
         \tbench           Run end-to-end timed forest benchmark on JSON input"
    );
}

#[derive(Default)]
struct Flags {
    input: Option<String>,
    columns: BTreeMap<String, String>,
    covariance: Option<String>,
    summary: bool,
    out_arrow: Option<String>,
    trees: Option<usize>,
    threads: Option<usize>,
    seed: Option<u64>,
    min_node: Option<usize>,
    depth: Option<usize>,
    split_step: Option<usize>,
    folds: Option<usize>,
    gates_k: Option<usize>,
    variance: bool,
    honesty: Option<bool>,
    target: Option<String>,
    method: Option<String>,
    rule: Option<String>,
    rate_target: Option<String>,
    quantiles: Option<Vec<f64>>,
    horizon: Option<f64>,
    lambda: Option<f64>,
    rf_weight: Option<f64>,
}

fn parse_flags(args: &[String]) -> Result<Flags> {
    let mut f = Flags::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--x" | "--y" | "--w" | "--z" | "--clusters" | "--dr_scores" => {
                let flag = &args[i];
                i += 1;
                f.columns
                    .insert(flag[2..].to_owned(), arg_val(args, i, flag)?);
            }
            "--covariance" => {
                i += 1;
                f.covariance = Some(arg_val(args, i, "--covariance")?);
            }
            "--summary" => f.summary = true,
            "--input" => {
                i += 1;
                f.input = Some(arg_val(args, i, "--input")?);
            }
            "--out-arrow" => {
                i += 1;
                f.out_arrow = Some(arg_val(args, i, "--out-arrow")?);
            }
            "--trees" => {
                i += 1;
                f.trees = Some(parse_usize(&arg_val(args, i, "--trees")?, "--trees")?);
            }
            "--threads" => {
                i += 1;
                f.threads = Some(parse_usize(&arg_val(args, i, "--threads")?, "--threads")?);
            }
            "--seed" => {
                i += 1;
                let s = arg_val(args, i, "--seed")?;
                f.seed = Some(s.parse::<u64>().map_err(|_| {
                    CausalForestError::InvalidInput(format!("invalid --seed '{s}'"))
                })?);
            }
            "--min-node" => {
                i += 1;
                f.min_node = Some(parse_usize(&arg_val(args, i, "--min-node")?, "--min-node")?);
            }
            "--depth" => {
                i += 1;
                f.depth = Some(parse_usize(&arg_val(args, i, "--depth")?, "--depth")?);
            }
            "--split-step" => {
                i += 1;
                f.split_step = Some(parse_usize(
                    &arg_val(args, i, "--split-step")?,
                    "--split-step",
                )?);
            }
            "--folds" => {
                i += 1;
                f.folds = Some(parse_usize(&arg_val(args, i, "--folds")?, "--folds")?);
            }
            "--gates" => {
                i += 1;
                f.gates_k = Some(parse_usize(&arg_val(args, i, "--gates")?, "--gates")?);
            }
            "--variance" => f.variance = true,
            "--no-honesty" => f.honesty = Some(false),
            "--target" => {
                i += 1;
                f.target = Some(arg_val(args, i, "--target")?);
            }
            "--method" => {
                i += 1;
                f.method = Some(arg_val(args, i, "--method")?);
            }
            "--rule" => {
                i += 1;
                f.rule = Some(arg_val(args, i, "--rule")?);
            }
            "--rate" => {
                i += 1;
                f.rate_target = Some(arg_val(args, i, "--rate")?);
            }
            "--quantiles" => {
                i += 1;
                let s = arg_val(args, i, "--quantiles")?;
                let mut qs = Vec::new();
                for part in s.split(',') {
                    let q = part.trim().parse::<f64>().map_err(|_| {
                        CausalForestError::InvalidInput(format!("invalid quantile '{part}'"))
                    })?;
                    qs.push(q);
                }
                f.quantiles = Some(qs);
            }
            "--horizon" => {
                i += 1;
                f.horizon = Some(parse_f64(&arg_val(args, i, "--horizon")?, "--horizon")?);
            }
            "--lambda" => {
                i += 1;
                f.lambda = Some(parse_f64(&arg_val(args, i, "--lambda")?, "--lambda")?);
            }
            "--rf-weight" => {
                i += 1;
                f.rf_weight = Some(parse_f64(&arg_val(args, i, "--rf-weight")?, "--rf-weight")?);
            }
            other => {
                return Err(CausalForestError::InvalidInput(format!(
                    "unknown flag '{other}'"
                )))
            }
        }
        i += 1;
    }
    Ok(f)
}

fn arg_val(args: &[String], idx: usize, flag: &str) -> Result<String> {
    args.get(idx)
        .cloned()
        .ok_or_else(|| CausalForestError::InvalidInput(format!("missing value for {flag}")))
}

fn parse_usize(s: &str, flag: &str) -> Result<usize> {
    s.parse::<usize>()
        .map_err(|_| CausalForestError::InvalidInput(format!("invalid integer for {flag}: '{s}'")))
}

fn parse_f64(s: &str, flag: &str) -> Result<f64> {
    s.parse::<f64>()
        .map_err(|_| CausalForestError::InvalidInput(format!("invalid float for {flag}: '{s}'")))
}

fn load_json(flags: &Flags) -> Result<JsonValue> {
    let path = flags
        .input
        .as_deref()
        .ok_or_else(|| CausalForestError::InvalidInput("--input <path> is required".to_string()))?;
    let mut doc = if path.to_ascii_lowercase().ends_with(".csv") {
        let table = ColumnTable::read_path(Path::new(path))?;
        let mut obj = BTreeMap::new();
        for (key, name) in &flags.columns {
            let values = if key == "x" {
                let cols = name
                    .split(',')
                    .map(|n| table.column(n.trim()))
                    .collect::<Result<Vec<_>>>()?;
                (0..table.n_rows)
                    .map(|i| {
                        JsonValue::Array(cols.iter().map(|c| JsonValue::Number(c[i])).collect())
                    })
                    .collect()
            } else {
                table
                    .column(name)?
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect()
            };
            obj.insert(key.clone(), JsonValue::Array(values));
        }
        JsonValue::Object(obj)
    } else {
        let raw = fs::read_to_string(path)
            .map_err(|e| CausalForestError::IoError(format!("cannot read {path}: {e}")))?;
        JsonValue::parse(&raw)?
    };
    if let JsonValue::Object(fields) = &mut doc {
        let n = fields
            .get("x")
            .and_then(JsonValue::as_array)
            .map_or(0, |x| x.len());
        let keys = [
            "x",
            "y",
            "w",
            "z",
            "clusters",
            "gamma",
            "dr_scores",
            "time",
            "status",
            "event",
        ];
        let mut keep = vec![true; n];
        for key in keys {
            if let Some(JsonValue::Array(rows)) = fields.get(key) {
                if rows.len() != n {
                    return Err(CausalForestError::DimensionMismatch(format!(
                        "{key} length differs from x"
                    )));
                }
                for (valid, v) in keep.iter_mut().zip(rows) {
                    let missing = |v: &JsonValue| {
                        matches!(v, JsonValue::Null) || v.as_f64().is_some_and(f64::is_nan)
                    };
                    *valid &= !missing(v) && !v.as_array().is_some_and(|r| r.iter().any(missing));
                }
            }
        }
        let dropped = keep.iter().filter(|v| !**v).count();
        if dropped > 0 {
            eprintln!("omitted {dropped} of {n} incomplete training rows");
            for key in keys {
                if let Some(JsonValue::Array(rows)) = fields.get_mut(key) {
                    let mut mask = keep.iter();
                    rows.retain(|_| mask.next() == Some(&true));
                }
            }
        }
    }
    Ok(doc)
}

fn build_forest_cfg(flags: &Flags, doc: &JsonValue) -> ForestConfig {
    let mut cfg = ForestConfig::default();
    if let Some(t) = flags
        .trees
        .or_else(|| doc.get("n_trees").and_then(JsonValue::as_usize))
    {
        cfg.n_trees = t;
    }
    if let Some(th) = flags
        .threads
        .or_else(|| doc.get("n_threads").and_then(JsonValue::as_usize))
    {
        cfg.n_threads = th;
    }
    if let Some(s) = flags.seed.or_else(|| {
        doc.get("seed")
            .and_then(JsonValue::as_usize)
            .map(|x| x as u64)
    }) {
        cfg.seed = s;
    }
    if let Some(mn) = flags
        .min_node
        .or_else(|| doc.get("min_node_size").and_then(JsonValue::as_usize))
    {
        cfg.min_node_size = mn;
    }
    if let Some(h) = flags
        .honesty
        .or_else(|| doc.get("honesty").and_then(JsonValue::as_bool))
    {
        cfg.honesty = h;
    }
    if let Some(sf) = doc.get("sample_fraction").and_then(JsonValue::as_f64) {
        cfg.sample_fraction = sf;
    }
    if let Some(cg) = doc.get("ci_group_size").and_then(JsonValue::as_usize) {
        cfg.ci_group_size = cg;
    }
    if let Some(mb) = doc.get("max_bins").and_then(JsonValue::as_usize) {
        cfg.max_bins = mb;
    }
    cfg
}

fn req_field<'a>(doc: &'a JsonValue, name: &str) -> Result<&'a JsonValue> {
    doc.get(name)
        .ok_or_else(|| CausalForestError::InvalidInput(format!("missing JSON field '{name}'")))
}

fn opt_clusters(doc: &JsonValue) -> Result<Option<Vec<i64>>> {
    match doc.get("clusters") {
        Some(v) if !matches!(v, JsonValue::Null) => Ok(Some(v.as_i64_vec()?)),
        _ => Ok(None),
    }
}

fn cmd_causal(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let w = req_field(&doc, "w")?.as_f64_vec()?;
    let clusters = opt_clusters(&doc)?;
    let cfg = build_forest_cfg(flags, &doc);
    let est_var = flags.variance || cfg.ci_group_size >= 2;
    let cf = CausalForest::fit(
        &x,
        &y,
        &w,
        CausalForestOptions {
            forest: cfg,
            ..CausalForestOptions::default()
        },
        clusters.as_deref(),
    )?;

    let target = match flags.target.as_deref().unwrap_or("all") {
        "treated" | "att" | "atet" => TargetSample::Treated,
        "control" | "atc" => TargetSample::Control,
        "overlap" | "ato" => TargetSample::Overlap,
        _ => TargetSample::All,
    };
    let ate = cf.average_treatment_effect(target)?;
    let pred = if let Some(xt) = doc.get("x_test") {
        let xt_mat = xt.as_f64_matrix()?;
        Some(cf.predict(&xt_mat, est_var)?)
    } else {
        None
    };

    let mut out = BTreeMap::new();
    out.insert("ate".to_string(), JsonValue::Number(ate.estimate));
    out.insert("ate_se".to_string(), JsonValue::Number(ate.std_error));
    out.insert("ate_p_value".to_string(), JsonValue::Number(ate.p_value));
    out.insert(
        "oob_predictions".to_string(),
        JsonValue::Array(
            cf.oob_predictions
                .iter()
                .map(|&v| JsonValue::Number(v))
                .collect(),
        ),
    );
    out.insert(
        "oob_std_errors".to_string(),
        JsonValue::Array(
            cf.oob_std_errors
                .iter()
                .map(|&v| JsonValue::Number(v))
                .collect(),
        ),
    );
    if let Some(p) = pred {
        out.insert(
            "predictions".to_string(),
            JsonValue::Array(
                p.predictions
                    .iter()
                    .map(|&v| JsonValue::Number(v))
                    .collect(),
            ),
        );
        out.insert(
            "std_errors".to_string(),
            JsonValue::Array(p.std_errors.iter().map(|&v| JsonValue::Number(v)).collect()),
        );
    }
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_multi_arm(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let w = req_field(&doc, "w")?.as_usize_vec()?;
    let clusters = opt_clusters(&doc)?;
    let cfg = build_forest_cfg(flags, &doc);
    let est_var = flags.variance || cfg.ci_group_size >= 2;
    let maf = MultiArmCausalForest::fit(&x, &y, &w, cfg, clusters.as_deref())?;
    let x_eval = match doc.get("x_test") {
        Some(xt) => xt.as_f64_matrix()?,
        None => x,
    };
    let pred = maf.predict(&x_eval, est_var)?;
    let mut out = BTreeMap::new();
    out.insert("n_arms".to_string(), JsonValue::Number(maf.n_arms as f64));
    out.insert(
        "predictions".to_string(),
        JsonValue::Array(
            pred.predictions
                .into_iter()
                .map(|r| JsonValue::Array(r.into_iter().map(JsonValue::Number).collect()))
                .collect(),
        ),
    );
    out.insert(
        "std_errors".to_string(),
        JsonValue::Array(
            pred.std_errors
                .into_iter()
                .map(|r| JsonValue::Array(r.into_iter().map(JsonValue::Number).collect()))
                .collect(),
        ),
    );
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_instrumental(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let w = req_field(&doc, "w")?.as_f64_vec()?;
    let z = req_field(&doc, "z")?.as_f64_vec()?;
    let clusters = opt_clusters(&doc)?;
    let cfg = build_forest_cfg(flags, &doc);
    let rf_w = flags.rf_weight.unwrap_or(0.0);
    let est_var = flags.variance || cfg.ci_group_size >= 2;
    let ivf = InstrumentalForest::fit(&x, &y, &w, &z, rf_w, cfg, clusters.as_deref())?;
    let late = ivf.average_late()?;
    let mut out = BTreeMap::new();
    out.insert("late".to_string(), JsonValue::Number(late.estimate));
    out.insert("late_se".to_string(), JsonValue::Number(late.std_error));
    out.insert("late_p_value".to_string(), JsonValue::Number(late.p_value));
    if let Some(xt) = doc.get("x_test") {
        let xt_mat = xt.as_f64_matrix()?;
        let pred = ivf.predict(&xt_mat, est_var)?;
        out.insert(
            "predictions".to_string(),
            JsonValue::Array(
                pred.predictions
                    .into_iter()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        );
        out.insert(
            "std_errors".to_string(),
            JsonValue::Array(pred.std_errors.into_iter().map(JsonValue::Number).collect()),
        );
    }
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_quantile(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let qs = match &flags.quantiles {
        Some(q) => q.clone(),
        None => match doc.get("quantiles") {
            Some(v) => v.as_f64_vec()?,
            None => vec![0.1, 0.5, 0.9],
        },
    };
    let cfg = build_forest_cfg(flags, &doc);
    let qf = QuantileForest::fit(&x, &y, &qs, false, cfg)?;
    let x_eval = match doc.get("x_test") {
        Some(xt) => xt.as_f64_matrix()?,
        None => x,
    };
    let preds = qf.predict(&x_eval, &qs)?;
    let mut out = BTreeMap::new();
    out.insert(
        "quantiles".to_string(),
        JsonValue::Array(qs.into_iter().map(JsonValue::Number).collect()),
    );
    out.insert(
        "predictions".to_string(),
        JsonValue::Array(
            preds
                .into_iter()
                .map(|r| JsonValue::Array(r.into_iter().map(JsonValue::Number).collect()))
                .collect(),
        ),
    );
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_survival(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let time = req_field(&doc, "time")?.as_f64_vec()?;
    let status_u = req_field(&doc, "status")?.as_usize_vec()?;
    let status: Vec<u8> = status_u
        .into_iter()
        .map(|s| if s > 0 { 1 } else { 0 })
        .collect();
    let cfg = build_forest_cfg(flags, &doc);
    let rule = match flags.rule.as_deref().unwrap_or("logrank") {
        "score" | "logrank_score" => SurvivalSplitRule::LogRankScore,
        "cindex" => SurvivalSplitRule::CIndex,
        _ => SurvivalSplitRule::LogRank,
    };
    let sf = SurvivalForest::fit(&x, &time, &status, rule, cfg)?;
    let mut out = BTreeMap::new();
    out.insert("oob_c_index".to_string(), JsonValue::Number(sf.oob_c_index));
    out.insert(
        "oob_mortality".to_string(),
        JsonValue::Array(
            sf.oob_mortality
                .iter()
                .map(|&v| JsonValue::Number(v))
                .collect(),
        ),
    );
    if let Some(xt) = doc.get("x_test") {
        let xt_mat = xt.as_f64_matrix()?;
        let pred = sf.predict(&xt_mat)?;
        out.insert(
            "mortality".to_string(),
            JsonValue::Array(pred.mortality.into_iter().map(JsonValue::Number).collect()),
        );
    }
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_causal_survival(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let time = req_field(&doc, "time")?.as_f64_vec()?;
    let status_u = req_field(&doc, "status")?.as_usize_vec()?;
    let status: Vec<u8> = status_u
        .into_iter()
        .map(|s| if s > 0 { 1 } else { 0 })
        .collect();
    let w = req_field(&doc, "w")?.as_f64_vec()?;
    let clusters = opt_clusters(&doc)?;
    let horizon = flags
        .horizon
        .or_else(|| doc.get("horizon").and_then(JsonValue::as_f64))
        .ok_or_else(|| CausalForestError::InvalidInput("--horizon is required".to_string()))?;
    let target = match flags.target.as_deref().unwrap_or("rmst") {
        "surv" | "prob" | "survival_probability" => {
            CausalSurvivalTarget::SurvivalProbability { horizon }
        }
        _ => CausalSurvivalTarget::RestrictedMeanSurvivalTime { horizon },
    };
    let cfg = build_forest_cfg(flags, &doc);
    let est_var = flags.variance || cfg.ci_group_size >= 2;
    let csf = CausalSurvivalForest::fit(&x, &time, &status, &w, target, cfg, clusters.as_deref())?;
    let ate = csf.average_treatment_effect(TargetSample::All)?;
    let mut out = BTreeMap::new();
    out.insert("ate".to_string(), JsonValue::Number(ate.estimate));
    out.insert("ate_se".to_string(), JsonValue::Number(ate.std_error));
    out.insert("ate_p_value".to_string(), JsonValue::Number(ate.p_value));
    if let Some(xt) = doc.get("x_test") {
        let xt_mat = xt.as_f64_matrix()?;
        let pred = csf.predict(&xt_mat, est_var)?;
        out.insert(
            "predictions".to_string(),
            JsonValue::Array(
                pred.predictions
                    .into_iter()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        );
        out.insert(
            "std_errors".to_string(),
            JsonValue::Array(pred.std_errors.into_iter().map(JsonValue::Number).collect()),
        );
    }
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_local_linear(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let clusters = opt_clusters(&doc)?;
    let cfg = build_forest_cfg(flags, &doc);
    let est_var = flags.variance || cfg.ci_group_size >= 2;
    let llf = LocalLinearForest::fit(&x, &y, None, flags.lambda, cfg, clusters.as_deref())?;
    let x_eval = match doc.get("x_test") {
        Some(xt) => xt.as_f64_matrix()?,
        None => x,
    };
    let pred = llf.predict(&x_eval, est_var)?;
    let mut out = BTreeMap::new();
    out.insert("lambda".to_string(), JsonValue::Number(llf.lambda));
    out.insert(
        "predictions".to_string(),
        JsonValue::Array(
            pred.predictions
                .into_iter()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    out.insert(
        "std_errors".to_string(),
        JsonValue::Array(pred.std_errors.into_iter().map(JsonValue::Number).collect()),
    );
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_regression(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let clusters = opt_clusters(&doc)?;
    let cfg = build_forest_cfg(flags, &doc);
    let est_var = flags.variance || cfg.ci_group_size >= 2;
    let rf = RegressionForest::fit(&x, &y, cfg, clusters.as_deref())?;
    let mut out = BTreeMap::new();
    out.insert("oob_mse".to_string(), JsonValue::Number(rf.oob_mse));
    out.insert("oob_r2".to_string(), JsonValue::Number(rf.oob_r2));
    if let Some(xt) = doc.get("x_test") {
        let xt_mat = xt.as_f64_matrix()?;
        let pred = rf.predict(&xt_mat, est_var)?;
        out.insert(
            "predictions".to_string(),
            JsonValue::Array(
                pred.predictions
                    .into_iter()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        );
        out.insert(
            "std_errors".to_string(),
            JsonValue::Array(pred.std_errors.into_iter().map(JsonValue::Number).collect()),
        );
    }
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_classification(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let y = req_field(&doc, "y")?.as_usize_vec()?;
    let cfg = build_forest_cfg(flags, &doc);
    let cf = ClassificationForest::fit(&x, &y, cfg)?;
    let mut out = BTreeMap::new();
    out.insert("oob_error".to_string(), JsonValue::Number(cf.oob_error));
    out.insert("oob_brier".to_string(), JsonValue::Number(cf.oob_brier));
    if let Some(xt) = doc.get("x_test") {
        let xt_mat = xt.as_f64_matrix()?;
        let (labels, probs) = cf.predict_probabilities(&xt_mat)?;
        out.insert(
            "labels".to_string(),
            JsonValue::Array(
                labels
                    .into_iter()
                    .map(|v| JsonValue::Number(v as f64))
                    .collect(),
            ),
        );
        out.insert(
            "probabilities".to_string(),
            JsonValue::Array(
                probs
                    .into_iter()
                    .map(|r| JsonValue::Array(r.into_iter().map(JsonValue::Number).collect()))
                    .collect(),
            ),
        );
    }
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_blp(flags: &Flags) -> Result<()> {
    use causalforest_core::{weighted_ols, Covariance::*, Mat};
    let doc = load_json(flags)?;
    let mut x = req_field(&doc, "x")?.as_f64_matrix()?;
    for row in &mut x {
        row.insert(0, 1.);
    }
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let ids = opt_clusters(&doc)?;
    let cluster = || {
        ids.as_deref()
            .ok_or_else(|| CausalForestError::InvalidInput("cluster IDs required".into()))
    };
    let cov =
        match flags
            .covariance
            .as_deref()
            .unwrap_or(if ids.is_some() { "crv1" } else { "hc1" })
        {
            "hc0" => Hc0,
            "hc1" => Hc1,
            "hc2" => Hc2,
            "hc3" => Hc3,
            "crv1" => Crv1(cluster()?),
            "crv2" => Crv2(cluster()?),
            "crv3" => Crv3(cluster()?),
            s if s.starts_with("hac:") => Hac(parse_usize(&s[4..], "hac")?),
            s if s.starts_with("wild:") => {
                WildBootstrap(parse_usize(&s[5..], "wild")?, flags.seed.unwrap_or(42))
            }
            _ => return Err(CausalForestError::InvalidInput("unknown covariance".into())),
        };
    let fit = weighted_ols(&Mat::from_rows(&x)?, &y, None, cov)?;
    let mut out = BTreeMap::new();
    out.insert("rank".into(), JsonValue::Number(fit.rank as f64));
    out.insert("n".into(), JsonValue::Number(y.len() as f64));
    for (name, vs) in [
        ("coef", fit.coef),
        ("se", fit.std_errors),
        ("vcov", fit.vcov.data),
        (
            "aliased",
            fit.aliased.into_iter().map(|v| v as f64).collect(),
        ),
    ] {
        out.insert(
            name.into(),
            JsonValue::Array(vs.into_iter().map(JsonValue::Number).collect()),
        );
    }
    println!("{}", JsonValue::Object(out).to_json_string(false));
    Ok(())
}

fn cmd_cate(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let w = req_field(&doc, "w")?.as_f64_vec()?;
    let clusters = opt_clusters(&doc)?;
    let forest = build_forest_cfg(flags, &doc);
    let method = match flags.method.as_deref().unwrap_or("dr") {
        "po" => CateMethod::Po,
        "t" => CateMethod::TLearner,
        "aipw" => CateMethod::Aipw,
        "r" | "rlearner" => CateMethod::RLearner,
        "dr" => CateMethod::DrLearner,
        _ => {
            return Err(CausalForestError::InvalidInput(
                "unknown CATE method".into(),
            ))
        }
    };
    let n_folds = flags.folds.unwrap_or(5);
    let start = Instant::now();
    let res = fit_cate(
        &x,
        &y,
        &w,
        CateConfig {
            method,
            n_folds,
            propensity_clip: 0.02,
            forest,
        },
        clusters.as_deref(),
    )?;

    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    if flags.summary {
        let mut out = BTreeMap::new();
        for (k, v) in [
            ("fit_ms", elapsed),
            ("n", x.len() as f64),
            ("ate", res.ate.estimate),
            ("ate_se", res.ate.std_error),
            (
                "clipped",
                res.e_hat
                    .iter()
                    .filter(|&&v| v == 0.02 || v == 0.98)
                    .count() as f64,
            ),
        ] {
            out.insert(k.to_string(), JsonValue::Number(v));
        }
        println!("{}", JsonValue::Object(out).to_json_string(false));
        return Ok(());
    }
    let g_k = flags.gates_k.unwrap_or(4);
    let blp = best_linear_projection(&res.ate.dr_scores, &x, None, clusters.as_deref())?;
    let y_cent: Vec<f64> = y.iter().zip(res.m_hat.iter()).map(|(a, b)| a - b).collect();
    let w_cent: Vec<f64> = w.iter().zip(res.e_hat.iter()).map(|(a, b)| a - b).collect();
    let cal = test_calibration(&y_cent, &w_cent, &res.cate_hat, clusters.as_deref())?;
    let gates_res = gates(&res.ate.dr_scores, &res.cate_hat, g_k, clusters.as_deref())?;
    let clan_res = causalforest_core::cate::clan_with_clusters(
        &x,
        &res.cate_hat,
        g_k,
        None,
        clusters.as_deref(),
    )?;
    let r_target = match flags.rate_target.as_deref().unwrap_or("autoc") {
        "qini" => RateTarget::Qini,
        _ => RateTarget::Autoc,
    };
    let rate_res = rank_average_treatment_effect(
        &res.ate.dr_scores,
        &res.cate_hat,
        r_target,
        200,
        clusters.as_deref(),
        42,
    )?;

    let mut out = BTreeMap::new();
    out.insert("ate".to_string(), JsonValue::Number(res.ate.estimate));
    out.insert("ate_se".to_string(), JsonValue::Number(res.ate.std_error));
    out.insert(
        "ate_p_value".to_string(),
        JsonValue::Number(res.ate.p_value),
    );
    out.insert(
        "blp_wald_p".to_string(),
        JsonValue::Number(blp.wald_p_value),
    );
    out.insert(
        "calibration_mean_coef".to_string(),
        JsonValue::Number(cal.mean_prediction.estimate),
    );
    out.insert(
        "calibration_diff_coef".to_string(),
        JsonValue::Number(cal.differential_prediction.estimate),
    );
    out.insert(
        "calibration_diff_p".to_string(),
        JsonValue::Number(cal.differential_prediction.p_value),
    );
    out.insert(
        "gates_most_minus_least".to_string(),
        JsonValue::Number(gates_res.most_minus_least),
    );
    out.insert(
        "gates_most_minus_least_p".to_string(),
        JsonValue::Number(gates_res.most_minus_least_p),
    );
    out.insert(
        "gates_wald_p".to_string(),
        JsonValue::Number(gates_res.heterogeneity_wald_p),
    );
    out.insert(
        "clan_top_minus_bottom".to_string(),
        JsonValue::Array(
            clan_res
                .iter()
                .map(|c| JsonValue::Number(c.top_minus_bottom))
                .collect(),
        ),
    );
    out.insert("rate".to_string(), JsonValue::Number(rate_res.estimate));
    out.insert("rate_se".to_string(), JsonValue::Number(rate_res.std_error));
    out.insert(
        "rate_p_value".to_string(),
        JsonValue::Number(rate_res.p_value),
    );
    out.insert(
        "dr_scores".into(),
        JsonValue::Array(
            res.ate
                .dr_scores
                .into_iter()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    out.insert(
        "clan_p".into(),
        JsonValue::Array(
            clan_res
                .iter()
                .map(|v| JsonValue::Number(v.p_value))
                .collect(),
        ),
    );
    out.insert(
        "gates_estimates".into(),
        JsonValue::Array(
            gates_res
                .groups
                .iter()
                .map(|v| JsonValue::Number(v.estimate))
                .collect(),
        ),
    );
    out.insert(
        "cate_hat".to_string(),
        JsonValue::Array(res.cate_hat.into_iter().map(JsonValue::Number).collect()),
    );
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_policy_tree(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    let gamma = if let Some(g) = doc.get("gamma") {
        g.as_f64_matrix()?
    } else if let Some(dr) = doc.get("dr_scores") {
        binary_rewards_from_dr(&dr.as_f64_vec()?)
    } else {
        return Err(CausalForestError::InvalidInput(
            "policy-tree requires 'gamma' (2D) or 'dr_scores' (1D)".to_string(),
        ));
    };
    let cfg = PolicyTreeConfig {
        depth: flags.depth.unwrap_or(2),
        min_node_size: flags.min_node.unwrap_or(1),
        split_step: flags.split_step.unwrap_or(1),
    };
    let tree = fit_policy_tree(&x, &gamma, cfg)?;
    let actions = tree.predict(&x)?;
    let mut out = BTreeMap::new();
    out.insert(
        "total_reward".to_string(),
        JsonValue::Number(tree.total_reward),
    );
    out.insert(
        "mean_reward".to_string(),
        JsonValue::Number(tree.mean_reward),
    );
    out.insert("tree".to_string(), policy_node_to_json(&tree.root));
    out.insert(
        "actions".to_string(),
        JsonValue::Array(
            actions
                .into_iter()
                .map(|a| JsonValue::Number(a as f64))
                .collect(),
        ),
    );
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn policy_node_to_json(node: &PolicyNode) -> JsonValue {
    let mut m = BTreeMap::new();
    match node {
        PolicyNode::Leaf { action } => {
            m.insert("leaf_action".to_string(), JsonValue::Number(*action as f64));
        }
        PolicyNode::Split {
            split_var,
            split_val,
            left,
            right,
        } => {
            m.insert(
                "split_var".to_string(),
                JsonValue::Number(*split_var as f64),
            );
            m.insert("split_val".to_string(), JsonValue::Number(*split_val));
            m.insert("left".to_string(), policy_node_to_json(left));
            m.insert("right".to_string(), policy_node_to_json(right));
        }
    }
    JsonValue::Object(m)
}

fn cmd_ingest(flags: &Flags) -> Result<()> {
    let path = flags
        .input
        .as_deref()
        .ok_or_else(|| CausalForestError::InvalidInput("--input <path> is required".to_string()))?;
    let tbl = ColumnTable::read_path(Path::new(path))?;
    if let Some(ref out_p) = flags.out_arrow {
        let arrow_bytes = tbl.to_arrow_ipc()?;
        fs::write(out_p, arrow_bytes)
            .map_err(|e| CausalForestError::IoError(format!("failed to write {out_p}: {e}")))?;
    }
    let mut out = BTreeMap::new();
    out.insert("n_rows".to_string(), JsonValue::Number(tbl.n_rows as f64));
    out.insert(
        "n_cols".to_string(),
        JsonValue::Number(tbl.column_names.len() as f64),
    );
    out.insert(
        "columns".to_string(),
        JsonValue::Array(
            tbl.column_names
                .into_iter()
                .map(JsonValue::String)
                .collect(),
        ),
    );
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn cmd_bench(flags: &Flags) -> Result<()> {
    let doc = load_json(flags)?;
    let x = req_field(&doc, "x")?.as_f64_matrix()?;
    if x.is_empty() || x[0].is_empty() {
        return Err(CausalForestError::InvalidInput(
            "feature matrix 'x' must have at least 1 row and 1 column".to_string(),
        ));
    }
    let y = req_field(&doc, "y")?.as_f64_vec()?;
    let cfg = build_forest_cfg(flags, &doc);
    let threads_used = cfg.effective_threads();
    let mode = flags.method.as_deref().unwrap_or("causal");

    let t0 = Instant::now();
    let mut out = BTreeMap::new();
    out.insert("mode".to_string(), JsonValue::String(mode.to_string()));
    out.insert("n_obs".to_string(), JsonValue::Number(x.len() as f64));
    out.insert(
        "n_features".to_string(),
        JsonValue::Number(x[0].len() as f64),
    );
    out.insert("n_trees".to_string(), JsonValue::Number(cfg.n_trees as f64));
    out.insert(
        "threads".to_string(),
        JsonValue::Number(threads_used as f64),
    );

    match mode {
        "regression" => {
            let rf = RegressionForest::fit(&x, &y, cfg, None)?;
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            out.insert("elapsed_ms".to_string(), JsonValue::Number(dt_ms));
            out.insert("oob_mse".to_string(), JsonValue::Number(rf.oob_mse));
            out.insert("oob_r2".to_string(), JsonValue::Number(rf.oob_r2));
        }
        _ => {
            let w = req_field(&doc, "w")?.as_f64_vec()?;
            let cf = CausalForest::fit(
                &x,
                &y,
                &w,
                CausalForestOptions {
                    forest: cfg,
                    ..CausalForestOptions::default()
                },
                None,
            )?;
            let ate = cf.average_treatment_effect(TargetSample::All)?;
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            out.insert("elapsed_ms".to_string(), JsonValue::Number(dt_ms));
            out.insert("ate".to_string(), JsonValue::Number(ate.estimate));
            out.insert("ate_se".to_string(), JsonValue::Number(ate.std_error));
        }
    }
    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}
