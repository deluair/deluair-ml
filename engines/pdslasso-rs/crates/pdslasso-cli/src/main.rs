//! Zero-dependency CLI frontend for `pdslasso-core`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use pdslasso_core::json::{
    f64_slice_to_json, json_f64_vec, json_matrix_rows_to_cols, json_usize_vec, usize_slice_to_json,
    JsonValue,
};
use pdslasso_core::{
    cv_lasso, expand_basis, fit_ddml, fit_ds_glm, fit_iv_lasso, fit_lasso, fit_pds_ols, fit_rlasso,
    BasisConfig, CsvTable, DdmlConfig, DdmlModel, DsGlmConfig, DsGlmFamily, InteractiveEstimand,
    IvLassoConfig, IvLassoMethod, LassoConfig, LassoMethod, LearnerKind, PdsConfig, PdsMethod,
    PdslassoError, Result, RlassoConfig, RlassoPenaltyMode, RlassoScoreMode, StackingMethod,
    VceType,
};

fn main() -> ExitCode {
    match run() {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

#[derive(Default)]
struct CliOpts {
    input_path: Option<String>,
    pretty: bool,
    y_col: Option<String>,
    d_cols: Vec<String>,
    x_cols: Vec<String>,
    z_cols: Vec<String>,
    ctrl_cols: Vec<String>,
    fe_cols: Vec<String>,
    cluster_col: Option<String>,
    vce: Option<String>,
    method: Option<String>,
    threads: Option<usize>,
    folds: Option<usize>,
    splits: Option<usize>,
    lambda: Option<f64>,
    alpha: Option<f64>,
    poly_degree: Option<usize>,
    hac_lags: Option<usize>,
}

fn run() -> Result<String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(help_text());
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        return Ok(format!("pdslasso {}", env!("CARGO_PKG_VERSION")));
    }

    let subcmd = args[0].as_str();
    let mut opts = CliOpts::default();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                opts.input_path = Some(next_arg(&args, i, "--input")?.to_string());
            }
            "--pretty" => opts.pretty = true,
            "--y" => {
                i += 1;
                opts.y_col = Some(next_arg(&args, i, "--y")?.to_string());
            }
            "--d" => {
                i += 1;
                opts.d_cols = split_csv_arg(next_arg(&args, i, "--d")?);
            }
            "--x" => {
                i += 1;
                opts.x_cols = split_csv_arg(next_arg(&args, i, "--x")?);
            }
            "--z" => {
                i += 1;
                opts.z_cols = split_csv_arg(next_arg(&args, i, "--z")?);
            }
            "--controls" => {
                i += 1;
                opts.ctrl_cols = split_csv_arg(next_arg(&args, i, "--controls")?);
            }
            "--fe" => {
                i += 1;
                opts.fe_cols = split_csv_arg(next_arg(&args, i, "--fe")?);
            }
            "--cluster" => {
                i += 1;
                opts.cluster_col = Some(next_arg(&args, i, "--cluster")?.to_string());
            }
            "--vce" => {
                i += 1;
                opts.vce = Some(next_arg(&args, i, "--vce")?.to_string());
            }
            "--method" => {
                i += 1;
                opts.method = Some(next_arg(&args, i, "--method")?.to_string());
            }
            "--threads" => {
                i += 1;
                let v: usize = next_arg(&args, i, "--threads")?.parse().map_err(|_| {
                    PdslassoError::InvalidInput("--threads must be >= 1".to_string())
                })?;
                opts.threads = Some(v.max(1));
            }
            "--folds" => {
                i += 1;
                let v: usize = next_arg(&args, i, "--folds")?
                    .parse()
                    .map_err(|_| PdslassoError::InvalidInput("--folds must be >= 2".to_string()))?;
                opts.folds = Some(v);
            }
            "--splits" => {
                i += 1;
                let v: usize = next_arg(&args, i, "--splits")?.parse().map_err(|_| {
                    PdslassoError::InvalidInput("--splits must be >= 1".to_string())
                })?;
                opts.splits = Some(v);
            }
            "--lambda" => {
                i += 1;
                let v: f64 = next_arg(&args, i, "--lambda")?.parse().map_err(|_| {
                    PdslassoError::InvalidInput("--lambda must be a float".to_string())
                })?;
                opts.lambda = Some(v);
            }
            "--alpha" => {
                i += 1;
                let v: f64 = next_arg(&args, i, "--alpha")?.parse().map_err(|_| {
                    PdslassoError::InvalidInput("--alpha must be a float".to_string())
                })?;
                opts.alpha = Some(v);
            }
            "--poly" => {
                i += 1;
                let v: usize = next_arg(&args, i, "--poly")?.parse().map_err(|_| {
                    PdslassoError::InvalidInput("--poly must be an integer >= 1".to_string())
                })?;
                opts.poly_degree = Some(v.max(1));
            }
            "--hac-lags" => {
                i += 1;
                let v: usize = next_arg(&args, i, "--hac-lags")?.parse().map_err(|_| {
                    PdslassoError::InvalidInput("--hac-lags must be an integer".to_string())
                })?;
                opts.hac_lags = Some(v);
            }
            other => {
                return Err(PdslassoError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )));
            }
        }
        i += 1;
    }

    let raw = match &opts.input_path {
        Some(p) => fs::read_to_string(p)?,
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
    };

    let is_csv = opts
        .input_path
        .as_deref()
        .is_some_and(|p| p.ends_with(".csv"))
        || (!raw.trim_start().starts_with('{') && !raw.trim_start().starts_with('['));

    let payload = if is_csv {
        csv_to_payload(&raw, &opts)?
    } else {
        JsonValue::parse(&raw)?
    };

    let out = match subcmd {
        "lasso2" => run_lasso2(&payload, &opts)?,
        "rlasso" => run_rlasso(&payload, &opts)?,
        "pdslasso" | "dsregress" => run_pds(&payload, &opts, PdsMethod::DoubleSelection)?,
        "poregress" => run_pds(&payload, &opts, PdsMethod::PartiallingOut)?,
        "xporegress" => run_pds(&payload, &opts, PdsMethod::CrossFitPartiallingOut)?,
        "dslogit" => run_ds_glm(&payload, &opts, DsGlmFamily::Logit)?,
        "dspois" => run_ds_glm(&payload, &opts, DsGlmFamily::Poisson)?,
        "ivlasso" => run_ivlasso(&payload, &opts, IvLassoMethod::PostDoubleSelection)?,
        "poivregress" => run_ivlasso(&payload, &opts, IvLassoMethod::PartiallingOut)?,
        "xpoivregress" => run_ivlasso(&payload, &opts, IvLassoMethod::CrossFitPartiallingOut)?,
        "ddml" => run_ddml(&payload, &opts)?,
        "suite" => run_suite(&payload, &opts)?,
        other => {
            return Err(PdslassoError::InvalidInput(format!(
                "unknown subcommand '{other}'"
            )));
        }
    };

    Ok(out.to_json_string(opts.pretty))
}

fn next_arg<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str> {
    args.get(i)
        .map(String::as_str)
        .ok_or_else(|| PdslassoError::InvalidInput(format!("{flag} requires a value")))
}

fn split_csv_arg(s: &str) -> Vec<String> {
    s.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn csv_to_payload(raw: &str, opts: &CliOpts) -> Result<JsonValue> {
    let table = CsvTable::parse(raw)?;
    let mut map = BTreeMap::new();
    let y_name = opts
        .y_col
        .as_deref()
        .or_else(|| table.headers.first().map(String::as_str))
        .ok_or_else(|| PdslassoError::InvalidInput("CSV has no y column".to_string()))?;
    let x_names: Vec<String> = if !opts.x_cols.is_empty() {
        opts.x_cols.clone()
    } else {
        table
            .headers
            .iter()
            .filter(|h| {
                h.as_str() != y_name
                    && !opts.d_cols.contains(h)
                    && !opts.z_cols.contains(h)
                    && !opts.ctrl_cols.contains(h)
                    && !opts.fe_cols.contains(h)
                    && opts.cluster_col.as_deref() != Some(h.as_str())
            })
            .cloned()
            .collect()
    };

    let mut num_names: Vec<&str> = Vec::new();
    num_names.push(y_name);
    for s in &opts.d_cols {
        num_names.push(s.as_str());
    }
    for s in &x_names {
        num_names.push(s.as_str());
    }
    for s in &opts.z_cols {
        num_names.push(s.as_str());
    }
    for s in &opts.ctrl_cols {
        num_names.push(s.as_str());
    }

    let mut id_names: Vec<&str> = Vec::new();
    for s in &opts.fe_cols {
        id_names.push(s.as_str());
    }
    if let Some(cl) = &opts.cluster_col {
        id_names.push(cl.as_str());
    }

    let cc = table.extract_complete_cases(&num_names, &id_names)?;
    map.insert(
        "n_dropped_missing".to_string(),
        JsonValue::Number(cc.n_dropped as f64),
    );
    if let Some(yv) = cc.numeric.get(y_name) {
        map.insert("y".to_string(), f64_slice_to_json(yv));
    }
    if !opts.d_cols.is_empty() {
        let mut d_arr = Vec::with_capacity(opts.d_cols.len());
        for name in &opts.d_cols {
            if let Some(col) = cc.numeric.get(name) {
                d_arr.push(f64_slice_to_json(col));
            }
        }
        map.insert("d_cols".to_string(), JsonValue::Array(d_arr));
    }

    let raw_x: Vec<Vec<f64>> = x_names
        .iter()
        .filter_map(|name| cc.numeric.get(name).cloned())
        .collect();
    let final_x = if let Some(deg) = opts.poly_degree {
        let bcfg = BasisConfig {
            poly_degree: deg,
            ..BasisConfig::default()
        };
        expand_basis(&raw_x, &x_names, &bcfg)?.cols
    } else {
        raw_x
    };
    let x_arr: Vec<JsonValue> = final_x.iter().map(|c| f64_slice_to_json(c)).collect();
    map.insert("x_cols".to_string(), JsonValue::Array(x_arr));

    if !opts.z_cols.is_empty() {
        let mut z_arr = Vec::with_capacity(opts.z_cols.len());
        for name in &opts.z_cols {
            if let Some(col) = cc.numeric.get(name) {
                z_arr.push(f64_slice_to_json(col));
            }
        }
        map.insert("z_cols".to_string(), JsonValue::Array(z_arr));
    }
    if !opts.ctrl_cols.is_empty() {
        let mut c_arr = Vec::with_capacity(opts.ctrl_cols.len());
        for name in &opts.ctrl_cols {
            if let Some(col) = cc.numeric.get(name) {
                c_arr.push(f64_slice_to_json(col));
            }
        }
        map.insert("controls".to_string(), JsonValue::Array(c_arr));
    }
    if !opts.fe_cols.is_empty() {
        let mut fe_arr = Vec::with_capacity(opts.fe_cols.len());
        for name in &opts.fe_cols {
            if let Some(col) = cc.ids.get(name) {
                fe_arr.push(usize_slice_to_json(col));
            }
        }
        map.insert("fe_ids".to_string(), JsonValue::Array(fe_arr));
    }
    if let Some(cl_name) = &opts.cluster_col {
        if let Some(col) = cc.ids.get(cl_name) {
            map.insert("clusters".to_string(), usize_slice_to_json(col));
        }
    }
    Ok(JsonValue::Object(map))
}

fn extract_cols(obj: &JsonValue, cols_key: &str, mat_key: &str) -> Result<Vec<Vec<f64>>> {
    if let Some(cval) = obj.get(cols_key) {
        let arr = cval.as_array().ok_or_else(|| {
            PdslassoError::ParseError(format!("'{cols_key}' must be an array of columns"))
        })?;
        let mut out = Vec::with_capacity(arr.len());
        for (idx, col) in arr.iter().enumerate() {
            out.push(json_f64_vec(col, &format!("{cols_key}[{idx}]"))?);
        }
        return Ok(out);
    }
    if let Some(mval) = obj.get(mat_key) {
        return json_matrix_rows_to_cols(mval, mat_key);
    }
    Err(PdslassoError::ParseError(format!(
        "missing '{cols_key}' or '{mat_key}'"
    )))
}

fn extract_opt_cols(
    obj: &JsonValue,
    cols_key: &str,
    mat_key: &str,
) -> Result<Option<Vec<Vec<f64>>>> {
    if obj.get(cols_key).is_some() || obj.get(mat_key).is_some() {
        Ok(Some(extract_cols(obj, cols_key, mat_key)?))
    } else {
        Ok(None)
    }
}

fn extract_opt_fe(obj: &JsonValue) -> Result<Option<Vec<Vec<usize>>>> {
    let Some(val) = obj.get("fe_ids") else {
        return Ok(None);
    };
    let arr = val
        .as_array()
        .ok_or_else(|| PdslassoError::ParseError("'fe_ids' must be an array".to_string()))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        out.push(json_usize_vec(item, &format!("fe_ids[{idx}]"))?);
    }
    Ok(Some(out))
}

fn parse_vce(s: Option<&str>, hac_lags: Option<usize>) -> Result<VceType> {
    match s.unwrap_or("hc1").to_lowercase().as_str() {
        "ols" | "homoskedastic" | "iid" => Ok(VceType::Homoskedastic),
        "hc0" | "robust" => Ok(VceType::Hc0),
        "hc1" => Ok(VceType::Hc1),
        "hc2" => Ok(VceType::Hc2),
        "hc3" => Ok(VceType::Hc3),
        "cluster" | "crv1" | "cr1" => Ok(VceType::Cluster),
        "crv2" | "cr2" => Ok(VceType::Crv2),
        "crv3" | "cr3" => Ok(VceType::Crv3),
        "hac" | "nw" | "newey_west" => Ok(VceType::Hac { lags: hac_lags }),
        "bootstrap" | "wild" | "wild_bootstrap" => Ok(VceType::WildBootstrap {
            reps: 499,
            seed: 42,
        }),
        other => Err(PdslassoError::InvalidInput(format!(
            "unknown vce '{other}'"
        ))),
    }
}

fn run_lasso2(payload: &JsonValue, opts: &CliOpts) -> Result<JsonValue> {
    let y = json_f64_vec(
        payload
            .get("y")
            .ok_or_else(|| PdslassoError::ParseError("missing 'y'".to_string()))?,
        "y",
    )?;
    let x_cols = extract_cols(payload, "x_cols", "x")?;
    let weights = payload
        .get("weights")
        .map(|w| json_f64_vec(w, "weights"))
        .transpose()?;

    let method_str = opts
        .method
        .as_deref()
        .or_else(|| payload.get("method").and_then(JsonValue::as_str))
        .unwrap_or("lasso");
    let alpha = opts
        .alpha
        .or_else(|| payload.get("alpha").and_then(JsonValue::as_f64))
        .unwrap_or(1.0);
    let method = match method_str.to_lowercase().as_str() {
        "lasso" => LassoMethod::ElasticNet { alpha: 1.0 },
        "ridge" => LassoMethod::ElasticNet { alpha: 0.0 },
        "elastic_net" | "enet" => LassoMethod::ElasticNet { alpha },
        "sqrt" | "sqrt_lasso" => LassoMethod::SqrtLasso,
        "adaptive" | "adaptive_lasso" => LassoMethod::AdaptiveLasso {
            gamma: payload
                .get("gamma")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1.0),
        },
        other => {
            return Err(PdslassoError::InvalidInput(format!(
                "unknown lasso2 method '{other}'"
            )));
        }
    };

    let cfg = LassoConfig {
        method,
        intercept: payload
            .get("intercept")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        standardize: payload
            .get("standardize")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        tol: payload
            .get("tol")
            .and_then(JsonValue::as_f64)
            .unwrap_or(1e-10),
        post_ols: payload
            .get("post_ols")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        use_screening: payload
            .get("use_screening")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        ..LassoConfig::default()
    };

    let lam_opt = opts
        .lambda
        .or_else(|| payload.get("lambda").and_then(JsonValue::as_f64));
    let mut out = BTreeMap::new();
    if let Some(lam) = lam_opt {
        let fit = fit_lasso(&x_cols, &y, lam, weights.as_deref(), &cfg)?;
        out.insert("lambda".to_string(), JsonValue::Number(fit.lambda));
        out.insert("intercept".to_string(), JsonValue::Number(fit.intercept));
        out.insert("coef".to_string(), f64_slice_to_json(&fit.coef));
        if let Some(pc) = &fit.post_coef {
            out.insert("post_coef".to_string(), f64_slice_to_json(pc));
        }
        out.insert(
            "active_set".to_string(),
            usize_slice_to_json(&fit.active_set),
        );
        out.insert("mse".to_string(), JsonValue::Number(fit.mse));
        out.insert(
            "kkt_violation".to_string(),
            JsonValue::Number(fit.kkt_violation),
        );
        out.insert(
            "iterations".to_string(),
            JsonValue::Number(fit.iterations as f64),
        );
        out.insert(
            "screened_out".to_string(),
            JsonValue::Number(fit.screened_out as f64),
        );
    } else {
        let n_folds = opts
            .folds
            .or_else(|| payload.get("n_folds").and_then(JsonValue::as_usize))
            .unwrap_or(5);
        let n_lambdas = payload
            .get("n_lambdas")
            .and_then(JsonValue::as_usize)
            .unwrap_or(50);
        let cv = cv_lasso(
            &x_cols,
            &y,
            n_folds,
            None,
            n_lambdas,
            weights.as_deref(),
            &cfg,
            42,
            opts.threads,
        )?;
        out.insert(
            "lambda_min".to_string(),
            JsonValue::Number(cv.fit_min.lambda),
        );
        out.insert(
            "lambda_1se".to_string(),
            JsonValue::Number(cv.fit_1se.lambda),
        );
        out.insert("coef_min".to_string(), f64_slice_to_json(&cv.fit_min.coef));
        out.insert("coef_1se".to_string(), f64_slice_to_json(&cv.fit_1se.coef));
        out.insert(
            "active_min".to_string(),
            usize_slice_to_json(&cv.fit_min.active_set),
        );
        out.insert(
            "kkt_violation".to_string(),
            JsonValue::Number(cv.fit_min.kkt_violation),
        );
    }
    Ok(JsonValue::Object(out))
}

fn parse_rlasso_config(payload: &JsonValue) -> Result<RlassoConfig> {
    let mut cfg = RlassoConfig::default();
    if let Some(c) = payload.get("c").and_then(JsonValue::as_f64) {
        cfg.c = c;
    }
    if let Some(g) = payload.get("gamma").and_then(JsonValue::as_f64) {
        cfg.gamma = Some(g);
    }
    if let Some(sm) = payload.get("score_mode").and_then(JsonValue::as_str) {
        cfg.score_mode = match sm.to_lowercase().as_str() {
            "homoskedastic" | "iid" => RlassoScoreMode::Homoskedastic,
            "heteroskedastic" | "het" | "robust" => RlassoScoreMode::Heteroskedastic,
            "cluster" => RlassoScoreMode::Cluster,
            other => {
                return Err(PdslassoError::InvalidInput(format!(
                    "unknown rlasso score_mode '{other}'"
                )));
            }
        };
    }
    if let Some(pm) = payload.get("penalty_mode").and_then(JsonValue::as_str) {
        cfg.penalty_mode = match pm.to_lowercase().as_str() {
            "x_independent" | "asymptotic" => RlassoPenaltyMode::XIndependent,
            "x_dependent" | "bootstrap" | "cck" => RlassoPenaltyMode::XDependentBootstrap,
            other => {
                return Err(PdslassoError::InvalidInput(format!(
                    "unknown rlasso penalty_mode '{other}'"
                )));
            }
        };
    }
    if let Some(reps) = payload.get("bootstrap_reps").and_then(JsonValue::as_usize) {
        cfg.bootstrap_reps = reps;
    }
    if let Some(stdz) = payload.get("standardize").and_then(JsonValue::as_bool) {
        cfg.standardize = stdz;
    }
    if let Some(inter) = payload.get("intercept").and_then(JsonValue::as_bool) {
        cfg.intercept = inter;
    }
    Ok(cfg)
}

fn run_rlasso(payload: &JsonValue, _opts: &CliOpts) -> Result<JsonValue> {
    let y = json_f64_vec(
        payload
            .get("y")
            .ok_or_else(|| PdslassoError::ParseError("missing 'y'".to_string()))?,
        "y",
    )?;
    let x_cols = extract_cols(payload, "x_cols", "x")?;
    let controls = extract_opt_cols(payload, "controls", "controls_mat")?;
    let fe_ids = extract_opt_fe(payload)?;
    let weights = payload
        .get("weights")
        .map(|w| json_f64_vec(w, "weights"))
        .transpose()?;
    let clusters = payload
        .get("clusters")
        .map(|c| json_usize_vec(c, "clusters"))
        .transpose()?;
    let mut cfg = parse_rlasso_config(payload)?;
    if clusters.is_some() && payload.get("score_mode").is_none() {
        cfg.score_mode = RlassoScoreMode::Cluster;
    }

    let res = fit_rlasso(
        &x_cols,
        &y,
        controls.as_deref(),
        fe_ids.as_deref(),
        weights.as_deref(),
        clusters.as_deref(),
        &cfg,
    )?;

    let mut out = BTreeMap::new();
    out.insert("lambda_cd".to_string(), JsonValue::Number(res.lambda_cd));
    out.insert("lambda_bch".to_string(), JsonValue::Number(res.lambda_bch));
    out.insert(
        "critical_quantile".to_string(),
        JsonValue::Number(res.critical_quantile),
    );
    out.insert("intercept".to_string(), JsonValue::Number(res.intercept));
    out.insert("coef".to_string(), f64_slice_to_json(&res.coef));
    out.insert(
        "post_intercept".to_string(),
        JsonValue::Number(res.post_intercept),
    );
    out.insert("post_coef".to_string(), f64_slice_to_json(&res.post_coef));
    out.insert(
        "active_set".to_string(),
        usize_slice_to_json(&res.active_set),
    );
    out.insert(
        "loading_iterations".to_string(),
        JsonValue::Number(res.loading_iterations as f64),
    );
    out.insert(
        "kkt_violation".to_string(),
        JsonValue::Number(res.kkt_violation),
    );
    Ok(JsonValue::Object(out))
}

fn run_pds(payload: &JsonValue, opts: &CliOpts, default_method: PdsMethod) -> Result<JsonValue> {
    let y = json_f64_vec(
        payload
            .get("y")
            .ok_or_else(|| PdslassoError::ParseError("missing 'y'".to_string()))?,
        "y",
    )?;
    let d_cols = extract_cols(payload, "d_cols", "d")?;
    let x_cols = extract_cols(payload, "x_cols", "x")?;
    let controls = extract_opt_cols(payload, "controls", "controls_mat")?;
    let fe_ids = extract_opt_fe(payload)?;
    let weights = payload
        .get("weights")
        .map(|w| json_f64_vec(w, "weights"))
        .transpose()?;
    let clusters = payload
        .get("clusters")
        .map(|c| json_usize_vec(c, "clusters"))
        .transpose()?;

    let method = match opts
        .method
        .as_deref()
        .or_else(|| payload.get("method").and_then(JsonValue::as_str))
    {
        Some(m) => match m.to_lowercase().as_str() {
            "ds" | "double_selection" | "pdslasso" | "dsregress" => PdsMethod::DoubleSelection,
            "po" | "partialling_out" | "poregress" => PdsMethod::PartiallingOut,
            "xpo" | "crossfit" | "xporegress" => PdsMethod::CrossFitPartiallingOut,
            other => {
                return Err(PdslassoError::InvalidInput(format!(
                    "unknown pds method '{other}'"
                )));
            }
        },
        None => default_method,
    };

    let vce = match opts
        .vce
        .as_deref()
        .or_else(|| payload.get("vce").and_then(JsonValue::as_str))
    {
        Some(v) => parse_vce(Some(v), opts.hac_lags)?,
        None => {
            if clusters.is_some() {
                VceType::Cluster
            } else {
                VceType::Hc1
            }
        }
    };

    let cfg = PdsConfig {
        method,
        rlasso: parse_rlasso_config(payload)?,
        vce,
        n_folds: opts
            .folds
            .or_else(|| payload.get("n_folds").and_then(JsonValue::as_usize))
            .unwrap_or(5),
        intercept: payload
            .get("intercept")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        seed: payload
            .get("seed")
            .and_then(JsonValue::as_usize)
            .map_or(42, |v| v as u64),
        threads: opts
            .threads
            .or_else(|| payload.get("threads").and_then(JsonValue::as_usize)),
    };

    let res = fit_pds_ols(
        &y,
        &d_cols,
        &x_cols,
        controls.as_deref(),
        fe_ids.as_deref(),
        weights.as_deref(),
        clusters.as_deref(),
        &cfg,
    )?;

    let mut out = BTreeMap::new();
    out.insert("coef".to_string(), f64_slice_to_json(&res.coef));
    out.insert("se".to_string(), f64_slice_to_json(&res.se));
    out.insert("t_stat".to_string(), f64_slice_to_json(&res.t_stat));
    out.insert("p_value".to_string(), f64_slice_to_json(&res.p_value));
    out.insert("ci_low".to_string(), f64_slice_to_json(&res.ci_low));
    out.insert("ci_high".to_string(), f64_slice_to_json(&res.ci_high));
    out.insert("wald_chi2".to_string(), JsonValue::Number(res.wald_chi2));
    out.insert(
        "wald_pvalue".to_string(),
        JsonValue::Number(res.wald_pvalue),
    );
    out.insert(
        "selected_y".to_string(),
        usize_slice_to_json(&res.selected_y),
    );
    out.insert(
        "selected_union".to_string(),
        usize_slice_to_json(&res.selected_union),
    );
    out.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    out.insert(
        "p_controls".to_string(),
        JsonValue::Number(res.p_controls as f64),
    );
    Ok(JsonValue::Object(out))
}

fn run_ds_glm(payload: &JsonValue, opts: &CliOpts, family: DsGlmFamily) -> Result<JsonValue> {
    let y = json_f64_vec(
        payload
            .get("y")
            .ok_or_else(|| PdslassoError::ParseError("missing 'y'".to_string()))?,
        "y",
    )?;
    let d_cols = extract_cols(payload, "d_cols", "d")?;
    let x_cols = extract_cols(payload, "x_cols", "x")?;
    let controls = extract_opt_cols(payload, "controls", "controls_mat")?;
    let clusters = payload
        .get("clusters")
        .map(|c| json_usize_vec(c, "clusters"))
        .transpose()?;

    let vce = match opts
        .vce
        .as_deref()
        .or_else(|| payload.get("vce").and_then(JsonValue::as_str))
    {
        Some(v) => parse_vce(Some(v), opts.hac_lags)?,
        None => {
            if clusters.is_some() {
                VceType::Cluster
            } else {
                VceType::Hc1
            }
        }
    };

    let cfg = DsGlmConfig {
        rlasso: parse_rlasso_config(payload)?,
        vce,
        intercept: payload
            .get("intercept")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        cross_fit_orthogonal: payload
            .get("cross_fit_orthogonal")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        n_folds: opts
            .folds
            .or_else(|| payload.get("n_folds").and_then(JsonValue::as_usize))
            .unwrap_or(5),
        ..DsGlmConfig::default()
    };

    let res = fit_ds_glm(
        &y,
        &d_cols,
        &x_cols,
        family,
        controls.as_deref(),
        clusters.as_deref(),
        &cfg,
    )?;

    let mut out = BTreeMap::new();
    out.insert("coef".to_string(), f64_slice_to_json(&res.coef));
    out.insert("exp_coef".to_string(), f64_slice_to_json(&res.exp_coef));
    out.insert("se".to_string(), f64_slice_to_json(&res.se));
    out.insert("z_stat".to_string(), f64_slice_to_json(&res.z_stat));
    out.insert("p_value".to_string(), f64_slice_to_json(&res.p_value));
    out.insert("ci_low".to_string(), f64_slice_to_json(&res.ci_low));
    out.insert("ci_high".to_string(), f64_slice_to_json(&res.ci_high));
    out.insert(
        "selected_y".to_string(),
        usize_slice_to_json(&res.selected_y),
    );
    out.insert(
        "selected_union".to_string(),
        usize_slice_to_json(&res.selected_union),
    );
    out.insert(
        "log_likelihood".to_string(),
        JsonValue::Number(res.log_likelihood),
    );
    out.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    Ok(JsonValue::Object(out))
}

fn run_ivlasso(
    payload: &JsonValue,
    opts: &CliOpts,
    default_method: IvLassoMethod,
) -> Result<JsonValue> {
    let y = json_f64_vec(
        payload
            .get("y")
            .ok_or_else(|| PdslassoError::ParseError("missing 'y'".to_string()))?,
        "y",
    )?;
    let d_cols = extract_cols(payload, "d_cols", "d")?;
    let z_cols = extract_cols(payload, "z_cols", "z")?;
    let x_cols = extract_opt_cols(payload, "x_cols", "x")?.unwrap_or_default();
    let controls = extract_opt_cols(payload, "controls", "controls_mat")?;
    let fe_ids = extract_opt_fe(payload)?;
    let weights = payload
        .get("weights")
        .map(|w| json_f64_vec(w, "weights"))
        .transpose()?;
    let clusters = payload
        .get("clusters")
        .map(|c| json_usize_vec(c, "clusters"))
        .transpose()?;

    let method = match opts
        .method
        .as_deref()
        .or_else(|| payload.get("method").and_then(JsonValue::as_str))
    {
        Some(m) => match m.to_lowercase().as_str() {
            "pds" | "ivlasso" => IvLassoMethod::PostDoubleSelection,
            "po" | "poivregress" => IvLassoMethod::PartiallingOut,
            "xpo" | "xpoivregress" => IvLassoMethod::CrossFitPartiallingOut,
            other => {
                return Err(PdslassoError::InvalidInput(format!(
                    "unknown ivlasso method '{other}'"
                )));
            }
        },
        None => default_method,
    };

    let vce = match opts
        .vce
        .as_deref()
        .or_else(|| payload.get("vce").and_then(JsonValue::as_str))
    {
        Some(v) => parse_vce(Some(v), opts.hac_lags)?,
        None => {
            if clusters.is_some() {
                VceType::Cluster
            } else {
                VceType::Hc1
            }
        }
    };

    let cfg = IvLassoConfig {
        method,
        rlasso: parse_rlasso_config(payload)?,
        vce,
        n_folds: opts
            .folds
            .or_else(|| payload.get("n_folds").and_then(JsonValue::as_usize))
            .unwrap_or(5),
        intercept: payload
            .get("intercept")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        compute_chs_sup_score: payload
            .get("compute_chs_sup_score")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        chs_bootstrap_reps: payload
            .get("chs_bootstrap_reps")
            .and_then(JsonValue::as_usize)
            .unwrap_or(300),
        seed: payload
            .get("seed")
            .and_then(JsonValue::as_usize)
            .map_or(42, |v| v as u64),
        threads: opts
            .threads
            .or_else(|| payload.get("threads").and_then(JsonValue::as_usize)),
    };

    let res = fit_iv_lasso(
        &y,
        &d_cols,
        &z_cols,
        &x_cols,
        controls.as_deref(),
        fe_ids.as_deref(),
        weights.as_deref(),
        clusters.as_deref(),
        &cfg,
    )?;

    let mut out = BTreeMap::new();
    out.insert("coef".to_string(), f64_slice_to_json(&res.coef));
    out.insert("se".to_string(), f64_slice_to_json(&res.se));
    out.insert("t_stat".to_string(), f64_slice_to_json(&res.t_stat));
    out.insert("p_value".to_string(), f64_slice_to_json(&res.p_value));
    out.insert("ci_low".to_string(), f64_slice_to_json(&res.ci_low));
    out.insert("ci_high".to_string(), f64_slice_to_json(&res.ci_high));
    out.insert(
        "first_stage_f".to_string(),
        f64_slice_to_json(&res.first_stage_f),
    );
    out.insert(
        "chs_sup_score".to_string(),
        JsonValue::Number(res.weak_iv.chs_sup_score),
    );
    out.insert(
        "chs_asymptotic_pvalue".to_string(),
        JsonValue::Number(res.weak_iv.chs_asymptotic_pvalue),
    );
    out.insert(
        "chs_bootstrap_pvalue".to_string(),
        JsonValue::Number(res.weak_iv.chs_bootstrap_pvalue),
    );
    out.insert(
        "ar_chi2".to_string(),
        JsonValue::Number(res.weak_iv.ar_chi2),
    );
    out.insert(
        "ar_pvalue".to_string(),
        JsonValue::Number(res.weak_iv.ar_pvalue),
    );
    if let Some((lo, hi)) = res.weak_iv.ar_ci_95 {
        out.insert("ar_ci_95".to_string(), f64_slice_to_json(&[lo, hi]));
    }
    out.insert(
        "selected_y_x".to_string(),
        usize_slice_to_json(&res.selected_y_x),
    );
    out.insert(
        "selected_z_for_d".to_string(),
        JsonValue::Array(
            res.selected_z_for_d
                .iter()
                .map(|v| usize_slice_to_json(v))
                .collect(),
        ),
    );
    Ok(JsonValue::Object(out))
}

fn run_ddml(payload: &JsonValue, opts: &CliOpts) -> Result<JsonValue> {
    let y = json_f64_vec(
        payload
            .get("y")
            .ok_or_else(|| PdslassoError::ParseError("missing 'y'".to_string()))?,
        "y",
    )?;
    let d_cols = extract_cols(payload, "d_cols", "d")?;
    let x_cols = extract_cols(payload, "x_cols", "x")?;
    let z_cols = extract_opt_cols(payload, "z_cols", "z")?;
    let clusters = payload
        .get("clusters")
        .map(|c| json_usize_vec(c, "clusters"))
        .transpose()?;

    let model = match opts
        .method
        .as_deref()
        .or_else(|| payload.get("model").and_then(JsonValue::as_str))
        .unwrap_or("plr")
        .to_lowercase()
        .as_str()
    {
        "plr" => DdmlModel::Plr,
        "interactive" | "irm" | "ate" | "atet" => DdmlModel::Interactive,
        "pliv" => DdmlModel::Pliv,
        "interactive_iv" | "late" => DdmlModel::InteractiveIv,
        other => {
            return Err(PdslassoError::InvalidInput(format!(
                "unknown ddml model '{other}'"
            )));
        }
    };

    let estimand = match payload
        .get("estimand")
        .and_then(JsonValue::as_str)
        .unwrap_or("ate")
        .to_lowercase()
        .as_str()
    {
        "ate" => InteractiveEstimand::Ate,
        "atet" | "att" => InteractiveEstimand::Atet,
        other => {
            return Err(PdslassoError::InvalidInput(format!(
                "unknown ddml estimand '{other}'"
            )));
        }
    };

    let learners = if let Some(lval) = payload.get("learners").and_then(JsonValue::as_array) {
        let mut ls = Vec::with_capacity(lval.len());
        for item in lval {
            let name = item.as_str().ok_or_else(|| {
                PdslassoError::ParseError("learners entries must be strings".to_string())
            })?;
            ls.push(parse_learner(name)?);
        }
        ls
    } else {
        DdmlConfig::default().learners
    };

    let stacking = match payload
        .get("stacking")
        .and_then(JsonValue::as_str)
        .unwrap_or("nnls_simplex")
        .to_lowercase()
        .as_str()
    {
        "nnls" => StackingMethod::Nnls,
        "nnls_simplex" | "nnls1" => StackingMethod::NnlsSimplex,
        "ols" => StackingMethod::Ols,
        "single_best" | "best" => StackingMethod::SingleBest,
        "average" | "mean" => StackingMethod::Average,
        other => {
            return Err(PdslassoError::InvalidInput(format!(
                "unknown stacking method '{other}'"
            )));
        }
    };

    let vce = match opts
        .vce
        .as_deref()
        .or_else(|| payload.get("vce").and_then(JsonValue::as_str))
    {
        Some(v) => parse_vce(Some(v), opts.hac_lags)?,
        None => {
            if clusters.is_some() {
                VceType::Cluster
            } else {
                VceType::Hc1
            }
        }
    };

    let cfg = DdmlConfig {
        model,
        interactive_estimand: estimand,
        learners,
        stacking,
        n_folds: opts
            .folds
            .or_else(|| payload.get("n_folds").and_then(JsonValue::as_usize))
            .unwrap_or(5),
        n_splits: opts
            .splits
            .or_else(|| payload.get("n_splits").and_then(JsonValue::as_usize))
            .unwrap_or(1),
        vce,
        propensity_trim: payload
            .get("propensity_trim")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.01),
        seed: payload
            .get("seed")
            .and_then(JsonValue::as_usize)
            .map_or(42, |v| v as u64),
        threads: opts
            .threads
            .or_else(|| payload.get("threads").and_then(JsonValue::as_usize)),
    };

    let res = fit_ddml(
        &y,
        &d_cols,
        &x_cols,
        z_cols.as_deref(),
        clusters.as_deref(),
        &cfg,
    )?;

    let mut out = BTreeMap::new();
    out.insert("coef".to_string(), f64_slice_to_json(&res.coef));
    out.insert("se".to_string(), f64_slice_to_json(&res.se));
    out.insert("t_stat".to_string(), f64_slice_to_json(&res.t_stat));
    out.insert("p_value".to_string(), f64_slice_to_json(&res.p_value));
    out.insert("ci_low".to_string(), f64_slice_to_json(&res.ci_low));
    out.insert("ci_high".to_string(), f64_slice_to_json(&res.ci_high));
    out.insert(
        "threads_used".to_string(),
        JsonValue::Number(res.threads_used as f64),
    );
    out.insert(
        "learner_labels".to_string(),
        JsonValue::Array(
            res.learner_labels
                .iter()
                .map(|s| JsonValue::String(s.clone()))
                .collect(),
        ),
    );
    let nuis_json: Vec<JsonValue> = res
        .nuisance_summary
        .iter()
        .map(|nd| {
            let mut m = BTreeMap::new();
            m.insert("name".to_string(), JsonValue::String(nd.name.clone()));
            m.insert("weights".to_string(), f64_slice_to_json(&nd.weights));
            m.insert(
                "learner_mses".to_string(),
                f64_slice_to_json(&nd.learner_mses),
            );
            m.insert("stacked_mse".to_string(), JsonValue::Number(nd.stacked_mse));
            JsonValue::Object(m)
        })
        .collect();
    out.insert("nuisance_summary".to_string(), JsonValue::Array(nuis_json));
    Ok(JsonValue::Object(out))
}

fn parse_learner(name: &str) -> Result<LearnerKind> {
    match name.to_lowercase().as_str() {
        "ols" => Ok(LearnerKind::Ols),
        "ridge" => Ok(LearnerKind::Ridge { lambda: None }),
        "lasso" => Ok(LearnerKind::Lasso { n_folds: 5 }),
        "enet" | "elastic_net" => Ok(LearnerKind::ElasticNet {
            alpha: 0.5,
            n_folds: 5,
        }),
        "rlasso" => Ok(LearnerKind::Rlasso),
        "rf" | "random_forest" => Ok(LearnerKind::RandomForest {
            n_trees: 25,
            max_depth: 5,
            min_samples_leaf: 5,
        }),
        "gbt" | "boosted_trees" => Ok(LearnerKind::GradientBoostedTrees {
            n_trees: 30,
            learning_rate: 0.1,
            max_depth: 3,
        }),
        other => Err(PdslassoError::InvalidInput(format!(
            "unknown ddml learner '{other}'"
        ))),
    }
}

fn inherit_xy<'a>(sub: &'a JsonValue, base: Option<&'a JsonValue>) -> JsonValue {
    let Some(base_obj) = base.and_then(JsonValue::as_object) else {
        return sub.clone();
    };
    let Some(sub_obj) = sub.as_object() else {
        return sub.clone();
    };
    if sub_obj.contains_key("y") && (sub_obj.contains_key("x_cols") || sub_obj.contains_key("x")) {
        return sub.clone();
    }
    let mut merged = sub_obj.clone();
    if !merged.contains_key("y") {
        if let Some(yv) = base_obj.get("y") {
            merged.insert("y".to_string(), yv.clone());
        }
    }
    if !merged.contains_key("x_cols") && !merged.contains_key("x") {
        if let Some(xv) = base_obj.get("x_cols").or_else(|| base_obj.get("x")) {
            merged.insert("x_cols".to_string(), xv.clone());
        }
    }
    JsonValue::Object(merged)
}

fn run_suite(payload: &JsonValue, opts: &CliOpts) -> Result<JsonValue> {
    let mut out = BTreeMap::new();
    let lasso2_p = payload.get("lasso2");
    if let Some(p) = lasso2_p {
        out.insert("lasso2".to_string(), run_lasso2(p, opts)?);
    }
    if let Some(p) = payload.get("elastic_net") {
        let merged = inherit_xy(p, lasso2_p);
        out.insert("elastic_net".to_string(), run_lasso2(&merged, opts)?);
    }
    if let Some(p) = payload.get("rlasso") {
        let merged = inherit_xy(p, lasso2_p);
        out.insert("rlasso".to_string(), run_rlasso(&merged, opts)?);
    }
    if let Some(p) = payload.get("dsregress") {
        out.insert(
            "dsregress".to_string(),
            run_pds(p, opts, PdsMethod::DoubleSelection)?,
        );
    }
    if let Some(p) = payload.get("dslogit") {
        out.insert(
            "dslogit".to_string(),
            run_ds_glm(p, opts, DsGlmFamily::Logit)?,
        );
    }
    if let Some(p) = payload.get("dspois") {
        out.insert(
            "dspois".to_string(),
            run_ds_glm(p, opts, DsGlmFamily::Poisson)?,
        );
    }
    if let Some(p) = payload.get("ivlasso") {
        out.insert(
            "ivlasso".to_string(),
            run_ivlasso(p, opts, IvLassoMethod::PostDoubleSelection)?,
        );
    }
    if let Some(p) = payload.get("ddml") {
        out.insert("ddml".to_string(), run_ddml(p, opts)?);
    }
    Ok(JsonValue::Object(out))
}

fn help_text() -> String {
    [
        "pdslasso - Sparse high-dimensional regularized inference & DML CLI",
        "",
        "USAGE:",
        "  pdslasso <SUBCOMMAND> [--input <path.json|path.csv>] [OPTIONS]",
        "",
        "SUBCOMMANDS:",
        "  lasso2        Lasso, Elastic Net, Ridge, Adaptive, and Square-Root Lasso",
        "  rlasso        Belloni-Chernozhukov-Hansen (2012, 2014) rigorous plugin Lasso",
        "  dsregress     Post-double-selection OLS (alias: pdslasso)",
        "  poregress     Partialling-out OLS",
        "  xporegress    Cross-fitted partialling-out OLS",
        "  dslogit       Post-double-selection binary Logit",
        "  dspois        Post-double-selection Poisson",
        "  ivlasso       Sparse optimal-instrument IV + CHS sup-score & AR inference",
        "  poivregress   Partialling-out high-dimensional IV",
        "  xpoivregress  Cross-fitted partialling-out high-dimensional IV",
        "  ddml          Multi-learner cross-fitted DML stacking (PLR, IRM, PLIV, LATE)",
        "  suite         Run multi-estimator JSON suite",
        "",
        "OPTIONS:",
        "  -i, --input <PATH>    Input JSON or CSV file (defaults to stdin)",
        "      --y <COL>         Outcome column name (CSV)",
        "      --d <C1,C2,...>   Treatment column names (CSV)",
        "      --x <C1,C2,...>   Control column names (CSV; defaults to remaining numeric cols)",
        "      --z <C1,C2,...>   Instrument column names (CSV)",
        "      --controls <...>  Unpenalized always-included control columns (CSV)",
        "      --fe <F1,F2,...>  Fixed-effect ID columns to absorb (CSV)",
        "      --cluster <COL>   Cluster ID column (CSV)",
        "      --vce <TYPE>      ols | hc0 | hc1 | hc2 | hc3 | cluster | crv2 | crv3 | hac | wild",
        "      --hac-lags <L>    Newey-West lag truncation for --vce hac",
        "      --poly <DEG>      Auto-expand CSV controls into poly+spline+interaction basis",
        "      --method <M>      Estimator / model / learner variant",
        "      --lambda <VAL>    Explicit regularization parameter for lasso2",
        "      --alpha <VAL>     Elastic Net L1 ratio in [0, 1]",
        "      --folds <K>       Cross-validation / cross-fitting folds",
        "      --splits <S>      Number of splits for ddml median aggregation",
        "      --threads <T>     Worker threads for cross-fitting (1 = single-threaded)",
        "      --pretty          Pretty-print JSON output",
    ]
    .join("\n")
}
