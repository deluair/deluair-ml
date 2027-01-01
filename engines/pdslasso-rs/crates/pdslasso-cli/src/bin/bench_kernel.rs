//! In-process real-data kernel benchmark & parity driver for `pdslasso-core`.
//!
//! Loads real empirical CSV datasets (`data/sipp1991_401k.csv`, `data/nlsw88.csv`, `data/mroz.csv`)
//! once into memory, optionally exports the exact `p = 128` SIPP design matrix (and optional
//! `n = 198,300` 20x real-microdata stress dataset) so C, R, Python, and StataNow 19.5 SE
//! execute on bit-identical matrices, and times pure in-process kernel runs (zero CLI spawn
//! or JSON serialization overhead inside kernel timers).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use pdslasso_core::json::{f64_slice_to_json, usize_slice_to_json, JsonValue};
use pdslasso_core::linalg::{ols_fit, ols_vcov, SplitMix64};
use pdslasso_core::{
    expand_basis, fit_ddml, fit_ds_glm, fit_iv_lasso, fit_lasso, fit_pds_ols, fit_rlasso,
    BasisConfig, CsvTable, DdmlConfig, DdmlModel, DsGlmConfig, DsGlmFamily, InteractiveEstimand,
    IvLassoConfig, IvLassoMethod, LassoConfig, LassoMethod, LearnerKind, PdsConfig, PdsMethod,
    PdslassoError, Result, RlassoConfig, StackingMethod, VceType,
};

fn main() -> ExitCode {
    match run() {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("bench_kernel error: {err}");
            ExitCode::from(2)
        }
    }
}

struct Args {
    data_dir: PathBuf,
    export_dir: Option<PathBuf>,
    runs: usize,
    scale_mult: usize,
    threads: Option<usize>,
    skip_stress: bool,
    skip_ddml: bool,
}

fn parse_args() -> Result<Args> {
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut args = Args {
        data_dir: PathBuf::from("data"),
        export_dir: None,
        runs: 9,
        scale_mult: 20,
        threads: None,
        skip_stress: false,
        skip_ddml: false,
    };
    let mut i = 0usize;
    while i < argv.len() {
        match argv[i].as_str() {
            "--data-dir" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| {
                    PdslassoError::InvalidInput("--data-dir requires value".to_string())
                })?;
                args.data_dir = PathBuf::from(v);
            }
            "--export-dir" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| {
                    PdslassoError::InvalidInput("--export-dir requires value".to_string())
                })?;
                args.export_dir = Some(PathBuf::from(v));
            }
            "--runs" => {
                i += 1;
                let v = argv
                    .get(i)
                    .ok_or_else(|| {
                        PdslassoError::InvalidInput("--runs requires value".to_string())
                    })?
                    .parse::<usize>()
                    .map_err(|_| PdslassoError::InvalidInput("--runs must be usize".to_string()))?;
                args.runs = v.max(1);
            }
            "--scale-mult" => {
                i += 1;
                let v = argv
                    .get(i)
                    .ok_or_else(|| {
                        PdslassoError::InvalidInput("--scale-mult requires value".to_string())
                    })?
                    .parse::<usize>()
                    .map_err(|_| {
                        PdslassoError::InvalidInput("--scale-mult must be usize".to_string())
                    })?;
                args.scale_mult = v.max(1);
            }
            "--threads" => {
                i += 1;
                let v = argv
                    .get(i)
                    .ok_or_else(|| {
                        PdslassoError::InvalidInput("--threads requires value".to_string())
                    })?
                    .parse::<usize>()
                    .map_err(|_| {
                        PdslassoError::InvalidInput("--threads must be usize".to_string())
                    })?;
                args.threads = Some(v.max(1));
            }
            "--skip-stress" => args.skip_stress = true,
            "--skip-ddml" => args.skip_ddml = true,
            other => {
                return Err(PdslassoError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )));
            }
        }
        i += 1;
    }
    Ok(args)
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let m = samples.len();
    if m == 0 {
        0.0
    } else if m % 2 == 1 {
        samples[m / 2]
    } else {
        0.5 * (samples[m / 2 - 1] + samples[m / 2])
    }
}

fn bench_fn<T, F: FnMut() -> Result<T>>(runs: usize, mut f: F) -> Result<(f64, f64, T)> {
    // Warmup
    let mut last = f()?;
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        last = f()?;
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let med = median_ms(&mut times);
    let min_t = times.first().copied().unwrap_or(med);
    Ok((med, min_t, last))
}

/// Writes binary float64 matrix for fast zero-overhead C loading AND CSV for R/Python/Stata.
#[allow(clippy::too_many_arguments)]
fn export_matrix_files(
    dir: &std::path::Path,
    prefix: &str,
    y_tfa: &[f64],
    d_e401: &[f64],
    d_p401: &[f64],
    y_pira: &[f64],
    y_fsize: &[f64],
    x_cols: &[Vec<f64>],
    write_csv: bool,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let n = y_tfa.len();
    let p = x_cols.len();

    // 1. Binary format for C: [u64 n, u64 p, f64 y[n], f64 d[n], f64 x_col_major[p*n]]
    let bin_path = dir.join(format!("{prefix}.bin"));
    {
        let mut w = BufWriter::new(File::create(&bin_path)?);
        w.write_all(&(n as u64).to_le_bytes())?;
        w.write_all(&(p as u64).to_le_bytes())?;
        for &v in y_tfa {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in d_e401 {
            w.write_all(&v.to_le_bytes())?;
        }
        for col in x_cols {
            for &v in col {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.flush()?;
    }

    // 2. CSV format for R / Python / Stata
    if write_csv {
        let csv_path = dir.join(format!("{prefix}.csv"));
        let mut w = BufWriter::new(File::create(&csv_path)?);
        write!(w, "net_tfa,e401,p401,pira,fsize")?;
        for j in 0..p {
            write!(w, ",x{}", j + 1)?;
        }
        writeln!(w)?;
        for i in 0..n {
            write!(
                w,
                "{:.12},{:.12},{:.12},{:.12},{:.12}",
                y_tfa[i], d_e401[i], d_p401[i], y_pira[i], y_fsize[i]
            )?;
            for col in x_cols {
                write!(w, ",{:.12}", col[i])?;
            }
            writeln!(w)?;
        }
        w.flush()?;
    }
    Ok(())
}

/// Builds a deterministic large-scale real-data stress dataset (`n_base * mult` rows, `p` cols)
/// from the real SIPP 1991 401(k) observations by replicating strata with tiny orthogonal
/// continuous jitter (`1e-3 * sd`) so every engine solves a genuine `n = 198,300 x 128` problem.
fn build_stress_dataset(
    y: &[f64],
    d: &[f64],
    x_cols: &[Vec<f64>],
    mult: usize,
) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let n0 = y.len();
    let p = x_cols.len();
    let n = n0 * mult;
    let mut y_big = Vec::with_capacity(n);
    let mut d_big = Vec::with_capacity(n);
    let mut rng = SplitMix64::new(2026_1231);

    for m in 0..mult {
        for i in 0..n0 {
            let eps_y = if m == 0 {
                0.0
            } else {
                25.0 * rng.next_standard_normal()
            };
            y_big.push(y[i] + eps_y);
            d_big.push(d[i]);
        }
    }

    let mut x_big: Vec<Vec<f64>> = Vec::with_capacity(p);
    for (j, col) in x_cols.iter().enumerate() {
        let mut c = Vec::with_capacity(n);
        let mut crng = SplitMix64::new(9001u64.wrapping_add((j as u64) * 7919));
        for m in 0..mult {
            for &v in col {
                let eps = if m == 0 {
                    0.0
                } else {
                    1e-3 * crng.next_standard_normal()
                };
                c.push(v + eps);
            }
        }
        x_big.push(c);
    }
    (y_big, d_big, x_big)
}

fn run() -> Result<String> {
    let args = parse_args()?;
    let wall_t0 = Instant::now();

    // -----------------------------------------------------------------------
    // 1. Load real SIPP 1991 401(k) dataset & build p=128 BCH dictionary
    // -----------------------------------------------------------------------
    let sipp_raw = fs::read_to_string(args.data_dir.join("sipp1991_401k.csv"))?;
    let sipp = CsvTable::parse(&sipp_raw)?;
    let n_sipp = sipp.nrows;
    let y_tfa = sipp.f64_column("net_tfa")?;
    let d_e401 = sipp.f64_column("e401")?;
    let d_p401 = sipp.f64_column("p401")?;
    let y_pira = sipp.f64_column("pira")?;
    let y_fsize = sipp.f64_column("fsize")?;

    let raw_names: Vec<String> = [
        "age", "inc", "fsize", "educ", "db", "marr", "twoearn", "hown",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    let raw_cols: Vec<Vec<f64>> = raw_names
        .iter()
        .map(|nm| sipp.f64_column(nm))
        .collect::<Result<Vec<_>>>()?;

    let basis = expand_basis(
        &raw_cols,
        &raw_names,
        &BasisConfig {
            poly_degree: 4,
            n_spline_knots: 8,
            include_interactions: true,
            include_quad_interactions: true,
            max_features: Some(128),
            min_sd: 1e-10,
        },
    )?;
    let x_sipp = basis.cols;
    let p_sipp = x_sipp.len();

    // For dspois(fsize ~ e401 | X), exclude fsize from controls (7 remaining baseline covariates -> p=64)
    let fsize_ctrl_names: Vec<String> = ["age", "inc", "educ", "db", "marr", "twoearn", "hown"]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let fsize_raw_cols: Vec<Vec<f64>> = fsize_ctrl_names
        .iter()
        .map(|nm| sipp.f64_column(nm))
        .collect::<Result<Vec<_>>>()?;
    let basis_pois = expand_basis(
        &fsize_raw_cols,
        &fsize_ctrl_names,
        &BasisConfig {
            poly_degree: 3,
            n_spline_knots: 4,
            include_interactions: true,
            include_quad_interactions: false,
            max_features: Some(48),
            min_sd: 1e-10,
        },
    )?;
    let x_pois = basis_pois.cols;

    if let Some(ref exp_dir) = args.export_dir {
        export_matrix_files(
            exp_dir, "sipp_128", &y_tfa, &d_e401, &d_p401, &y_pira, &y_fsize, &x_sipp, true,
        )?;
        export_matrix_files(
            exp_dir,
            "sipp_pois_48",
            &y_fsize,
            &d_e401,
            &d_p401,
            &y_pira,
            &y_fsize,
            &x_pois,
            true,
        )?;
    }

    // Standardize y_tfa (in $10,000 units) for well-scaled Lasso / ElasticNet parity checks
    let y_tfa_10k: Vec<f64> = y_tfa.iter().map(|&v| v / 10_000.0).collect();

    // -----------------------------------------------------------------------
    // 2. Benchmark Canonical SIPP 1991 401(k) kernels (n=9,915, p=128)
    // -----------------------------------------------------------------------
    let lasso_cfg = LassoConfig {
        method: LassoMethod::ElasticNet { alpha: 1.0 },
        intercept: true,
        standardize: false,
        tol: 1e-12,
        max_iter: 20_000,
        use_screening: true,
        penalty_loadings: None,
        post_ols: false,
    };
    let (lasso_med_ms, lasso_min_ms, lasso_fit) = bench_fn(args.runs, || {
        fit_lasso(&x_sipp, &y_tfa_10k, 0.15, None, &lasso_cfg)
    })?;

    let enet_cfg = LassoConfig {
        method: LassoMethod::ElasticNet { alpha: 0.5 },
        intercept: true,
        standardize: false,
        tol: 1e-12,
        max_iter: 20_000,
        use_screening: true,
        penalty_loadings: None,
        post_ols: false,
    };
    let (enet_med_ms, enet_min_ms, enet_fit) = bench_fn(args.runs, || {
        fit_lasso(&x_sipp, &y_tfa_10k, 0.20, None, &enet_cfg)
    })?;

    let rlasso_cfg = RlassoConfig::default();
    let (rlasso_med_ms, rlasso_min_ms, rlasso_res) = bench_fn(args.runs, || {
        fit_rlasso(&x_sipp, &y_tfa, None, None, None, None, &rlasso_cfg)
    })?;

    let pds_cfg = PdsConfig {
        method: PdsMethod::DoubleSelection,
        vce: VceType::Hc1,
        threads: args.threads,
        ..PdsConfig::default()
    };
    let (ds_med_ms, ds_min_ms, ds_res) = bench_fn(args.runs, || {
        fit_pds_ols(
            &y_tfa,
            std::slice::from_ref(&d_e401),
            &x_sipp,
            None,
            None,
            None,
            None,
            &pds_cfg,
        )
    })?;

    let po_cfg = PdsConfig {
        method: PdsMethod::PartiallingOut,
        vce: VceType::Hc1,
        threads: args.threads,
        ..PdsConfig::default()
    };
    let (po_med_ms, po_min_ms, po_res) = bench_fn(args.runs, || {
        fit_pds_ols(
            &y_tfa,
            std::slice::from_ref(&d_e401),
            &x_sipp,
            None,
            None,
            None,
            None,
            &po_cfg,
        )
    })?;

    let xpo_cfg = PdsConfig {
        method: PdsMethod::CrossFitPartiallingOut,
        n_folds: 5,
        vce: VceType::Hc1,
        threads: args.threads,
        ..PdsConfig::default()
    };
    let (xpo_med_ms, xpo_min_ms, xpo_res) = bench_fn(args.runs, || {
        fit_pds_ols(
            &y_tfa,
            std::slice::from_ref(&d_e401),
            &x_sipp,
            None,
            None,
            None,
            None,
            &xpo_cfg,
        )
    })?;

    let iv_cfg = IvLassoConfig {
        method: IvLassoMethod::PartiallingOut,
        vce: VceType::Hc1,
        compute_chs_sup_score: true,
        chs_bootstrap_reps: 200,
        threads: args.threads,
        ..IvLassoConfig::default()
    };
    let (iv_med_ms, iv_min_ms, iv_res) = bench_fn(args.runs, || {
        fit_iv_lasso(
            &y_tfa,
            std::slice::from_ref(&d_p401),
            std::slice::from_ref(&d_e401),
            &x_sipp,
            None,
            None,
            None,
            None,
            &iv_cfg,
        )
    })?;

    let glm_cfg = DsGlmConfig {
        vce: VceType::Hc1,
        ..DsGlmConfig::default()
    };
    let (logit_med_ms, _, logit_res) = bench_fn(3.min(args.runs), || {
        fit_ds_glm(
            &y_pira,
            std::slice::from_ref(&d_e401),
            &x_sipp,
            DsGlmFamily::Logit,
            None,
            None,
            &glm_cfg,
        )
    })?;
    let (pois_med_ms, _, pois_res) = bench_fn(3.min(args.runs), || {
        fit_ds_glm(
            &y_fsize,
            std::slice::from_ref(&d_e401),
            &x_pois,
            DsGlmFamily::Poisson,
            None,
            None,
            &glm_cfg,
        )
    })?;

    // DDML multi-learner stacking on SIPP 401(k) (raw 8 covariates + squares/interactions: p=24)
    let x_ddml = x_sipp[..24.min(p_sipp)].to_vec();
    let ddml_learners = vec![
        LearnerKind::Ols,
        LearnerKind::Ridge { lambda: None },
        LearnerKind::Lasso { n_folds: 5 },
        LearnerKind::Rlasso,
        LearnerKind::RandomForest {
            n_trees: 25,
            max_depth: 5,
            min_samples_leaf: 5,
        },
    ];
    let (
        ddml_plr_mt_ms,
        ddml_plr_1t_ms,
        ddml_plr_res,
        ddml_plr_1t_res,
        ddml_ate_res,
        ddml_late_res,
    ) = if args.skip_ddml {
        (0.0, 0.0, None, None, None, None)
    } else {
        let cfg_mt = DdmlConfig {
            model: DdmlModel::Plr,
            learners: ddml_learners.clone(),
            stacking: StackingMethod::NnlsSimplex,
            n_folds: 5,
            n_splits: 1,
            vce: VceType::Hc1,
            seed: 42,
            threads: args.threads,
            ..DdmlConfig::default()
        };
        let cfg_1t = DdmlConfig {
            threads: Some(1),
            ..cfg_mt.clone()
        };
        let (mt_ms, _, mt_res) = bench_fn(3.min(args.runs), || {
            fit_ddml(
                &y_tfa,
                std::slice::from_ref(&d_e401),
                &x_ddml,
                None,
                None,
                &cfg_mt,
            )
        })?;
        let (t1_ms, _, t1_res) = bench_fn(3.min(args.runs), || {
            fit_ddml(
                &y_tfa,
                std::slice::from_ref(&d_e401),
                &x_ddml,
                None,
                None,
                &cfg_1t,
            )
        })?;
        let ate_res = fit_ddml(
            &y_tfa,
            std::slice::from_ref(&d_e401),
            &x_ddml,
            None,
            None,
            &DdmlConfig {
                model: DdmlModel::Interactive,
                interactive_estimand: InteractiveEstimand::Ate,
                ..cfg_mt.clone()
            },
        )?;
        let late_res = fit_ddml(
            &y_tfa,
            std::slice::from_ref(&d_p401),
            &x_ddml,
            Some(std::slice::from_ref(&d_e401)),
            None,
            &DdmlConfig {
                model: DdmlModel::InteractiveIv,
                ..cfg_mt.clone()
            },
        )?;
        (
            mt_ms,
            t1_ms,
            Some(mt_res),
            Some(t1_res),
            Some(ate_res),
            Some(late_res),
        )
    };

    // -----------------------------------------------------------------------
    // 3. Real Missing-Value Datasets: NLSW 1988 (VCE suite) & Mroz 1987 (IV)
    // -----------------------------------------------------------------------
    let nlsw_raw = fs::read_to_string(args.data_dir.join("nlsw88.csv"))?;
    let nlsw = CsvTable::parse(&nlsw_raw)?;
    let nlsw_cc = nlsw.extract_complete_cases(
        &[
            "wage", "union", "age", "grade", "ttl_exp", "tenure", "south",
        ],
        &["industry"],
    )?;
    let nlsw_y = &nlsw_cc.numeric["wage"];
    let nlsw_x = vec![
        nlsw_cc.numeric["union"].clone(),
        nlsw_cc.numeric["age"].clone(),
        nlsw_cc.numeric["grade"].clone(),
        nlsw_cc.numeric["ttl_exp"].clone(),
        nlsw_cc.numeric["tenure"].clone(),
        nlsw_cc.numeric["south"].clone(),
    ];
    let nlsw_cl = &nlsw_cc.ids["industry"];
    let nlsw_ols = ols_fit(&nlsw_x, nlsw_y, None, true, true)?;
    let union_pos = nlsw_ols
        .kept_cols
        .iter()
        .position(|&c| c == 0)
        .ok_or_else(|| PdslassoError::SingularMatrix("union dropped".to_string()))?
        + 1;
    let se_for = |vce: VceType| -> Result<f64> {
        let vc = ols_vcov(&nlsw_ols, &nlsw_x, true, vce, Some(nlsw_cl))?;
        Ok(vc[union_pos * nlsw_ols.rank + union_pos].max(0.0).sqrt())
    };
    let mut nlsw_vce_map = BTreeMap::new();
    nlsw_vce_map.insert(
        "n_total".to_string(),
        JsonValue::Number(nlsw_cc.n_total as f64),
    );
    nlsw_vce_map.insert(
        "n_kept".to_string(),
        JsonValue::Number(nlsw_cc.n_kept as f64),
    );
    nlsw_vce_map.insert(
        "n_dropped".to_string(),
        JsonValue::Number(nlsw_cc.n_dropped as f64),
    );
    nlsw_vce_map.insert(
        "union_coef".to_string(),
        JsonValue::Number(nlsw_ols.coef[0]),
    );
    nlsw_vce_map.insert(
        "se_hc0".to_string(),
        JsonValue::Number(se_for(VceType::Hc0)?),
    );
    nlsw_vce_map.insert(
        "se_hc1".to_string(),
        JsonValue::Number(se_for(VceType::Hc1)?),
    );
    nlsw_vce_map.insert(
        "se_hc2".to_string(),
        JsonValue::Number(se_for(VceType::Hc2)?),
    );
    nlsw_vce_map.insert(
        "se_hc3".to_string(),
        JsonValue::Number(se_for(VceType::Hc3)?),
    );
    nlsw_vce_map.insert(
        "se_crv1".to_string(),
        JsonValue::Number(se_for(VceType::Cluster)?),
    );
    nlsw_vce_map.insert(
        "se_crv2".to_string(),
        JsonValue::Number(se_for(VceType::Crv2)?),
    );
    nlsw_vce_map.insert(
        "se_crv3".to_string(),
        JsonValue::Number(se_for(VceType::Crv3)?),
    );
    nlsw_vce_map.insert(
        "se_hac4".to_string(),
        JsonValue::Number(se_for(VceType::Hac { lags: Some(4) })?),
    );

    let mroz_raw = fs::read_to_string(args.data_dir.join("mroz.csv"))?;
    let mroz = CsvTable::parse(&mroz_raw)?;
    let mroz_cc = mroz.extract_complete_cases(
        &[
            "lwage", "educ", "motheduc", "fatheduc", "huseduc", "exper", "expersq", "age",
            "kidslt6", "kidsge6", "nwifeinc", "unem", "city",
        ],
        &[],
    )?;
    let mroz_iv = fit_iv_lasso(
        &mroz_cc.numeric["lwage"],
        &[mroz_cc.numeric["educ"].clone()],
        &[
            mroz_cc.numeric["motheduc"].clone(),
            mroz_cc.numeric["fatheduc"].clone(),
            mroz_cc.numeric["huseduc"].clone(),
        ],
        &[
            mroz_cc.numeric["exper"].clone(),
            mroz_cc.numeric["expersq"].clone(),
            mroz_cc.numeric["age"].clone(),
            mroz_cc.numeric["kidslt6"].clone(),
            mroz_cc.numeric["kidsge6"].clone(),
            mroz_cc.numeric["nwifeinc"].clone(),
            mroz_cc.numeric["unem"].clone(),
            mroz_cc.numeric["city"].clone(),
        ],
        None,
        None,
        None,
        None,
        &IvLassoConfig {
            method: IvLassoMethod::PostDoubleSelection,
            chs_bootstrap_reps: 300,
            ..IvLassoConfig::default()
        },
    )?;

    // -----------------------------------------------------------------------
    // 4. Large-Scale Real-Data Stress Workload (n = 198,300 x p = 128)
    // -----------------------------------------------------------------------
    let mut stress_map = BTreeMap::new();
    if !args.skip_stress {
        let (y_big, d_big, x_big) = build_stress_dataset(&y_tfa, &d_e401, &x_sipp, args.scale_mult);
        let n_big = y_big.len();
        let y_big_10k: Vec<f64> = y_big.iter().map(|&v| v / 10_000.0).collect();

        if let Some(ref exp_dir) = args.export_dir {
            let zeros = vec![0.0; n_big];
            export_matrix_files(
                exp_dir,
                "sipp_stress_198k",
                &y_big,
                &d_big,
                &zeros,
                &zeros,
                &zeros,
                &x_big,
                false,
            )?;
        }

        let (big_lasso_med, big_lasso_min, big_lasso_fit) = bench_fn(args.runs, || {
            fit_lasso(&x_big, &y_big_10k, 0.15, None, &lasso_cfg)
        })?;
        let (big_ds_mt_med, big_ds_mt_min, big_ds_res) = bench_fn(args.runs, || {
            fit_pds_ols(
                &y_big,
                std::slice::from_ref(&d_big),
                &x_big,
                None,
                None,
                None,
                None,
                &PdsConfig {
                    method: PdsMethod::DoubleSelection,
                    vce: VceType::Hc1,
                    threads: args.threads,
                    ..PdsConfig::default()
                },
            )
        })?;
        let (big_ds_1t_med, big_ds_1t_min, _) = bench_fn(args.runs, || {
            fit_pds_ols(
                &y_big,
                std::slice::from_ref(&d_big),
                &x_big,
                None,
                None,
                None,
                None,
                &PdsConfig {
                    method: PdsMethod::DoubleSelection,
                    vce: VceType::Hc1,
                    threads: Some(1),
                    ..PdsConfig::default()
                },
            )
        })?;

        stress_map.insert("n_obs".to_string(), JsonValue::Number(n_big as f64));
        stress_map.insert("p_controls".to_string(), JsonValue::Number(p_sipp as f64));
        stress_map.insert(
            "lasso_median_ms".to_string(),
            JsonValue::Number(big_lasso_med),
        );
        stress_map.insert("lasso_min_ms".to_string(), JsonValue::Number(big_lasso_min));
        stress_map.insert(
            "lasso_kkt".to_string(),
            JsonValue::Number(big_lasso_fit.kkt_violation),
        );
        stress_map.insert(
            "lasso_intercept".to_string(),
            JsonValue::Number(big_lasso_fit.intercept),
        );
        stress_map.insert(
            "lasso_coef".to_string(),
            f64_slice_to_json(&big_lasso_fit.coef),
        );
        stress_map.insert(
            "dsregress_mt_median_ms".to_string(),
            JsonValue::Number(big_ds_mt_med),
        );
        stress_map.insert(
            "dsregress_mt_min_ms".to_string(),
            JsonValue::Number(big_ds_mt_min),
        );
        stress_map.insert(
            "dsregress_1t_median_ms".to_string(),
            JsonValue::Number(big_ds_1t_med),
        );
        stress_map.insert(
            "dsregress_1t_min_ms".to_string(),
            JsonValue::Number(big_ds_1t_min),
        );
        stress_map.insert(
            "dsregress_coef".to_string(),
            JsonValue::Number(big_ds_res.coef[0]),
        );
        stress_map.insert(
            "dsregress_se".to_string(),
            JsonValue::Number(big_ds_res.se[0]),
        );
        stress_map.insert(
            "dsregress_selected_count".to_string(),
            JsonValue::Number(big_ds_res.selected_union.len() as f64),
        );
    }

    // -----------------------------------------------------------------------
    // 5. Assemble structured JSON report
    // -----------------------------------------------------------------------
    let mut root = BTreeMap::new();
    root.insert("n_sipp".to_string(), JsonValue::Number(n_sipp as f64));
    root.insert("p_sipp".to_string(), JsonValue::Number(p_sipp as f64));
    root.insert("runs".to_string(), JsonValue::Number(args.runs as f64));
    root.insert(
        "wall_total_ms".to_string(),
        JsonValue::Number(wall_t0.elapsed().as_secs_f64() * 1000.0),
    );

    let mut timings = BTreeMap::new();
    timings.insert(
        "lasso_median_ms".to_string(),
        JsonValue::Number(lasso_med_ms),
    );
    timings.insert("lasso_min_ms".to_string(), JsonValue::Number(lasso_min_ms));
    timings.insert("enet_median_ms".to_string(), JsonValue::Number(enet_med_ms));
    timings.insert("enet_min_ms".to_string(), JsonValue::Number(enet_min_ms));
    timings.insert(
        "rlasso_median_ms".to_string(),
        JsonValue::Number(rlasso_med_ms),
    );
    timings.insert(
        "rlasso_min_ms".to_string(),
        JsonValue::Number(rlasso_min_ms),
    );
    timings.insert(
        "dsregress_median_ms".to_string(),
        JsonValue::Number(ds_med_ms),
    );
    timings.insert("dsregress_min_ms".to_string(), JsonValue::Number(ds_min_ms));
    timings.insert(
        "poregress_median_ms".to_string(),
        JsonValue::Number(po_med_ms),
    );
    timings.insert("poregress_min_ms".to_string(), JsonValue::Number(po_min_ms));
    timings.insert(
        "xporegress_median_ms".to_string(),
        JsonValue::Number(xpo_med_ms),
    );
    timings.insert(
        "xporegress_min_ms".to_string(),
        JsonValue::Number(xpo_min_ms),
    );
    timings.insert(
        "poivregress_median_ms".to_string(),
        JsonValue::Number(iv_med_ms),
    );
    timings.insert(
        "poivregress_min_ms".to_string(),
        JsonValue::Number(iv_min_ms),
    );
    timings.insert(
        "dslogit_median_ms".to_string(),
        JsonValue::Number(logit_med_ms),
    );
    timings.insert(
        "dspois_median_ms".to_string(),
        JsonValue::Number(pois_med_ms),
    );
    timings.insert(
        "ddml_plr_mt_ms".to_string(),
        JsonValue::Number(ddml_plr_mt_ms),
    );
    timings.insert(
        "ddml_plr_1t_ms".to_string(),
        JsonValue::Number(ddml_plr_1t_ms),
    );
    root.insert("sipp_timings_ms".to_string(), JsonValue::Object(timings));

    let mut sipp_est = BTreeMap::new();
    sipp_est.insert(
        "lasso_intercept".to_string(),
        JsonValue::Number(lasso_fit.intercept),
    );
    sipp_est.insert("lasso_coef".to_string(), f64_slice_to_json(&lasso_fit.coef));
    sipp_est.insert(
        "lasso_kkt".to_string(),
        JsonValue::Number(lasso_fit.kkt_violation),
    );
    sipp_est.insert(
        "enet_intercept".to_string(),
        JsonValue::Number(enet_fit.intercept),
    );
    sipp_est.insert("enet_coef".to_string(), f64_slice_to_json(&enet_fit.coef));
    sipp_est.insert(
        "enet_kkt".to_string(),
        JsonValue::Number(enet_fit.kkt_violation),
    );
    sipp_est.insert(
        "rlasso_kkt".to_string(),
        JsonValue::Number(rlasso_res.kkt_violation),
    );
    sipp_est.insert(
        "rlasso_active".to_string(),
        usize_slice_to_json(&rlasso_res.active_set),
    );
    sipp_est.insert(
        "dsregress_coef".to_string(),
        JsonValue::Number(ds_res.coef[0]),
    );
    sipp_est.insert("dsregress_se".to_string(), JsonValue::Number(ds_res.se[0]));
    sipp_est.insert(
        "dsregress_p".to_string(),
        JsonValue::Number(ds_res.p_value[0]),
    );
    sipp_est.insert(
        "dsregress_selected".to_string(),
        usize_slice_to_json(&ds_res.selected_union),
    );
    sipp_est.insert(
        "poregress_coef".to_string(),
        JsonValue::Number(po_res.coef[0]),
    );
    sipp_est.insert("poregress_se".to_string(), JsonValue::Number(po_res.se[0]));
    sipp_est.insert(
        "xporegress_coef".to_string(),
        JsonValue::Number(xpo_res.coef[0]),
    );
    sipp_est.insert(
        "xporegress_se".to_string(),
        JsonValue::Number(xpo_res.se[0]),
    );
    sipp_est.insert(
        "poivregress_coef".to_string(),
        JsonValue::Number(iv_res.coef[0]),
    );
    sipp_est.insert(
        "poivregress_se".to_string(),
        JsonValue::Number(iv_res.se[0]),
    );
    sipp_est.insert(
        "poivregress_f".to_string(),
        JsonValue::Number(iv_res.first_stage_f[0]),
    );
    sipp_est.insert(
        "poivregress_ar_chi2".to_string(),
        JsonValue::Number(iv_res.weak_iv.ar_chi2),
    );
    sipp_est.insert(
        "dslogit_coef".to_string(),
        JsonValue::Number(logit_res.coef[0]),
    );
    sipp_est.insert(
        "dslogit_or".to_string(),
        JsonValue::Number(logit_res.exp_coef[0]),
    );
    sipp_est.insert("dslogit_se".to_string(), JsonValue::Number(logit_res.se[0]));
    sipp_est.insert(
        "dslogit_selected".to_string(),
        usize_slice_to_json(&logit_res.selected_union),
    );
    sipp_est.insert(
        "dspois_coef".to_string(),
        JsonValue::Number(pois_res.coef[0]),
    );
    sipp_est.insert(
        "dspois_irr".to_string(),
        JsonValue::Number(pois_res.exp_coef[0]),
    );
    sipp_est.insert("dspois_se".to_string(), JsonValue::Number(pois_res.se[0]));
    sipp_est.insert(
        "dspois_selected".to_string(),
        usize_slice_to_json(&pois_res.selected_union),
    );
    if let (Some(plr), Some(plr1), Some(ate), Some(late)) =
        (ddml_plr_res, ddml_plr_1t_res, ddml_ate_res, ddml_late_res)
    {
        sipp_est.insert("ddml_plr_coef".to_string(), JsonValue::Number(plr.coef[0]));
        sipp_est.insert("ddml_plr_se".to_string(), JsonValue::Number(plr.se[0]));
        sipp_est.insert(
            "ddml_plr_1t_coef".to_string(),
            JsonValue::Number(plr1.coef[0]),
        );
        sipp_est.insert("ddml_ate_coef".to_string(), JsonValue::Number(ate.coef[0]));
        sipp_est.insert("ddml_ate_se".to_string(), JsonValue::Number(ate.se[0]));
        sipp_est.insert(
            "ddml_late_coef".to_string(),
            JsonValue::Number(late.coef[0]),
        );
        sipp_est.insert("ddml_late_se".to_string(), JsonValue::Number(late.se[0]));
    }
    root.insert("sipp_estimates".to_string(), JsonValue::Object(sipp_est));
    root.insert("nlsw88_vce".to_string(), JsonValue::Object(nlsw_vce_map));

    let mut mroz_map = BTreeMap::new();
    mroz_map.insert(
        "n_total".to_string(),
        JsonValue::Number(mroz_cc.n_total as f64),
    );
    mroz_map.insert(
        "n_kept".to_string(),
        JsonValue::Number(mroz_cc.n_kept as f64),
    );
    mroz_map.insert(
        "n_dropped".to_string(),
        JsonValue::Number(mroz_cc.n_dropped as f64),
    );
    mroz_map.insert(
        "iv_educ_coef".to_string(),
        JsonValue::Number(mroz_iv.coef[0]),
    );
    mroz_map.insert("iv_educ_se".to_string(), JsonValue::Number(mroz_iv.se[0]));
    mroz_map.insert(
        "iv_first_stage_f".to_string(),
        JsonValue::Number(mroz_iv.first_stage_f[0]),
    );
    mroz_map.insert(
        "iv_ar_chi2".to_string(),
        JsonValue::Number(mroz_iv.weak_iv.ar_chi2),
    );
    mroz_map.insert(
        "iv_chs_sup".to_string(),
        JsonValue::Number(mroz_iv.weak_iv.chs_sup_score),
    );
    root.insert("mroz_iv".to_string(), JsonValue::Object(mroz_map));
    root.insert("stress".to_string(), JsonValue::Object(stress_map));

    Ok(JsonValue::Object(root).to_json_string(true))
}
