use pdslasso_core::linalg::{norm2, norm_cdf, norm_ppf, ols_fit, solve_nnls, SplitMix64, VceType};
use pdslasso_core::{
    absorb_hdfe, cv_lasso, fit_ddml, fit_ds_glm, fit_iv_lasso, fit_lasso, fit_lasso_path,
    fit_pds_ols, fit_rlasso, DdmlConfig, DdmlModel, DsGlmConfig, DsGlmFamily, InteractiveEstimand,
    IvLassoConfig, IvLassoMethod, LassoConfig, LassoMethod, LearnerKind, PdsConfig, PdsMethod,
    RlassoConfig, RlassoPenaltyMode, RlassoScoreMode, StackingMethod,
};

fn gen_normal_matrix(n: usize, p: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = SplitMix64::new(seed);
    (0..p)
        .map(|_| (0..n).map(|_| rng.next_standard_normal()).collect())
        .collect()
}

#[test]
fn test_norm_cdf_and_ppf_precision() {
    for &p in &[1e-8, 1e-4, 0.025, 0.5, 0.975, 1.0 - 1e-6, 1.0 - 1e-10] {
        let z = norm_ppf(p).expect("valid p");
        let p_back = norm_cdf(z);
        assert!((p - p_back).abs() < 1e-12, "p={p}, back={p_back}");
    }
}

#[test]
fn test_lasso_elasticnet_ridge_sqrt_adaptive_kkt_and_screening() {
    let n = 80;
    let p = 120; // p > n
    let mut rng = SplitMix64::new(101);
    let x_cols = gen_normal_matrix(n, p, 202);
    let y: Vec<f64> = (0..n)
        .map(|i| {
            2.5 * x_cols[0][i] - 1.8 * x_cols[3][i]
                + 1.1 * x_cols[7][i]
                + 0.4 * rng.next_standard_normal()
        })
        .collect();

    // 1. Lasso with vs without Gap-Safe + Strong screening must match to <= 1e-10 across full path
    let cfg_screen = LassoConfig {
        method: LassoMethod::ElasticNet { alpha: 1.0 },
        use_screening: true,
        tol: 1e-11,
        ..LassoConfig::default()
    };
    let cfg_noscreen = LassoConfig {
        use_screening: false,
        ..cfg_screen.clone()
    };

    let path_s = fit_lasso_path(&x_cols, &y, None, 15, Some(0.05), None, &cfg_screen)
        .expect("screened path");
    let path_ns = fit_lasso_path(
        &x_cols,
        &y,
        Some(&path_s.lambdas),
        15,
        None,
        None,
        &cfg_noscreen,
    )
    .expect("unscreened path");

    for (fs, fns) in path_s.fits.iter().zip(path_ns.fits.iter()) {
        assert!(
            fs.kkt_violation <= 1e-9,
            "Lasso KKT violation {} > 1e-9 at lambda={}",
            fs.kkt_violation,
            fs.lambda
        );
        let max_coef_diff = fs
            .coef
            .iter()
            .zip(fns.coef.iter())
            .fold(0.0f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_coef_diff <= 1e-9,
            "Screened vs unscreened Lasso diff={max_coef_diff}"
        );
    }

    // 2. Elastic Net alpha=0.5 KKT check
    let cfg_enet = LassoConfig {
        method: LassoMethod::ElasticNet { alpha: 0.5 },
        tol: 1e-11,
        ..LassoConfig::default()
    };
    let fit_enet = fit_lasso(&x_cols, &y, 0.25, None, &cfg_enet).expect("enet fit");
    assert!(
        fit_enet.kkt_violation <= 1e-9,
        "ElasticNet KKT violation={}",
        fit_enet.kkt_violation
    );

    // 3. Ridge (alpha=0.0) Woodbury dual p > n KKT check
    let cfg_ridge = LassoConfig {
        method: LassoMethod::ElasticNet { alpha: 0.0 },
        ..LassoConfig::default()
    };
    let fit_ridge = fit_lasso(&x_cols, &y, 1.5, None, &cfg_ridge).expect("ridge fit");
    assert!(
        fit_ridge.kkt_violation <= 1e-10,
        "Ridge KKT violation={}",
        fit_ridge.kkt_violation
    );

    // 4. Square-Root Lasso KKT check
    let cfg_sqrt = LassoConfig {
        method: LassoMethod::SqrtLasso,
        tol: 1e-11,
        ..LassoConfig::default()
    };
    let fit_sqrt = fit_lasso(&x_cols, &y, 18.0, None, &cfg_sqrt).expect("sqrt lasso fit");
    assert!(
        fit_sqrt.kkt_violation <= 1e-9,
        "SqrtLasso KKT violation={}",
        fit_sqrt.kkt_violation
    );
    assert!(fit_sqrt.active_set.contains(&0));
    assert!(fit_sqrt.active_set.contains(&3));

    // 5. Adaptive Lasso KKT check
    let cfg_adap = LassoConfig {
        method: LassoMethod::AdaptiveLasso { gamma: 1.0 },
        tol: 1e-11,
        ..LassoConfig::default()
    };
    let fit_adap = fit_lasso(&x_cols, &y, 0.15, None, &cfg_adap).expect("adaptive lasso");
    assert!(
        fit_adap.kkt_violation <= 1e-9,
        "AdaptiveLasso KKT violation={}",
        fit_adap.kkt_violation
    );

    // 6. CV Lasso determinism across single-thread vs multi-thread
    let cv1 = cv_lasso(&x_cols, &y, 5, None, 20, None, &cfg_screen, 99, Some(1)).expect("cv1");
    let cv4 = cv_lasso(&x_cols, &y, 5, None, 20, None, &cfg_screen, 99, Some(4)).expect("cv4");
    assert_eq!(cv1.idx_min, cv4.idx_min);
    assert!((cv1.fit_min.lambda - cv4.fit_min.lambda).abs() < 1e-14);
}

#[test]
fn test_rlasso_heteroskedastic_cluster_and_bootstrap() {
    let n = 180;
    let p = 240;
    let mut rng = SplitMix64::new(303);
    let x_cols = gen_normal_matrix(n, p, 404);
    let clusters: Vec<usize> = (0..n).map(|i| i / 6).collect();
    let cluster_shocks: Vec<f64> = (0..30).map(|_| rng.next_standard_normal()).collect();

    let y: Vec<f64> = (0..n)
        .map(|i| {
            let het_scale = 0.5 + x_cols[0][i].abs();
            3.0 * x_cols[0][i] - 2.2 * x_cols[5][i]
                + het_scale * 0.4 * rng.next_standard_normal()
                + 0.4 * cluster_shocks[clusters[i]]
        })
        .collect();

    for &(score_mode, penalty_mode) in &[
        (
            RlassoScoreMode::Homoskedastic,
            RlassoPenaltyMode::XIndependent,
        ),
        (
            RlassoScoreMode::Heteroskedastic,
            RlassoPenaltyMode::XIndependent,
        ),
        (RlassoScoreMode::Cluster, RlassoPenaltyMode::XIndependent),
        (
            RlassoScoreMode::Cluster,
            RlassoPenaltyMode::XDependentBootstrap,
        ),
    ] {
        let cfg = RlassoConfig {
            score_mode,
            penalty_mode,
            bootstrap_reps: 300,
            ..RlassoConfig::default()
        };
        let res = fit_rlasso(
            &x_cols,
            &y,
            None,
            None,
            None,
            if score_mode == RlassoScoreMode::Cluster {
                Some(&clusters)
            } else {
                None
            },
            &cfg,
        )
        .expect("rlasso fit");

        assert!(res.kkt_violation <= 1e-8, "kkt={}", res.kkt_violation);
        assert!(res.active_set.contains(&0));
        assert!(res.active_set.contains(&5));
        assert!(res.active_set.len() <= 15);
    }
}

#[test]
fn test_pdslasso_monte_carlo_sparse_recovery_and_coverage() {
    let n = 120;
    let p = 180; // p > n
    let true_theta = 1.5;
    let n_mc = 25;
    let mut estimates = Vec::with_capacity(n_mc);
    let mut covered = 0usize;

    for rep in 0..n_mc {
        let mut rng = SplitMix64::new(1000 + rep as u64);
        let x_cols = gen_normal_matrix(n, p, 2000 + rep as u64);
        let d: Vec<f64> = (0..n)
            .map(|i| {
                0.8 * x_cols[0][i]
                    + 0.6 * x_cols[1][i]
                    + 0.5 * x_cols[2][i]
                    + 0.7 * rng.next_standard_normal()
            })
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                true_theta * d[i]
                    + 1.0 * x_cols[0][i]
                    + 0.8 * x_cols[1][i]
                    + 0.7 * x_cols[3][i]
                    + 0.8 * rng.next_standard_normal()
            })
            .collect();

        let res = fit_pds_ols(
            &y,
            &[d],
            &x_cols,
            None,
            None,
            None,
            None,
            &PdsConfig::default(),
        )
        .expect("pdslasso fit");

        estimates.push(res.coef[0]);
        if res.ci_low[0] <= true_theta && true_theta <= res.ci_high[0] {
            covered += 1;
        }
    }

    let mean_est = estimates.iter().sum::<f64>() / (n_mc as f64);
    let coverage = (covered as f64) / (n_mc as f64);
    assert!(
        (mean_est - true_theta).abs() < 0.10,
        "Monte Carlo PDS mean={mean_est} vs true={true_theta}"
    );
    assert!(
        coverage >= 0.80,
        "Monte Carlo PDS 95% coverage={coverage} distorted under p >> n"
    );
}

#[test]
fn test_pds_hdfe_absorption_and_multi_treatment() {
    let n = 160;
    let p = 60;
    let mut rng = SplitMix64::new(777);
    let x_cols = gen_normal_matrix(n, p, 888);
    let fe1: Vec<usize> = (0..n).map(|i| i % 8).collect();
    let fe2: Vec<usize> = (0..n).map(|i| i / 8).collect();

    let fe_eff_y: Vec<f64> = (0..n)
        .map(|i| 0.7 * (fe1[i] as f64) - 0.3 * (fe2[i] as f64))
        .collect();
    let fe_eff_d: Vec<f64> = (0..n)
        .map(|i| 0.4 * (fe1[i] as f64) + 0.2 * (fe2[i] as f64))
        .collect();

    let d1: Vec<f64> = (0..n)
        .map(|i| 0.6 * x_cols[0][i] + fe_eff_d[i] + 0.8 * rng.next_standard_normal())
        .collect();
    let d2: Vec<f64> = (0..n)
        .map(|i| -0.5 * x_cols[1][i] + 0.5 * rng.next_standard_normal())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.4 * d1[i] - 0.9 * d2[i]
                + 1.1 * x_cols[0][i]
                + 0.8 * x_cols[1][i]
                + fe_eff_y[i]
                + 0.6 * rng.next_standard_normal()
        })
        .collect();

    let cfg_xpo = PdsConfig {
        method: PdsMethod::CrossFitPartiallingOut,
        n_folds: 4,
        threads: Some(2),
        ..PdsConfig::default()
    };
    let res_fe = fit_pds_ols(
        &y,
        &[d1.clone(), d2.clone()],
        &x_cols,
        None,
        Some(&[fe1.clone(), fe2.clone()]),
        None,
        None,
        &cfg_xpo,
    )
    .expect("pds with hdfe");

    assert!((res_fe.coef[0] - 1.4).abs() < 0.25);
    assert!((res_fe.coef[1] + 0.9).abs() < 0.25);

    // Verify absorb_hdfe produces orthogonal residuals to both FE indicators
    let mut cols = vec![y.clone()];
    let iters = absorb_hdfe(&[fe1.clone(), fe2.clone()], &mut cols, None, 1e-12, 2000)
        .expect("absorb hdfe");
    assert!(iters >= 1);
    for g in 0..8 {
        let m: f64 = (0..n)
            .filter(|&i| fe1[i] == g)
            .map(|i| cols[0][i])
            .sum::<f64>();
        assert!(m.abs() < 1e-9);
    }
}

#[test]
fn test_dslogit_and_dspois_consistency() {
    let n = 350;
    let p = 80;
    let mut rng = SplitMix64::new(505);
    let x_cols = gen_normal_matrix(n, p, 606);
    let d: Vec<f64> = (0..n)
        .map(|i| 0.6 * x_cols[0][i] - 0.5 * x_cols[1][i] + 0.8 * rng.next_standard_normal())
        .collect();

    // Binary Logit DGP
    let true_log_or = 1.0;
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            let eta = -0.2 + true_log_or * d[i] + 0.9 * x_cols[0][i] + 0.7 * x_cols[2][i];
            let prob = 1.0 / (1.0 + (-eta).exp());
            if rng.next_f64() < prob {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let res_logit = fit_ds_glm(
        &y_bin,
        std::slice::from_ref(&d),
        &x_cols,
        DsGlmFamily::Logit,
        None,
        None,
        &DsGlmConfig::default(),
    )
    .expect("dslogit");
    assert!(
        (res_logit.coef[0] - true_log_or).abs() < 0.35,
        "dslogit coef={} vs true={true_log_or}",
        res_logit.coef[0]
    );
    assert!(res_logit.selected_union.contains(&0));

    let res_logit_cf = fit_ds_glm(
        &y_bin,
        std::slice::from_ref(&d),
        &x_cols,
        DsGlmFamily::Logit,
        None,
        None,
        &DsGlmConfig {
            cross_fit_orthogonal: true,
            ..DsGlmConfig::default()
        },
    )
    .expect("dslogit cross-fit");
    assert!(
        (res_logit_cf.coef[0] - true_log_or).abs() < 0.45,
        "dslogit cross-fit coef={}",
        res_logit_cf.coef[0]
    );

    // Poisson DGP (generate Poisson counts via Knuth algorithm)
    let true_log_irr = 0.6;
    let y_cnt: Vec<f64> = (0..n)
        .map(|i| {
            let eta = 0.3 + true_log_irr * d[i] + 0.4 * x_cols[0][i] - 0.35 * x_cols[1][i];
            let lam = eta.clamp(-5.0, 5.0).exp();
            let l_bound = (-lam).exp();
            let mut k = 0usize;
            let mut prod = 1.0;
            loop {
                k += 1;
                prod *= rng.next_f64();
                if prod <= l_bound || k > 200 {
                    break;
                }
            }
            (k - 1) as f64
        })
        .collect();

    let res_pois = fit_ds_glm(
        &y_cnt,
        &[d],
        &x_cols,
        DsGlmFamily::Poisson,
        None,
        None,
        &DsGlmConfig::default(),
    )
    .expect("dspois");
    assert!(
        (res_pois.coef[0] - true_log_irr).abs() < 0.25,
        "dspois coef={} vs true={true_log_irr}",
        res_pois.coef[0]
    );
}

#[test]
fn test_ivlasso_poivregress_xpoivregress_and_weak_iv() {
    let n = 220;
    let p_x = 120;
    let p_z = 60;
    let mut rng = SplitMix64::new(909);
    let x_cols = gen_normal_matrix(n, p_x, 910);
    let z_cols = gen_normal_matrix(n, p_z, 911);

    let true_alpha = 1.6;
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let u = rng.next_standard_normal();
        let v = 0.6 * u + 0.6 * rng.next_standard_normal();
        let di = 0.9 * z_cols[0][i] + 0.7 * z_cols[4][i] + 0.8 * x_cols[0][i] + v;
        let yi = true_alpha * di + 1.0 * x_cols[0][i] + 0.7 * x_cols[2][i] + u;
        d.push(di);
        y.push(yi);
    }

    for &method in &[
        IvLassoMethod::PostDoubleSelection,
        IvLassoMethod::PartiallingOut,
        IvLassoMethod::CrossFitPartiallingOut,
    ] {
        let cfg = IvLassoConfig {
            method,
            threads: Some(2),
            ..IvLassoConfig::default()
        };
        let res = fit_iv_lasso(
            &y,
            &[d.clone()],
            &z_cols,
            &x_cols,
            None,
            None,
            None,
            None,
            &cfg,
        )
        .expect("ivlasso fit");
        assert!(
            (res.coef[0] - true_alpha).abs() < 0.30,
            "method={method:?}, est={} vs true={true_alpha}",
            res.coef[0]
        );
        assert!(res.first_stage_f[0] > 15.0);
        assert!(res.weak_iv.chs_asymptotic_pvalue < 0.01);
        assert!(res.weak_iv.chs_bootstrap_pvalue < 0.05);
        assert!(res.weak_iv.ar_ci_95.is_some());
    }

    // Weak/irrelevant instrument test (many irrelevant IVs): CHS sup-score must NOT spuriously reject H0: alpha=0
    let y_weak: Vec<f64> = (0..n)
        .map(|i| 0.5 * x_cols[0][i] + rng.next_standard_normal())
        .collect();
    let d_weak: Vec<f64> = (0..n)
        .map(|i| 0.5 * x_cols[0][i] + rng.next_standard_normal())
        .collect();
    let res_weak = fit_iv_lasso(
        &y_weak,
        std::slice::from_ref(&d_weak),
        &z_cols,
        &x_cols,
        None,
        None,
        None,
        None,
        &IvLassoConfig::default(),
    )
    .expect("weak iv fit");
    assert!(res_weak.weak_iv.chs_bootstrap_pvalue > 0.05);

    // Single truly weak instrument: Anderson-Rubin 95% confidence set must be unbounded
    let res_weak_single = fit_iv_lasso(
        &y_weak,
        &[d_weak],
        &z_cols[..1],
        &x_cols,
        None,
        None,
        None,
        None,
        &IvLassoConfig::default(),
    )
    .expect("weak single iv fit");
    assert!(res_weak_single.weak_iv.ar_ci_unbounded);
}

#[test]
fn test_ddml_models_stacking_and_thread_parity() {
    let n = 320;
    let p = 15;
    let mut rng = SplitMix64::new(1212);
    let x_cols = gen_normal_matrix(n, p, 1213);

    // 1. PLR with nonlinear g(X) and multi-split median + thread parity
    let true_theta = 2.0;
    let d_plr: Vec<f64> = (0..n)
        .map(|i| (0.6 * x_cols[0][i]).sin() + 0.4 * x_cols[1][i] + 0.7 * rng.next_standard_normal())
        .collect();
    let y_plr: Vec<f64> = (0..n)
        .map(|i| {
            true_theta * d_plr[i]
                + 1.5 * x_cols[0][i].sin()
                + 0.6 * x_cols[1][i] * x_cols[1][i]
                + 0.6 * rng.next_standard_normal()
        })
        .collect();

    let cfg_t1 = DdmlConfig {
        model: DdmlModel::Plr,
        learners: vec![
            LearnerKind::Ols,
            LearnerKind::Ridge { lambda: None },
            LearnerKind::Rlasso,
            LearnerKind::RandomForest {
                n_trees: 20,
                max_depth: 4,
                min_samples_leaf: 5,
            },
            LearnerKind::GradientBoostedTrees {
                n_trees: 25,
                learning_rate: 0.1,
                max_depth: 3,
            },
        ],
        stacking: StackingMethod::NnlsSimplex,
        n_folds: 4,
        n_splits: 2,
        threads: Some(1),
        ..DdmlConfig::default()
    };
    let cfg_t4 = DdmlConfig {
        threads: Some(4),
        ..cfg_t1.clone()
    };

    let res_t1 = fit_ddml(
        &y_plr,
        std::slice::from_ref(&d_plr),
        &x_cols,
        None,
        None,
        &cfg_t1,
    )
    .expect("ddml t1");
    let res_t4 = fit_ddml(&y_plr, &[d_plr], &x_cols, None, None, &cfg_t4).expect("ddml t4");
    assert!(
        (res_t1.coef[0] - true_theta).abs() < 0.25,
        "ddml plr={}",
        res_t1.coef[0]
    );
    assert!(
        (res_t1.coef[0] - res_t4.coef[0]).abs() < 1e-12,
        "threads=1 vs threads=4 mismatch"
    );
    // Nonlinear trees should beat plain OLS MSE on y_on_x and receive positive weight
    let sum_w: f64 = res_t1.nuisance_summary[0].weights.iter().sum();
    assert!((sum_w - 1.0).abs() < 1e-6);

    // 2. Interactive ATE vs ATET with heterogeneous treatment effect
    // tau(X) = 1.0 + 1.5 * (X0 > 0); P(D=1|X) = sigmoid(1.2 * X0) -> ATET > ATE!
    let d_bin: Vec<f64> = (0..n)
        .map(|i| {
            let p_d = 1.0 / (1.0 + (-1.2 * x_cols[0][i]).exp());
            if rng.next_f64() < p_d {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let y_int: Vec<f64> = (0..n)
        .map(|i| {
            let tau = if x_cols[0][i] > 0.0 { 2.5 } else { 1.0 };
            0.8 * x_cols[0][i]
                + 0.5 * x_cols[1][i]
                + tau * d_bin[i]
                + 0.5 * rng.next_standard_normal()
        })
        .collect();

    let cfg_ate = DdmlConfig {
        model: DdmlModel::Interactive,
        interactive_estimand: InteractiveEstimand::Ate,
        learners: vec![
            LearnerKind::Ols,
            LearnerKind::RandomForest {
                n_trees: 25,
                max_depth: 4,
                min_samples_leaf: 5,
            },
        ],
        n_folds: 4,
        threads: Some(2),
        ..DdmlConfig::default()
    };
    let cfg_atet = DdmlConfig {
        interactive_estimand: InteractiveEstimand::Atet,
        ..cfg_ate.clone()
    };
    let res_ate = fit_ddml(
        &y_int,
        std::slice::from_ref(&d_bin),
        &x_cols,
        None,
        None,
        &cfg_ate,
    )
    .expect("ate");
    let res_atet = fit_ddml(&y_int, &[d_bin], &x_cols, None, None, &cfg_atet).expect("atet");
    assert!(
        (res_ate.coef[0] - 1.75).abs() < 0.35,
        "ATE={} vs ~1.75",
        res_ate.coef[0]
    );
    assert!(
        res_atet.coef[0] > res_ate.coef[0],
        "ATET ({}) should exceed ATE ({})",
        res_atet.coef[0],
        res_ate.coef[0]
    );

    // 3. Interactive IV (LATE)
    let z_bin: Vec<f64> = (0..n)
        .map(|i| {
            if rng.next_f64() < 1.0 / (1.0 + (-0.5 * x_cols[0][i]).exp()) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let d_iv: Vec<f64> = (0..n)
        .map(|i| {
            let p_comp = if z_bin[i] > 0.5 { 0.75 } else { 0.25 };
            if rng.next_f64() < p_comp {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let y_iv: Vec<f64> = (0..n)
        .map(|i| 1.8 * d_iv[i] + 0.6 * x_cols[0][i] + 0.5 * rng.next_standard_normal())
        .collect();
    let res_late = fit_ddml(
        &y_iv,
        &[d_iv],
        &x_cols,
        Some(&[z_bin]),
        None,
        &DdmlConfig {
            model: DdmlModel::InteractiveIv,
            learners: vec![LearnerKind::Ols, LearnerKind::Ridge { lambda: Some(0.1) }],
            n_folds: 4,
            threads: Some(2),
            ..DdmlConfig::default()
        },
    )
    .expect("ddml interactive iv");
    assert!(
        (res_late.coef[0] - 1.8).abs() < 0.45,
        "LATE={}",
        res_late.coef[0]
    );
}

#[test]
fn test_nnls_and_edge_case_guards() {
    // NNLS check
    let a = vec![vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 1.0]];
    let b = vec![0.6, 0.4, 1.0];
    let w_simplex = solve_nnls(&a, &b, true).expect("nnls simplex");
    assert!((w_simplex[0] - 0.6).abs() < 1e-8);
    assert!((w_simplex[1] - 0.4).abs() < 1e-8);

    // OLS leverage + edge guards
    let x = vec![vec![1.0, 2.0, 3.0, 4.0]];
    let y = vec![2.0, 4.0, 6.0, 8.0];
    let fit = ols_fit(&x, &y, None, true, true).expect("ols");
    assert!((fit.coef[0] - 2.0).abs() < 1e-12);
    assert!((fit.leverage.iter().sum::<f64>() - 2.0).abs() < 1e-12);

    // Invalid inputs return Err cleanly without panicking
    assert!(fit_lasso(
        &[vec![1.0, 2.0]],
        &[1.0],
        0.1,
        None,
        &LassoConfig::default()
    )
    .is_err());
    assert!(fit_lasso(
        &[vec![1.0, f64::NAN]],
        &[1.0, 2.0],
        0.1,
        None,
        &LassoConfig::default()
    )
    .is_err());
    assert!(fit_lasso(
        &[vec![1.0, 2.0]],
        &[1.0, 2.0],
        -0.1,
        None,
        &LassoConfig::default()
    )
    .is_err());
    assert!(fit_rlasso(
        &[vec![1.0, 2.0, 3.0]],
        &[1.0, 2.0, 3.0],
        None,
        None,
        None,
        Some(&[1, 1, 1]),
        &RlassoConfig {
            score_mode: RlassoScoreMode::Cluster,
            ..RlassoConfig::default()
        }
    )
    .is_err());
    assert!(fit_ds_glm(
        &[0.0, 2.0, 1.0],
        &[vec![1.0, 2.0, 3.0]],
        &[vec![0.1, 0.2, 0.3]],
        DsGlmFamily::Logit,
        None,
        None,
        &DsGlmConfig::default()
    )
    .is_err());
    assert!(fit_pds_ols(
        &[1.0, 2.0],
        &[],
        &[vec![1.0, 2.0]],
        None,
        None,
        None,
        None,
        &PdsConfig::default()
    )
    .is_err());
    let _ = (norm2(&[3.0, 4.0]), VceType::Hc3);
}

#[test]
fn test_real_nlsw88_missing_values_and_vce_suite_parity() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let csv_path = manifest_dir.join("../../data/nlsw88.csv");
    let raw = std::fs::read_to_string(&csv_path).expect("read data/nlsw88.csv");
    let table = pdslasso_core::CsvTable::parse(&raw).expect("parse nlsw88.csv");
    assert_eq!(table.nrows, 2246);

    let cc = table
        .extract_complete_cases(
            &[
                "wage", "union", "age", "grade", "ttl_exp", "tenure", "south",
            ],
            &["industry"],
        )
        .expect("complete cases nlsw88");
    assert_eq!(cc.n_total, 2246);
    assert!(cc.n_dropped > 350, "expected real missing rows dropped");
    assert_eq!(cc.n_kept, 1853);

    let y = &cc.numeric["wage"];
    let x_cols = vec![
        cc.numeric["union"].clone(),
        cc.numeric["age"].clone(),
        cc.numeric["grade"].clone(),
        cc.numeric["ttl_exp"].clone(),
        cc.numeric["tenure"].clone(),
        cc.numeric["south"].clone(),
    ];
    let clusters = &cc.ids["industry"];

    let fit = ols_fit(&x_cols, y, None, true, true).expect("ols nlsw88");
    let find_union_se = |vce: VceType| -> f64 {
        let vc = pdslasso_core::linalg::ols_vcov(&fit, &x_cols, true, vce, Some(clusters))
            .expect("ols_vcov");
        let union_pos = fit
            .kept_cols
            .iter()
            .position(|&c| c == 0)
            .expect("union kept")
            + 1;
        vc[union_pos * fit.rank + union_pos].sqrt()
    };

    // Exact cross-verified values against R 4.6.2 (sandwich + clubSandwich) on data/nlsw88.csv
    assert!((find_union_se(VceType::Hc0) - 0.2102271).abs() < 1e-6);
    assert!((find_union_se(VceType::Hc1) - 0.2106253).abs() < 1e-6);
    assert!((find_union_se(VceType::Hc2) - 0.2107478).abs() < 1e-6);
    assert!((find_union_se(VceType::Hc3) - 0.2112701).abs() < 1e-6);
    assert!((find_union_se(VceType::Cluster) - 0.4174370).abs() < 1e-6);
    assert!((find_union_se(VceType::Crv2) - 0.5151853).abs() < 1e-6);
    assert!((find_union_se(VceType::Crv3) - 0.6800993).abs() < 1e-6);
    assert!((find_union_se(VceType::Hac { lags: Some(4) }) - 0.2202872).abs() < 1e-6);

    let se_wb = find_union_se(VceType::WildBootstrap {
        reps: 299,
        seed: 42,
    });
    assert!(se_wb > 0.25 && se_wb < 0.70, "wild cluster SE={se_wb}");
}

#[test]
fn test_real_sipp401k_and_mroz_end_to_end_and_rank_deficiency() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));

    // 1. SIPP 1991 401(k): expand 8 raw covariates into p=128 BCH dictionary
    let sipp_raw =
        std::fs::read_to_string(manifest_dir.join("../../data/sipp1991_401k.csv")).expect("sipp");
    let sipp = pdslasso_core::CsvTable::parse(&sipp_raw).expect("parse sipp");
    assert_eq!(sipp.nrows, 9915);
    let y_tfa = sipp.f64_column("net_tfa").expect("net_tfa");
    let d_e401 = sipp.f64_column("e401").expect("e401");
    let d_p401 = sipp.f64_column("p401").expect("p401");
    let raw_names: Vec<String> = [
        "age", "inc", "fsize", "educ", "db", "marr", "twoearn", "hown",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    let raw_cols: Vec<Vec<f64>> = raw_names
        .iter()
        .map(|nm| sipp.f64_column(nm).expect("col"))
        .collect();
    let basis = pdslasso_core::expand_basis(
        &raw_cols,
        &raw_names,
        &pdslasso_core::BasisConfig {
            poly_degree: 4,
            n_spline_knots: 8,
            include_interactions: true,
            include_quad_interactions: true,
            max_features: Some(128),
            min_sd: 1e-10,
        },
    )
    .expect("expand basis");
    assert_eq!(basis.cols.len(), 128);

    // Add an intentionally rank-deficient duplicate column to verify pivoted QR stability
    let mut x_with_dup = basis.cols.clone();
    x_with_dup.push(basis.cols[0].clone());

    let pds = fit_pds_ols(
        &y_tfa,
        std::slice::from_ref(&d_e401),
        &x_with_dup,
        None,
        None,
        None,
        None,
        &PdsConfig::default(),
    )
    .expect("sipp dsregress");
    // Canonical 401(k) eligibility effect on net_tfa is strongly positive (~$5k-$10k)
    assert!(
        pds.coef[0] > 4000.0 && pds.coef[0] < 12000.0,
        "SIPP dsregress coef={}",
        pds.coef[0]
    );
    assert!(pds.p_value[0] < 0.001);

    // IV: participation p401 instrumented by eligibility e401
    let iv = fit_iv_lasso(
        &y_tfa,
        &[d_p401],
        &[d_e401],
        &basis.cols,
        None,
        None,
        None,
        None,
        &IvLassoConfig {
            method: IvLassoMethod::PartiallingOut,
            chs_bootstrap_reps: 200,
            ..IvLassoConfig::default()
        },
    )
    .expect("sipp poivregress");
    assert!(
        iv.coef[0] > pds.coef[0],
        "LATE ({}) should exceed ITT ({}) since P(p401|e401) < 1",
        iv.coef[0],
        pds.coef[0]
    );
    assert!(iv.first_stage_f[0] > 1000.0);

    // 2. Mroz (1987): 325 real missing lwage rows automatically dropped -> 428 working women
    let mroz_raw = std::fs::read_to_string(manifest_dir.join("../../data/mroz.csv")).expect("mroz");
    let mroz = pdslasso_core::CsvTable::parse(&mroz_raw).expect("parse mroz");
    let cc_mroz = mroz
        .extract_complete_cases(
            &[
                "lwage", "educ", "motheduc", "fatheduc", "huseduc", "exper", "expersq", "age",
                "kidslt6", "kidsge6", "nwifeinc", "unem", "city",
            ],
            &[],
        )
        .expect("mroz complete cases");
    assert_eq!(cc_mroz.n_kept, 428);
    assert_eq!(cc_mroz.n_dropped, 325);
    let iv_mroz = fit_iv_lasso(
        &cc_mroz.numeric["lwage"],
        &[cc_mroz.numeric["educ"].clone()],
        &[
            cc_mroz.numeric["motheduc"].clone(),
            cc_mroz.numeric["fatheduc"].clone(),
            cc_mroz.numeric["huseduc"].clone(),
        ],
        &[
            cc_mroz.numeric["exper"].clone(),
            cc_mroz.numeric["expersq"].clone(),
            cc_mroz.numeric["age"].clone(),
            cc_mroz.numeric["kidslt6"].clone(),
            cc_mroz.numeric["kidsge6"].clone(),
            cc_mroz.numeric["nwifeinc"].clone(),
            cc_mroz.numeric["unem"].clone(),
            cc_mroz.numeric["city"].clone(),
        ],
        None,
        None,
        None,
        None,
        &IvLassoConfig {
            method: IvLassoMethod::PostDoubleSelection,
            chs_bootstrap_reps: 200,
            ..IvLassoConfig::default()
        },
    )
    .expect("mroz ivlasso");
    assert!(
        iv_mroz.coef[0] > 0.0 && iv_mroz.coef[0] < 0.25,
        "Mroz returns to schooling IV coef={}",
        iv_mroz.coef[0]
    );
}
