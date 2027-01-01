use causalforest_core::math::{mean, pearson_corr, Rng};
use causalforest_core::{
    CausalForest, CausalForestOptions, CausalSurvivalForest, CausalSurvivalTarget, ForestConfig,
    InstrumentalForest, LocalLinearForest, MultiArmCausalForest, TargetSample,
};

fn std_normal(rng: &mut Rng) -> f64 {
    let u1 = rng.next_f64().max(1e-12);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[test]
fn test_causal_forest_cate_ate_att_ato_and_thread_invariance() {
    let mut rng = Rng::new(202601);
    let n = 1200usize;
    let p = 6usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut true_tau = Vec::with_capacity(n);

    for _ in 0..n {
        let mut row = Vec::with_capacity(p);
        for _ in 0..p {
            row.push(2.0 * rng.next_f64() - 1.0);
        }
        let logit = 0.7 * row[0] - 0.5 * row[1];
        let e = 1.0 / (1.0 + (-logit).exp());
        let wi = if rng.next_f64() < e { 1.0 } else { 0.0 };
        let mu0 = (2.0 * row[0]).sin() + 0.5 * row[1] * row[1];
        let tau = if row[0] > 0.0 {
            1.5 * row[0] + 0.5
        } else {
            0.2
        } + 0.4 * row[2];
        let yi = mu0 + wi * tau + 0.4 * std_normal(&mut rng);
        x.push(row);
        w.push(wi);
        y.push(yi);
        true_tau.push(tau);
    }

    let cfg1 = ForestConfig {
        n_trees: 200,
        n_threads: 1,
        seed: 777,
        ..ForestConfig::default()
    };

    let mut cfg4 = cfg1.clone();
    cfg4.n_threads = 4;

    let cf1 = CausalForest::fit(
        &x,
        &y,
        &w,
        CausalForestOptions {
            forest: cfg1,
            ..CausalForestOptions::default()
        },
        None,
    )
    .expect("cf1 fit");

    let cf4 = CausalForest::fit(
        &x,
        &y,
        &w,
        CausalForestOptions {
            forest: cfg4,
            ..CausalForestOptions::default()
        },
        None,
    )
    .expect("cf4 fit");

    // Bit-for-bit reproducibility across thread counts
    for (a, b) in cf1.oob_predictions.iter().zip(cf4.oob_predictions.iter()) {
        assert!((a - b).abs() <= 1e-12, "thread mismatch: {a} vs {b}");
    }

    let corr = pearson_corr(&cf1.oob_predictions, &true_tau);
    assert!(corr > 0.72, "OOB CATE corr too low: {corr}");

    let rmse = (cf1
        .oob_predictions
        .iter()
        .zip(true_tau.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    assert!(rmse < 0.45, "OOB CATE RMSE too high: {rmse}");

    let ate = cf1
        .average_treatment_effect(TargetSample::All)
        .expect("ate");
    let true_ate = mean(&true_tau);
    assert!(
        (ate.estimate - true_ate).abs() < 3.0 * ate.std_error + 0.05,
        "ATE {} far from true {true_ate} (se={})",
        ate.estimate,
        ate.std_error
    );

    let att = cf1
        .average_treatment_effect(TargetSample::Treated)
        .expect("att");
    let ato = cf1
        .average_treatment_effect(TargetSample::Overlap)
        .expect("ato");
    assert!(att.std_error > 0.0 && att.std_error.is_finite());
    assert!(ato.std_error > 0.0 && ato.std_error.is_finite());
    assert!(
        att.estimate > ate.estimate - 0.3,
        "expected ATT >= ~ATE due to positive X0 selection"
    );

    // BLB CI coverage check on 40 held-out points
    let mut x_test = Vec::new();
    let mut tau_test = Vec::new();
    for _ in 0..40 {
        let mut row = Vec::with_capacity(p);
        for _ in 0..p {
            row.push(1.6 * rng.next_f64() - 0.8);
        }
        let tau = if row[0] > 0.0 {
            1.5 * row[0] + 0.5
        } else {
            0.2
        } + 0.4 * row[2];
        x_test.push(row);
        tau_test.push(tau);
    }
    let pred = cf1
        .predict(&x_test, true)
        .expect("predict with BLB variance");
    let covered = pred
        .predictions
        .iter()
        .zip(pred.std_errors.iter())
        .zip(tau_test.iter())
        .filter(|((&p_hat, &se), &t)| {
            assert!(se.is_finite() && se > 0.0, "invalid BLB SE {se}");
            (t - p_hat).abs() <= 2.3 * se + 0.05
        })
        .count();
    let cov = covered as f64 / 40.0;
    assert!(cov >= 0.70, "BLB coverage too low: {cov}");
}

#[test]
fn test_causal_forest_clustered_se() {
    let mut rng = Rng::new(9911);
    let n_clusters = 40usize;
    let per_cl = 15usize;
    let n = n_clusters * per_cl;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);

    for c in 0..n_clusters {
        let cl_shock = 0.8 * std_normal(&mut rng);
        for _ in 0..per_cl {
            let row = vec![
                2.0 * rng.next_f64() - 1.0,
                2.0 * rng.next_f64() - 1.0,
                2.0 * rng.next_f64() - 1.0,
            ];
            let wi = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
            let yi = row[0] + wi * (1.0 + row[0]) + cl_shock + 0.3 * std_normal(&mut rng);
            x.push(row);
            w.push(wi);
            y.push(yi);
            clusters.push(c as i64);
        }
    }

    let cfg = ForestConfig {
        n_trees: 160,
        seed: 42,
        ..ForestConfig::default()
    };
    let cf_cl = CausalForest::fit(
        &x,
        &y,
        &w,
        CausalForestOptions {
            forest: cfg.clone(),
            ..CausalForestOptions::default()
        },
        Some(&clusters),
    )
    .expect("clustered cf");
    let ate_cl = cf_cl
        .average_treatment_effect(TargetSample::All)
        .expect("ate_cl");
    assert!(ate_cl.std_error > 0.02 && ate_cl.std_error.is_finite());
    assert!((ate_cl.estimate - 1.0).abs() < 0.5);
}

#[test]
fn test_multi_arm_causal_forest() {
    let mut rng = Rng::new(3344);
    let n = 900usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut true_t1 = Vec::with_capacity(n);
    let mut true_t2 = Vec::with_capacity(n);

    for _ in 0..n {
        let row = vec![
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
        ];
        let u = rng.next_f64();
        let wi = if u < 0.34 {
            0usize
        } else if u < 0.67 {
            1usize
        } else {
            2usize
        };
        let t1 = 1.0 + 1.2 * row[0];
        let t2 = -0.8 + 1.4 * row[1];
        let eff = match wi {
            1 => t1,
            2 => t2,
            _ => 0.0,
        };
        let yi = 0.5 * row[2] + eff + 0.35 * std_normal(&mut rng);
        x.push(row);
        w.push(wi);
        y.push(yi);
        true_t1.push(t1);
        true_t2.push(t2);
    }

    let cfg = ForestConfig {
        n_trees: 160,
        ..ForestConfig::default()
    };
    let maf = MultiArmCausalForest::fit(&x, &y, &w, cfg, None).expect("maf fit");
    let pred = maf.predict(&x[..150], true).expect("maf predict");
    let p1: Vec<f64> = pred.predictions.iter().map(|r| r[0]).collect();
    let p2: Vec<f64> = pred.predictions.iter().map(|r| r[1]).collect();
    assert!(pearson_corr(&p1, &true_t1[..150]) > 0.75);
    assert!(pearson_corr(&p2, &true_t2[..150]) > 0.75);
    assert!(pred.std_errors[0][0] > 0.0 && pred.std_errors[0][1] > 0.0);
}

#[test]
fn test_instrumental_forest_clate_under_confounding() {
    let mut rng = Rng::new(8822);
    let n = 1200usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut true_tau = Vec::with_capacity(n);

    for _ in 0..n {
        let row = vec![
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
        ];
        let u = std_normal(&mut rng); // unobserved confounder affecting both W and Y!
        let zi = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        let wi = if 1.8 * (zi - 0.5) + 1.5 * u + 0.3 * row[1] > 0.0 {
            1.0
        } else {
            0.0
        };
        let tau = 1.2 + 1.4 * row[0];
        let yi = 0.5 * row[2] + tau * wi + 2.0 * u + 0.3 * std_normal(&mut rng);
        x.push(row);
        z.push(zi);
        w.push(wi);
        y.push(yi);
        true_tau.push(tau);
    }

    let cfg = ForestConfig {
        n_trees: 300,
        min_node_size: 15,
        ..ForestConfig::default()
    };
    let ivf = InstrumentalForest::fit(&x, &y, &w, &z, 0.0, cfg, None).expect("ivf fit");
    let pred = ivf.predict(&x[..200], true).expect("ivf predict");
    let corr = pearson_corr(&pred.predictions, &true_tau[..200]);
    assert!(corr > 0.70, "IV CLATE corr too low: {corr}");
    let late = ivf.average_late().expect("late");
    assert!(
        (late.estimate - 1.2).abs() < 0.35,
        "LATE {} far from 1.2",
        late.estimate
    );
    assert!(late.std_error > 0.0 && pred.std_errors[0] > 0.0);
}

#[test]
fn test_causal_survival_forest_rmst_and_surv_prob() {
    let mut rng = Rng::new(5566);
    let n = 800usize;
    let mut x = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);

    for _ in 0..n {
        let row = vec![
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
        ];
        let wi = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
        // Treatment strongly reduces hazard when X0 > 0
        let rate = (0.2_f64 - 0.8 * wi * (if row[0] > 0.0 { 1.0 } else { 0.2 })).exp();
        let t_event = -(rng.next_f64().max(1e-6)).ln() / rate;
        let t_cens = -(rng.next_f64().max(1e-6)).ln() / 0.35;
        let obs_t = t_event.min(t_cens);
        let st = if t_event <= t_cens { 1u8 } else { 0u8 };
        x.push(row);
        w.push(wi);
        time.push(obs_t);
        status.push(st);
    }

    let cfg = ForestConfig {
        n_trees: 200,
        min_node_size: 10,
        ..ForestConfig::default()
    };
    let csf = CausalSurvivalForest::fit(
        &x,
        &time,
        &status,
        &w,
        CausalSurvivalTarget::RestrictedMeanSurvivalTime { horizon: 1.5 },
        cfg.clone(),
        None,
    )
    .expect("csf rmst fit");
    let ate = csf
        .average_treatment_effect(TargetSample::All)
        .expect("csf ate");
    assert!(
        ate.estimate > 0.05,
        "expected positive RMST ATE, got {}",
        ate.estimate
    );
    assert!(ate.std_error > 0.0);

    let pred = csf
        .predict(&[vec![0.8, 0.0, 0.0], vec![-0.8, 0.0, 0.0]], true)
        .expect("csf pred");
    assert!(
        pred.predictions[0] > pred.predictions[1],
        "expected larger RMST gain for X0=0.8 ({}) than X0=-0.8 ({})",
        pred.predictions[0],
        pred.predictions[1]
    );

    let csf_prob = CausalSurvivalForest::fit(
        &x,
        &time,
        &status,
        &w,
        CausalSurvivalTarget::SurvivalProbability { horizon: 1.0 },
        cfg,
        None,
    )
    .expect("csf surv prob fit");
    let ate_prob = csf_prob
        .average_treatment_effect(TargetSample::All)
        .expect("csf prob ate");
    assert!(
        ate_prob.estimate > 0.05,
        "expected positive SurvivalProbability ATE, got {}",
        ate_prob.estimate
    );
    assert!(ate_prob.std_error > 0.0);
    let pred_prob = csf_prob
        .predict(&[vec![0.8, 0.0, 0.0], vec![-0.8, 0.0, 0.0]], true)
        .expect("csf prob pred");
    assert!(
        pred_prob.predictions[0] > pred_prob.predictions[1],
        "expected larger SurvivalProbability gain for X0=0.8 ({}) than X0=-0.8 ({})",
        pred_prob.predictions[0],
        pred_prob.predictions[1]
    );
}

#[test]
fn test_local_linear_forest_reduces_boundary_bias() {
    let mut rng = Rng::new(7171);
    let n = 600usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);

    for _ in 0..n {
        let row = vec![
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
        ];
        let yi = 4.0 * row[0] + (2.0 * row[1]).sin() + 0.2 * std_normal(&mut rng);
        x.push(row);
        y.push(yi);
    }

    let cfg = ForestConfig {
        n_trees: 200,
        min_node_size: 10,
        ..ForestConfig::default()
    };
    let llf = LocalLinearForest::fit(&x, &y, Some(&[0, 1]), None, cfg, None).expect("llf fit");

    // Boundary points X0 = +-0.95
    let test_x = vec![
        vec![0.95, 0.3, 0.0],
        vec![-0.95, 0.3, 0.0],
        vec![0.92, -0.4, 0.1],
        vec![-0.92, -0.4, 0.1],
    ];
    let truth: Vec<f64> = test_x
        .iter()
        .map(|r: &Vec<f64>| 4.0 * r[0] + (2.0 * r[1]).sin())
        .collect();
    let ll_pred = llf.predict(&test_x, true).expect("llf pred");
    let rf_pred = llf.base_forest.predict(&test_x, false).expect("rf pred");

    let ll_mse: f64 = ll_pred
        .predictions
        .iter()
        .zip(truth.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / 4.0;
    let rf_mse: f64 = rf_pred
        .predictions
        .iter()
        .zip(truth.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / 4.0;

    assert!(
        ll_mse < rf_mse,
        "LocalLinearForest should beat step-function RegressionForest on boundary ({ll_mse} vs {rf_mse})"
    );
    assert!(ll_mse < 0.25, "LLF boundary MSE too high: {ll_mse}");
    assert!(ll_pred.std_errors[0] > 0.0);
}
