use causalforest_core::math::{mean, pearson_corr, Rng};
use causalforest_core::{
    best_linear_projection, binary_rewards_from_dr, clan, fit_cate, fit_policy_tree, gates,
    rank_average_treatment_effect, test_calibration, CateConfig, CateMethod, ForestConfig,
    PolicyTreeConfig, RateTarget,
};

fn std_normal(rng: &mut Rng) -> f64 {
    let u1 = rng.next_f64().max(1e-12);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[test]
fn test_stata19_cate_po_aipw_dr_rlearner_and_gates_blp_clan_rate() {
    let mut rng = Rng::new(202612);
    let n = 1000usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut true_tau = Vec::with_capacity(n);

    for _ in 0..n {
        let row = vec![
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
        ];
        let e = 1.0 / (1.0 + (-(0.6 * row[0] - 0.4 * row[1])).exp());
        let wi = if rng.next_f64() < e { 1.0 } else { 0.0 };
        let mu0 = 1.0 + row[1] + 0.5 * row[2];
        let tau = 1.0 + 1.8 * row[0];
        let yi = mu0 + wi * tau + 0.4 * std_normal(&mut rng);
        x.push(row);
        w.push(wi);
        y.push(yi);
        true_tau.push(tau);
    }

    let fcfg = ForestConfig {
        n_trees: 120,
        seed: 99,
        ..ForestConfig::default()
    };

    for method in [
        CateMethod::Po,
        CateMethod::Aipw,
        CateMethod::DrLearner,
        CateMethod::RLearner,
    ] {
        let res = fit_cate(
            &x,
            &y,
            &w,
            CateConfig {
                method,
                n_folds: 4,
                propensity_clip: 0.03,
                forest: fcfg.clone(),
            },
            None,
        )
        .expect("cate fit");

        let true_ate = mean(&true_tau);
        assert!(
            (res.ate.estimate - true_ate).abs() < 0.25,
            "{method:?} ATE {} far from {true_ate}",
            res.ate.estimate
        );
        let corr = pearson_corr(&res.cate_hat, &true_tau);
        assert!(corr > 0.72, "{method:?} CATE corr too low: {corr}");
    }

    // Verify Po and Aipw produce distinct ATE & scores (G-computation vs doubly-robust AIPW)
    let po_res = fit_cate(
        &x,
        &y,
        &w,
        CateConfig {
            method: CateMethod::Po,
            n_folds: 4,
            propensity_clip: 0.03,
            forest: fcfg.clone(),
        },
        None,
    )
    .expect("po");
    let aipw_res = fit_cate(
        &x,
        &y,
        &w,
        CateConfig {
            method: CateMethod::Aipw,
            n_folds: 4,
            propensity_clip: 0.03,
            forest: fcfg.clone(),
        },
        None,
    )
    .expect("aipw");
    assert!(
        (po_res.ate.estimate - aipw_res.ate.estimate).abs() > 1e-6,
        "Po and Aipw ATE should differ"
    );
    assert_ne!(po_res.ate.dr_scores, aipw_res.ate.dr_scores);

    // NaN/Inf rejection guards in cate.rs
    let bad_dr = vec![f64::NAN; 10];
    let ok_x = vec![vec![1.0, 2.0]; 10];
    let ok_tau = (0..10).map(|i| i as f64).collect::<Vec<_>>();
    assert!(best_linear_projection(&bad_dr, &ok_x, None, None).is_err());
    assert!(gates(&bad_dr, &ok_tau, 2, None).is_err());
    assert!(gates(&ok_tau, &bad_dr, 2, None).is_err());
    assert!(clan(&ok_x, &bad_dr, 2, None).is_err());
    assert!(
        rank_average_treatment_effect(&bad_dr, &ok_tau, RateTarget::Autoc, 10, None, 1).is_err()
    );

    // Detailed heterogeneity tests on R-learner
    let r_res = fit_cate(
        &x,
        &y,
        &w,
        CateConfig {
            method: CateMethod::RLearner,
            n_folds: 5,
            propensity_clip: 0.03,
            forest: fcfg,
        },
        None,
    )
    .expect("r-learner");

    // 1. BLP: X0 slope should be strongly significant (~1.8), joint Wald p < 0.001
    let blp = best_linear_projection(&r_res.ate.dr_scores, &x, None, None).expect("blp");
    assert!((blp.terms[1].estimate - 1.8).abs() < 0.45);
    assert!(
        blp.wald_p_value < 0.001,
        "BLP Wald p too high: {}",
        blp.wald_p_value
    );

    // 2. test_calibration: differential_prediction > 0.5 and p < 0.001
    let y_cent: Vec<f64> = y
        .iter()
        .zip(r_res.m_hat.iter())
        .map(|(a, b)| a - b)
        .collect();
    let w_cent: Vec<f64> = w
        .iter()
        .zip(r_res.e_hat.iter())
        .map(|(a, b)| a - b)
        .collect();
    let cal = test_calibration(&y_cent, &w_cent, &r_res.cate_hat, None).expect("calibration");
    assert!((cal.mean_prediction.estimate - 1.0).abs() < 0.25);
    assert!(cal.differential_prediction.estimate > 0.5);
    assert!(cal.differential_prediction.p_value < 0.001);

    // 3. GATES: 4 quartiles strictly increasing, most-minus-least > 2.0, p < 0.001
    let gates_res = gates(&r_res.ate.dr_scores, &r_res.cate_hat, 4, None).expect("gates");
    assert!(gates_res.most_minus_least > 2.0);
    assert!(gates_res.most_minus_least_p < 0.001);
    assert!(gates_res.heterogeneity_wald_p < 0.001);

    // 4. CLAN: X0 top quartile mean significantly greater than bottom quartile mean
    let clan_res = clan(&x, &r_res.cate_hat, 4, None).expect("clan");
    assert!(clan_res[0].top_minus_bottom > 1.0);
    assert!(clan_res[0].p_value < 0.001);

    // 5. RATE: AUTOC and QINI positive & significant, TOC(1.0) == 0.0
    let autoc = rank_average_treatment_effect(
        &r_res.ate.dr_scores,
        &r_res.cate_hat,
        RateTarget::Autoc,
        150,
        None,
        42,
    )
    .expect("autoc");
    assert!(autoc.estimate > 0.4 && autoc.p_value < 0.001);
    let last_toc = autoc.toc_curve.last().expect("toc point");
    assert!(last_toc.toc.abs() < 1e-10);

    let qini = rank_average_treatment_effect(
        &r_res.ate.dr_scores,
        &r_res.cate_hat,
        RateTarget::Qini,
        150,
        None,
        42,
    )
    .expect("qini");
    assert!(qini.estimate > 0.15 && qini.p_value < 0.001);
}

#[test]
fn test_exact_depth2_policy_tree_matches_brute_force() {
    let mut rng = Rng::new(31415);
    let n = 18usize;
    let k = 3usize;
    let mut x = Vec::with_capacity(n);
    let mut gamma = Vec::with_capacity(n);
    for _ in 0..n {
        let r = vec![2.0 * rng.next_f64() - 1.0, 2.0 * rng.next_f64() - 1.0];
        let g = vec![
            0.5 * std_normal(&mut rng),
            r[0] + 0.4 * std_normal(&mut rng),
            r[1] - 0.5 * r[0] + 0.4 * std_normal(&mut rng),
        ];
        x.push(r);
        gamma.push(g);
    }

    // Brute-force optimal depth-2 policy over all splits & leaf actions
    let bf_reward = brute_force_depth2(&x, &gamma, k);

    let tree0 = fit_policy_tree(
        &x,
        &gamma,
        PolicyTreeConfig {
            depth: 0,
            min_node_size: 1,
            split_step: 1,
        },
    )
    .expect("d0");
    let tree1 = fit_policy_tree(
        &x,
        &gamma,
        PolicyTreeConfig {
            depth: 1,
            min_node_size: 1,
            split_step: 1,
        },
    )
    .expect("d1");
    let tree2 = fit_policy_tree(
        &x,
        &gamma,
        PolicyTreeConfig {
            depth: 2,
            min_node_size: 1,
            split_step: 1,
        },
    )
    .expect("d2");
    let tree3 = fit_policy_tree(
        &x,
        &gamma,
        PolicyTreeConfig {
            depth: 3,
            min_node_size: 1,
            split_step: 1,
        },
    )
    .expect("d3");

    // Verify predicted actions yield exact reported total_reward
    let acts = tree2.predict(&x).expect("predict");
    let eval_reward: f64 = acts.iter().enumerate().map(|(i, &a)| gamma[i][a]).sum();
    assert!((eval_reward - tree2.total_reward).abs() < 1e-10);

    // Exact match against brute force!
    assert!(
        (tree2.total_reward - bf_reward).abs() < 1e-10,
        "policy_tree depth=2 ({}) != brute force ({bf_reward})",
        tree2.total_reward
    );
    assert!(tree0.total_reward <= tree1.total_reward + 1e-10);
    assert!(tree1.total_reward <= tree2.total_reward + 1e-10);
    assert!(tree2.total_reward <= tree3.total_reward + 1e-10);

    // Binary reward conversion helper check
    let bin_g = binary_rewards_from_dr(&[1.2, -0.5, 0.8]);
    assert_eq!(bin_g[1], vec![0.0, -0.5]);
}

fn brute_force_depth1(idxs: &[usize], x: &[Vec<f64>], gamma: &[Vec<f64>], k: usize) -> f64 {
    if idxs.is_empty() {
        return 0.0;
    }
    let mut best = (0..k)
        .map(|a| idxs.iter().map(|&i| gamma[i][a]).sum::<f64>())
        .fold(f64::NEG_INFINITY, f64::max);
    let p = x[0].len();
    #[allow(clippy::needless_range_loop)]
    for j in 0..p {
        let mut vals: Vec<f64> = idxs.iter().map(|&i| x[i][j]).collect();
        vals.sort_by(f64::total_cmp);
        vals.dedup();
        for w in vals.windows(2) {
            let thr = 0.5 * (w[0] + w[1]);
            let mut ls = vec![0.0; k];
            let mut rs = vec![0.0; k];
            for &i in idxs {
                let dst = if x[i][j] <= thr { &mut ls } else { &mut rs };
                for a in 0..k {
                    dst[a] += gamma[i][a];
                }
            }
            let lbest = ls.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let rbest = rs.into_iter().fold(f64::NEG_INFINITY, f64::max);
            if lbest + rbest > best {
                best = lbest + rbest;
            }
        }
    }
    best
}

fn brute_force_depth2(x: &[Vec<f64>], gamma: &[Vec<f64>], k: usize) -> f64 {
    let all: Vec<usize> = (0..x.len()).collect();
    let mut best = brute_force_depth1(&all, x, gamma, k);
    let p = x[0].len();
    #[allow(clippy::needless_range_loop)]
    for j in 0..p {
        let mut vals: Vec<f64> = all.iter().map(|&i| x[i][j]).collect();
        vals.sort_by(f64::total_cmp);
        vals.dedup();
        for w in vals.windows(2) {
            let thr = 0.5 * (w[0] + w[1]);
            let left: Vec<usize> = all.iter().copied().filter(|&i| x[i][j] <= thr).collect();
            let right: Vec<usize> = all.iter().copied().filter(|&i| x[i][j] > thr).collect();
            let val =
                brute_force_depth1(&left, x, gamma, k) + brute_force_depth1(&right, x, gamma, k);
            if val > best {
                best = val;
            }
        }
    }
    best
}
