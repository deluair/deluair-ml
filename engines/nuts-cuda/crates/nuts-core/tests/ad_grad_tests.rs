//! Central finite-difference verification (<= 1e-8) of reverse-mode AD across all likelihoods,
//! distributional sub-formulas, LKJ Cholesky hierarchical models, and centered vs non-centered parameterizations.

use nuts_core::ad::Tape;
use nuts_core::formula::{DataFrame, Parameterization};
use nuts_core::math::Rng;
use nuts_core::model::{GlmmModel, GlmmSpec, Likelihood, LogPosterior, PriorConfig};

fn build_test_df() -> DataFrame {
    let n = 16;
    let mut df = DataFrame::new(n);
    let mut rng = Rng::from_seed(777);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut grp = Vec::with_capacity(n);
    let mut site = Vec::with_capacity(n);
    let mut subj = Vec::with_capacity(n);
    for i in 0..n {
        x1.push(rng.normal01() * 0.7);
        x2.push((i as f64 - 7.5) / 5.0);
        grp.push(format!("g{}", i % 4));
        site.push(format!("s{}", i % 2));
        subj.push(format!("u{}", i % 4));
    }
    let y_cont: Vec<f64> = (0..n)
        .map(|i| 0.5 + 1.1 * x1[i] - 0.4 * x2[i] + 0.2 * ((i % 3) as f64))
        .collect();
    let y_bin: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
    let trials: Vec<f64> = (0..n).map(|i| 5.0 + (i % 4) as f64).collect();
    let y_binom: Vec<f64> = (0..n).map(|i| (i % 4) as f64 + 1.0).collect();
    let y_count: Vec<f64> = (0..n)
        .map(|i| {
            if i % 4 == 0 {
                0.0
            } else {
                ((i % 5) + 1) as f64
            }
        })
        .collect();
    let y_ord: Vec<f64> = (0..n).map(|i| (i % 4) as f64).collect();
    let time: Vec<f64> = (0..n).map(|i| 0.5 + ((i % 6) as f64) * 0.6).collect();
    let event: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();

    df.add_numeric("x1", x1)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("x2", x2)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("y", y_cont)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("y_bin", y_bin)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("trials", trials)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("y_binom", y_binom)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("y_count", y_count)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("y_ord", y_ord)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("time", time)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("event", event)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_categorical("group", grp)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_categorical("site", site)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_categorical("subj", subj)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df
}

fn verify_ad_vs_fd(spec: &GlmmSpec, df: &DataFrame, seed: u64) {
    let model = GlmmModel::from_spec(spec, df).unwrap_or_else(|e| unreachable!("{e}"));
    let d = model.dim();
    let mut rng = Rng::from_seed(seed);
    let theta: Vec<f64> = (0..d).map(|_| (rng.uniform01() - 0.5) * 0.6).collect();
    let mut tape = Tape::new();
    let mut grad_ad = vec![0.0; d];
    let _lp = model
        .log_prob_and_grad(&theta, &mut tape, &mut grad_ad)
        .unwrap_or_else(|e| {
            unreachable!(
                "formula='{}' lik={:?} param_mode={:?}: {e}",
                spec.formula, spec.likelihood, spec.parameterization
            )
        });

    let h = 1e-6;
    let mut g_tmp = vec![0.0; d];
    for i in 0..d {
        let mut xp = theta.clone();
        xp[i] += h;
        let fp = model
            .log_prob_and_grad(&xp, &mut tape, &mut g_tmp)
            .unwrap_or_else(|e| unreachable!("{e}"));

        let mut xm = theta.clone();
        xm[i] -= h;
        let fm = model
            .log_prob_and_grad(&xm, &mut tape, &mut g_tmp)
            .unwrap_or_else(|e| unreachable!("{e}"));

        let fd = (fp - fm) / (2.0 * h);
        let diff = (grad_ad[i] - fd).abs();
        let rel = diff / fd.abs().max(1.0);
        assert!(
            diff <= 1e-8 || rel <= 1e-8,
            "formula='{}' lik={:?} param[{}]='{}': ad={}, fd={}, diff={}, rel={}",
            spec.formula,
            spec.likelihood,
            i,
            model.param_names()[i],
            grad_ad[i],
            fd,
            diff,
            rel
        );
    }
}

#[test]
fn ad_gradients_match_finite_diff_all_likelihoods() {
    let df = build_test_df();

    let cases = vec![
        (
            "y ~ 1 + x1 + (1 + x1 + x2 | group)",
            None,
            Likelihood::Gaussian,
            Parameterization::NonCentered,
        ),
        (
            "y ~ 1 + x1 + (1 + x1 + x2 | group)",
            None,
            Likelihood::Gaussian,
            Parameterization::Centered,
        ),
        (
            "y ~ 1 + x1 + (1 + x1 || group) + (1 | site/subj)",
            Some("sigma ~ 1 + x2 + (1 | site)"),
            Likelihood::Gaussian,
            Parameterization::NonCentered,
        ),
        (
            "y ~ 1 + x1 + (1 + x1 | group)",
            None,
            Likelihood::StudentT,
            Parameterization::NonCentered,
        ),
        (
            "y_bin ~ 1 + x1 + (1 + x1 | group)",
            None,
            Likelihood::BernoulliLogit,
            Parameterization::NonCentered,
        ),
        (
            "y_bin ~ 1 + x1 + (1 | group)",
            None,
            Likelihood::BernoulliProbit,
            Parameterization::NonCentered,
        ),
        (
            "y_binom | trials(trials) ~ 1 + x1 + (1 + x1 | group)",
            None,
            Likelihood::BinomialLogit,
            Parameterization::NonCentered,
        ),
        (
            "y_count ~ 1 + x1 + (1 + x1 | group)",
            None,
            Likelihood::PoissonLog,
            Parameterization::NonCentered,
        ),
        (
            "y_count ~ 1 + x1 + (1 | group)",
            None,
            Likelihood::NegativeBinomialLog,
            Parameterization::NonCentered,
        ),
        (
            "y_ord ~ 1 + x1 + x2 + (1 | group)",
            None,
            Likelihood::CumulativeOrdinal { num_categories: 4 },
            Parameterization::NonCentered,
        ),
        (
            "y_count ~ 1 + x1 + (1 | group)",
            Some("zi ~ 1 + x2"),
            Likelihood::ZeroInflatedPoisson,
            Parameterization::NonCentered,
        ),
        (
            "y_count ~ 1 + x1 + (1 | group)",
            Some("zi ~ 1 + x2"),
            Likelihood::ZeroInflatedNegBinomial,
            Parameterization::NonCentered,
        ),
        (
            "y_count ~ 1 + x1 + (1 | group)",
            Some("hu ~ 1 + x2"),
            Likelihood::HurdlePoisson,
            Parameterization::NonCentered,
        ),
        (
            "y_count ~ 1 + x1 + (1 | group)",
            Some("hu ~ 1 + x2"),
            Likelihood::HurdleNegBinomial,
            Parameterization::NonCentered,
        ),
        (
            "Surv(time, event) ~ 1 + x1 + (1 | group)",
            None,
            Likelihood::ExponentialSurvival,
            Parameterization::NonCentered,
        ),
        (
            "Surv(time, event) ~ 1 + x1 + (1 + x1 | group)",
            None,
            Likelihood::WeibullSurvival,
            Parameterization::NonCentered,
        ),
        (
            "Surv(time, event) ~ 0 + x1 + x2 + (1 | group)",
            None,
            Likelihood::CoxPH,
            Parameterization::NonCentered,
        ),
    ];

    for (idx, (formula, aux, lik, pmode)) in cases.into_iter().enumerate() {
        let spec = GlmmSpec {
            formula: formula.to_string(),
            aux_formula: aux.map(str::to_string),
            likelihood: lik,
            parameterization: pmode,
            priors: PriorConfig::default(),
        };
        verify_ad_vs_fd(&spec, &df, 1000 + idx as u64);
    }
}

#[test]
fn centered_and_non_centered_match_exact_posterior_density() {
    let df = build_test_df();
    let spec_nc = GlmmSpec {
        formula: "y ~ 1 + x1 + (1 + x1 | group)".to_string(),
        aux_formula: None,
        likelihood: Likelihood::Gaussian,
        parameterization: Parameterization::NonCentered,
        priors: PriorConfig::default(),
    };
    let spec_c = GlmmSpec {
        parameterization: Parameterization::Centered,
        ..spec_nc.clone()
    };
    let m_nc = GlmmModel::from_spec(&spec_nc, &df).unwrap_or_else(|e| unreachable!("{e}"));
    let m_c = GlmmModel::from_spec(&spec_c, &df).unwrap_or_else(|e| unreachable!("{e}"));
    assert_eq!(m_nc.dim(), m_c.dim());

    // Parameter layout: [b_0, b_1, log_tau0, log_tau1, raw_lkj, (g0..g3 x 2), log_sigma]
    let theta_nc: Vec<f64> = vec![
        0.5, 1.1, -0.3, -0.7, 0.4, // fixed + tau + lkj
        0.2, -0.1, 0.5, 0.3, -0.4, 0.2, 0.1, -0.3, // z_0..z_3
        -0.5, // log_sigma
    ];
    let tau0 = theta_nc[2].exp();
    let tau1 = theta_nc[3].exp();
    let rho = theta_nc[4].tanh();
    let l10 = rho;
    let l11 = (1.0 - rho * rho).sqrt();

    let mut theta_c = theta_nc.clone();
    let mut log_jac = 0.0;
    for g in 0..4 {
        let base = 5 + g * 2;
        let z0 = theta_nc[base];
        let z1 = theta_nc[base + 1];
        theta_c[base] = tau0 * z0;
        theta_c[base + 1] = tau1 * (l10 * z0 + l11 * z1);
        log_jac += theta_nc[2] + theta_nc[3] + l11.ln();
    }

    let mut t1 = Tape::new();
    let mut t2 = Tape::new();
    let mut g1 = vec![0.0; m_nc.dim()];
    let mut g2 = vec![0.0; m_c.dim()];
    let lp_nc = m_nc
        .log_prob_and_grad(&theta_nc, &mut t1, &mut g1)
        .unwrap_or_else(|e| unreachable!("{e}"));
    let lp_c = m_c
        .log_prob_and_grad(&theta_c, &mut t2, &mut g2)
        .unwrap_or_else(|e| unreachable!("{e}"));

    assert!(
        ((lp_nc - log_jac) - lp_c).abs() < 1e-11,
        "lp_nc - log_jac = {}, lp_c = {}",
        lp_nc - log_jac,
        lp_c
    );
}
