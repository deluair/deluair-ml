use hmcsmc_core::diag::{fit_gpd_zhang_stephens_raw, summarize_parameter};
use hmcsmc_core::math::Rng;
use hmcsmc_core::{
    eval_soa_batch, eval_tape_fn, log_bayes_factor, psis_loo, run_advi, run_chees, run_nuts,
    run_pathfinder, run_smc, AdviConfig, AdviFamily, BayesianLogisticModel, BimodalMixtureModel,
    CheesConfig, ClosureModel, ConjugateNormalModel, EightSchoolsModel, GraphModel,
    HorseshoeRegressionModel, MetricType, MutationKernel, MvNormalLkjModel, NutsConfig,
    PathfinderConfig, ProbModel, ResamplingMethod, SmcConfig, Tape, ViOptimizer,
};

fn check_ad_vs_fd<F>(q: &[f64], f: F, tol: f64)
where
    F: Fn(&mut Tape, &[hmcsmc_core::Var]) -> hmcsmc_core::HmcSmcResult<hmcsmc_core::Var> + Copy,
{
    let d = q.len();
    let mut tape = Tape::with_capacity(256);
    let mut grad = vec![0.0; d];
    let _val = eval_tape_fn(&mut tape, q, &mut grad, f).expect("tape forward/backward failed");

    let eps = 1e-5;
    let mut dummy = vec![0.0; d];
    for j in 0..d {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[j] += eps;
        qm[j] -= eps;
        let fp = eval_tape_fn(&mut tape, &qp, &mut dummy, f).expect("fd+ failed");
        let fm = eval_tape_fn(&mut tape, &qm, &mut dummy, f).expect("fd- failed");
        let fd = (fp - fm) / (2.0 * eps);
        let scale = grad[j].abs().max(1.0);
        let rel_diff = (grad[j] - fd).abs() / scale;
        assert!(
            rel_diff <= tol,
            "AD vs FD mismatch at index {j}: ad={}, fd={fd}, rel_diff={rel_diff}",
            grad[j]
        );
    }
}

#[test]
fn test_ad_gradients_vs_finite_differences() {
    // 1. Transcendental, special functions, and bijectors
    check_ad_vs_fd(
        &[0.4, -0.7, 1.3, 0.25, -0.6, 0.9],
        |tape, v| {
            let e = tape.exp(v[0]);
            let s = tape.sigmoid(v[1]);
            let sp = tape.log1p_exp(v[2]);
            let erf_v = tape.erf(v[3]);
            let at = tape.atan(v[4]);
            let lg_arg = tape.exp(v[5]);
            let lg = tape.lgamma(lg_arg);
            let t1 = tape.mul(e, s);
            let t2 = tape.add(t1, sp);
            let t3 = tape.sub(t2, erf_v);
            let t4 = tape.add(t3, at);
            let (b, ladj_b) = tape.constrain_bounded(v[1], -2.0, 3.0)?;
            let t5 = tape.add(t4, lg);
            let t6 = tape.add(t5, b);
            Ok(tape.add(t6, ladj_b))
        },
        1e-8,
    );

    // 2. Simplex + LKJ Cholesky bijectors and densities
    check_ad_vs_fd(
        &[0.3, -0.4, 0.2, -0.15, 0.5],
        |tape, v| {
            let (simp, ladj_s) = tape.constrain_simplex(&v[0..2]);
            let (l_corr, ladj_c) = tape.constrain_corr_chol(&v[2..5], 3)?;
            let lkj = tape.lkj_corr_chol_lpdf(&l_corr, 3, 2.5)?;
            let p_beta = tape.beta_lpdf(simp[0], 2.0, 3.0)?;
            let s1 = tape.add(ladj_s, ladj_c);
            let s2 = tape.add(s1, lkj);
            Ok(tape.add(s2, p_beta))
        },
        1e-8,
    );

    // 3. Student-t, Gamma, InvGamma, Binomial-Logit, Poisson-Log
    check_ad_vs_fd(
        &[0.6, -0.3, 0.8, 0.2],
        |tape, v| {
            let (x_pos, ladj) = tape.constrain_positive(v[0]);
            let g_lp = tape.gamma_lpdf(x_pos, 2.5, 1.5)?;
            let ig_lp = tape.inv_gamma_lpdf(x_pos, 3.0, 2.0)?;
            let zero = tape.constant(0.0);
            let one = tape.constant(1.0);
            let st = tape.student_t_lpdf(v[1], 4.0, zero, one)?;
            let bin = tape.binomial_logit_lpmf(7.0, 12.0, v[2]);
            let pois = tape.poisson_log_lpmf(4.0, v[3]);
            Ok(tape.sum(&[ladj, g_lp, ig_lp, st, bin, pois]))
        },
        1e-8,
    );

    // 4. All preset models AD vs FD
    let models: Vec<Box<dyn ProbModel>> = vec![
        Box::new(ConjugateNormalModel::default_instance()),
        Box::new(EightSchoolsModel::classic(false)),
        Box::new(EightSchoolsModel::classic(true)),
        Box::new(BayesianLogisticModel::synthetic(40, 4, 7).expect("logistic synthetic")),
        Box::new(HorseshoeRegressionModel::synthetic(30, 4, 8).expect("horseshoe synthetic")),
        Box::new(MvNormalLkjModel::synthetic(25, 3, 9).expect("lkj synthetic")),
        Box::new(BimodalMixtureModel::default_instance()),
    ];
    let mut tape = Tape::with_capacity(512);
    let eps = 1e-5;
    for m in &models {
        let d = m.dim();
        let q: Vec<f64> = (0..d).map(|i| 0.1 * ((i as f64) - 1.0) * 0.25).collect();
        let mut grad = vec![0.0; d];
        let _ = m
            .log_prob_grad(&mut tape, &q, &mut grad)
            .expect("grad failed");
        let mut dummy = vec![0.0; d];
        for j in 0..d {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[j] += eps;
            qm[j] -= eps;
            let fp = m.log_prob_grad(&mut tape, &qp, &mut dummy).expect("fp");
            let fm = m.log_prob_grad(&mut tape, &qm, &mut dummy).expect("fm");
            let fd = (fp - fm) / (2.0 * eps);
            let scale = grad[j].abs().max(1.0);
            let rel_diff = (grad[j] - fd).abs() / scale;
            assert!(
                rel_diff <= 1e-8,
                "model {} dim {j}: ad={}, fd={fd}, rel_diff={rel_diff}",
                m.name(),
                grad[j]
            );
        }
        // Also verify Wengert tape matches log_prob_grad directly
        let mut grad_tape = vec![0.0; d];
        let val_tape = eval_tape_fn(&mut tape, &q, &mut grad_tape, |t, vars| {
            m.log_prob_tape(t, vars)
        })
        .expect("tape eval");
        let val_direct = m
            .log_prob_grad(&mut tape, &q, &mut dummy)
            .expect("direct eval");
        assert!((val_tape - val_direct).abs() <= 1e-11);
        for j in 0..d {
            assert!((grad_tape[j] - grad[j]).abs() <= 1e-11);
        }
    }
}

#[test]
fn test_conjugate_exact_posterior_and_marginal_likelihood() {
    let model = ConjugateNormalModel::default_instance();
    let exact_mean = model.exact_posterior_mean();
    let exact_sd = model.exact_posterior_sd();
    let exact_log_z = model.exact_log_marginal_likelihood();

    // Dynamic NUTS
    let nuts = run_nuts(
        &model,
        &NutsConfig {
            n_chains: 4,
            n_warmup: 500,
            n_samples: 1000,
            seed: 101,
            threads: 2,
            compute_loo: true,
            ..NutsConfig::default()
        },
        None,
    )
    .expect("NUTS failed");
    assert!((nuts.diagnostics[0].mean - exact_mean).abs() < 0.02);
    assert!((nuts.diagnostics[0].sd - exact_sd).abs() < 0.02);
    assert!(nuts.diagnostics[0].rhat < 1.02);

    // ChEES-HMC
    let chees = run_chees(
        &model,
        &CheesConfig {
            n_chains: 64,
            n_warmup: 200,
            n_samples: 200,
            seed: 202,
            threads: 2,
            ..CheesConfig::default()
        },
        None,
    )
    .expect("ChEES-HMC failed");
    assert!((chees.diagnostics[0].mean - exact_mean).abs() < 0.02);
    assert!((chees.diagnostics[0].sd - exact_sd).abs() < 0.02);
    assert!(chees.diagnostics[0].rhat < 1.02);

    // Herbst-Schorfheide Tempered SMC (HMC + RWMH) & Bayes factor
    let smc_hmc = run_smc(
        &model,
        &SmcConfig {
            n_particles: 100_000,
            ess_target_ratio: 0.85,
            mutation_kernel: MutationKernel::Hmc,
            n_mutation_steps: 3,
            resampling: ResamplingMethod::Systematic,
            seed: 303,
            threads: 0,
            ..SmcConfig::default()
        },
    )
    .expect("SMC HMC failed");
    let smc_log_z_rel_err =
        (smc_hmc.log_marginal_likelihood - exact_log_z).abs() / exact_log_z.abs();
    assert!(
        smc_log_z_rel_err <= 1e-3 && (smc_hmc.log_marginal_likelihood - exact_log_z).abs() < 0.02,
        "SMC log_z={} vs exact={exact_log_z} (rel_err={smc_log_z_rel_err})",
        smc_hmc.log_marginal_likelihood
    );
    assert!((smc_hmc.summaries[0].mean - exact_mean).abs() < 0.02);

    let alt_model = ConjugateNormalModel::new(0.0, 5.0, model.sigma_obs, model.y.clone())
        .expect("alt conjugate");
    let exact_log_bf = exact_log_z - alt_model.exact_log_marginal_likelihood();
    let smc_alt = run_smc(
        &alt_model,
        &SmcConfig {
            n_particles: 100_000,
            ess_target_ratio: 0.85,
            mutation_kernel: MutationKernel::Rwmh,
            n_mutation_steps: 6,
            resampling: ResamplingMethod::Stratified,
            seed: 404,
            threads: 0,
            ..SmcConfig::default()
        },
    )
    .expect("SMC RWMH failed");
    let log_bf = log_bayes_factor(&smc_hmc, &smc_alt);
    assert!(
        (log_bf - exact_log_bf).abs() <= 0.015,
        "SMC log_bf={log_bf} vs exact={exact_log_bf}"
    );
}

#[test]
fn test_eight_schools_hmc_smc_and_psis_loo() {
    let nc = EightSchoolsModel::classic(false);
    let nuts = run_nuts(
        &nc,
        &NutsConfig {
            n_chains: 4,
            n_warmup: 600,
            n_samples: 600,
            metric: MetricType::Dense,
            seed: 55,
            threads: 2,
            compute_loo: true,
            ..NutsConfig::default()
        },
        None,
    )
    .expect("Eight Schools NUTS failed");

    let mu_diag = &nuts.diagnostics[0];
    let tau_diag = &nuts.diagnostics[1];
    assert!(mu_diag.rhat < 1.05, "mu rhat={}", mu_diag.rhat);
    assert!(tau_diag.rhat < 1.05, "tau rhat={}", tau_diag.rhat);
    assert!(mu_diag.ess_bulk > 400.0, "mu ess={}", mu_diag.ess_bulk);
    assert!(
        tau_diag.ess_tail > 200.0,
        "tau tail ess={}",
        tau_diag.ess_tail
    );
    assert!((mu_diag.mean - 4.4).abs() < 1.5, "mu mean={}", mu_diag.mean);
    assert!(
        (tau_diag.mean - 3.6).abs() < 1.5,
        "tau mean={}",
        tau_diag.mean
    );
    let total_div: usize = nuts.divergences.iter().sum();
    assert!(total_div <= 5, "unexpected divergences: {total_div}");
    let loo = nuts.psis_loo.as_ref().expect("PSIS-LOO missing");
    assert!(loo.elpd_loo.is_finite() && loo.p_loo > 0.0);

    let smc = run_smc(
        &nc,
        &SmcConfig {
            n_particles: 4096,
            mutation_kernel: MutationKernel::Hmc,
            seed: 66,
            threads: 2,
            ..SmcConfig::default()
        },
    )
    .expect("Eight Schools SMC failed");
    assert!(
        (smc.summaries[0].mean - mu_diag.mean).abs() < 0.8,
        "SMC mu={} vs NUTS mu={}",
        smc.summaries[0].mean,
        mu_diag.mean
    );
}

#[test]
fn test_bimodal_smc_mode_recovery_and_marginal_likelihood() {
    let bimodal = BimodalMixtureModel::default_instance();
    let exact_log_z = bimodal.exact_log_marginal_likelihood();
    let smc = run_smc(
        &bimodal,
        &SmcConfig {
            n_particles: 4096,
            mutation_kernel: MutationKernel::Rwmh,
            n_mutation_steps: 4,
            seed: 777,
            threads: 2,
            ..SmcConfig::default()
        },
    )
    .expect("Bimodal SMC failed");

    // Symmetric modes at +/- 3.5 => posterior mean ~ 0.0 and SD ~ 3.5
    assert!(
        smc.summaries[0].mean.abs() < 0.45,
        "bimodal mean={} not symmetric",
        smc.summaries[0].mean
    );
    assert!(
        (smc.summaries[0].sd - 3.4).abs() < 0.5,
        "bimodal sd={} failed to span both modes",
        smc.summaries[0].sd
    );
    assert!(
        (smc.log_marginal_likelihood - exact_log_z).abs() < 0.05,
        "bimodal log_z={} vs exact={exact_log_z}",
        smc.log_marginal_likelihood
    );
}

#[test]
fn test_pathfinder_advi_ordering_and_warmstart() {
    let lkj = MvNormalLkjModel::synthetic(60, 3, 24680).expect("lkj");
    let advi_mf = run_advi(
        &lkj,
        &AdviConfig {
            family: AdviFamily::MeanField,
            optimizer: ViOptimizer::Adam,
            n_iters: 700,
            seed: 111,
            ..AdviConfig::default()
        },
    )
    .expect("ADVI MF failed");
    let advi_fr = run_advi(
        &lkj,
        &AdviConfig {
            family: AdviFamily::FullRank,
            optimizer: ViOptimizer::Adam,
            n_iters: 700,
            seed: 111,
            ..AdviConfig::default()
        },
    )
    .expect("ADVI FR failed");
    let advi_rms = run_advi(
        &lkj,
        &AdviConfig {
            family: AdviFamily::MeanField,
            optimizer: ViOptimizer::RmsProp,
            n_iters: 500,
            seed: 111,
            ..AdviConfig::default()
        },
    )
    .expect("ADVI RMSProp failed");

    assert!(advi_mf.elbo.is_finite() && advi_fr.elbo.is_finite() && advi_rms.elbo.is_finite());
    assert!(
        advi_fr.elbo >= advi_mf.elbo - 0.5,
        "FullRank ELBO {} should match or exceed MeanField ELBO {}",
        advi_fr.elbo,
        advi_mf.elbo
    );

    let pf = run_pathfinder(
        &lkj,
        &PathfinderConfig {
            n_paths: 6,
            n_output_draws: 8,
            seed: 222,
            threads: 2,
            ..PathfinderConfig::default()
        },
    )
    .expect("Pathfinder failed");
    assert!(pf.best_elbo.is_finite() && pf.pareto_k.is_finite());

    // Warm-start NUTS from Pathfinder draws
    let nuts_ws = run_nuts(
        &lkj,
        &NutsConfig {
            n_chains: 8,
            n_warmup: 200,
            n_samples: 200,
            seed: 333,
            threads: 2,
            ..NutsConfig::default()
        },
        Some(&pf.unconstrained_draws),
    )
    .expect("warmstart NUTS failed");
    assert!(nuts_ws.diagnostics.iter().all(|d| d.rhat < 1.05));
}

#[test]
fn test_psis_loo_vs_exact_conjugate_loo() {
    let conj = ConjugateNormalModel::default_instance();
    let n_obs = conj.n_obs();
    let mut exact_loo = 0.0;
    for i in 0..n_obs {
        let sub_y: Vec<f64> = conj
            .y
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| if i != j { Some(v) } else { None })
            .collect();
        let sub_m =
            ConjugateNormalModel::new(conj.mu0, conj.sigma0, conj.sigma_obs, sub_y).expect("sub_m");
        let pm = sub_m.exact_posterior_mean();
        let psd = sub_m.exact_posterior_sd();
        let pvar = psd * psd + conj.sigma_obs * conj.sigma_obs;
        let z = (conj.y[i] - pm) / pvar.sqrt();
        exact_loo += -0.5 * (2.0 * std::f64::consts::PI * pvar).ln() - 0.5 * z * z;
    }

    let nuts = run_nuts(
        &conj,
        &NutsConfig {
            n_chains: 4,
            n_warmup: 400,
            n_samples: 1000,
            seed: 99,
            threads: 2,
            ..NutsConfig::default()
        },
        None,
    )
    .expect("conj nuts");
    let s = nuts.unconstrained_draws.len() * nuts.unconstrained_draws[0].len();
    let mut ll = vec![0.0; s * n_obs];
    let mut idx = 0;
    for ch in &nuts.unconstrained_draws {
        for dr in ch {
            conj.log_lik_pointwise(dr, &mut ll[idx * n_obs..(idx + 1) * n_obs])
                .expect("ll");
            idx += 1;
        }
    }
    let res = psis_loo(&ll, s, n_obs).expect("psis_loo");
    assert!(
        (res.elpd_loo - exact_loo).abs() < 0.1,
        "psis_loo={} vs exact_loo={exact_loo}",
        res.elpd_loo
    );
    assert_eq!(res.n_high_pareto_k, 0);
}

#[test]
fn test_json_graph_model_closure_model_and_soa_batch() {
    let spec = r#"{
        "name": "poisson_test",
        "parameters": [
            {"name": "alpha", "constraint": "real", "prior": {"dist": "normal", "mu": 0.0, "sigma": 2.0}},
            {"name": "beta1", "constraint": "real", "prior": {"dist": "normal", "mu": 0.0, "sigma": 2.0}}
        ],
        "likelihood": {
            "type": "poisson_log_linear",
            "intercept": "alpha",
            "betas": ["beta1"],
            "x": [[-1.0], [0.0], [0.5], [1.0], [1.5]],
            "y": [1, 2, 3, 5, 7]
        }
    }"#;
    let gm = GraphModel::from_json_str(spec).expect("valid JSON spec");
    let nuts = run_nuts(
        &gm,
        &NutsConfig {
            n_chains: 2,
            n_warmup: 300,
            n_samples: 300,
            seed: 12,
            threads: 1,
            compute_loo: true,
            ..NutsConfig::default()
        },
        None,
    )
    .expect("GraphModel NUTS failed");
    assert!(nuts.diagnostics[1].mean > 0.3);

    // Custom ClosureModel
    let custom = ClosureModel::new(
        "rosenbrock_2d",
        2,
        vec!["x".to_string(), "y".to_string()],
        |tape, q| {
            let zero = tape.constant(0.0);
            let ten = tape.constant(10.0);
            let p0 = tape.normal_lpdf(q[0], zero, ten);
            let p1 = tape.normal_lpdf(q[1], zero, ten);
            Ok(tape.add(p0, p1))
        },
        |tape, q| {
            let one = tape.constant(1.0);
            let diff1 = tape.sub(one, q[0]);
            let t1 = tape.square(diff1);
            let x2 = tape.square(q[0]);
            let diff2 = tape.sub(q[1], x2);
            let sq2 = tape.square(diff2);
            let t2 = tape.mul_const(sq2, 20.0);
            let sum = tape.add(t1, t2);
            Ok(tape.neg(sum))
        },
        1.0,
    )
    .expect("ClosureModel");
    let cm_res = run_chees(
        &custom,
        &CheesConfig {
            n_chains: 32,
            n_warmup: 200,
            n_samples: 200,
            seed: 88,
            threads: 2,
            ..CheesConfig::default()
        },
        None,
    )
    .expect("ClosureModel ChEES failed");
    assert!(cm_res.diagnostics[0].mean.is_finite());

    // SoA batch parity: threads=1 vs threads=4
    let logistic = BayesianLogisticModel::synthetic(100, 6, 42).expect("logistic");
    let d = logistic.dim();
    let n_chains = 64;
    let q_soa: Vec<f64> = (0..(d * n_chains))
        .map(|i| 0.05 * ((i % 13) as f64 - 6.0))
        .collect();
    let mut lp1 = vec![0.0; n_chains];
    let mut g1 = vec![0.0; d * n_chains];
    let mut lp4 = vec![0.0; n_chains];
    let mut g4 = vec![0.0; d * n_chains];
    eval_soa_batch(&q_soa, d, n_chains, 1, &mut lp1, &mut g1, |t, q, g| {
        logistic.log_prob_grad(t, q, g)
    })
    .expect("soa 1");
    eval_soa_batch(&q_soa, d, n_chains, 4, &mut lp4, &mut g4, |t, q, g| {
        logistic.log_prob_grad(t, q, g)
    })
    .expect("soa 4");
    for i in 0..n_chains {
        assert!((lp1[i] - lp4[i]).abs() <= 1e-12);
    }
    for i in 0..(d * n_chains) {
        assert!((g1[i] - g4[i]).abs() <= 1e-12);
    }

    // Error handling checks
    assert!(GraphModel::from_json_str("{bad json").is_err());
    assert!(ConjugateNormalModel::new(0.0, -1.0, 1.0, vec![1.0]).is_err());
    assert!(run_nuts(
        &gm,
        &NutsConfig {
            n_chains: 0,
            ..NutsConfig::default()
        },
        None
    )
    .is_err());
    assert!(run_smc(
        &gm,
        &SmcConfig {
            n_particles: 4,
            ..SmcConfig::default()
        }
    )
    .is_err());
}

#[test]
fn test_zhang_stephens_gpd_and_psis_pareto_k() {
    // 1. Exact < 1e-10 parity against Python/SciPy Zhang-Stephens GPD reference
    let z_heavy: Vec<f64> = (0..80)
        .map(|i| (1.0 - ((i as f64) + 0.5) / 80.0).powf(-0.85) - 1.0)
        .collect();
    let (k_h, s_h) = fit_gpd_zhang_stephens_raw(&z_heavy);
    assert!(
        (k_h - 0.841_442_475_585_866_2).abs() < 1e-10,
        "heavy k_hat={k_h}"
    );
    assert!(
        (s_h - 0.850_446_562_457_847_6).abs() < 1e-10,
        "heavy sigma={s_h}"
    );

    let z_light: Vec<f64> = (0..80)
        .map(|i| -(1.0 - ((i as f64) + 0.5) / 80.0).ln())
        .collect();
    let (k_l, s_l) = fit_gpd_zhang_stephens_raw(&z_light);
    assert!(
        (k_l - 0.027_483_068_111_391_572).abs() < 1e-10,
        "light k_hat={k_l}"
    );
    assert!(
        (s_l - 0.969_489_059_861_333_6).abs() < 1e-10,
        "light sigma={s_l}"
    );

    // 2. psis_loo detects k_hat > 0.7 (n_high_pareto_k > 0) on heavy-tailed outlier obs
    //    and k_hat < 0.5 on well-behaved obs (never hardcoded to 0.5)
    let n_draws = 400;
    let n_obs = 2;
    let mut ll = vec![0.0; n_draws * n_obs];
    for s in 0..n_draws {
        let p = ((s as f64) + 0.5) / (n_draws as f64);
        // Obs 0: well-behaved tight log-likelihood variation -> small k < 0.5
        ll[s * n_obs] = -1.0 - 0.08 * (2.0 * std::f64::consts::PI * p).cos();
        // Obs 1: extreme tail draws where importance ratio exp(-ll) follows Pareto(k ~ 1.1)
        let w_tail = (1.0 - p).powf(-1.1);
        ll[s * n_obs + 1] = -w_tail.ln();
    }
    let res = psis_loo(&ll, n_draws, n_obs).expect("psis_loo heavy vs light");
    assert!(
        res.pareto_k[0] < 0.5 && (res.pareto_k[0] - 0.5).abs() > 0.05,
        "well-behaved obs pareto_k={} should be < 0.5 and not stuck at 0.5",
        res.pareto_k[0]
    );
    assert!(
        res.pareto_k[1] > 0.7,
        "heavy-tailed outlier obs pareto_k={} should exceed 0.7",
        res.pareto_k[1]
    );
    assert!(res.n_high_pareto_k >= 1);
}

#[test]
fn test_min_draws_and_bounds_guards() {
    let ch_7 = [1.0; 7];
    assert!(summarize_parameter("p", &[&ch_7, &ch_7]).is_err());

    let c1 = [1.0, 2.0, 1.5, 2.5, 1.2, 2.2, 1.8, 2.0];
    let c2 = [1.1, 2.1, 1.4, 2.4, 1.3, 2.3, 1.7, 2.1];
    let ok8 = summarize_parameter("p", &[&c1, &c2]).expect("n_draws=8 must succeed");
    assert!(ok8.rhat.is_finite() && ok8.ess_bulk.is_finite() && ok8.ess_tail.is_finite());

    let conj = ConjugateNormalModel::default_instance();
    assert!(run_nuts(
        &conj,
        &NutsConfig {
            n_chains: 2,
            n_warmup: 50,
            n_samples: 7,
            ..NutsConfig::default()
        },
        None
    )
    .is_err());
    assert!(run_chees(
        &conj,
        &CheesConfig {
            n_chains: 4,
            n_warmup: 20,
            n_samples: 7,
            ..CheesConfig::default()
        },
        None
    )
    .is_err());
    assert!(run_chees(
        &conj,
        &CheesConfig {
            n_chains: 4,
            n_warmup: 20,
            n_samples: 8,
            max_leapfrog: 0,
            ..CheesConfig::default()
        },
        None
    )
    .is_err());

    // GraphModel::log_lik_pointwise dimension guards + continuous Gamma/Beta/InvGamma/StudentT priors
    let spec = r#"{
        "name": "cont_priors",
        "parameters": [
            {"name": "g", "constraint": "positive", "prior": {"dist": "gamma", "alpha": 0.5, "beta": 1.5}},
            {"name": "ig", "constraint": "positive", "prior": {"dist": "inv_gamma", "alpha": 2.5, "beta": 2.0}},
            {"name": "b", "constraint": "bounded", "lower": 0.0, "upper": 1.0, "prior": {"dist": "beta", "alpha": 0.7, "beta": 2.3}},
            {"name": "st", "constraint": "real", "prior": {"dist": "student_t", "nu": 3.5, "mu": 0.0, "sigma": 1.0}}
        ],
        "likelihood": {
            "type": "normal_mean",
            "param": "st",
            "sigma": 1.0,
            "y": [0.1, -0.2, 0.3]
        }
    }"#;
    let gm = GraphModel::from_json_str(spec).expect("cont_priors JSON");
    let mut bad_out = [0.0; 2];
    assert!(gm
        .log_lik_pointwise(&[0.0, 0.0, 0.0, 0.0], &mut bad_out)
        .is_err());
    let mut good_out = [0.0; 3];
    assert!(gm
        .log_lik_pointwise(&[0.0, 0.0, 0.0], &mut good_out)
        .is_err());
    assert!(gm
        .log_lik_pointwise(&[0.0, 0.0, 0.0, 0.0], &mut good_out)
        .is_ok());

    // Check continuous Gamma(0.5, 1.5) prior sampling mean == alpha / beta = 1/3
    let mut rng = Rng::new(777);
    let mut draw = [0.0; 4];
    let mut g_sum = 0.0;
    let n_mc = 4000;
    for _ in 0..n_mc {
        gm.sample_prior(&mut rng, &mut draw).expect("sample_prior");
        let c = gm.to_constrained(&draw);
        assert!(c.iter().all(|v| v.is_finite()));
        g_sum += c[0];
    }
    let g_mean = g_sum / (n_mc as f64);
    assert!(
        (g_mean - (0.5 / 1.5)).abs() < 0.04,
        "continuous Gamma(0.5, 1.5) mean={g_mean} vs 0.3333"
    );

    // Extreme |u| > 37 in constrain_bounded must stay finite (no -inf underflow)
    let mut tape = Tape::with_capacity(64);
    for &u_val in &[-100.0_f64, 100.0_f64] {
        let mut grad = [0.0; 1];
        let val = eval_tape_fn(&mut tape, &[u_val], &mut grad, |t, v| {
            let (_x, ladj) = t.constrain_bounded(v[0], -2.0, 5.0)?;
            Ok(ladj)
        })
        .expect("extreme bounded bijector must remain finite");
        assert!(val.is_finite() && grad[0].is_finite());
    }
}
