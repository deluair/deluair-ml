//! End-to-end sampling, exact conjugate posterior recovery, Pathfinder warm-start,
//! Dense mass matrix, ChEES-HMC, and brute-force LOO cross-validation tests.

use nuts_core::ad::Tape;
use nuts_core::chees::{run_chees_hmc, CheesConfig};
use nuts_core::error::Result;
use nuts_core::formula::{DataFrame, Parameterization};
use nuts_core::loo::psis_loo;
use nuts_core::math::{cholesky, cholesky_solve, dot, invert_spd_from_chol, Rng};
use nuts_core::model::{GlmmModel, GlmmSpec, Likelihood, LogPosterior, PriorConfig};
use nuts_core::nuts::{run_nuts, MetricKind, NutsConfig};
use nuts_core::pathfinder::{run_pathfinder, PathfinderConfig};
use std::f64::consts::PI;

struct CorrelatedMvn {
    dim: usize,
    mean: Vec<f64>,
    precision: Vec<f64>,
    names: Vec<String>,
}

impl CorrelatedMvn {
    fn new(mean: Vec<f64>, cov: &[f64]) -> Self {
        let dim = mean.len();
        let chol = cholesky(cov, dim).unwrap_or_else(|e| unreachable!("{e}"));
        let precision = invert_spd_from_chol(&chol, dim);
        let names = (0..dim).map(|i| format!("x_{i}")).collect();
        Self {
            dim,
            mean,
            precision,
            names,
        }
    }
}

impl LogPosterior for CorrelatedMvn {
    fn dim(&self) -> usize {
        self.dim
    }

    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn log_prob_and_grad(
        &self,
        theta: &[f64],
        _tape: &mut Tape,
        grad_out: &mut [f64],
    ) -> Result<f64> {
        let d = self.dim;
        let diff: Vec<f64> = (0..d).map(|i| theta[i] - self.mean[i]).collect();
        let mut prec_diff = vec![0.0; d];
        for i in 0..d {
            let mut s = 0.0;
            for (j, &dj) in diff.iter().enumerate() {
                s += self.precision[i * d + j] * dj;
            }
            prec_diff[i] = s;
            grad_out[i] = -s;
        }
        Ok(-0.5 * dot(&diff, &prec_diff))
    }
}

struct KnownNoiseNormalRegression {
    x: Vec<f64>,
    y: Vec<f64>,
    sigma: f64,
    prior_sd: f64,
    names: Vec<String>,
}

impl LogPosterior for KnownNoiseNormalRegression {
    fn dim(&self) -> usize {
        2
    }

    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn num_obs(&self) -> usize {
        self.y.len()
    }

    fn log_prob_and_grad(
        &self,
        theta: &[f64],
        _tape: &mut Tape,
        grad_out: &mut [f64],
    ) -> Result<f64> {
        let b0 = theta[0];
        let b1 = theta[1];
        let inv_s2 = 1.0 / (self.sigma * self.sigma);
        let inv_p2 = 1.0 / (self.prior_sd * self.prior_sd);

        let mut lp = -0.5 * (b0 * b0 + b1 * b1) * inv_p2;
        let mut g0 = -b0 * inv_p2;
        let mut g1 = -b1 * inv_p2;
        let c_norm = -0.5 * (2.0 * PI * self.sigma * self.sigma).ln();

        for (&xi, &yi) in self.x.iter().zip(self.y.iter()) {
            let res = yi - (b0 + b1 * xi);
            lp += c_norm - 0.5 * res * res * inv_s2;
            g0 += res * inv_s2;
            g1 += res * xi * inv_s2;
        }
        grad_out[0] = g0;
        grad_out[1] = g1;
        Ok(lp)
    }

    fn log_lik_pointwise(&self, theta: &[f64]) -> Result<Vec<f64>> {
        let b0 = theta[0];
        let b1 = theta[1];
        let inv_s2 = 1.0 / (self.sigma * self.sigma);
        let c_norm = -0.5 * (2.0 * PI * self.sigma * self.sigma).ln();
        Ok(self
            .x
            .iter()
            .zip(self.y.iter())
            .map(|(&xi, &yi)| {
                let res = yi - (b0 + b1 * xi);
                c_norm - 0.5 * res * res * inv_s2
            })
            .collect())
    }
}

fn conjugate_posterior_stats(
    x: &[f64],
    y: &[f64],
    sigma: f64,
    prior_sd: f64,
) -> ([f64; 2], [f64; 4]) {
    let inv_s2 = 1.0 / (sigma * sigma);
    let inv_p2 = 1.0 / (prior_sd * prior_sd);
    let mut xtx = [inv_p2, 0.0, 0.0, inv_p2];
    let mut xty = [0.0, 0.0];
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        xtx[0] += inv_s2;
        xtx[1] += xi * inv_s2;
        xtx[2] += xi * inv_s2;
        xtx[3] += xi * xi * inv_s2;
        xty[0] += yi * inv_s2;
        xty[1] += xi * yi * inv_s2;
    }
    let l = cholesky(&xtx, 2).unwrap_or_else(|e| unreachable!("{e}"));
    let mean = cholesky_solve(&l, &xty, 2);
    let cov = invert_spd_from_chol(&l, 2);
    ([mean[0], mean[1]], [cov[0], cov[1], cov[2], cov[3]])
}

#[test]
fn conjugate_normal_posterior_and_exact_loo_match() {
    let x: Vec<f64> = (0..12).map(|i| (i as f64 - 5.5) / 3.0).collect();
    let mut rng = Rng::from_seed(321);
    let sigma = 0.8;
    let prior_sd = 3.0;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 1.2 - 0.7 * xi + sigma * rng.normal01())
        .collect();

    let model = KnownNoiseNormalRegression {
        x: x.clone(),
        y: y.clone(),
        sigma,
        prior_sd,
        names: vec!["b0".to_string(), "b1".to_string()],
    };

    let (exact_mean, exact_cov) = conjugate_posterior_stats(&x, &y, sigma, prior_sd);
    let exact_sd0 = exact_cov[0].sqrt();
    let exact_sd1 = exact_cov[3].sqrt();

    let cfg = NutsConfig {
        num_chains: 4,
        num_warmup: 400,
        num_samples: 600,
        use_pathfinder: true,
        compute_loo: true,
        seed: 2026,
        ..NutsConfig::default()
    };
    let res = run_nuts(&model, &cfg).unwrap_or_else(|e| unreachable!("{e}"));

    assert_eq!(res.divergences.iter().sum::<usize>(), 0);
    for d in &res.diagnostics {
        assert!(d.split_rhat < 1.02, "rhat={}", d.split_rhat);
        assert!(d.bulk_ess > 400.0, "bulk_ess={}", d.bulk_ess);
        assert!(d.tail_ess > 400.0, "tail_ess={}", d.tail_ess);
    }

    assert!((res.diagnostics[0].mean - exact_mean[0]).abs() < 0.03);
    assert!((res.diagnostics[1].mean - exact_mean[1]).abs() < 0.03);
    assert!((res.diagnostics[0].sd - exact_sd0).abs() < 0.025);
    assert!((res.diagnostics[1].sd - exact_sd1).abs() < 0.025);

    // Brute-force exact leave-one-out predictive density:
    // y_i | y_{-i} ~ N(mu_{-i}^T x_i, sigma^2 + x_i^T Sigma_{-i} x_i)
    let mut exact_elpd_loo = 0.0;
    for i in 0..x.len() {
        let mut x_loo = Vec::with_capacity(x.len() - 1);
        let mut y_loo = Vec::with_capacity(y.len() - 1);
        for j in 0..x.len() {
            if j != i {
                x_loo.push(x[j]);
                y_loo.push(y[j]);
            }
        }
        let (m_i, cov_i) = conjugate_posterior_stats(&x_loo, &y_loo, sigma, prior_sd);
        let pred_mean = m_i[0] + m_i[1] * x[i];
        let pred_var = sigma * sigma + cov_i[0] + 2.0 * x[i] * cov_i[1] + x[i] * x[i] * cov_i[3];
        exact_elpd_loo +=
            -0.5 * (2.0 * PI * pred_var).ln() - 0.5 * (y[i] - pred_mean).powi(2) / pred_var;
    }

    let loo = res
        .loo
        .as_ref()
        .unwrap_or_else(|| unreachable!("missing loo"));
    assert!(
        (loo.elpd_loo - exact_elpd_loo).abs() < 0.25,
        "psis_elpd_loo={}, exact_elpd_loo={}",
        loo.elpd_loo,
        exact_elpd_loo
    );
    assert_eq!(loo.pareto_k_counts.very_bad, 0);

    // Also verify standalone psis_loo agrees
    let mut all_ll = Vec::new();
    for ch in &res.unconstrained_draws {
        for th in ch {
            all_ll.push(
                model
                    .log_lik_pointwise(th)
                    .unwrap_or_else(|e| unreachable!("{e}")),
            );
        }
    }
    let loo2 = psis_loo(&all_ll).unwrap_or_else(|e| unreachable!("{e}"));
    assert!((loo2.elpd_loo - loo.elpd_loo).abs() < 1e-12);
}

#[test]
fn dense_metric_nuts_and_chees_hmc_recover_correlated_mvn() {
    let mean = vec![1.0, -2.0, 0.5];
    let rho = 0.92;
    let cov = vec![
        1.0,
        rho,
        0.5 * rho,
        rho,
        1.0,
        0.5 * rho,
        0.5 * rho,
        0.5 * rho,
        1.0,
    ];
    let model = CorrelatedMvn::new(mean.clone(), &cov);

    let nuts_res = run_nuts(
        &model,
        &NutsConfig {
            num_chains: 4,
            num_warmup: 400,
            num_samples: 500,
            metric: MetricKind::Dense,
            use_pathfinder: true,
            seed: 42,
            ..NutsConfig::default()
        },
    )
    .unwrap_or_else(|e| unreachable!("{e}"));

    for (j, d) in nuts_res.diagnostics.iter().enumerate() {
        assert!(d.split_rhat < 1.02, "dense NUTS rhat={}", d.split_rhat);
        assert!(d.bulk_ess > 400.0, "dense NUTS ess={}", d.bulk_ess);
        assert!((d.mean - mean[j]).abs() < 0.08, "mean[{}]={}", j, d.mean);
        assert!((d.sd - 1.0).abs() < 0.08, "sd[{}]={}", j, d.sd);
    }

    let chees_res = run_chees_hmc(
        &model,
        &CheesConfig {
            num_chains: 8,
            num_warmup: 400,
            num_samples: 400,
            use_pathfinder: true,
            seed: 99,
            ..CheesConfig::default()
        },
    )
    .unwrap_or_else(|e| unreachable!("{e}"));

    for (j, d) in chees_res.diagnostics.iter().enumerate() {
        assert!(d.split_rhat < 1.02, "ChEES rhat={}", d.split_rhat);
        assert!(d.bulk_ess > 400.0, "ChEES ess={}", d.bulk_ess);
        assert!(
            (d.mean - mean[j]).abs() < 0.1,
            "ChEES mean[{}]={}",
            j,
            d.mean
        );
    }
}

#[test]
fn hierarchical_glmm_and_pathfinder_warmstart_superiority() {
    let mut rng = Rng::from_seed(9001);
    let n_groups = 10;
    let per_group = 15;
    let n = n_groups * per_group;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut grp = Vec::with_capacity(n);

    let b0_true = 1.5;
    let b1_true = -0.8;
    let tau0_true = 0.7;
    let tau1_true = 0.5;
    let sigma_true = 0.6;

    for g in 0..n_groups {
        let u0 = tau0_true * rng.normal01();
        let u1 = tau1_true * (0.4 * (u0 / tau0_true) + (1.0 - 0.16f64).sqrt() * rng.normal01());
        for _ in 0..per_group {
            let xi = rng.normal01();
            let yi = (b0_true + u0) + (b1_true + u1) * xi + sigma_true * rng.normal01();
            x.push(xi);
            y.push(yi);
            grp.push(format!("grp_{g}"));
        }
    }

    let mut df = DataFrame::new(n);
    df.add_numeric("x", x)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_numeric("y", y)
        .unwrap_or_else(|e| unreachable!("{e}"));
    df.add_categorical("group", grp)
        .unwrap_or_else(|e| unreachable!("{e}"));

    let model = GlmmModel::from_spec(
        &GlmmSpec {
            formula: "y ~ 1 + x + (1 + x | group)".to_string(),
            aux_formula: None,
            likelihood: Likelihood::Gaussian,
            parameterization: Parameterization::NonCentered,
            priors: PriorConfig::default(),
        },
        &df,
    )
    .unwrap_or_else(|e| unreachable!("{e}"));

    // Compare Pathfinder initial points against Uniform(-2, 2) random initialization
    let pf = run_pathfinder(
        &model,
        4,
        &PathfinderConfig {
            num_paths: 4,
            max_lbfgs_iters: 60,
            seed: 42,
            ..PathfinderConfig::default()
        },
    )
    .unwrap_or_else(|e| unreachable!("{e}"));

    let mut tape = Tape::new();
    let mut g_tmp = vec![0.0; model.dim()];
    let mut pf_lps = Vec::new();
    for pt in &pf.initial_points {
        pf_lps.push(
            model
                .log_prob_and_grad(pt, &mut tape, &mut g_tmp)
                .unwrap_or_else(|e| unreachable!("{e}")),
        );
    }
    let mean_pf_lp: f64 = pf_lps.iter().sum::<f64>() / (pf_lps.len() as f64);

    let mut rand_rng = Rng::from_seed(42);
    let mut rand_lps = Vec::new();
    for _ in 0..4 {
        let pt: Vec<f64> = (0..model.dim())
            .map(|_| (2.0 * rand_rng.uniform01() - 1.0) * 1.5)
            .collect();
        rand_lps.push(
            model
                .log_prob_and_grad(&pt, &mut tape, &mut g_tmp)
                .unwrap_or_else(|e| unreachable!("{e}")),
        );
    }
    let mean_rand_lp: f64 = rand_lps.iter().sum::<f64>() / (rand_lps.len() as f64);
    assert!(
        mean_pf_lp > mean_rand_lp + 20.0,
        "Pathfinder init lp={mean_pf_lp} should far exceed random init lp={mean_rand_lp}"
    );

    let res = run_nuts(
        &model,
        &NutsConfig {
            num_chains: 4,
            num_warmup: 400,
            num_samples: 400,
            target_accept: 0.9,
            use_pathfinder: true,
            compute_loo: true,
            seed: 77,
            ..NutsConfig::default()
        },
    )
    .unwrap_or_else(|e| unreachable!("{e}"));

    assert_eq!(res.divergences.iter().sum::<usize>(), 0);
    for d in &res.diagnostics {
        assert!(d.split_rhat < 1.03, "{} rhat={}", d.name, d.split_rhat);
        assert!(d.bulk_ess > 200.0, "{} bulk_ess={}", d.name, d.bulk_ess);
    }
    let loo = res
        .loo
        .as_ref()
        .unwrap_or_else(|| unreachable!("missing loo"));
    assert!(loo.elpd_loo.is_finite());
    assert!(loo.p_loo > 0.0 && loo.p_loo < 30.0);
}
