//! Probabilistic model graph, JSON AST/DAG model DSL, preset Bayesian models, and custom closure support.

use crate::ad::{eval_tape_fn, Tape, Var};
use crate::error::{HmcSmcError, HmcSmcResult};
use crate::json::JsonValue;
use crate::math::{ln_gamma, log1p_exp, log_sum_exp, Rng, LN_SQRT_2PI, PI};

/// Differentiable Bayesian model interface supporting AD gradients, tempered SMC, prior sampling,
/// and pointwise log-likelihoods for PSIS-LOO.
pub trait ProbModel: Sync {
    /// Human-readable model identifier.
    fn name(&self) -> &str;

    /// Unconstrained parameter dimension.
    fn dim(&self) -> usize;

    /// Number of observations (for pointwise PSIS-LOO; `0` if likelihood-free target).
    fn n_obs(&self) -> usize;

    /// Parameter names in constrained/reporting space.
    fn param_names(&self) -> Vec<String>;

    /// Builds the differentiable log-prior (plus bijector log-abs-det-Jacobian) on `tape`.
    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var>;

    /// Builds the differentiable total log-likelihood on `tape`.
    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var>;

    /// Builds the differentiable total log-posterior (`log_prior + log_lik`) on `tape`.
    fn log_prob_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        let lp = self.log_prior_tape(tape, q)?;
        let ll = self.log_lik_tape(tape, q)?;
        Ok(tape.add(lp, ll))
    }

    /// Evaluates full log-posterior and gradient w.r.t. unconstrained `q`.
    fn log_prob_grad(&self, tape: &mut Tape, q: &[f64], grad: &mut [f64]) -> HmcSmcResult<f64> {
        eval_tape_fn(tape, q, grad, |t, vars| self.log_prob_tape(t, vars))
    }

    /// Evaluates tempered log-density `log_prior(q) + phi * log_lik(q)` and its gradient,
    /// returning `(tempered_logp, log_prior, log_lik)`.
    fn log_tempered_grad(
        &self,
        tape: &mut Tape,
        q: &[f64],
        phi: f64,
        grad: &mut [f64],
    ) -> HmcSmcResult<(f64, f64, f64)> {
        tape.reset();
        let vars = tape.vars(q);
        let lp_var = self.log_prior_tape(tape, &vars)?;
        let ll_var = self.log_lik_tape(tape, &vars)?;
        let lp_val = tape.val(lp_var);
        let ll_val = tape.val(ll_var);
        let target = if (phi - 1.0).abs() < 1e-15 {
            tape.add(lp_var, ll_var)
        } else if phi.abs() < 1e-15 {
            lp_var
        } else {
            let scaled_ll = tape.mul_const(ll_var, phi);
            tape.add(lp_var, scaled_ll)
        };
        let total = tape.backward(target, &vars, grad)?;
        Ok((total, lp_val, ll_val))
    }

    /// Evaluates `log_prior(q)` and `log_lik(q)` without backpropagation (for SMC reweighting).
    fn log_prior_and_lik(&self, tape: &mut Tape, q: &[f64]) -> HmcSmcResult<(f64, f64)> {
        tape.reset();
        let vars = tape.vars(q);
        let lp_var = self.log_prior_tape(tape, &vars)?;
        let ll_var = self.log_lik_tape(tape, &vars)?;
        let lp = tape.val(lp_var);
        let ll = tape.val(ll_var);
        if !lp.is_finite() || !ll.is_finite() {
            return Err(HmcSmcError::NumericalFailure(
                "non-finite log_prior or log_lik".to_string(),
            ));
        }
        Ok((lp, ll))
    }

    /// Evaluates per-observation log-likelihoods `log p(y_i | q)` for PSIS-LOO.
    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> HmcSmcResult<()>;

    /// Pointwise likelihood for a contiguous range. Large models can override to avoid
    /// computing unused observations when PSIS processes a block of columns.
    fn log_lik_block(&self, q: &[f64], start: usize, out: &mut [f64]) -> HmcSmcResult<()> {
        if start > self.n_obs() || out.len() > self.n_obs() - start {
            return Err(HmcSmcError::DimensionMismatch("likelihood block".into()));
        }
        if out.len() == self.n_obs() {
            return self.log_lik_pointwise(q, out);
        }
        let mut full = vec![0.; self.n_obs()];
        self.log_lik_pointwise(q, &mut full)?;
        out.copy_from_slice(&full[start..start + out.len()]);
        Ok(())
    }

    /// Draws an exact sample from the unconstrained prior $p_q(q)$ (for SMC $\phi_0 = 0$).
    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()>;

    /// Maps unconstrained coordinates `q` to constrained reporting coordinates.
    fn to_constrained(&self, q: &[f64]) -> Vec<f64> {
        q.to_vec()
    }
}

/// Custom closure-based probabilistic model evaluated directly via [`Tape`].
pub struct ClosureModel<F, G>
where
    F: Fn(&mut Tape, &[Var]) -> HmcSmcResult<Var> + Sync,
    G: Fn(&mut Tape, &[Var]) -> HmcSmcResult<Var> + Sync,
{
    model_name: String,
    dim: usize,
    names: Vec<String>,
    prior_fn: F,
    lik_fn: G,
    prior_sd: f64,
}

impl<F, G> ClosureModel<F, G>
where
    F: Fn(&mut Tape, &[Var]) -> HmcSmcResult<Var> + Sync,
    G: Fn(&mut Tape, &[Var]) -> HmcSmcResult<Var> + Sync,
{
    /// Constructs a custom closure-backed AD model with explicit prior and likelihood tape builders.
    pub fn new(
        name: impl Into<String>,
        dim: usize,
        names: Vec<String>,
        prior_fn: F,
        lik_fn: G,
        prior_sd: f64,
    ) -> HmcSmcResult<Self> {
        if dim == 0 || names.len() != dim {
            return Err(HmcSmcError::DimensionMismatch(
                "ClosureModel dim must be > 0 and match names.len()".to_string(),
            ));
        }
        Ok(Self {
            model_name: name.into(),
            dim,
            names,
            prior_fn,
            lik_fn,
            prior_sd: prior_sd.max(1e-3),
        })
    }
}

impl<F, G> ProbModel for ClosureModel<F, G>
where
    F: Fn(&mut Tape, &[Var]) -> HmcSmcResult<Var> + Sync,
    G: Fn(&mut Tape, &[Var]) -> HmcSmcResult<Var> + Sync,
{
    fn name(&self) -> &str {
        &self.model_name
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn n_obs(&self) -> usize {
        0
    }

    fn param_names(&self) -> Vec<String> {
        self.names.clone()
    }

    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        (self.prior_fn)(tape, q)
    }

    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        (self.lik_fn)(tape, q)
    }

    fn log_lik_pointwise(&self, _q: &[f64], out: &mut [f64]) -> HmcSmcResult<()> {
        out.fill(0.0);
        Ok(())
    }

    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != self.dim {
            return Err(HmcSmcError::DimensionMismatch(
                "sample_prior length mismatch".to_string(),
            ));
        }
        for v in out.iter_mut() {
            *v = self.prior_sd * rng.next_normal();
        }
        Ok(())
    }
}

// ============================================================================
// 1. Exact Conjugate Normal-Normal Model (for analytical posterior & log p(Y) checks)
// ============================================================================

/// Conjugate Normal-Normal model: $\theta \sim \mathcal{N}(\mu_0, \sigma_0^2)$, $y_i \sim \mathcal{N}(\theta, \sigma_{\text{obs}}^2)$.
#[derive(Debug, Clone)]
pub struct ConjugateNormalModel {
    /// Prior mean $\mu_0$.
    pub mu0: f64,
    /// Prior standard deviation $\sigma_0$.
    pub sigma0: f64,
    /// Known observation standard deviation $\sigma_{\text{obs}}$.
    pub sigma_obs: f64,
    /// Observations $y_1, \dots, y_N$.
    pub y: Vec<f64>,
}

impl ConjugateNormalModel {
    /// Creates a validated conjugate Normal-Normal model.
    pub fn new(mu0: f64, sigma0: f64, sigma_obs: f64, y: Vec<f64>) -> HmcSmcResult<Self> {
        if sigma0 <= 0.0 || sigma_obs <= 0.0 || !mu0.is_finite() || y.is_empty() {
            return Err(HmcSmcError::InvalidInput(
                "ConjugateNormalModel requires sigma0 > 0, sigma_obs > 0, and non-empty y"
                    .to_string(),
            ));
        }
        Ok(Self {
            mu0,
            sigma0,
            sigma_obs,
            y,
        })
    }

    /// Standard benchmark instance (`mu0 = 0, sigma0 = 2, sigma_obs = 1.5, N = 20`).
    pub fn default_instance() -> Self {
        let y = vec![
            2.1, 1.4, 3.2, 0.8, 2.5, 1.9, 2.7, 1.1, 2.3, 1.6, 2.8, 1.3, 2.0, 2.4, 1.7, 2.9, 1.5,
            2.2, 1.8, 2.6,
        ];
        Self {
            mu0: 0.0,
            sigma0: 2.0,
            sigma_obs: 1.5,
            y,
        }
    }

    /// Exact analytical posterior mean $\mathbb{E}[\theta \mid Y]$.
    pub fn exact_posterior_mean(&self) -> f64 {
        let n = self.y.len() as f64;
        let sum_y: f64 = self.y.iter().sum();
        let prec0 = 1.0 / (self.sigma0 * self.sigma0);
        let prec_lik = n / (self.sigma_obs * self.sigma_obs);
        (prec0 * self.mu0 + sum_y / (self.sigma_obs * self.sigma_obs)) / (prec0 + prec_lik)
    }

    /// Exact analytical posterior standard deviation $\operatorname{SD}(\theta \mid Y)$.
    pub fn exact_posterior_sd(&self) -> f64 {
        let n = self.y.len() as f64;
        let prec0 = 1.0 / (self.sigma0 * self.sigma0);
        let prec_lik = n / (self.sigma_obs * self.sigma_obs);
        (1.0 / (prec0 + prec_lik)).sqrt()
    }

    /// Exact analytical log marginal data density $\log p(Y) = \log \int p(Y \mid \theta) p(\theta) d\theta$.
    pub fn exact_log_marginal_likelihood(&self) -> f64 {
        let n = self.y.len() as f64;
        let y_bar = self.y.iter().sum::<f64>() / n;
        let sse: f64 = self.y.iter().map(|&yi| (yi - y_bar).powi(2)).sum();
        let s2 = self.sigma_obs * self.sigma_obs;
        let s02 = self.sigma0 * self.sigma0;
        -n * (LN_SQRT_2PI + self.sigma_obs.ln())
            - 0.5 * (1.0 + n * s02 / s2).ln()
            - 0.5 * sse / s2
            - 0.5 * n * (y_bar - self.mu0).powi(2) / (s2 + n * s02)
    }
}

impl ProbModel for ConjugateNormalModel {
    fn name(&self) -> &str {
        "conjugate_normal"
    }

    fn dim(&self) -> usize {
        1
    }

    fn n_obs(&self) -> usize {
        self.y.len()
    }

    fn param_names(&self) -> Vec<String> {
        vec!["theta".to_string()]
    }

    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != 1 {
            return Err(HmcSmcError::DimensionMismatch(
                "conjugate_normal expects dim=1".to_string(),
            ));
        }
        let mu0 = tape.constant(self.mu0);
        let s0 = tape.constant(self.sigma0);
        Ok(tape.normal_lpdf(q[0], mu0, s0))
    }

    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != 1 {
            return Err(HmcSmcError::DimensionMismatch(
                "conjugate_normal expects dim=1".to_string(),
            ));
        }
        let so = tape.constant(self.sigma_obs);
        let mut terms = Vec::with_capacity(self.y.len());
        for &yi in &self.y {
            let yv = tape.constant(yi);
            terms.push(tape.normal_lpdf(yv, q[0], so));
        }
        Ok(tape.sum(&terms))
    }

    fn log_prior_and_lik(&self, _tape: &mut Tape, q: &[f64]) -> HmcSmcResult<(f64, f64)> {
        if q.len() != 1 {
            return Err(HmcSmcError::DimensionMismatch(
                "conjugate_normal expects dim=1".to_string(),
            ));
        }
        let th = q[0];
        let z0 = (th - self.mu0) / self.sigma0;
        let lp = -LN_SQRT_2PI - self.sigma0.ln() - 0.5 * z0 * z0;
        let inv_s2 = 1.0 / (self.sigma_obs * self.sigma_obs);
        let c = -LN_SQRT_2PI - self.sigma_obs.ln();
        let mut ll = (self.y.len() as f64) * c;
        let mut sse = 0.0;
        for &yi in &self.y {
            let d = yi - th;
            sse += d * d;
        }
        ll -= 0.5 * sse * inv_s2;
        Ok((lp, ll))
    }

    fn log_tempered_grad(
        &self,
        _tape: &mut Tape,
        q: &[f64],
        phi: f64,
        grad: &mut [f64],
    ) -> HmcSmcResult<(f64, f64, f64)> {
        if q.len() != 1 || grad.len() != 1 {
            return Err(HmcSmcError::DimensionMismatch(
                "conjugate_normal expects dim=1".to_string(),
            ));
        }
        let th = q[0];
        let inv_s02 = 1.0 / (self.sigma0 * self.sigma0);
        let inv_s2 = 1.0 / (self.sigma_obs * self.sigma_obs);
        let lp =
            -LN_SQRT_2PI - self.sigma0.ln() - 0.5 * (th - self.mu0) * (th - self.mu0) * inv_s02;
        let c = -LN_SQRT_2PI - self.sigma_obs.ln();
        let mut sse = 0.0;
        let mut sum_res = 0.0;
        for &yi in &self.y {
            let d = yi - th;
            sse += d * d;
            sum_res += d;
        }
        let ll = (self.y.len() as f64) * c - 0.5 * sse * inv_s2;
        let total = lp + phi * ll;
        grad[0] = -(th - self.mu0) * inv_s02 + phi * inv_s2 * sum_res;
        if !total.is_finite() || !grad[0].is_finite() {
            return Err(HmcSmcError::NumericalFailure(
                "non-finite conjugate_normal log_tempered_grad".to_string(),
            ));
        }
        Ok((total, lp, ll))
    }

    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> HmcSmcResult<()> {
        if q.len() != 1 || out.len() != self.y.len() {
            return Err(HmcSmcError::DimensionMismatch(
                "conjugate_normal pointwise length mismatch".to_string(),
            ));
        }
        let inv_s = 1.0 / self.sigma_obs;
        let c = -LN_SQRT_2PI - self.sigma_obs.ln();
        for (i, &yi) in self.y.iter().enumerate() {
            let z = (yi - q[0]) * inv_s;
            out[i] = c - 0.5 * z * z;
        }
        Ok(())
    }

    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != 1 {
            return Err(HmcSmcError::DimensionMismatch(
                "conjugate_normal sample_prior expects dim=1".to_string(),
            ));
        }
        out[0] = self.mu0 + self.sigma0 * rng.next_normal();
        Ok(())
    }
}

// ============================================================================
// 2. Eight Schools Hierarchical Model (Centered & Non-Centered)
// ============================================================================

/// Gelman et al. Eight Schools hierarchical Bayesian model (centered or non-centered parameterization).
#[derive(Debug, Clone)]
pub struct EightSchoolsModel {
    /// Observed treatment effects $y_1, \dots, y_J$.
    pub y: Vec<f64>,
    /// Known standard errors $\sigma_1, \dots, \sigma_J$.
    pub sigma: Vec<f64>,
    /// Whether to use centered (`true`) or non-centered (`false`) parameterization.
    pub centered: bool,
    /// Scale of the Half-Cauchy prior on $\tau$.
    pub tau_scale: f64,
}

impl EightSchoolsModel {
    /// Standard Rubin (1981) / Gelman et al. Eight Schools dataset.
    pub fn classic(centered: bool) -> Self {
        Self {
            y: vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
            sigma: vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
            centered,
            tau_scale: 5.0,
        }
    }

    /// Validates and constructs an Eight Schools-style hierarchical normal model.
    pub fn new(y: Vec<f64>, sigma: Vec<f64>, centered: bool, tau_scale: f64) -> HmcSmcResult<Self> {
        if y.is_empty() || y.len() != sigma.len() || tau_scale <= 0.0 || !tau_scale.is_finite() {
            return Err(HmcSmcError::InvalidInput(
                "EightSchoolsModel requires matching non-empty y/sigma and tau_scale > 0"
                    .to_string(),
            ));
        }
        if sigma.iter().any(|&s| !(s > 0.0 && s.is_finite())) {
            return Err(HmcSmcError::InvalidInput(
                "EightSchoolsModel requires all sigma_j > 0".to_string(),
            ));
        }
        Ok(Self {
            y,
            sigma,
            centered,
            tau_scale,
        })
    }

    fn school_thetas(&self, tape: &mut Tape, q: &[Var]) -> (Var, Var, Vec<Var>) {
        let mu = q[0];
        let (tau, _) = tape.constrain_positive(q[1]);
        let j_count = self.y.len();
        let mut thetas = Vec::with_capacity(j_count);
        for j in 0..j_count {
            if self.centered {
                thetas.push(q[2 + j]);
            } else {
                let prod = tape.mul(tau, q[2 + j]);
                thetas.push(tape.add(mu, prod));
            }
        }
        (mu, tau, thetas)
    }
}

impl ProbModel for EightSchoolsModel {
    fn name(&self) -> &str {
        if self.centered {
            "eight_schools_centered"
        } else {
            "eight_schools_non_centered"
        }
    }

    fn dim(&self) -> usize {
        2 + self.y.len()
    }

    fn n_obs(&self) -> usize {
        self.y.len()
    }

    fn param_names(&self) -> Vec<String> {
        let mut names = vec!["mu".to_string(), "tau".to_string()];
        for j in 0..self.y.len() {
            names.push(format!("theta[{}]", j + 1));
        }
        names
    }

    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "eight_schools parameter dimension mismatch".to_string(),
            ));
        }
        let mu = q[0];
        let (tau, ladj_tau) = tape.constrain_positive(q[1]);
        let zero = tape.constant(0.0);
        let five = tape.constant(5.0);
        let t_scale = tape.constant(self.tau_scale);

        let lp_mu = tape.normal_lpdf(mu, zero, five);
        let lp_tau = tape.half_cauchy_lpdf(tau, t_scale);

        let mut terms = Vec::with_capacity(2 + self.y.len() + 1);
        terms.push(lp_mu);
        terms.push(lp_tau);
        terms.push(ladj_tau);
        for j in 0..self.y.len() {
            if self.centered {
                terms.push(tape.normal_lpdf(q[2 + j], mu, tau));
            } else {
                terms.push(tape.std_normal_lpdf(q[2 + j]));
            }
        }
        Ok(tape.sum(&terms))
    }

    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "eight_schools parameter dimension mismatch".to_string(),
            ));
        }
        let (_, _, thetas) = self.school_thetas(tape, q);
        let mut terms = Vec::with_capacity(self.y.len());
        for (j, &theta_v) in thetas.iter().enumerate() {
            let yv = tape.constant(self.y[j]);
            let sv = tape.constant(self.sigma[j]);
            terms.push(tape.normal_lpdf(yv, theta_v, sv));
        }
        Ok(tape.sum(&terms))
    }

    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> HmcSmcResult<()> {
        if q.len() != self.dim() || out.len() != self.y.len() {
            return Err(HmcSmcError::DimensionMismatch(
                "eight_schools pointwise length mismatch".to_string(),
            ));
        }
        let mu = q[0];
        let tau = q[1].exp();
        for j in 0..self.y.len() {
            let theta_j = if self.centered {
                q[2 + j]
            } else {
                mu + tau * q[2 + j]
            };
            let s = self.sigma[j];
            let z = (self.y[j] - theta_j) / s;
            out[j] = -LN_SQRT_2PI - s.ln() - 0.5 * z * z;
        }
        Ok(())
    }

    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "eight_schools sample_prior length mismatch".to_string(),
            ));
        }
        let mu = 5.0 * rng.next_normal();
        // Exact Half-Cauchy draw: tau = scale * tan(pi/2 * U)
        let u = rng.next_f64();
        let tau = self.tau_scale * (0.5 * PI * u).tan();
        out[0] = mu;
        out[1] = tau.ln();
        for j in 0..self.y.len() {
            if self.centered {
                out[2 + j] = mu + tau * rng.next_normal();
            } else {
                out[2 + j] = rng.next_normal();
            }
        }
        Ok(())
    }

    fn to_constrained(&self, q: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.dim());
        let mu = q[0];
        let tau = q[1].exp();
        out.push(mu);
        out.push(tau);
        for j in 0..self.y.len() {
            if self.centered {
                out.push(q[2 + j]);
            } else {
                out.push(mu + tau * q[2 + j]);
            }
        }
        out
    }
}

// ============================================================================
// 3. Bayesian Logistic Regression
// ============================================================================

/// Bayesian Logistic Regression: $y_i \sim \text{Bernoulli}(\sigma(\alpha + x_i^T \beta))$.
#[derive(Debug, Clone)]
pub struct BayesianLogisticModel {
    /// Row-major design matrix `n_obs x n_features`.
    pub x: Vec<f64>,
    /// Binary targets `0.0` or `1.0` of length `n_obs`.
    pub y: Vec<f64>,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of features (excluding intercept).
    pub n_features: usize,
    /// Prior SD for intercept $\alpha$.
    pub prior_sd_intercept: f64,
    /// Prior SD for slopes $\beta_j$.
    pub prior_sd_beta: f64,
}

impl BayesianLogisticModel {
    /// Constructs a validated Bayesian Logistic Regression model.
    pub fn new(
        x: Vec<f64>,
        y: Vec<f64>,
        n_obs: usize,
        n_features: usize,
        prior_sd_intercept: f64,
        prior_sd_beta: f64,
    ) -> HmcSmcResult<Self> {
        if n_obs == 0
            || n_features == 0
            || x.len() != n_obs * n_features
            || y.len() != n_obs
            || !prior_sd_intercept.is_finite()
            || !prior_sd_beta.is_finite()
            || x.iter().any(|v| !v.is_finite())
            || y.iter().any(|&v| v != 0. && v != 1.)
            || !(prior_sd_intercept > 0.0 && prior_sd_beta > 0.0)
        {
            return Err(HmcSmcError::InvalidInput(
                "invalid dimensions or prior scales in BayesianLogisticModel".to_string(),
            ));
        }
        Ok(Self {
            x,
            y,
            n_obs,
            n_features,
            prior_sd_intercept,
            prior_sd_beta,
        })
    }

    /// Generates a deterministic synthetic benchmark dataset (`n_obs`, `n_features`).
    pub fn synthetic(n_obs: usize, n_features: usize, seed: u64) -> HmcSmcResult<Self> {
        let mut rng = Rng::new(seed);
        let mut beta_true = vec![0.0; n_features];
        for (j, b) in beta_true.iter_mut().enumerate() {
            *b = if j < 4 {
                0.7 * (if j % 2 == 0 { 1.0 } else { -1.0 })
            } else {
                0.15 * rng.next_normal()
            };
        }
        let alpha_true = -0.3;
        let mut x = vec![0.0; n_obs * n_features];
        let mut y = vec![0.0; n_obs];
        for i in 0..n_obs {
            let mut eta = alpha_true;
            for j in 0..n_features {
                let val = rng.next_normal();
                x[i * n_features + j] = val;
                eta += val * beta_true[j];
            }
            let p = crate::math::sigmoid(eta);
            y[i] = if rng.next_f64() < p { 1.0 } else { 0.0 };
        }
        Self::new(x, y, n_obs, n_features, 5.0, 2.5)
    }
}

impl ProbModel for BayesianLogisticModel {
    fn name(&self) -> &str {
        "bayesian_logistic"
    }

    fn dim(&self) -> usize {
        1 + self.n_features
    }

    fn n_obs(&self) -> usize {
        self.n_obs
    }

    fn param_names(&self) -> Vec<String> {
        let mut names = vec!["alpha".to_string()];
        for j in 0..self.n_features {
            names.push(format!("beta[{}]", j + 1));
        }
        names
    }

    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "bayesian_logistic dim mismatch".to_string(),
            ));
        }
        let zero = tape.constant(0.0);
        let sa = tape.constant(self.prior_sd_intercept);
        let sb = tape.constant(self.prior_sd_beta);
        let mut terms = Vec::with_capacity(self.dim());
        terms.push(tape.normal_lpdf(q[0], zero, sa));
        for &qj in &q[1..] {
            terms.push(tape.normal_lpdf(qj, zero, sb));
        }
        Ok(tape.sum(&terms))
    }

    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "bayesian_logistic dim mismatch".to_string(),
            ));
        }
        let alpha = q[0];
        let beta = &q[1..];
        let mut terms = Vec::with_capacity(self.n_obs);
        for i in 0..self.n_obs {
            let row = &self.x[i * self.n_features..(i + 1) * self.n_features];
            let mut eta = alpha;
            for (j, &xij) in row.iter().enumerate() {
                if xij != 0.0 {
                    let prod = tape.mul_const(beta[j], xij);
                    eta = tape.add(eta, prod);
                }
            }
            terms.push(tape.bernoulli_logit_lpmf(self.y[i], eta));
        }
        Ok(tape.sum(&terms))
    }

    /// Fast hand-fused log-posterior and gradient matching the tape exactly (zero tape overhead).
    fn log_prob_grad(&self, _tape: &mut Tape, q: &[f64], grad: &mut [f64]) -> HmcSmcResult<f64> {
        Ok(self.log_tempered_grad(_tape, q, 1., grad)?.0)
    }
    fn log_tempered_grad(
        &self,
        _: &mut Tape,
        q: &[f64],
        phi: f64,
        grad: &mut [f64],
    ) -> HmcSmcResult<(f64, f64, f64)> {
        if q.len() != self.dim() || grad.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "bayesian_logistic grad dim mismatch".to_string(),
            ));
        }
        let alpha = q[0];
        let beta = &q[1..];
        let inv_sa2 = 1.0 / (self.prior_sd_intercept * self.prior_sd_intercept);
        let inv_sb2 = 1.0 / (self.prior_sd_beta * self.prior_sd_beta);

        let mut lp = -LN_SQRT_2PI - self.prior_sd_intercept.ln() - 0.5 * alpha * alpha * inv_sa2;
        grad[0] = -alpha * inv_sa2;
        let c_b = -LN_SQRT_2PI - self.prior_sd_beta.ln();
        for (j, &bj) in beta.iter().enumerate() {
            lp += c_b - 0.5 * bj * bj * inv_sb2;
            grad[1 + j] = -bj * inv_sb2;
        }
        let mut ll = 0.;

        for i in 0..self.n_obs {
            let row = &self.x[i * self.n_features..(i + 1) * self.n_features];
            let mut eta = alpha;
            for (j, &xij) in row.iter().enumerate() {
                eta += xij * beta[j];
            }
            let sign = 2. * self.y[i] - 1.;
            let margin = sign * eta;
            let e = (-margin.abs()).exp();
            ll += margin.min(0.) - e.ln_1p();
            let res = phi * sign * (if margin >= 0. { e } else { 1. }) / (1. + e);
            grad[0] += res;
            for (j, &xij) in row.iter().enumerate() {
                grad[1 + j] += res * xij;
            }
        }
        if !(lp + phi * ll).is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return Err(HmcSmcError::NumericalFailure(
                "non-finite logistic log_prob or grad".to_string(),
            ));
        }
        Ok((lp + phi * ll, lp, ll))
    }

    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != self.n_obs {
            return Err(HmcSmcError::DimensionMismatch(
                "logistic observations".into(),
            ));
        }
        self.log_lik_block(q, 0, out)
    }
    fn log_lik_block(&self, q: &[f64], start: usize, out: &mut [f64]) -> HmcSmcResult<()> {
        if q.len() != self.dim() || start > self.n_obs || out.len() > self.n_obs - start {
            return Err(HmcSmcError::DimensionMismatch(
                "bayesian_logistic pointwise length mismatch".to_string(),
            ));
        }
        let alpha = q[0];
        let beta = &q[1..];
        for (i, out_v) in out.iter_mut().enumerate() {
            let i = start + i;
            let row = &self.x[i * self.n_features..(i + 1) * self.n_features];
            let mut eta = alpha;
            for (j, &xij) in row.iter().enumerate() {
                eta += xij * beta[j];
            }
            *out_v = -log1p_exp((1. - 2. * self.y[i]) * eta);
        }
        Ok(())
    }

    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "bayesian_logistic sample_prior length mismatch".to_string(),
            ));
        }
        out[0] = self.prior_sd_intercept * rng.next_normal();
        for j in 0..self.n_features {
            out[1 + j] = self.prior_sd_beta * rng.next_normal();
        }
        Ok(())
    }
}

// ============================================================================
// 4. Regularized Horseshoe Hierarchical Shrinkage Regression
// ============================================================================

/// Piironen-Vehtari (2017) Regularized Horseshoe Regression:
/// $\beta_j = z_j \tau \tilde{\lambda}_j$, $\tilde{\lambda}_j^2 = \frac{c^2 \lambda_j^2}{c^2 + \tau^2 \lambda_j^2}$.
///
/// Unconstrained vector layout (`dim = 3 + 2 * P`):
/// - `q[0]`: intercept $\alpha$
/// - `q[1]`: $\ln \sigma$ ($\sigma \sim \text{HalfCauchy}(0, 2)$)
/// - `q[2]`: $\ln \tau$ ($\tau \sim \text{HalfCauchy}(0, \tau_0)$)
/// - `q[3]`: $\ln c^2$ ($c^2 \sim \text{InvGamma}(\nu_{\text{slab}}/2, \nu_{\text{slab}} s_{\text{slab}}^2 / 2)$)
/// - `q[4 .. 4+P]`: $\ln \lambda_j$ ($\lambda_j \sim \text{HalfCauchy}(0, 1)$)
/// - `q[4+P .. 4+2P]`: $z_j \sim \mathcal{N}(0, 1)$
#[derive(Debug, Clone)]
pub struct HorseshoeRegressionModel {
    /// Row-major predictors `n_obs x n_features`.
    pub x: Vec<f64>,
    /// Continuous response `y` of length `n_obs`.
    pub y: Vec<f64>,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of features.
    pub n_features: usize,
    /// Global shrinkage scale $\tau_0$.
    pub tau0: f64,
    /// Slab degrees of freedom $\nu_{\text{slab}}$.
    pub slab_df: f64,
    /// Slab scale $s_{\text{slab}}$.
    pub slab_scale: f64,
}

impl HorseshoeRegressionModel {
    /// Creates a validated Regularized Horseshoe regression model.
    pub fn new(
        x: Vec<f64>,
        y: Vec<f64>,
        n_obs: usize,
        n_features: usize,
        tau0: f64,
        slab_df: f64,
        slab_scale: f64,
    ) -> HmcSmcResult<Self> {
        if n_obs == 0
            || n_features == 0
            || x.len() != n_obs * n_features
            || y.len() != n_obs
            || !(tau0 > 0.0 && slab_df > 0.0 && slab_scale > 0.0)
        {
            return Err(HmcSmcError::InvalidInput(
                "invalid dimensions or hyperparameters in HorseshoeRegressionModel".to_string(),
            ));
        }
        Ok(Self {
            x,
            y,
            n_obs,
            n_features,
            tau0,
            slab_df,
            slab_scale,
        })
    }

    /// Sparse synthetic regression benchmark (`n_obs=80`, `n_features=12`, 3 active signals).
    pub fn synthetic(n_obs: usize, n_features: usize, seed: u64) -> HmcSmcResult<Self> {
        let mut rng = Rng::new(seed);
        let mut beta_true = vec![0.0; n_features];
        if n_features >= 1 {
            beta_true[0] = 2.5;
        }
        if n_features >= 2 {
            beta_true[1] = -1.8;
        }
        if n_features >= 3 {
            beta_true[2] = 1.2;
        }
        let mut x = vec![0.0; n_obs * n_features];
        let mut y = vec![0.0; n_obs];
        for i in 0..n_obs {
            let mut mu = 0.5;
            for j in 0..n_features {
                let v = rng.next_normal();
                x[i * n_features + j] = v;
                mu += v * beta_true[j];
            }
            y[i] = mu + 0.5 * rng.next_normal();
        }
        Self::new(x, y, n_obs, n_features, 0.25, 4.0, 2.0)
    }

    fn compute_betas_tape(&self, tape: &mut Tape, q: &[Var]) -> (Var, Var, Vec<Var>) {
        let alpha = q[0];
        let (sigma, _) = tape.constrain_positive(q[1]);
        let (tau, _) = tape.constrain_positive(q[2]);
        let (c2, _) = tape.constrain_positive(q[3]);
        let tau2 = tape.square(tau);
        let p = self.n_features;
        let mut betas = Vec::with_capacity(p);
        for j in 0..p {
            let (lam_j, _) = tape.constrain_positive(q[4 + j]);
            let z_j = q[4 + p + j];
            let lam2 = tape.square(lam_j);
            let num = tape.mul(c2, lam2);
            let tau2_lam2 = tape.mul(tau2, lam2);
            let den = tape.add(c2, tau2_lam2);
            let ratio = tape.div(num, den);
            let lam_tilde = tape.sqrt(ratio);
            let scale = tape.mul(tau, lam_tilde);
            betas.push(tape.mul(z_j, scale));
        }
        (alpha, sigma, betas)
    }
}

impl ProbModel for HorseshoeRegressionModel {
    fn name(&self) -> &str {
        "horseshoe_regression"
    }

    fn dim(&self) -> usize {
        4 + 2 * self.n_features
    }

    fn n_obs(&self) -> usize {
        self.n_obs
    }

    fn param_names(&self) -> Vec<String> {
        let mut names = vec![
            "alpha".to_string(),
            "sigma".to_string(),
            "tau".to_string(),
            "c2".to_string(),
        ];
        for j in 0..self.n_features {
            names.push(format!("lambda[{}]", j + 1));
        }
        for j in 0..self.n_features {
            names.push(format!("beta[{}]", j + 1));
        }
        names
    }

    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "horseshoe_regression dim mismatch".to_string(),
            ));
        }
        let alpha = q[0];
        let (sigma, ladj_s) = tape.constrain_positive(q[1]);
        let (tau, ladj_t) = tape.constrain_positive(q[2]);
        let (c2, ladj_c2) = tape.constrain_positive(q[3]);

        let zero = tape.constant(0.0);
        let five = tape.constant(5.0);
        let two = tape.constant(2.0);
        let one = tape.constant(1.0);
        let tau0_v = tape.constant(self.tau0);

        let mut terms = Vec::with_capacity(7 + 2 * self.n_features);
        terms.push(tape.normal_lpdf(alpha, zero, five));
        terms.push(tape.half_cauchy_lpdf(sigma, two));
        terms.push(ladj_s);
        terms.push(tape.half_cauchy_lpdf(tau, tau0_v));
        terms.push(ladj_t);

        let ig_alpha = 0.5 * self.slab_df;
        let ig_beta = 0.5 * self.slab_df * self.slab_scale * self.slab_scale;
        terms.push(tape.inv_gamma_lpdf(c2, ig_alpha, ig_beta)?);
        terms.push(ladj_c2);

        let p = self.n_features;
        for j in 0..p {
            let (lam_j, ladj_l) = tape.constrain_positive(q[4 + j]);
            terms.push(tape.half_cauchy_lpdf(lam_j, one));
            terms.push(ladj_l);
            terms.push(tape.std_normal_lpdf(q[4 + p + j]));
        }
        Ok(tape.sum(&terms))
    }

    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "horseshoe_regression dim mismatch".to_string(),
            ));
        }
        let (alpha, sigma, betas) = self.compute_betas_tape(tape, q);
        let mut terms = Vec::with_capacity(self.n_obs);
        for i in 0..self.n_obs {
            let row = &self.x[i * self.n_features..(i + 1) * self.n_features];
            let mut mu = alpha;
            for (j, &xij) in row.iter().enumerate() {
                if xij != 0.0 {
                    let prod = tape.mul_const(betas[j], xij);
                    mu = tape.add(mu, prod);
                }
            }
            let yv = tape.constant(self.y[i]);
            terms.push(tape.normal_lpdf(yv, mu, sigma));
        }
        Ok(tape.sum(&terms))
    }

    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> HmcSmcResult<()> {
        if q.len() != self.dim() || out.len() != self.n_obs {
            return Err(HmcSmcError::DimensionMismatch(
                "horseshoe pointwise length mismatch".to_string(),
            ));
        }
        let alpha = q[0];
        let sigma = q[1].exp();
        let tau = q[2].exp();
        let c2 = q[3].exp();
        let p = self.n_features;
        let mut betas = vec![0.0; p];
        for j in 0..p {
            let lam = q[4 + j].exp();
            let lam2 = lam * lam;
            let lam_tilde = (c2 * lam2 / (c2 + tau * tau * lam2)).sqrt();
            betas[j] = q[4 + p + j] * tau * lam_tilde;
        }
        let c_norm = -LN_SQRT_2PI - sigma.ln();
        let inv_s = 1.0 / sigma;
        for (i, out_v) in out.iter_mut().enumerate().take(self.n_obs) {
            let row = &self.x[i * p..(i + 1) * p];
            let mut mu = alpha;
            for (j, &xij) in row.iter().enumerate() {
                mu += xij * betas[j];
            }
            let z = (self.y[i] - mu) * inv_s;
            *out_v = c_norm - 0.5 * z * z;
        }
        Ok(())
    }

    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "horseshoe sample_prior length mismatch".to_string(),
            ));
        }
        out[0] = 5.0 * rng.next_normal();
        let u_s = rng.next_f64();
        out[1] = (2.0 * (0.5 * PI * u_s).tan()).ln();
        let u_t = rng.next_f64();
        out[2] = (self.tau0 * (0.5 * PI * u_t).tan()).ln();
        // InvGamma(slab_df/2, slab_df*slab_scale^2/2) via continuous Marsaglia-Tsang Gamma
        let g_val = rng.next_gamma(0.5 * self.slab_df, 1.0).max(1e-12);
        let ig_scale = 0.5 * self.slab_df * self.slab_scale * self.slab_scale;
        out[3] = (ig_scale / g_val).ln();
        let p = self.n_features;
        for j in 0..p {
            let u_l = rng.next_f64();
            out[4 + j] = (0.5 * PI * u_l).tan().ln();
            out[4 + p + j] = rng.next_normal();
        }
        Ok(())
    }

    fn to_constrained(&self, q: &[f64]) -> Vec<f64> {
        let p = self.n_features;
        let mut out = Vec::with_capacity(self.dim());
        let alpha = q[0];
        let sigma = q[1].exp();
        let tau = q[2].exp();
        let c2 = q[3].exp();
        out.push(alpha);
        out.push(sigma);
        out.push(tau);
        out.push(c2);
        for j in 0..p {
            out.push(q[4 + j].exp());
        }
        for j in 0..p {
            let lam = q[4 + j].exp();
            let lam2 = lam * lam;
            let lam_tilde = (c2 * lam2 / (c2 + tau * tau * lam2)).sqrt();
            out.push(q[4 + p + j] * tau * lam_tilde);
        }
        out
    }
}

// ============================================================================
// 5. Multivariate Normal + LKJ Cholesky Model
// ============================================================================

/// Hierarchical Multivariate Normal model with LKJ Cholesky correlation prior:
/// $y_i \sim \mathcal{N}(\mu, \operatorname{diag}(\sigma) L L^T \operatorname{diag}(\sigma))$.
#[derive(Debug, Clone)]
pub struct MvNormalLkjModel {
    /// Row-major observations `n_obs x k`.
    pub y: Vec<f64>,
    /// Number of multivariate observations.
    pub n_obs: usize,
    /// Dimension $K \ge 2$.
    pub k: usize,
    /// LKJ concentration parameter $\eta > 0$.
    pub eta: f64,
}

impl MvNormalLkjModel {
    /// Creates a validated MVN-LKJ model.
    pub fn new(y: Vec<f64>, n_obs: usize, k: usize, eta: f64) -> HmcSmcResult<Self> {
        if k < 2 || n_obs == 0 || y.len() != n_obs * k || eta <= 0.0 || !eta.is_finite() {
            return Err(HmcSmcError::InvalidInput(
                "MvNormalLkjModel requires k >= 2, n_obs > 0, and eta > 0".to_string(),
            ));
        }
        Ok(Self { y, n_obs, k, eta })
    }

    /// Deterministic synthetic 3D correlated Gaussian sample (`k = 3`, `n_obs = 60`).
    pub fn synthetic(n_obs: usize, k: usize, seed: u64) -> HmcSmcResult<Self> {
        let mut rng = Rng::new(seed);
        let mut y = vec![0.0; n_obs * k];
        for i in 0..n_obs {
            let z0 = rng.next_normal();
            for j in 0..k {
                let zj = rng.next_normal();
                y[i * k + j] = (j as f64) * 0.5 + 0.7 * z0 + 0.7 * zj;
            }
        }
        Self::new(y, n_obs, k, 2.0)
    }

    fn n_corr_unconstrained(&self) -> usize {
        self.k * (self.k - 1) / 2
    }
}

impl ProbModel for MvNormalLkjModel {
    fn name(&self) -> &str {
        "mvnormal_lkj"
    }

    fn dim(&self) -> usize {
        2 * self.k + self.n_corr_unconstrained()
    }

    fn n_obs(&self) -> usize {
        self.n_obs
    }

    fn param_names(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(self.dim());
        for j in 0..self.k {
            names.push(format!("mu[{}]", j + 1));
        }
        for j in 0..self.k {
            names.push(format!("sigma[{}]", j + 1));
        }
        for i in 1..self.k {
            for j in 0..i {
                names.push(format!("L_corr[{},{}]", i + 1, j + 1));
            }
        }
        names
    }

    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "mvnormal_lkj dim mismatch".to_string(),
            ));
        }
        let zero = tape.constant(0.0);
        let five = tape.constant(5.0);
        let s_scale = tape.constant(2.5);
        let mut terms = Vec::with_capacity(3 * self.k + 2);
        for &qv in q.iter().take(self.k) {
            terms.push(tape.normal_lpdf(qv, zero, five));
        }
        for j in 0..self.k {
            let (sj, ladj_s) = tape.constrain_positive(q[self.k + j]);
            terms.push(tape.half_cauchy_lpdf(sj, s_scale));
            terms.push(ladj_s);
        }
        let (l_corr, ladj_l) = tape.constrain_corr_chol(&q[2 * self.k..], self.k)?;
        terms.push(tape.lkj_corr_chol_lpdf(&l_corr, self.k, self.eta)?);
        terms.push(ladj_l);
        Ok(tape.sum(&terms))
    }

    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "mvnormal_lkj dim mismatch".to_string(),
            ));
        }
        let mu = &q[0..self.k];
        let mut sigmas = Vec::with_capacity(self.k);
        for j in 0..self.k {
            let (sj, _) = tape.constrain_positive(q[self.k + j]);
            sigmas.push(sj);
        }
        let (l_corr, _) = tape.constrain_corr_chol(&q[2 * self.k..], self.k)?;
        let zero = tape.constant(0.0);
        let mut l_cov = vec![zero; self.k * self.k];
        for i in 0..self.k {
            for j in 0..=i {
                l_cov[i * self.k + j] = tape.mul(sigmas[i], l_corr[i * self.k + j]);
            }
        }
        let mut terms = Vec::with_capacity(self.n_obs);
        for i in 0..self.n_obs {
            let mut yv = Vec::with_capacity(self.k);
            for j in 0..self.k {
                yv.push(tape.constant(self.y[i * self.k + j]));
            }
            terms.push(tape.mvnormal_chol_lpdf(&yv, mu, &l_cov, self.k)?);
        }
        Ok(tape.sum(&terms))
    }

    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> HmcSmcResult<()> {
        if q.len() != self.dim() || out.len() != self.n_obs {
            return Err(HmcSmcError::DimensionMismatch(
                "mvnormal_lkj pointwise length mismatch".to_string(),
            ));
        }
        let mut tape = Tape::with_capacity(self.k * self.k * 4 + 32);
        let vars = tape.vars(q);
        let mu = &vars[0..self.k];
        let mut sigmas = Vec::with_capacity(self.k);
        for j in 0..self.k {
            let (sj, _) = tape.constrain_positive(vars[self.k + j]);
            sigmas.push(sj);
        }
        let (l_corr, _) = tape.constrain_corr_chol(&vars[2 * self.k..], self.k)?;
        let zero = tape.constant(0.0);
        let mut l_cov = vec![zero; self.k * self.k];
        for i in 0..self.k {
            for j in 0..=i {
                l_cov[i * self.k + j] = tape.mul(sigmas[i], l_corr[i * self.k + j]);
            }
        }
        for (i, out_v) in out.iter_mut().enumerate().take(self.n_obs) {
            let mut yv = Vec::with_capacity(self.k);
            for j in 0..self.k {
                yv.push(tape.constant(self.y[i * self.k + j]));
            }
            let ll_i = tape.mvnormal_chol_lpdf(&yv, mu, &l_cov, self.k)?;
            *out_v = tape.val(ll_i);
        }
        Ok(())
    }

    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != self.dim() {
            return Err(HmcSmcError::DimensionMismatch(
                "mvnormal_lkj sample_prior length mismatch".to_string(),
            ));
        }
        for j in 0..self.k {
            out[j] = 5.0 * rng.next_normal();
            let u = rng.next_f64();
            out[self.k + j] = (2.5 * (0.5 * PI * u).tan()).ln();
        }
        // Canonical partial correlations: (1+z)/2 ~ Beta(a,a).
        let mut pos = 2 * self.k;
        for i in 1..self.k {
            for j in 0..i {
                let a = self.eta + 0.5 * (self.k - j - 2) as f64;
                out[pos] = 0.5 * (rng.next_gamma(a, 1.).ln() - rng.next_gamma(a, 1.).ln());
                pos += 1;
            }
        }
        Ok(())
    }

    fn to_constrained(&self, q: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.dim());
        for &qv in q.iter().take(self.k) {
            out.push(qv);
        }
        for j in 0..self.k {
            out.push(q[self.k + j].exp());
        }
        // Extract strictly lower-triangular L_corr entries
        let mut pos = 2 * self.k;
        for i in 1..self.k {
            let mut rem_sq: f64 = 1.0;
            for _j in 0..i {
                let z = q[pos].tanh();
                pos += 1;
                out.push(z * rem_sq.sqrt());
                rem_sq *= 1.0 - z * z;
            }
        }
        out
    }
}

// ============================================================================
// 6. Bimodal Mixture Benchmark Model (for Tempered SMC mode-hopping & log p(Y))
// ============================================================================

/// Symmetric bimodal mixture posterior with exact closed-form marginal data density:
/// Prior $\theta \sim \mathcal{N}(0, \sigma_0^2 I_D)$,
/// Likelihood $p(y \mid \theta) = w \mathcal{N}(\theta \mid -\Delta, s^2 I_D) + (1 - w) \mathcal{N}(\theta \mid +\Delta, s^2 I_D)$
/// (implemented as a mixture over $D$-dimensional mean vector $\pm \Delta e_0$).
#[derive(Debug, Clone)]
pub struct BimodalMixtureModel {
    /// Dimension $D \ge 1$.
    pub dim: usize,
    /// Prior SD $\sigma_0$.
    pub sigma0: f64,
    /// Mode offset $\Delta$ along coordinate 0 (and remaining coords centered at 0).
    pub delta: f64,
    /// Component likelihood SD $s$.
    pub sigma_lik: f64,
    /// Mixture weight on mode 1 (`-\Delta`), with `1 - w` on mode 2 (`+\Delta`).
    pub weight1: f64,
}

impl BimodalMixtureModel {
    /// Default 2D well-separated bimodal target (`delta = 3.5`, `sigma_lik = 0.45`, `sigma0 = 3.0`).
    pub fn default_instance() -> Self {
        Self {
            dim: 2,
            sigma0: 3.0,
            delta: 3.5,
            sigma_lik: 0.45,
            weight1: 0.5,
        }
    }

    /// Exact analytical log marginal data density $\log \int L(\theta) p(\theta) d\theta$.
    pub fn exact_log_marginal_likelihood(&self) -> f64 {
        let s02 = self.sigma0 * self.sigma0;
        let sl2 = self.sigma_lik * self.sigma_lik;
        let sum_var = s02 + sl2;
        // Integral of N(0, s02) * N(mu_m, sl2) over R^D:
        // coord 0 contributes N(mu_m; 0, s02 + sl2); coords 1..D contribute N(0; 0, s02 + sl2)
        let log_other = ((self.dim - 1) as f64) * (-LN_SQRT_2PI - 0.5 * sum_var.ln());
        let log_c1 = -LN_SQRT_2PI - 0.5 * sum_var.ln() - 0.5 * self.delta * self.delta / sum_var;
        let l1 = self.weight1.ln() + log_c1 + log_other;
        let l2 = (1.0 - self.weight1).ln() + log_c1 + log_other;
        log_sum_exp(&[l1, l2])
    }
}

impl ProbModel for BimodalMixtureModel {
    fn name(&self) -> &str {
        "bimodal_mixture"
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn n_obs(&self) -> usize {
        1
    }

    fn param_names(&self) -> Vec<String> {
        (0..self.dim).map(|j| format!("theta[{}]", j + 1)).collect()
    }

    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim {
            return Err(HmcSmcError::DimensionMismatch(
                "bimodal_mixture dim mismatch".to_string(),
            ));
        }
        let zero = tape.constant(0.0);
        let s0 = tape.constant(self.sigma0);
        let mut terms = Vec::with_capacity(self.dim);
        for &qj in q {
            terms.push(tape.normal_lpdf(qj, zero, s0));
        }
        Ok(tape.sum(&terms))
    }

    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.dim {
            return Err(HmcSmcError::DimensionMismatch(
                "bimodal_mixture dim mismatch".to_string(),
            ));
        }
        let zero = tape.constant(0.0);
        let sl = tape.constant(self.sigma_lik);
        let neg_d = tape.constant(-self.delta);
        let pos_d = tape.constant(self.delta);
        let mut rest = Vec::with_capacity(self.dim);
        for &qj in &q[1..] {
            rest.push(tape.normal_lpdf(qj, zero, sl));
        }
        let rest_sum = tape.sum(&rest);
        let c1 = tape.normal_lpdf(q[0], neg_d, sl);
        let c2 = tape.normal_lpdf(q[0], pos_d, sl);
        let lw1 = tape.add_const(c1, self.weight1.ln());
        let lw2 = tape.add_const(c2, (1.0 - self.weight1).ln());
        let lse = tape.log_sum_exp(&[lw1, lw2])?;
        Ok(tape.add(lse, rest_sum))
    }

    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> HmcSmcResult<()> {
        if q.len() != self.dim || out.len() != 1 {
            return Err(HmcSmcError::DimensionMismatch(
                "bimodal_mixture pointwise mismatch".to_string(),
            ));
        }
        let c = -LN_SQRT_2PI - self.sigma_lik.ln();
        let inv_s = 1.0 / self.sigma_lik;
        let mut rest = 0.0;
        for &qj in &q[1..] {
            let z = qj * inv_s;
            rest += c - 0.5 * z * z;
        }
        let z1 = (q[0] + self.delta) * inv_s;
        let z2 = (q[0] - self.delta) * inv_s;
        let l1 = self.weight1.ln() + c - 0.5 * z1 * z1;
        let l2 = (1.0 - self.weight1).ln() + c - 0.5 * z2 * z2;
        out[0] = log_sum_exp(&[l1, l2]) + rest;
        Ok(())
    }

    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != self.dim {
            return Err(HmcSmcError::DimensionMismatch(
                "bimodal_mixture sample_prior length mismatch".to_string(),
            ));
        }
        for v in out.iter_mut() {
            *v = self.sigma0 * rng.next_normal();
        }
        Ok(())
    }
}

// ============================================================================
// 7. JSON-Specified Probabilistic Graph Model (`GraphModel`)
// ============================================================================

#[derive(Debug, Clone)]
enum ConstraintSpec {
    Real,
    Positive,
    Lower(f64),
    Upper(f64),
    Bounded(f64, f64),
}

#[derive(Debug, Clone)]
enum PriorDistSpec {
    Normal { mu: f64, sigma: f64 },
    HalfNormal { sigma: f64 },
    HalfCauchy { scale: f64 },
    Cauchy { loc: f64, scale: f64 },
    StudentT { nu: f64, mu: f64, sigma: f64 },
    Gamma { alpha: f64, beta: f64 },
    InvGamma { alpha: f64, beta: f64 },
    Beta { alpha: f64, beta: f64 },
}

#[derive(Debug, Clone)]
struct ParamNodeSpec {
    name: String,
    constraint: ConstraintSpec,
    prior: PriorDistSpec,
}

#[derive(Debug, Clone)]
enum LikelihoodSpec {
    None,
    NormalMean {
        param_idx: usize,
        sigma: f64,
        y: Vec<f64>,
    },
    NormalMeanScale {
        mu_idx: usize,
        sigma_idx: usize,
        y: Vec<f64>,
    },
    LinearNormal {
        intercept_idx: usize,
        beta_indices: Vec<usize>,
        sigma_idx: Option<usize>,
        fixed_sigma: f64,
        x: Vec<f64>,
        y: Vec<f64>,
    },
    LogisticRegression {
        intercept_idx: usize,
        beta_indices: Vec<usize>,
        x: Vec<f64>,
        y: Vec<f64>,
    },
    PoissonLogLinear {
        intercept_idx: usize,
        beta_indices: Vec<usize>,
        x: Vec<f64>,
        y: Vec<f64>,
    },
    BinomialLogit {
        param_idx: usize,
        k: Vec<f64>,
        n: Vec<f64>,
    },
}

/// JSON-configurable probabilistic model graph evaluated directly on the reverse-mode [`Tape`].
#[derive(Debug, Clone)]
pub struct GraphModel {
    model_name: String,
    params: Vec<ParamNodeSpec>,
    likelihood: LikelihoodSpec,
}

impl GraphModel {
    /// Parses a JSON model specification into an executable AD [`GraphModel`].
    pub fn from_json_str(json_str: &str) -> HmcSmcResult<Self> {
        let root = JsonValue::parse(json_str)?;
        Self::from_json(&root)
    }

    /// Builds a [`GraphModel`] from a parsed [`JsonValue`].
    pub fn from_json(root: &JsonValue) -> HmcSmcResult<Self> {
        let model_name = root
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("custom_graph")
            .to_string();
        let params_arr = root
            .get("parameters")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                HmcSmcError::ParseError("JSON model spec requires 'parameters' array".to_string())
            })?;
        if params_arr.is_empty() {
            return Err(HmcSmcError::InvalidInput(
                "JSON model spec 'parameters' must not be empty".to_string(),
            ));
        }

        let mut params = Vec::with_capacity(params_arr.len());
        for (idx, p) in params_arr.iter().enumerate() {
            let name = p
                .get("name")
                .and_then(JsonValue::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("theta_{idx}"));
            let constraint = match p
                .get("constraint")
                .and_then(JsonValue::as_str)
                .unwrap_or("real")
            {
                "real" => ConstraintSpec::Real,
                "positive" => ConstraintSpec::Positive,
                "lower" => {
                    let lo = p.get("lower").and_then(JsonValue::as_f64).ok_or_else(|| {
                        HmcSmcError::ParseError(format!(
                            "parameter '{name}' lower constraint missing 'lower'"
                        ))
                    })?;
                    ConstraintSpec::Lower(lo)
                }
                "upper" => {
                    let hi = p.get("upper").and_then(JsonValue::as_f64).ok_or_else(|| {
                        HmcSmcError::ParseError(format!(
                            "parameter '{name}' upper constraint missing 'upper'"
                        ))
                    })?;
                    ConstraintSpec::Upper(hi)
                }
                "bounded" => {
                    let lo = p.get("lower").and_then(JsonValue::as_f64).unwrap_or(0.0);
                    let hi = p.get("upper").and_then(JsonValue::as_f64).unwrap_or(1.0);
                    if hi <= lo || !lo.is_finite() || !hi.is_finite() {
                        return Err(HmcSmcError::InvalidInput(format!(
                            "parameter '{name}' bounded constraint requires upper > lower"
                        )));
                    }
                    ConstraintSpec::Bounded(lo, hi)
                }
                other => {
                    return Err(HmcSmcError::ParseError(format!(
                        "unsupported constraint '{other}' for '{name}'"
                    )));
                }
            };

            let prior_obj = p.get("prior").ok_or_else(|| {
                HmcSmcError::ParseError(format!("parameter '{name}' missing 'prior' object"))
            })?;
            let dist = prior_obj
                .get("dist")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    HmcSmcError::ParseError(format!("parameter '{name}' prior missing 'dist'"))
                })?;
            let prior = match dist {
                "normal" => PriorDistSpec::Normal {
                    mu: prior_obj
                        .get("mu")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(0.0),
                    sigma: prior_obj
                        .get("sigma")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                },
                "half_normal" => PriorDistSpec::HalfNormal {
                    sigma: prior_obj
                        .get("sigma")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                },
                "half_cauchy" => PriorDistSpec::HalfCauchy {
                    scale: prior_obj
                        .get("scale")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                },
                "cauchy" => PriorDistSpec::Cauchy {
                    loc: prior_obj
                        .get("loc")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(0.0),
                    scale: prior_obj
                        .get("scale")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                },
                "student_t" => PriorDistSpec::StudentT {
                    nu: prior_obj
                        .get("nu")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(3.0),
                    mu: prior_obj
                        .get("mu")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(0.0),
                    sigma: prior_obj
                        .get("sigma")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                },
                "gamma" => PriorDistSpec::Gamma {
                    alpha: prior_obj
                        .get("alpha")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                    beta: prior_obj
                        .get("beta")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                },
                "inv_gamma" => PriorDistSpec::InvGamma {
                    alpha: prior_obj
                        .get("alpha")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                    beta: prior_obj
                        .get("beta")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                },
                "beta" => PriorDistSpec::Beta {
                    alpha: prior_obj
                        .get("alpha")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                    beta: prior_obj
                        .get("beta")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(1.0),
                },
                other => {
                    return Err(HmcSmcError::ParseError(format!(
                        "unsupported prior distribution '{other}'"
                    )));
                }
            };
            let positive = |v: f64| v.is_finite() && v > 0.;
            let valid = match prior {
                PriorDistSpec::Normal { mu, sigma } => mu.is_finite() && positive(sigma),
                PriorDistSpec::HalfNormal { sigma } => positive(sigma),
                PriorDistSpec::HalfCauchy { scale } => positive(scale),
                PriorDistSpec::Cauchy { loc, scale } => loc.is_finite() && positive(scale),
                PriorDistSpec::StudentT { mu, sigma, nu } => {
                    mu.is_finite() && positive(sigma) && positive(nu)
                }
                PriorDistSpec::Gamma { alpha, beta }
                | PriorDistSpec::InvGamma { alpha, beta }
                | PriorDistSpec::Beta { alpha, beta } => positive(alpha) && positive(beta),
            };
            if !valid || params.iter().any(|p: &ParamNodeSpec| p.name == name) {
                return Err(HmcSmcError::InvalidInput(format!(
                    "invalid or duplicate prior for {name}"
                )));
            }
            params.push(ParamNodeSpec {
                name,
                constraint,
                prior,
            });
        }

        let find_param = |name: &str| -> HmcSmcResult<usize> {
            params
                .iter()
                .position(|p| p.name == name)
                .ok_or_else(|| HmcSmcError::ParseError(format!("unknown parameter '{name}'")))
        };

        let likelihood = if let Some(lik) = root.get("likelihood") {
            let ltype = lik
                .get("type")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| HmcSmcError::ParseError("likelihood missing 'type'".to_string()))?;
            match ltype {
                "none" => LikelihoodSpec::None,
                "normal_mean" => {
                    let pname = lik
                        .get("param")
                        .and_then(JsonValue::as_str)
                        .unwrap_or(&params[0].name);
                    let pidx = find_param(pname)?;
                    let sigma = lik.get("sigma").and_then(JsonValue::as_f64).unwrap_or(1.0);
                    let y = parse_f64_array(lik.get("y"))?;
                    LikelihoodSpec::NormalMean {
                        param_idx: pidx,
                        sigma,
                        y,
                    }
                }
                "normal_mean_scale" => {
                    let mu_idx = find_param(
                        lik.get("mu").and_then(JsonValue::as_str).ok_or_else(|| {
                            HmcSmcError::ParseError("normal_mean_scale requires 'mu'".to_string())
                        })?,
                    )?;
                    let sigma_idx =
                        find_param(lik.get("sigma").and_then(JsonValue::as_str).ok_or_else(
                            || {
                                HmcSmcError::ParseError(
                                    "normal_mean_scale requires 'sigma'".to_string(),
                                )
                            },
                        )?)?;
                    let y = parse_f64_array(lik.get("y"))?;
                    LikelihoodSpec::NormalMeanScale {
                        mu_idx,
                        sigma_idx,
                        y,
                    }
                }
                "linear_normal" | "logistic_regression" | "poisson_log_linear" => {
                    let intercept_idx = find_param(
                        lik.get("intercept")
                            .and_then(JsonValue::as_str)
                            .unwrap_or(&params[0].name),
                    )?;
                    let beta_names =
                        lik.get("betas")
                            .and_then(JsonValue::as_array)
                            .ok_or_else(|| {
                                HmcSmcError::ParseError(
                                    "regression likelihood requires 'betas'".to_string(),
                                )
                            })?;
                    let mut beta_indices = Vec::with_capacity(beta_names.len());
                    for bn in beta_names {
                        let s = bn.as_str().ok_or_else(|| {
                            HmcSmcError::ParseError("beta entry must be string".to_string())
                        })?;
                        beta_indices.push(find_param(s)?);
                    }
                    let y = parse_f64_array(lik.get("y"))?;
                    let x = parse_matrix_flat(lik.get("x"), y.len(), beta_indices.len())?;
                    if ltype == "linear_normal" {
                        let sigma_idx = match lik.get("sigma_param").and_then(JsonValue::as_str) {
                            Some(s) => Some(find_param(s)?),
                            None => None,
                        };
                        let fixed_sigma =
                            lik.get("sigma").and_then(JsonValue::as_f64).unwrap_or(1.0);
                        LikelihoodSpec::LinearNormal {
                            intercept_idx,
                            beta_indices,
                            sigma_idx,
                            fixed_sigma,
                            x,
                            y,
                        }
                    } else if ltype == "logistic_regression" {
                        LikelihoodSpec::LogisticRegression {
                            intercept_idx,
                            beta_indices,
                            x,
                            y,
                        }
                    } else {
                        LikelihoodSpec::PoissonLogLinear {
                            intercept_idx,
                            beta_indices,
                            x,
                            y,
                        }
                    }
                }
                "binomial_logit" => {
                    let pname = lik
                        .get("param")
                        .and_then(JsonValue::as_str)
                        .unwrap_or(&params[0].name);
                    let param_idx = find_param(pname)?;
                    let k = parse_f64_array(lik.get("k"))?;
                    let n = parse_f64_array(lik.get("n"))?;
                    if k.len() != n.len() {
                        return Err(HmcSmcError::DimensionMismatch(
                            "binomial_logit k and n lengths must match".to_string(),
                        ));
                    }
                    LikelihoodSpec::BinomialLogit { param_idx, k, n }
                }
                other => {
                    return Err(HmcSmcError::ParseError(format!(
                        "unsupported likelihood type '{other}'"
                    )));
                }
            }
        } else {
            LikelihoodSpec::None
        };

        let bad = match &likelihood {
            LikelihoodSpec::NormalMean { sigma, .. }
            | LikelihoodSpec::LinearNormal {
                fixed_sigma: sigma,
                sigma_idx: None,
                ..
            } => !sigma.is_finite() || *sigma <= 0.,
            LikelihoodSpec::LogisticRegression { y, .. } => y.iter().any(|&x| x != 0. && x != 1.),
            LikelihoodSpec::PoissonLogLinear { y, .. } => {
                y.iter().any(|&x| x < 0. || x.fract() != 0.)
            }
            LikelihoodSpec::BinomialLogit { k, n, .. } => k
                .iter()
                .zip(n)
                .any(|(&k, &n)| k < 0. || k > n || k.fract() != 0. || n.fract() != 0.),
            _ => false,
        };
        if bad {
            return Err(HmcSmcError::InvalidInput(
                "invalid likelihood scale or outcomes".into(),
            ));
        }
        Ok(Self {
            model_name,
            params,
            likelihood,
        })
    }

    fn constrain_param(tape: &mut Tape, u: Var, spec: &ConstraintSpec) -> HmcSmcResult<(Var, Var)> {
        match *spec {
            ConstraintSpec::Real => Ok((u, tape.constant(0.0))),
            ConstraintSpec::Positive => Ok(tape.constrain_positive(u)),
            ConstraintSpec::Lower(lo) => Ok(tape.constrain_lower(u, lo)),
            ConstraintSpec::Upper(hi) => Ok(tape.constrain_upper(u, hi)),
            ConstraintSpec::Bounded(lo, hi) => tape.constrain_bounded(u, lo, hi),
        }
    }

    fn constrain_f64(u: f64, spec: &ConstraintSpec) -> f64 {
        match *spec {
            ConstraintSpec::Real => u,
            ConstraintSpec::Positive => u.exp(),
            ConstraintSpec::Lower(lo) => lo + u.exp(),
            ConstraintSpec::Upper(hi) => hi - u.exp(),
            ConstraintSpec::Bounded(lo, hi) => lo + (hi - lo) * crate::math::sigmoid(u),
        }
    }
}

fn parse_f64_array(v: Option<&JsonValue>) -> HmcSmcResult<Vec<f64>> {
    let arr = v
        .and_then(JsonValue::as_array)
        .ok_or_else(|| HmcSmcError::ParseError("expected JSON number array".to_string()))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let x = item
            .as_f64()
            .ok_or_else(|| HmcSmcError::ParseError("expected number in array".to_string()))?;
        out.push(x);
    }
    Ok(out)
}

fn parse_matrix_flat(v: Option<&JsonValue>, rows: usize, cols: usize) -> HmcSmcResult<Vec<f64>> {
    let arr = v
        .and_then(JsonValue::as_array)
        .ok_or_else(|| HmcSmcError::ParseError("expected JSON 2D matrix 'x'".to_string()))?;
    if arr.len() != rows {
        return Err(HmcSmcError::DimensionMismatch(format!(
            "matrix 'x' expected {} rows, got {}",
            rows,
            arr.len()
        )));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for row_v in arr {
        let row = row_v
            .as_array()
            .ok_or_else(|| HmcSmcError::ParseError("matrix row must be array".to_string()))?;
        if row.len() != cols {
            return Err(HmcSmcError::DimensionMismatch(format!(
                "matrix row expected {} cols, got {}",
                cols,
                row.len()
            )));
        }
        for val in row {
            out.push(val.as_f64().ok_or_else(|| {
                HmcSmcError::ParseError("matrix element must be finite number".to_string())
            })?);
        }
    }
    Ok(out)
}

impl ProbModel for GraphModel {
    fn name(&self) -> &str {
        &self.model_name
    }

    fn dim(&self) -> usize {
        self.params.len()
    }

    fn n_obs(&self) -> usize {
        match &self.likelihood {
            LikelihoodSpec::None => 0,
            LikelihoodSpec::NormalMean { y, .. }
            | LikelihoodSpec::NormalMeanScale { y, .. }
            | LikelihoodSpec::LinearNormal { y, .. }
            | LikelihoodSpec::LogisticRegression { y, .. }
            | LikelihoodSpec::PoissonLogLinear { y, .. } => y.len(),
            LikelihoodSpec::BinomialLogit { k, .. } => k.len(),
        }
    }

    fn param_names(&self) -> Vec<String> {
        self.params.iter().map(|p| p.name.clone()).collect()
    }

    fn log_prior_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.params.len() {
            return Err(HmcSmcError::DimensionMismatch(
                "GraphModel parameter length mismatch".to_string(),
            ));
        }
        let mut terms = Vec::with_capacity(self.params.len() * 2);
        for (i, p) in self.params.iter().enumerate() {
            let (x, ladj) = Self::constrain_param(tape, q[i], &p.constraint)?;
            terms.push(ladj);
            let lp = match p.prior {
                PriorDistSpec::Normal { mu, sigma } => {
                    let mv = tape.constant(mu);
                    let sv = tape.constant(sigma);
                    tape.normal_lpdf(x, mv, sv)
                }
                PriorDistSpec::HalfNormal { sigma } => {
                    let sv = tape.constant(sigma);
                    tape.half_normal_lpdf(x, sv)
                }
                PriorDistSpec::HalfCauchy { scale } => {
                    let sv = tape.constant(scale);
                    tape.half_cauchy_lpdf(x, sv)
                }
                PriorDistSpec::Cauchy { loc, scale } => {
                    let lv = tape.constant(loc);
                    let sv = tape.constant(scale);
                    tape.cauchy_lpdf(x, lv, sv)
                }
                PriorDistSpec::StudentT { nu, mu, sigma } => {
                    let mv = tape.constant(mu);
                    let sv = tape.constant(sigma);
                    tape.student_t_lpdf(x, nu, mv, sv)?
                }
                PriorDistSpec::Gamma { alpha, beta } => tape.gamma_lpdf(x, alpha, beta)?,
                PriorDistSpec::InvGamma { alpha, beta } => tape.inv_gamma_lpdf(x, alpha, beta)?,
                PriorDistSpec::Beta { alpha, beta } => tape.beta_lpdf(x, alpha, beta)?,
            };
            terms.push(lp);
        }
        Ok(tape.sum(&terms))
    }

    fn log_lik_tape(&self, tape: &mut Tape, q: &[Var]) -> HmcSmcResult<Var> {
        if q.len() != self.params.len() {
            return Err(HmcSmcError::DimensionMismatch(
                "GraphModel parameter length mismatch".to_string(),
            ));
        }
        let mut constrained = Vec::with_capacity(self.params.len());
        for (i, p) in self.params.iter().enumerate() {
            let (x, _) = Self::constrain_param(tape, q[i], &p.constraint)?;
            constrained.push(x);
        }
        match &self.likelihood {
            LikelihoodSpec::None => Ok(tape.constant(0.0)),
            LikelihoodSpec::NormalMean {
                param_idx,
                sigma,
                y,
            } => {
                let mu = constrained[*param_idx];
                let sv = tape.constant(*sigma);
                let mut terms = Vec::with_capacity(y.len());
                for &yi in y {
                    let yv = tape.constant(yi);
                    terms.push(tape.normal_lpdf(yv, mu, sv));
                }
                Ok(tape.sum(&terms))
            }
            LikelihoodSpec::NormalMeanScale {
                mu_idx,
                sigma_idx,
                y,
            } => {
                let mu = constrained[*mu_idx];
                let sv = constrained[*sigma_idx];
                let mut terms = Vec::with_capacity(y.len());
                for &yi in y {
                    let yv = tape.constant(yi);
                    terms.push(tape.normal_lpdf(yv, mu, sv));
                }
                Ok(tape.sum(&terms))
            }
            LikelihoodSpec::LinearNormal {
                intercept_idx,
                beta_indices,
                sigma_idx,
                fixed_sigma,
                x,
                y,
            } => {
                let alpha = constrained[*intercept_idx];
                let sv = match sigma_idx {
                    Some(idx) => constrained[*idx],
                    None => tape.constant(*fixed_sigma),
                };
                let p = beta_indices.len();
                let mut terms = Vec::with_capacity(y.len());
                for (i, &yi) in y.iter().enumerate() {
                    let mut eta = alpha;
                    for (j, &bidx) in beta_indices.iter().enumerate() {
                        let prod = tape.mul_const(constrained[bidx], x[i * p + j]);
                        eta = tape.add(eta, prod);
                    }
                    let yv = tape.constant(yi);
                    terms.push(tape.normal_lpdf(yv, eta, sv));
                }
                Ok(tape.sum(&terms))
            }
            LikelihoodSpec::LogisticRegression {
                intercept_idx,
                beta_indices,
                x,
                y,
            } => {
                let alpha = constrained[*intercept_idx];
                let p = beta_indices.len();
                let mut terms = Vec::with_capacity(y.len());
                for (i, &yi) in y.iter().enumerate() {
                    let mut eta = alpha;
                    for (j, &bidx) in beta_indices.iter().enumerate() {
                        let prod = tape.mul_const(constrained[bidx], x[i * p + j]);
                        eta = tape.add(eta, prod);
                    }
                    terms.push(tape.bernoulli_logit_lpmf(yi, eta));
                }
                Ok(tape.sum(&terms))
            }
            LikelihoodSpec::PoissonLogLinear {
                intercept_idx,
                beta_indices,
                x,
                y,
            } => {
                let alpha = constrained[*intercept_idx];
                let p = beta_indices.len();
                let mut terms = Vec::with_capacity(y.len());
                for (i, &yi) in y.iter().enumerate() {
                    let mut eta = alpha;
                    for (j, &bidx) in beta_indices.iter().enumerate() {
                        let prod = tape.mul_const(constrained[bidx], x[i * p + j]);
                        eta = tape.add(eta, prod);
                    }
                    terms.push(tape.poisson_log_lpmf(yi, eta));
                }
                Ok(tape.sum(&terms))
            }
            LikelihoodSpec::BinomialLogit { param_idx, k, n } => {
                let eta = constrained[*param_idx];
                let mut terms = Vec::with_capacity(k.len());
                for (&ki, &ni) in k.iter().zip(n.iter()) {
                    terms.push(tape.binomial_logit_lpmf(ki, ni, eta));
                }
                Ok(tape.sum(&terms))
            }
        }
    }

    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> HmcSmcResult<()> {
        if q.len() != self.dim() || out.len() != self.n_obs() {
            return Err(HmcSmcError::DimensionMismatch(
                "GraphModel log_lik_pointwise length mismatch".to_string(),
            ));
        }
        let constrained: Vec<f64> = self
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| Self::constrain_f64(q[i], &p.constraint))
            .collect();
        match &self.likelihood {
            LikelihoodSpec::None => Ok(()),
            LikelihoodSpec::NormalMean {
                param_idx,
                sigma,
                y,
            } => {
                let mu = constrained[*param_idx];
                let c = -LN_SQRT_2PI - sigma.ln();
                for (i, &yi) in y.iter().enumerate() {
                    let z = (yi - mu) / sigma;
                    out[i] = c - 0.5 * z * z;
                }
                Ok(())
            }
            LikelihoodSpec::NormalMeanScale {
                mu_idx,
                sigma_idx,
                y,
            } => {
                let mu = constrained[*mu_idx];
                let sigma = constrained[*sigma_idx];
                let c = -LN_SQRT_2PI - sigma.ln();
                for (i, &yi) in y.iter().enumerate() {
                    let z = (yi - mu) / sigma;
                    out[i] = c - 0.5 * z * z;
                }
                Ok(())
            }
            LikelihoodSpec::LinearNormal {
                intercept_idx,
                beta_indices,
                sigma_idx,
                fixed_sigma,
                x,
                y,
            } => {
                let alpha = constrained[*intercept_idx];
                let sigma = sigma_idx.map(|i| constrained[i]).unwrap_or(*fixed_sigma);
                let c = -LN_SQRT_2PI - sigma.ln();
                let p = beta_indices.len();
                for (i, &yi) in y.iter().enumerate() {
                    let mut eta = alpha;
                    for (j, &bidx) in beta_indices.iter().enumerate() {
                        eta += x[i * p + j] * constrained[bidx];
                    }
                    let z = (yi - eta) / sigma;
                    out[i] = c - 0.5 * z * z;
                }
                Ok(())
            }
            LikelihoodSpec::LogisticRegression {
                intercept_idx,
                beta_indices,
                x,
                y,
            } => {
                let alpha = constrained[*intercept_idx];
                let p = beta_indices.len();
                for (i, &yi) in y.iter().enumerate() {
                    let mut eta = alpha;
                    for (j, &bidx) in beta_indices.iter().enumerate() {
                        eta += x[i * p + j] * constrained[bidx];
                    }
                    out[i] = -log1p_exp((1. - 2. * yi) * eta);
                }
                Ok(())
            }
            LikelihoodSpec::PoissonLogLinear {
                intercept_idx,
                beta_indices,
                x,
                y,
            } => {
                let alpha = constrained[*intercept_idx];
                let p = beta_indices.len();
                for (i, &yi) in y.iter().enumerate() {
                    let mut eta = alpha;
                    for (j, &bidx) in beta_indices.iter().enumerate() {
                        eta += x[i * p + j] * constrained[bidx];
                    }
                    out[i] = yi * eta - eta.exp() - ln_gamma(yi + 1.0);
                }
                Ok(())
            }
            LikelihoodSpec::BinomialLogit { param_idx, k, n } => {
                let eta = constrained[*param_idx];
                let sp = log1p_exp(eta);
                for (i, (&ki, &ni)) in k.iter().zip(n.iter()).enumerate() {
                    let c = ln_gamma(ni + 1.0) - ln_gamma(ki + 1.0) - ln_gamma(ni - ki + 1.0);
                    out[i] = c + ki * eta - ni * sp;
                }
                Ok(())
            }
        }
    }

    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> HmcSmcResult<()> {
        if out.len() != self.params.len() {
            return Err(HmcSmcError::DimensionMismatch(
                "GraphModel sample_prior length mismatch".to_string(),
            ));
        }
        for (i, p) in self.params.iter().enumerate() {
            let compatible = matches!(
                (&p.constraint, &p.prior),
                (
                    ConstraintSpec::Real,
                    PriorDistSpec::Normal { .. }
                        | PriorDistSpec::Cauchy { .. }
                        | PriorDistSpec::StudentT { .. }
                ) | (
                    ConstraintSpec::Positive | ConstraintSpec::Lower(0.),
                    PriorDistSpec::HalfNormal { .. }
                        | PriorDistSpec::HalfCauchy { .. }
                        | PriorDistSpec::Gamma { .. }
                        | PriorDistSpec::InvGamma { .. }
                ) | (ConstraintSpec::Bounded(0., 1.), PriorDistSpec::Beta { .. })
            );
            if !compatible {
                return Err(HmcSmcError::InvalidInput(format!(
                    "SMC requires matching prior and constraint support for {}",
                    p.name
                )));
            }
            // Sample directly in unconstrained coordinates to preserve both tails.
            out[i] = match p.prior {
                PriorDistSpec::Normal { mu, sigma } => mu + sigma * rng.next_normal(),
                PriorDistSpec::HalfNormal { sigma } => sigma.ln() + rng.next_normal().abs().ln(),
                PriorDistSpec::HalfCauchy { scale } => {
                    scale.ln() + (0.5 * PI * rng.next_f64()).tan().ln()
                }
                PriorDistSpec::Cauchy { loc, scale } => {
                    loc + scale * (PI * (rng.next_f64() - 0.5)).tan()
                }
                PriorDistSpec::StudentT { nu, mu, sigma } => {
                    mu + sigma * rng.next_normal() / (2. * rng.next_gamma(0.5 * nu, 1.) / nu).sqrt()
                }
                PriorDistSpec::Gamma { alpha, beta } => rng.next_gamma(alpha, 1.).ln() - beta.ln(),
                PriorDistSpec::InvGamma { alpha, beta } => {
                    beta.ln() - rng.next_gamma(alpha, 1.).ln()
                }
                PriorDistSpec::Beta { alpha, beta } => {
                    rng.next_gamma(alpha, 1.).ln() - rng.next_gamma(beta, 1.).ln()
                }
            };
            if !out[i].is_finite() {
                return Err(HmcSmcError::NumericalFailure(format!(
                    "prior draw overflow for {}",
                    p.name
                )));
            }
        }
        Ok(())
    }

    fn to_constrained(&self, q: &[f64]) -> Vec<f64> {
        self.params
            .iter()
            .enumerate()
            .map(|(i, p)| Self::constrain_f64(q[i], &p.constraint))
            .collect()
    }
}
