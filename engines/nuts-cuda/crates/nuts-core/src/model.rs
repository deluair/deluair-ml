//! Hierarchical GLMM model compilation, likelihoods, priors, and Wengert-tape evaluation.

use crate::ad::{Tape, Var};
use crate::error::{NutsError, Result};
use crate::formula::{
    compile_linear_predictor, parse_formula, CompiledLinearPredictor, DataFrame, Parameterization,
};
use crate::math::{lgamma, log1m_exp, log_normal_cdf, log_sigmoid, log_sum_exp, sigmoid};

/// Supported observation likelihood families.
#[derive(Debug, Clone, PartialEq)]
pub enum Likelihood {
    /// Gaussian likelihood with scalar `sigma > 0` or distributional `sigma ~ ...` sub-formula.
    Gaussian,
    /// Student-t likelihood with estimated `sigma > 0` and degrees of freedom `nu > 0`.
    StudentT,
    /// Bernoulli likelihood with logit link (`y in {0, 1}`).
    BernoulliLogit,
    /// Bernoulli likelihood with probit link (`y in {0, 1}`).
    BernoulliProbit,
    /// Binomial likelihood with logit link (`y` successes out of `trials` trials).
    BinomialLogit,
    /// Poisson count likelihood with log link (`y >= 0`).
    PoissonLog,
    /// Negative Binomial (NB2) count likelihood with log link (`y >= 0`) and overdispersion `phi > 0`.
    NegativeBinomialLog,
    /// Cumulative Ordinal proportional-odds logit model (`y in {0, ..., num_categories - 1}`).
    CumulativeOrdinal {
        /// Total number of ordered categories (`>= 2`).
        num_categories: usize,
    },
    /// Zero-Inflated Poisson with logit zero-inflation probability (`zi ~ ...`).
    ZeroInflatedPoisson,
    /// Zero-Inflated Negative Binomial (NB2) with logit zero-inflation probability (`zi ~ ...`) and `phi > 0`.
    ZeroInflatedNegBinomial,
    /// Hurdle Poisson with logit hurdle probability (`hu ~ ...`) for `y == 0`.
    HurdlePoisson,
    /// Hurdle Negative Binomial (NB2) with logit hurdle probability (`hu ~ ...`) for `y == 0` and `phi > 0`.
    HurdleNegBinomial,
    /// Right-censored Exponential survival model (`Surv(time, event)`).
    ExponentialSurvival,
    /// Right-censored Weibull survival model (`Surv(time, event)`) with shape `k > 0`.
    WeibullSurvival,
    /// Right-censored Cox proportional hazards partial likelihood (`Surv(time, event)`).
    CoxPH,
}

/// Prior hyperparameters for hierarchical GLMM parameters.
#[derive(Debug, Clone)]
pub struct PriorConfig {
    /// Standard deviation of Normal(0, sd) prior on fixed effects and ordered cutpoints.
    pub beta_sd: f64,
    /// Scale of Half-Normal(0, sd) prior on residual `sigma` and random-effect scales `tau`.
    pub scale_sd: f64,
    /// LKJ correlation concentration `eta > 0` (`1.0` = uniform over correlation matrices).
    pub lkj_eta: f64,
    /// Gamma shape parameter for `phi`, `nu`, `weibull_shape`.
    pub pos_shape: f64,
    /// Gamma rate parameter for `phi`, `nu`, `weibull_shape`.
    pub pos_rate: f64,
}

impl Default for PriorConfig {
    fn default() -> Self {
        Self {
            beta_sd: 5.0,
            scale_sd: 2.5,
            lkj_eta: 1.5,
            pos_shape: 2.0,
            pos_rate: 0.5,
        }
    }
}

/// Abstract log-posterior target supporting reverse-mode gradient and optional pointwise log-likelihoods.
pub trait LogPosterior: Sync {
    /// Dimension of the unconstrained parameter vector `theta`.
    fn dim(&self) -> usize;

    /// Human-readable names of unconstrained parameters (length `dim()`).
    fn param_names(&self) -> &[String];

    /// Evaluates `(log_posterior, gradient)` at unconstrained `theta` using caller-owned `tape`.
    fn log_prob_and_grad(
        &self,
        theta: &[f64],
        tape: &mut Tape,
        grad_out: &mut [f64],
    ) -> Result<f64>;

    /// Number of observations for pointwise log-likelihood (`0` if not observation-indexed).
    fn num_obs(&self) -> usize {
        0
    }

    /// Evaluates pointwise observation log-likelihoods `log p(y_i | theta)` for PSIS-LOO.
    fn log_lik_pointwise(&self, _theta: &[f64]) -> Result<Vec<f64>> {
        Err(NutsError::InvalidInput(
            "pointwise log-likelihood not implemented for this model".to_string(),
        ))
    }

    /// Evaluate a contiguous block for independent-observation PSIS.
    fn log_lik_block(&self, theta: &[f64], range: std::ops::Range<usize>) -> Result<Vec<f64>> {
        let row = self.log_lik_pointwise(theta)?;
        if range.start == 0 && range.end == row.len() {
            return Ok(row);
        }
        row.get(range)
            .map(<[f64]>::to_vec)
            .ok_or_else(|| NutsError::DimensionMismatch("invalid likelihood block".into()))
    }

    /// Maps unconstrained parameter vector `theta` to interpretable constrained parameter values
    /// (e.g. `sigma = exp(log_sigma)`, correlation coefficients, ordered cutpoints).
    fn constrained_names_and_values(&self, theta: &[f64]) -> Result<(Vec<String>, Vec<f64>)> {
        Ok((self.param_names().to_vec(), theta.to_vec()))
    }
}

#[derive(Debug, Clone)]
struct PredictorLayout {
    compiled: CompiledLinearPredictor,
    beta_offset: usize,
    random_layouts: Vec<RandomBlockLayout>,
}

#[derive(Debug, Clone)]
struct RandomBlockLayout {
    log_tau_offset: usize,
    raw_lkj_offset: usize,
    effects_offset: usize,
}

#[derive(Debug, Clone)]
struct CoxEventGroup {
    event_indices: Vec<usize>,
    risk_start_idx: usize,
}

/// Compiled hierarchical GLMM model ready for multi-threaded reverse-mode AD evaluation.
#[derive(Debug, Clone)]
pub struct GlmmModel {
    /// Observation likelihood family.
    pub likelihood: Likelihood,
    /// Prior configuration.
    pub priors: PriorConfig,
    /// Primary response vector `y` (or survival times).
    y: Vec<f64>,
    /// Precomputed `ln(y!)` for count likelihoods.
    lgamma_y1: Vec<f64>,
    /// Trial counts for `BinomialLogit`, or event indicators `0/1` for survival, or empty.
    aux_obs: Vec<f64>,
    /// Precomputed `ln(n! / (y! (n-y)!))` for `BinomialLogit`.
    log_binom_coeff: Vec<f64>,
    /// Precomputed `ln(time)` for `WeibullSurvival`.
    log_time: Vec<f64>,
    /// Sorted indices (ascending time) for `CoxPH`.
    cox_order: Vec<usize>,
    /// Event tie groups ordered from largest time down to smallest time for `CoxPH`.
    cox_groups: Vec<CoxEventGroup>,
    /// Main linear predictor layout (`mu` / `eta`).
    main_pred: PredictorLayout,
    gaussian_lines: Option<Vec<crate::gaussian::GaussianLine>>,
    /// Optional distributional / auxiliary linear predictor (`sigma`, `zi`, or `hu`).
    aux_pred: Option<PredictorLayout>,
    /// Offset for scalar positive parameter (`log_sigma`, `log_phi`, or `log_shape`), if present.
    scalar_pos_offset: Option<usize>,
    /// Offset for second positive parameter (`log_nu` for StudentT), if present.
    scalar_pos2_offset: Option<usize>,
    /// Offset for ordered cutpoints (`K - 1` unconstrained params) in `CumulativeOrdinal`.
    cutpoints_offset: Option<usize>,
    /// Total unconstrained dimension.
    total_dim: usize,
    /// Unconstrained parameter names.
    names: Vec<String>,
}

/// Configuration for building a [`GlmmModel`].
#[derive(Debug, Clone)]
pub struct GlmmSpec {
    /// Main R/brms-style formula, e.g. `y ~ 1 + x + (1 + x | group)`.
    pub formula: String,
    /// Optional distributional sub-formula (`sigma ~ ...`, `zi ~ ...`, `hu ~ ...`).
    pub aux_formula: Option<String>,
    /// Likelihood family.
    pub likelihood: Likelihood,
    /// Hierarchical random-effect parameterization (`Auto`, `NonCentered`, `Centered`).
    pub parameterization: Parameterization,
    /// Prior configuration.
    pub priors: PriorConfig,
}

impl GlmmModel {
    /// Compiles a [`GlmmSpec`] against a [`DataFrame`] into a thread-safe [`GlmmModel`].
    pub fn from_spec(spec: &GlmmSpec, df: &DataFrame) -> Result<Self> {
        let priors = &spec.priors;
        if [
            priors.beta_sd,
            priors.scale_sd,
            priors.lkj_eta,
            priors.pos_shape,
            priors.pos_rate,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(NutsError::InvalidInput(
                "prior scales, shapes and rates must be positive and finite".into(),
            ));
        }
        let mut parsed_main = parse_formula(&spec.formula)?;
        if spec.likelihood == Likelihood::CoxPH {
            parsed_main.has_intercept = false;
        }
        if matches!(spec.likelihood, Likelihood::CumulativeOrdinal { .. }) {
            // Cutpoints serve as category intercepts; drop redundant fixed intercept.
            parsed_main.has_intercept = false;
        }
        let main_compiled = compile_linear_predictor(&parsed_main, df, spec.parameterization)?;

        let n = df.nrows;
        if n == 0 {
            return Err(NutsError::InvalidInput(
                "dataset must have at least one observation".to_string(),
            ));
        }

        // Extract response and likelihood-specific auxiliary columns
        let (y, aux_obs, log_binom_coeff, log_time) = match &spec.likelihood {
            Likelihood::Gaussian | Likelihood::StudentT => (
                df.get_numeric(&parsed_main.lhs)?.to_vec(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
            Likelihood::BernoulliLogit | Likelihood::BernoulliProbit => {
                let y = df.get_numeric(&parsed_main.lhs)?.to_vec();
                for &v in &y {
                    if (v - 0.0).abs() > 1e-12 && (v - 1.0).abs() > 1e-12 {
                        return Err(NutsError::InvalidInput(
                            "Bernoulli response must be 0 or 1".to_string(),
                        ));
                    }
                }
                (y, Vec::new(), Vec::new(), Vec::new())
            }
            Likelihood::BinomialLogit => {
                let y = df.get_numeric(&parsed_main.lhs)?.to_vec();
                let tcol = parsed_main.trials_col.as_deref().unwrap_or("trials");
                let trials = df.get_numeric(tcol)?.to_vec();
                let mut lbc = Vec::with_capacity(n);
                for i in 0..n {
                    if y[i].fract() != 0.0
                        || trials[i].fract() != 0.0
                        || y[i] < 0.0
                        || trials[i] <= 0.0
                        || y[i] > trials[i]
                    {
                        return Err(NutsError::InvalidInput(format!(
                            "invalid binomial (y={}, trials={}) at row {i}",
                            y[i], trials[i]
                        )));
                    }
                    lbc.push(
                        lgamma(trials[i] + 1.0)
                            - lgamma(y[i] + 1.0)
                            - lgamma(trials[i] - y[i] + 1.0),
                    );
                }
                (y, trials, lbc, Vec::new())
            }
            Likelihood::PoissonLog
            | Likelihood::NegativeBinomialLog
            | Likelihood::ZeroInflatedPoisson
            | Likelihood::ZeroInflatedNegBinomial
            | Likelihood::HurdlePoisson
            | Likelihood::HurdleNegBinomial => {
                let y = df.get_numeric(&parsed_main.lhs)?.to_vec();
                for (i, &v) in y.iter().enumerate() {
                    if v < 0.0 || (v - v.round()).abs() > 1e-9 {
                        return Err(NutsError::InvalidInput(format!(
                            "count response must be non-negative integer, got {v} at row {i}"
                        )));
                    }
                }
                (y, Vec::new(), Vec::new(), Vec::new())
            }
            Likelihood::CumulativeOrdinal { num_categories } => {
                if *num_categories < 2 {
                    return Err(NutsError::InvalidInput(
                        "CumulativeOrdinal requires num_categories >= 2".to_string(),
                    ));
                }
                let y = df.get_numeric(&parsed_main.lhs)?.to_vec();
                for (i, &v) in y.iter().enumerate() {
                    let r = v.round();
                    if (v - r).abs() > 1e-9 || r < 0.0 || (r as usize) >= *num_categories {
                        return Err(NutsError::InvalidInput(format!(
                            "ordinal response must be in 0..{}, got {v} at row {i}",
                            num_categories
                        )));
                    }
                }
                (y, Vec::new(), Vec::new(), Vec::new())
            }
            Likelihood::ExponentialSurvival | Likelihood::WeibullSurvival | Likelihood::CoxPH => {
                let (t_col, e_col) = match &parsed_main.surv_cols {
                    Some((t, e)) => (t.as_str(), e.as_str()),
                    None => (parsed_main.lhs.as_str(), "event"),
                };
                let time = df.get_numeric(t_col)?.to_vec();
                let event = df.get_numeric(e_col)?.to_vec();
                let mut lt = Vec::with_capacity(n);
                for i in 0..n {
                    if time[i] <= 0.0 {
                        return Err(NutsError::InvalidInput(format!(
                            "survival time must be > 0, got {} at row {i}",
                            time[i]
                        )));
                    }
                    if (event[i] - 0.0).abs() > 1e-12 && (event[i] - 1.0).abs() > 1e-12 {
                        return Err(NutsError::InvalidInput(format!(
                            "survival event must be 0 or 1, got {} at row {i}",
                            event[i]
                        )));
                    }
                    lt.push(time[i].ln());
                }
                (time, event, Vec::new(), lt)
            }
        };

        let lgamma_y1: Vec<f64> = match &spec.likelihood {
            Likelihood::PoissonLog
            | Likelihood::NegativeBinomialLog
            | Likelihood::ZeroInflatedPoisson
            | Likelihood::ZeroInflatedNegBinomial
            | Likelihood::HurdlePoisson
            | Likelihood::HurdleNegBinomial => y.iter().map(|&v| lgamma(v + 1.0)).collect(),
            _ => Vec::new(),
        };

        // Precompute Cox PH sorted descending risk sets
        let (cox_order, cox_groups) = if matches!(spec.likelihood, Likelihood::CoxPH) {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| y[a].total_cmp(&y[b]));
            // Walk from largest time down to smallest time grouping tied event times
            let mut groups = Vec::new();
            let mut i = n;
            while i > 0 {
                let t_cur = y[order[i - 1]];
                let mut start = i - 1;
                while start > 0 && (y[order[start - 1]] - t_cur).abs() <= 1e-12 {
                    start -= 1;
                }
                let mut ev_idx = Vec::new();
                for &obs_idx in &order[start..i] {
                    if aux_obs[obs_idx] > 0.5 {
                        ev_idx.push(obs_idx);
                    }
                }
                if !ev_idx.is_empty() {
                    groups.push(CoxEventGroup {
                        event_indices: ev_idx,
                        risk_start_idx: start,
                    });
                }
                i = start;
            }
            (order, groups)
        } else {
            (Vec::new(), Vec::new())
        };

        // Optional auxiliary predictor:
        // - If aux_formula is provided, compile it.
        // - If ZIP/ZINB/Hurdle and aux_formula is None, default to intercept-only (`zi ~ 1` / `hu ~ 1`).
        let aux_compiled = if let Some(ref af) = spec.aux_formula {
            let parsed_aux = parse_formula(af)?;
            let expected = match spec.likelihood {
                Likelihood::Gaussian => "sigma",
                Likelihood::ZeroInflatedPoisson | Likelihood::ZeroInflatedNegBinomial => "zi",
                Likelihood::HurdlePoisson | Likelihood::HurdleNegBinomial => "hu",
                _ => {
                    return Err(NutsError::FormulaError(
                        "unsupported auxiliary formula for this family".into(),
                    ))
                }
            };
            if parsed_aux.lhs != expected
                || parsed_aux.trials_col.is_some()
                || parsed_aux.surv_cols.is_some()
            {
                return Err(NutsError::FormulaError(format!(
                    "expected {expected} auxiliary formula"
                )));
            }
            Some(compile_linear_predictor(
                &parsed_aux,
                df,
                spec.parameterization,
            )?)
        } else {
            match spec.likelihood {
                Likelihood::ZeroInflatedPoisson
                | Likelihood::ZeroInflatedNegBinomial
                | Likelihood::HurdlePoisson
                | Likelihood::HurdleNegBinomial => {
                    let prefix = match spec.likelihood {
                        Likelihood::ZeroInflatedPoisson | Likelihood::ZeroInflatedNegBinomial => {
                            "zi ~ 1"
                        }
                        _ => "hu ~ 1",
                    };
                    let parsed_aux = parse_formula(prefix)?;
                    Some(compile_linear_predictor(
                        &parsed_aux,
                        df,
                        spec.parameterization,
                    )?)
                }
                _ => None,
            }
        };

        // Assign parameter offsets and readable names
        let mut names = Vec::new();
        let mut offset = 0usize;

        let main_pred = layout_predictor(main_compiled, "b", &mut offset, &mut names);

        let aux_pred = aux_compiled.map(|c| {
            let pfx = match spec.likelihood {
                Likelihood::Gaussian => "b_sigma",
                Likelihood::ZeroInflatedPoisson | Likelihood::ZeroInflatedNegBinomial => "b_zi",
                Likelihood::HurdlePoisson | Likelihood::HurdleNegBinomial => "b_hu",
                _ => "b_aux",
            };
            layout_predictor(c, pfx, &mut offset, &mut names)
        });

        let scalar_pos_offset = match spec.likelihood {
            Likelihood::Gaussian if aux_pred.is_none() => {
                names.push("log_sigma".to_string());
                let idx = offset;
                offset += 1;
                Some(idx)
            }
            Likelihood::StudentT => {
                names.push("log_sigma".to_string());
                let idx = offset;
                offset += 1;
                Some(idx)
            }
            Likelihood::NegativeBinomialLog
            | Likelihood::ZeroInflatedNegBinomial
            | Likelihood::HurdleNegBinomial => {
                names.push("log_phi".to_string());
                let idx = offset;
                offset += 1;
                Some(idx)
            }
            Likelihood::WeibullSurvival => {
                names.push("log_shape".to_string());
                let idx = offset;
                offset += 1;
                Some(idx)
            }
            _ => None,
        };

        let scalar_pos2_offset = match spec.likelihood {
            Likelihood::StudentT => {
                names.push("log_nu".to_string());
                let idx = offset;
                offset += 1;
                Some(idx)
            }
            _ => None,
        };

        let cutpoints_offset = match spec.likelihood {
            Likelihood::CumulativeOrdinal { num_categories } => {
                let idx = offset;
                for k in 0..(num_categories - 1) {
                    names.push(format!("cutpoint_raw_{k}"));
                    offset += 1;
                }
                Some(idx)
            }
            _ => None,
        };

        let gaussian_lines = if spec.likelihood == Likelihood::Gaussian && aux_pred.is_none() {
            crate::gaussian::group_lines(&main_pred.compiled, &y)?
        } else {
            None
        };
        Ok(Self {
            gaussian_lines,
            likelihood: spec.likelihood.clone(),
            priors: spec.priors.clone(),
            y,
            lgamma_y1,
            aux_obs,
            log_binom_coeff,
            log_time,
            cox_order,
            cox_groups,
            main_pred,
            aux_pred,
            scalar_pos_offset,
            scalar_pos2_offset,
            cutpoints_offset,
            total_dim: offset,
            names,
        })
    }

    pub(crate) fn metal_moments(&self) -> Result<Vec<f64>> {
        if let (Some(lines), [block]) = (
            &self.gaussian_lines,
            self.main_pred.compiled.random_blocks.as_slice(),
        ) {
            if self.likelihood == Likelihood::Gaussian
                && block.correlated
                && block.parameterization == Parameterization::NonCentered
                && self.total_dim <= 512
            {
                let mut values = vec![
                    1.0 / self.priors.beta_sd.powi(2),
                    1.0 / self.priors.scale_sd.powi(2),
                    self.priors.lkj_eta,
                ];
                for line in lines {
                    values.extend(line.moments());
                }
                return Ok(values);
            }
        }
        Err(NutsError::InvalidInput("Metal requires a non-centered Gaussian y ~ 1 + x + (1 + x | group) with at most 253 groups".into()))
    }

    fn eval_predictor_vars_on_tape(
        &self,
        layout: &PredictorLayout,
        theta_vars: &[Var],
        tape: &mut Tape,
        prior_terms: &mut Vec<Var>,
    ) -> Vec<Vec<Var>> {
        let p = layout.compiled.p_fixed;
        let beta_vars = &theta_vars[layout.beta_offset..layout.beta_offset + p];

        // Normal priors on fixed effects: -0.5 * (b / beta_sd)^2
        let inv_sd2 = 1.0 / (self.priors.beta_sd * self.priors.beta_sd);
        for &bv in beta_vars {
            let b2 = tape.mul(bv, bv);
            prior_terms.push(tape.mul_const(b2, -0.5 * inv_sd2));
        }

        // Compute group random effects `u[g, k]` per random block
        let mut block_u: Vec<Vec<Var>> = Vec::with_capacity(layout.compiled.random_blocks.len());
        let inv_tau_sd2 = 1.0 / (self.priors.scale_sd * self.priors.scale_sd);

        for (b_idx, block) in layout.compiled.random_blocks.iter().enumerate() {
            let bl = &layout.random_layouts[b_idx];
            let k = block.effect_names.len();
            let g_count = block.group_levels.len();

            let mut taus = Vec::with_capacity(k);
            for j in 0..k {
                let log_tau = theta_vars[bl.log_tau_offset + j];
                let tau = tape.exp(log_tau);
                let tau2 = tape.mul(tau, tau);
                // Half-Normal(0, scale_sd) + log-Jacobian (+log_tau)
                let lp_tau = tape.mul_const(tau2, -0.5 * inv_tau_sd2);
                prior_terms.push(lp_tau);
                prior_terms.push(log_tau);
                taus.push(tau);
            }

            // Build LKJ Cholesky factor L (k x k) if correlated & k > 1
            let l_mat: Vec<Option<Var>> = if block.correlated && k > 1 {
                let mut l_entries = vec![None; k * k];
                l_entries[0] = Some(tape.constant(1.0));
                let mut lkj_idx = 0usize;
                for i in 1..k {
                    let mut acc = tape.constant(1.0);
                    for j in 0..i {
                        let raw = theta_vars[bl.raw_lkj_offset + lkj_idx];
                        lkj_idx += 1;
                        let z = tape.tanh(raw);
                        let twice = tape.mul_const(raw, 2.0);
                        let neg = tape.neg(twice);
                        let left = tape.log_sigmoid(twice);
                        let right = tape.log_sigmoid(neg);
                        let both = tape.add(left, right);
                        let log_omz2 = tape.add_const(both, 4.0_f64.ln());
                        let one_minus_z2 = tape.exp(log_omz2);
                        // Stick-breaking L_ij = z * sqrt(acc)
                        let sqrt_acc = tape.sqrt(acc);
                        l_entries[i * k + j] = Some(tape.mul(z, sqrt_acc));
                        acc = tape.mul(acc, one_minus_z2);

                        // Jacobian of tanh + stick-breaking: (1 + 0.5 * (i - j - 1)) * ln(1 - z^2)
                        let jac_coeff = 1.0 + 0.5 * ((i - j - 1) as f64);
                        prior_terms.push(tape.mul_const(log_omz2, jac_coeff));
                    }
                    let l_ii = tape.sqrt(acc);
                    l_entries[i * k + i] = Some(l_ii);
                    // LKJ Cholesky log-density: (k - i - 1 + 2*(eta - 1)) * ln(L_ii)
                    let lkj_exp = ((k - i - 1) as f64) + 2.0 * (self.priors.lkj_eta - 1.0);
                    if lkj_exp.abs() > 1e-12 {
                        let log_lii = tape.ln(l_ii);
                        prior_terms.push(tape.mul_const(log_lii, lkj_exp));
                    }
                }
                l_entries
            } else {
                Vec::new()
            };

            let mut u_all = Vec::with_capacity(g_count * k);
            match block.parameterization {
                Parameterization::NonCentered | Parameterization::Auto => {
                    for g in 0..g_count {
                        let base = bl.effects_offset + g * k;
                        let zs = &theta_vars[base..base + k];
                        for &zv in zs {
                            let z2 = tape.mul(zv, zv);
                            prior_terms.push(tape.mul_const(z2, -0.5));
                        }
                        if block.correlated && k > 1 {
                            for i in 0..k {
                                let mut acc = tape.constant(0.0);
                                for j in 0..=i {
                                    if let Some(lij) = l_mat[i * k + j] {
                                        let prod = tape.mul(lij, zs[j]);
                                        acc = tape.add(acc, prod);
                                    }
                                }
                                u_all.push(tape.mul(taus[i], acc));
                            }
                        } else {
                            for i in 0..k {
                                u_all.push(tape.mul(taus[i], zs[i]));
                            }
                        }
                    }
                }
                Parameterization::Centered => {
                    for g in 0..g_count {
                        let base = bl.effects_offset + g * k;
                        let us = &theta_vars[base..base + k];
                        // Standardized v_i = u_i / tau_i, subtract log(tau_i)
                        let mut vs = Vec::with_capacity(k);
                        for i in 0..k {
                            vs.push(tape.div(us[i], taus[i]));
                            prior_terms.push(tape.neg(theta_vars[bl.log_tau_offset + i]));
                        }
                        if block.correlated && k > 1 {
                            let mut zs = Vec::with_capacity(k);
                            for i in 0..k {
                                let mut rhs = vs[i];
                                for j in 0..i {
                                    if let Some(lij) = l_mat[i * k + j] {
                                        let prod = tape.mul(lij, zs[j]);
                                        rhs = tape.sub(rhs, prod);
                                    }
                                }
                                let l_ii = l_mat[i * k + i].unwrap_or(vs[i]);
                                let zi = tape.div(rhs, l_ii);
                                let z2 = tape.mul(zi, zi);
                                prior_terms.push(tape.mul_const(z2, -0.5));
                                if i > 0 {
                                    let log_lii = tape.ln(l_ii);
                                    prior_terms.push(tape.neg(log_lii));
                                }
                                zs.push(zi);
                            }
                        } else {
                            for &vi in &vs {
                                let v2 = tape.mul(vi, vi);
                                prior_terms.push(tape.mul_const(v2, -0.5));
                            }
                        }
                        u_all.extend_from_slice(us);
                    }
                }
            }
            block_u.push(u_all);
        }
        block_u
    }

    fn build_etas_on_tape(
        &self,
        layout: &PredictorLayout,
        beta_vars: &[Var],
        block_u: &[Vec<Var>],
        tape: &mut Tape,
    ) -> Vec<Var> {
        let n = layout.compiled.nrows;
        let p = layout.compiled.p_fixed;
        let total_terms = p + layout
            .compiled
            .random_blocks
            .iter()
            .map(|b| b.effect_names.len())
            .sum::<usize>();
        let mut row_vars = Vec::with_capacity(total_terms);
        let mut row_coeffs = Vec::with_capacity(total_terms);
        let mut etas = Vec::with_capacity(n);

        for i in 0..n {
            row_vars.clear();
            row_coeffs.clear();
            let x_row = &layout.compiled.x_mat[i * p..(i + 1) * p];
            for j in 0..p {
                if x_row[j] != 0.0 {
                    row_vars.push(beta_vars[j]);
                    row_coeffs.push(x_row[j]);
                }
            }
            for (b_idx, block) in layout.compiled.random_blocks.iter().enumerate() {
                let k = block.effect_names.len();
                let g = block.obs_group_idx[i];
                let z_row = &block.z_values[i * k..(i + 1) * k];
                for j in 0..k {
                    if z_row[j] != 0.0 {
                        row_vars.push(block_u[b_idx][g * k + j]);
                        row_coeffs.push(z_row[j]);
                    }
                }
            }
            etas.push(tape.linear_comb(&row_vars, &row_coeffs, 0.0));
        }
        etas
    }

    fn eval_predictor_on_tape(
        &self,
        layout: &PredictorLayout,
        theta_vars: &[Var],
        tape: &mut Tape,
        prior_terms: &mut Vec<Var>,
    ) -> Vec<Var> {
        let block_u = self.eval_predictor_vars_on_tape(layout, theta_vars, tape, prior_terms);
        let p = layout.compiled.p_fixed;
        let beta_vars = &theta_vars[layout.beta_offset..layout.beta_offset + p];
        self.build_etas_on_tape(layout, beta_vars, &block_u, tape)
    }

    fn eval_predictor_f64(
        &self,
        layout: &PredictorLayout,
        theta: &[f64],
        range: std::ops::Range<usize>,
    ) -> Vec<f64> {
        let n = range.len();
        let p = layout.compiled.p_fixed;
        let beta = &theta[layout.beta_offset..layout.beta_offset + p];

        let mut block_u: Vec<Vec<f64>> = Vec::with_capacity(layout.compiled.random_blocks.len());
        for (b_idx, block) in layout.compiled.random_blocks.iter().enumerate() {
            let bl = &layout.random_layouts[b_idx];
            let k = block.effect_names.len();
            let g_count = block.group_levels.len();
            let taus: Vec<f64> = (0..k).map(|j| theta[bl.log_tau_offset + j].exp()).collect();
            let mut l_mat = vec![0.0; k * k];
            if block.correlated && k > 1 {
                l_mat[0] = 1.0;
                let mut lkj_idx = 0usize;
                for i in 1..k {
                    let mut acc: f64 = 1.0;
                    for j in 0..i {
                        let raw = theta[bl.raw_lkj_offset + lkj_idx];
                        let z = raw.tanh();
                        lkj_idx += 1;
                        l_mat[i * k + j] = z * acc.sqrt();
                        acc *=
                            (4.0_f64.ln() + log_sigmoid(2.0 * raw) + log_sigmoid(-2.0 * raw)).exp();
                    }
                    l_mat[i * k + i] = acc.sqrt();
                }
            }
            let mut u_all = Vec::with_capacity(g_count * k);
            match block.parameterization {
                Parameterization::NonCentered | Parameterization::Auto => {
                    for g in 0..g_count {
                        let base = bl.effects_offset + g * k;
                        let zs = &theta[base..base + k];
                        if block.correlated && k > 1 {
                            for i in 0..k {
                                let mut s = 0.0;
                                for j in 0..=i {
                                    s += l_mat[i * k + j] * zs[j];
                                }
                                u_all.push(taus[i] * s);
                            }
                        } else {
                            for i in 0..k {
                                u_all.push(taus[i] * zs[i]);
                            }
                        }
                    }
                }
                Parameterization::Centered => {
                    for g in 0..g_count {
                        let base = bl.effects_offset + g * k;
                        u_all.extend_from_slice(&theta[base..base + k]);
                    }
                }
            }
            block_u.push(u_all);
        }

        let mut etas = vec![0.0; n];
        for (i, eta_i) in range.zip(&mut etas) {
            let mut s = 0.0;
            let x_row = &layout.compiled.x_mat[i * p..(i + 1) * p];
            for j in 0..p {
                s += x_row[j] * beta[j];
            }
            for (b_idx, block) in layout.compiled.random_blocks.iter().enumerate() {
                let k = block.effect_names.len();
                let g = block.obs_group_idx[i];
                let z_row = &block.z_values[i * k..(i + 1) * k];
                for j in 0..k {
                    s += z_row[j] * block_u[b_idx][g * k + j];
                }
            }
            *eta_i = s;
        }
        etas
    }

    fn positive_gamma_prior(
        &self,
        log_var: Var,
        tape: &mut Tape,
        prior_terms: &mut Vec<Var>,
    ) -> Var {
        // Gamma(alpha, beta) on x = exp(log_var) + log-Jacobian (+log_var):
        // (alpha - 1) * log_var - beta * x + log_var = alpha * log_var - beta * x
        let x = tape.exp(log_var);
        let t1 = tape.mul_const(log_var, self.priors.pos_shape);
        let t2 = tape.mul_const(x, -self.priors.pos_rate);
        prior_terms.push(t1);
        prior_terms.push(t2);
        x
    }

    fn half_normal_prior(&self, log_var: Var, tape: &mut Tape, prior_terms: &mut Vec<Var>) -> Var {
        let x = tape.exp(log_var);
        let x2 = tape.mul(x, x);
        let inv_sd2 = 1.0 / (self.priors.scale_sd * self.priors.scale_sd);
        prior_terms.push(tape.mul_const(x2, -0.5 * inv_sd2));
        prior_terms.push(log_var);
        x
    }
}

fn layout_predictor(
    compiled: CompiledLinearPredictor,
    prefix: &str,
    offset: &mut usize,
    names: &mut Vec<String>,
) -> PredictorLayout {
    let beta_offset = *offset;
    for fname in &compiled.fixed_names {
        names.push(format!("{prefix}_{fname}"));
        *offset += 1;
    }

    let mut random_layouts = Vec::with_capacity(compiled.random_blocks.len());
    for block in &compiled.random_blocks {
        let k = block.effect_names.len();
        let _g = block.group_levels.len();
        let log_tau_offset = *offset;
        for ename in &block.effect_names {
            names.push(format!(
                "log_tau_{}[{}:{}]",
                block.group_name, prefix, ename
            ));
            *offset += 1;
        }
        let num_lkj = if block.correlated && k > 1 {
            k * (k - 1) / 2
        } else {
            0
        };
        let raw_lkj_offset = *offset;
        for l_idx in 0..num_lkj {
            names.push(format!(
                "raw_lkj_{}[{}:{}]",
                block.group_name, prefix, l_idx
            ));
            *offset += 1;
        }
        let effects_offset = *offset;
        let tag = match block.parameterization {
            Parameterization::Centered => "u",
            _ => "z",
        };
        for (g_idx, lvl) in block.group_levels.iter().enumerate() {
            for ename in &block.effect_names {
                names.push(format!(
                    "{tag}_{}[{}:{}({g_idx}):{ename}]",
                    block.group_name, prefix, lvl
                ));
                *offset += 1;
            }
        }
        random_layouts.push(RandomBlockLayout {
            log_tau_offset,
            raw_lkj_offset,
            effects_offset,
        });
    }

    PredictorLayout {
        compiled,
        beta_offset,
        random_layouts,
    }
}

impl LogPosterior for GlmmModel {
    fn dim(&self) -> usize {
        self.total_dim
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
        tape: &mut Tape,
        grad_out: &mut [f64],
    ) -> Result<f64> {
        if theta.len() != self.total_dim || grad_out.len() != self.total_dim {
            return Err(NutsError::DimensionMismatch(format!(
                "expected dim {}, got theta={}, grad={}",
                self.total_dim,
                theta.len(),
                grad_out.len()
            )));
        }
        if theta.iter().any(|v| !v.is_finite()) {
            return Err(NutsError::NumericalError(
                "non-finite parameter vector".to_string(),
            ));
        }

        tape.reset();
        let theta_vars = tape.vars(theta);
        let mut terms: Vec<Var> = Vec::with_capacity(self.total_dim * 2);

        // Fused observation loop for scalar-scale GLM / survival likelihoods
        let is_fast_path = matches!(
            self.likelihood,
            Likelihood::Gaussian
                | Likelihood::BernoulliLogit
                | Likelihood::BinomialLogit
                | Likelihood::PoissonLog
                | Likelihood::ExponentialSurvival
        ) && self.aux_pred.is_none();

        if is_fast_path {
            let block_u =
                self.eval_predictor_vars_on_tape(&self.main_pred, &theta_vars, tape, &mut terms);
            let p = self.main_pred.compiled.p_fixed;
            let beta_vars = &theta_vars[self.main_pred.beta_offset..self.main_pred.beta_offset + p];
            let beta_vals: Vec<f64> = beta_vars.iter().map(|&v| tape.value(v)).collect();
            let u_vals: Vec<Vec<f64>> = block_u
                .iter()
                .map(|uv| uv.iter().map(|&v| tape.value(v)).collect())
                .collect();

            let mut d_beta = vec![0.0; p];
            let mut d_u: Vec<Vec<f64>> = u_vals.iter().map(|u| vec![0.0; u.len()]).collect();
            let mut d_log_sigma = 0.0;

            let n = self.y.len();
            let x_mat = &self.main_pred.compiled.x_mat;
            let blocks = &self.main_pred.compiled.random_blocks;

            let mut ll_sum = 0.0;
            match &self.likelihood {
                Likelihood::Gaussian => {
                    let log_sigma_var = theta_vars[self.scalar_pos_offset.unwrap_or(0)];
                    let _ = self.half_normal_prior(log_sigma_var, tape, &mut terms);
                    let log_sigma = theta[self.scalar_pos_offset.unwrap_or(0)];
                    if let Some(groups) = &self.gaussian_lines {
                        let scale = crate::gaussian::GaussianScale::new(log_sigma);
                        for (g, line) in groups.iter().enumerate() {
                            let (mut a, mut b) = (beta_vals[0], beta_vals[1]);
                            if let Some(u) = u_vals.first() {
                                a += u[2 * g];
                                b += u[2 * g + 1];
                            }
                            let [lp, da, db, ds] = line.evaluate(a, b, scale);
                            ll_sum += lp;
                            d_log_sigma += ds;
                            d_beta[0] += da;
                            d_beta[1] += db;
                            if let Some(du) = d_u.first_mut() {
                                du[2 * g] = da;
                                du[2 * g + 1] = db;
                            }
                        }
                    } else {
                        let sigma = log_sigma.exp();
                        let inv_s2 = 1.0 / (sigma * sigma);
                        let mut sum_r2 = 0.0;
                        for i in 0..n {
                            let x_row = &x_mat[i * p..(i + 1) * p];
                            let mut eta = 0.0;
                            for j in 0..p {
                                eta += x_row[j] * beta_vals[j];
                            }
                            for (b_idx, block) in blocks.iter().enumerate() {
                                let k = block.effect_names.len();
                                let g = block.obs_group_idx[i];
                                let z_row = &block.z_values[i * k..(i + 1) * k];
                                let u_base = g * k;
                                for j in 0..k {
                                    eta += z_row[j] * u_vals[b_idx][u_base + j];
                                }
                            }
                            let r = self.y[i] - eta;
                            sum_r2 += r * r;
                            let d_eta = r * inv_s2;
                            for j in 0..p {
                                d_beta[j] += x_row[j] * d_eta;
                            }
                            for (b_idx, block) in blocks.iter().enumerate() {
                                let k = block.effect_names.len();
                                let g = block.obs_group_idx[i];
                                let z_row = &block.z_values[i * k..(i + 1) * k];
                                let u_base = g * k;
                                for j in 0..k {
                                    d_u[b_idx][u_base + j] += z_row[j] * d_eta;
                                }
                            }
                        }
                        ll_sum = -(n as f64) * (0.918_938_533_204_672_7 + log_sigma)
                            - 0.5 * sum_r2 * inv_s2;
                        d_log_sigma = sum_r2 * inv_s2 - (n as f64);
                    }
                }
                Likelihood::BernoulliLogit => {
                    for i in 0..n {
                        let x_row = &x_mat[i * p..(i + 1) * p];
                        let mut eta = 0.0;
                        for j in 0..p {
                            eta += x_row[j] * beta_vals[j];
                        }
                        for (b_idx, block) in blocks.iter().enumerate() {
                            let k = block.effect_names.len();
                            let g = block.obs_group_idx[i];
                            let z_row = &block.z_values[i * k..(i + 1) * k];
                            let u_base = g * k;
                            for j in 0..k {
                                eta += z_row[j] * u_vals[b_idx][u_base + j];
                            }
                        }
                        let yi = self.y[i];
                        ll_sum += yi * log_sigmoid(eta) + (1.0 - yi) * log_sigmoid(-eta);
                        let d_eta = yi - sigmoid(eta);
                        for j in 0..p {
                            d_beta[j] += x_row[j] * d_eta;
                        }
                        for (b_idx, block) in blocks.iter().enumerate() {
                            let k = block.effect_names.len();
                            let g = block.obs_group_idx[i];
                            let z_row = &block.z_values[i * k..(i + 1) * k];
                            let u_base = g * k;
                            for j in 0..k {
                                d_u[b_idx][u_base + j] += z_row[j] * d_eta;
                            }
                        }
                    }
                }
                Likelihood::BinomialLogit => {
                    for i in 0..n {
                        let x_row = &x_mat[i * p..(i + 1) * p];
                        let mut eta = 0.0;
                        for j in 0..p {
                            eta += x_row[j] * beta_vals[j];
                        }
                        for (b_idx, block) in blocks.iter().enumerate() {
                            let k = block.effect_names.len();
                            let g = block.obs_group_idx[i];
                            let z_row = &block.z_values[i * k..(i + 1) * k];
                            let u_base = g * k;
                            for j in 0..k {
                                eta += z_row[j] * u_vals[b_idx][u_base + j];
                            }
                        }
                        let yi = self.y[i];
                        let tr = self.aux_obs[i];
                        ll_sum += self.log_binom_coeff[i]
                            + yi * log_sigmoid(eta)
                            + (tr - yi) * log_sigmoid(-eta);
                        let d_eta = yi - tr * sigmoid(eta);
                        for j in 0..p {
                            d_beta[j] += x_row[j] * d_eta;
                        }
                        for (b_idx, block) in blocks.iter().enumerate() {
                            let k = block.effect_names.len();
                            let g = block.obs_group_idx[i];
                            let z_row = &block.z_values[i * k..(i + 1) * k];
                            let u_base = g * k;
                            for j in 0..k {
                                d_u[b_idx][u_base + j] += z_row[j] * d_eta;
                            }
                        }
                    }
                }
                Likelihood::PoissonLog => {
                    for i in 0..n {
                        let x_row = &x_mat[i * p..(i + 1) * p];
                        let mut eta = 0.0;
                        for j in 0..p {
                            eta += x_row[j] * beta_vals[j];
                        }
                        for (b_idx, block) in blocks.iter().enumerate() {
                            let k = block.effect_names.len();
                            let g = block.obs_group_idx[i];
                            let z_row = &block.z_values[i * k..(i + 1) * k];
                            let u_base = g * k;
                            for j in 0..k {
                                eta += z_row[j] * u_vals[b_idx][u_base + j];
                            }
                        }
                        let yi = self.y[i];
                        let lam = eta.exp();
                        ll_sum += yi * eta - lam - self.lgamma_y1[i];
                        let d_eta = yi - lam;
                        for j in 0..p {
                            d_beta[j] += x_row[j] * d_eta;
                        }
                        for (b_idx, block) in blocks.iter().enumerate() {
                            let k = block.effect_names.len();
                            let g = block.obs_group_idx[i];
                            let z_row = &block.z_values[i * k..(i + 1) * k];
                            let u_base = g * k;
                            for j in 0..k {
                                d_u[b_idx][u_base + j] += z_row[j] * d_eta;
                            }
                        }
                    }
                }
                Likelihood::ExponentialSurvival => {
                    for i in 0..n {
                        let x_row = &x_mat[i * p..(i + 1) * p];
                        let mut eta = 0.0;
                        for j in 0..p {
                            eta += x_row[j] * beta_vals[j];
                        }
                        for (b_idx, block) in blocks.iter().enumerate() {
                            let k = block.effect_names.len();
                            let g = block.obs_group_idx[i];
                            let z_row = &block.z_values[i * k..(i + 1) * k];
                            let u_base = g * k;
                            for j in 0..k {
                                eta += z_row[j] * u_vals[b_idx][u_base + j];
                            }
                        }
                        let t = self.y[i];
                        let ev = self.aux_obs[i];
                        let exp_eta = eta.exp();
                        ll_sum += if ev > 0.5 {
                            eta - t * exp_eta
                        } else {
                            -t * exp_eta
                        };
                        let d_eta = if ev > 0.5 {
                            1.0 - t * exp_eta
                        } else {
                            -t * exp_eta
                        };
                        for j in 0..p {
                            d_beta[j] += x_row[j] * d_eta;
                        }
                        for (b_idx, block) in blocks.iter().enumerate() {
                            let k = block.effect_names.len();
                            let g = block.obs_group_idx[i];
                            let z_row = &block.z_values[i * k..(i + 1) * k];
                            let u_base = g * k;
                            for j in 0..k {
                                d_u[b_idx][u_base + j] += z_row[j] * d_eta;
                            }
                        }
                    }
                }
                _ => {}
            }

            let prior_sum = tape.sum(&terms);
            let lp = tape.value(prior_sum) + ll_sum;
            if !lp.is_finite() {
                return Err(NutsError::NumericalError(format!(
                    "non-finite log-posterior {lp}"
                )));
            }
            let mut seeds = Vec::with_capacity(1 + p + d_u.iter().map(Vec::len).sum::<usize>() + 1);
            seeds.push((prior_sum, 1.0));
            for (&bv, &db) in beta_vars.iter().zip(d_beta.iter()) {
                seeds.push((bv, db));
            }
            for (uv_vec, du_vec) in block_u.iter().zip(d_u.iter()) {
                for (&uv, &du) in uv_vec.iter().zip(du_vec.iter()) {
                    seeds.push((uv, du));
                }
            }
            if matches!(self.likelihood, Likelihood::Gaussian) {
                seeds.push((theta_vars[self.scalar_pos_offset.unwrap_or(0)], d_log_sigma));
            }
            tape.backward_from_seeds(prior_sum.0, &seeds);
            for (i, &v) in theta_vars.iter().enumerate() {
                let g = tape.grad(v);
                if !g.is_finite() {
                    return Err(NutsError::NumericalError(format!(
                        "non-finite gradient at parameter {i}"
                    )));
                }
                grad_out[i] = g;
            }
            return Ok(lp);
        }

        let etas = self.eval_predictor_on_tape(&self.main_pred, &theta_vars, tape, &mut terms);
        let aux_etas = self
            .aux_pred
            .as_ref()
            .map(|ap| self.eval_predictor_on_tape(ap, &theta_vars, tape, &mut terms));

        let n = self.y.len();
        match &self.likelihood {
            Likelihood::Gaussian => {
                if let Some(ref s_etas) = aux_etas {
                    for i in 0..n {
                        let sigma = tape.exp(s_etas[i]);
                        terms.push(tape.normal_lpdf(self.y[i], etas[i], sigma));
                    }
                } else {
                    let log_sigma = theta_vars[self.scalar_pos_offset.unwrap_or(0)];
                    let sigma = self.half_normal_prior(log_sigma, tape, &mut terms);
                    for (&yi, &ei) in self.y.iter().zip(etas.iter()) {
                        terms.push(tape.normal_lpdf(yi, ei, sigma));
                    }
                }
            }
            Likelihood::StudentT => {
                let log_sigma = theta_vars[self.scalar_pos_offset.unwrap_or(0)];
                let sigma = self.half_normal_prior(log_sigma, tape, &mut terms);
                let log_nu = theta_vars[self.scalar_pos2_offset.unwrap_or(0)];
                let nu = self.positive_gamma_prior(log_nu, tape, &mut terms);

                let half = tape.constant(0.5);
                let half_nu = tape.mul(nu, half);
                let half_nu_p1 = tape.add_const(half_nu, 0.5);
                let lgamma_p1 = tape.lgamma(half_nu_p1);
                let lgamma_nu = tape.lgamma(half_nu);
                let nu_pi = tape.mul_const(nu, std::f64::consts::PI);
                let log_nu_pi = tape.ln(nu_pi);
                let log_sigma = tape.ln(sigma);
                let half_log_nu_pi = tape.mul_const(log_nu_pi, 0.5);
                let d1 = tape.sub(lgamma_p1, lgamma_nu);
                let d2 = tape.sub(d1, half_log_nu_pi);
                let c_const = tape.sub(d2, log_sigma);
                let one_c = tape.constant(1.0);
                let inv_nu = tape.div(one_c, nu);
                let neg_exp = tape.neg(half_nu_p1);

                for (&yi, &ei) in self.y.iter().zip(etas.iter()) {
                    let yv = tape.constant(yi);
                    let diff = tape.sub(yv, ei);
                    let z = tape.div(diff, sigma);
                    let z2 = tape.mul(z, z);
                    let scaled_z2 = tape.mul(z2, inv_nu);
                    let quad = tape.add_const(scaled_z2, 1.0);
                    let log_q = tape.ln(quad);
                    let scaled_log_q = tape.mul(neg_exp, log_q);
                    let term = tape.add(c_const, scaled_log_q);
                    terms.push(term);
                }
            }
            Likelihood::BernoulliLogit => {
                for (&yi, &ei) in self.y.iter().zip(etas.iter()) {
                    terms.push(tape.bernoulli_logit_lpmf(yi, ei));
                }
            }
            Likelihood::BernoulliProbit => {
                for (&yi, &ei) in self.y.iter().zip(etas.iter()) {
                    if yi > 0.5 {
                        terms.push(tape.log_normal_cdf(ei));
                    } else {
                        let neg_e = tape.neg(ei);
                        terms.push(tape.log_normal_cdf(neg_e));
                    }
                }
            }
            Likelihood::BinomialLogit => {
                for ((&yi, &tri), (&lbc, &ei)) in self
                    .y
                    .iter()
                    .zip(self.aux_obs.iter())
                    .zip(self.log_binom_coeff.iter().zip(etas.iter()))
                {
                    terms.push(tape.binomial_logit_lpmf(yi, tri, lbc, ei));
                }
            }
            Likelihood::PoissonLog => {
                for ((&yi, &lgy1), &ei) in self.y.iter().zip(self.lgamma_y1.iter()).zip(etas.iter())
                {
                    terms.push(tape.poisson_log_lpmf(yi, lgy1, ei));
                }
            }
            Likelihood::NegativeBinomialLog => {
                let log_phi = theta_vars[self.scalar_pos_offset.unwrap_or(0)];
                let phi = self.positive_gamma_prior(log_phi, tape, &mut terms);
                let lgamma_phi = tape.lgamma(phi);
                let phi_log_phi = tape.mul(phi, log_phi);

                for ((&y, &lgy1), &ei) in self.y.iter().zip(self.lgamma_y1.iter()).zip(etas.iter())
                {
                    let y_p_phi = tape.add_const(phi, y);
                    let lgamma_yp = tape.lgamma(y_p_phi);
                    let lse = tape.log_sum_exp(&[ei, log_phi]);
                    let y_eta = tape.mul_const(ei, y);
                    let yp_lse = tape.mul(y_p_phi, lse);
                    let neg_yp_lse = tape.neg(yp_lse);
                    let diff_lg = tape.sub(lgamma_yp, lgamma_phi);
                    let const_lg = tape.add_const(diff_lg, -lgy1);
                    let part1 = tape.add(const_lg, y_eta);
                    let part2 = tape.add(phi_log_phi, neg_yp_lse);
                    let ll = tape.add(part1, part2);
                    terms.push(ll);
                }
            }
            Likelihood::CumulativeOrdinal { num_categories } => {
                let k_cut = num_categories - 1;
                let off = self.cutpoints_offset.unwrap_or(0);
                let mut cuts = Vec::with_capacity(k_cut);
                let inv_sd2 = 1.0 / (self.priors.beta_sd * self.priors.beta_sd);

                let c0 = theta_vars[off];
                let c0_sq = tape.mul(c0, c0);
                terms.push(tape.mul_const(c0_sq, -0.5 * inv_sd2));
                cuts.push(c0);

                for m in 1..k_cut {
                    let u = theta_vars[off + m];
                    let delta = tape.exp(u);
                    let cm = tape.add(cuts[m - 1], delta);
                    // Jacobian (+u) and Normal prior on cutpoint cm
                    terms.push(u);
                    let cm_sq = tape.mul(cm, cm);
                    terms.push(tape.mul_const(cm_sq, -0.5 * inv_sd2));
                    cuts.push(cm);
                }

                for (&yi, &ei) in self.y.iter().zip(etas.iter()) {
                    let cat = yi.round() as usize;
                    if cat == 0 {
                        let d = tape.sub(cuts[0], ei);
                        terms.push(tape.log_sigmoid(d));
                    } else if cat == k_cut {
                        let d = tape.sub(ei, cuts[k_cut - 1]);
                        terms.push(tape.log_sigmoid(d));
                    } else {
                        let u = tape.sub(cuts[cat], ei);
                        let v = tape.sub(cuts[cat - 1], ei);
                        let neg_v = tape.neg(v);
                        let gap = tape.exp(theta_vars[off + cat]);
                        terms.push(tape.log_sigmoid(u));
                        terms.push(tape.log_sigmoid(neg_v));
                        terms.push(tape.log1m_exp_neg(gap));
                    }
                }
            }
            Likelihood::ZeroInflatedPoisson => {
                let zi_etas = aux_etas.as_ref().ok_or_else(|| {
                    NutsError::InvalidInput("missing zi linear predictor".to_string())
                })?;
                for i in 0..n {
                    let y = self.y[i];
                    let lp_zi = tape.log_sigmoid(zi_etas[i]);
                    let neg_zi = tape.neg(zi_etas[i]);
                    let lp_1mzi = tape.log_sigmoid(neg_zi);
                    if y < 0.5 {
                        let lam = tape.exp(etas[i]);
                        let lp_pois0 = tape.sub(lp_1mzi, lam);
                        terms.push(tape.log_sum_exp(&[lp_zi, lp_pois0]));
                    } else {
                        let lp_pois = tape.poisson_log_lpmf(y, self.lgamma_y1[i], etas[i]);
                        terms.push(tape.add(lp_1mzi, lp_pois));
                    }
                }
            }
            Likelihood::ZeroInflatedNegBinomial => {
                let zi_etas = aux_etas.as_ref().ok_or_else(|| {
                    NutsError::InvalidInput("missing zi linear predictor".to_string())
                })?;
                let log_phi = theta_vars[self.scalar_pos_offset.unwrap_or(0)];
                let phi = self.positive_gamma_prior(log_phi, tape, &mut terms);
                let lgamma_phi = tape.lgamma(phi);
                let phi_log_phi = tape.mul(phi, log_phi);

                for i in 0..n {
                    let y = self.y[i];
                    let lp_zi = tape.log_sigmoid(zi_etas[i]);
                    let neg_zi = tape.neg(zi_etas[i]);
                    let lp_1mzi = tape.log_sigmoid(neg_zi);
                    let lse = tape.log_sum_exp(&[etas[i], log_phi]);
                    if y < 0.5 {
                        let phi_lse = tape.mul(phi, lse);
                        let lp_nb0 = tape.sub(phi_log_phi, phi_lse);
                        let branch = tape.add(lp_1mzi, lp_nb0);
                        terms.push(tape.log_sum_exp(&[lp_zi, branch]));
                    } else {
                        let y_p_phi = tape.add_const(phi, y);
                        let lgamma_yp = tape.lgamma(y_p_phi);
                        let y_eta = tape.mul_const(etas[i], y);
                        let yp_lse = tape.mul(y_p_phi, lse);
                        let neg_yp_lse = tape.neg(yp_lse);
                        let diff_lg = tape.sub(lgamma_yp, lgamma_phi);
                        let const_lg = tape.add_const(diff_lg, -self.lgamma_y1[i]);
                        let part1 = tape.add(const_lg, y_eta);
                        let part2 = tape.add(phi_log_phi, neg_yp_lse);
                        let lp_nb = tape.add(part1, part2);
                        terms.push(tape.add(lp_1mzi, lp_nb));
                    }
                }
            }
            Likelihood::HurdlePoisson => {
                let hu_etas = aux_etas.as_ref().ok_or_else(|| {
                    NutsError::InvalidInput("missing hu linear predictor".to_string())
                })?;
                for i in 0..n {
                    let y = self.y[i];
                    if y < 0.5 {
                        terms.push(tape.log_sigmoid(hu_etas[i]));
                    } else {
                        let neg_hu = tape.neg(hu_etas[i]);
                        let lp_1mhu = tape.log_sigmoid(neg_hu);
                        let lp_pois = tape.poisson_log_lpmf(y, self.lgamma_y1[i], etas[i]);
                        let lam = tape.exp(etas[i]);
                        let lp_trunc = tape.log1m_exp_neg(lam);
                        let num = tape.add(lp_1mhu, lp_pois);
                        terms.push(tape.sub(num, lp_trunc));
                    }
                }
            }
            Likelihood::HurdleNegBinomial => {
                let hu_etas = aux_etas.as_ref().ok_or_else(|| {
                    NutsError::InvalidInput("missing hu linear predictor".to_string())
                })?;
                let log_phi = theta_vars[self.scalar_pos_offset.unwrap_or(0)];
                let phi = self.positive_gamma_prior(log_phi, tape, &mut terms);
                let lgamma_phi = tape.lgamma(phi);
                let phi_log_phi = tape.mul(phi, log_phi);

                for i in 0..n {
                    let y = self.y[i];
                    if y < 0.5 {
                        terms.push(tape.log_sigmoid(hu_etas[i]));
                    } else {
                        let neg_hu = tape.neg(hu_etas[i]);
                        let lp_1mhu = tape.log_sigmoid(neg_hu);
                        let y_p_phi = tape.add_const(phi, y);
                        let lgamma_yp = tape.lgamma(y_p_phi);
                        let lse = tape.log_sum_exp(&[etas[i], log_phi]);
                        let y_eta = tape.mul_const(etas[i], y);
                        let yp_lse = tape.mul(y_p_phi, lse);
                        let neg_yp_lse = tape.neg(yp_lse);
                        let diff_lg = tape.sub(lgamma_yp, lgamma_phi);
                        let const_lg = tape.add_const(diff_lg, -self.lgamma_y1[i]);
                        let part1 = tape.add(const_lg, y_eta);
                        let part2 = tape.add(phi_log_phi, neg_yp_lse);
                        let lp_nb = tape.add(part1, part2);
                        // -log P(Y=0) = phi * softplus(eta - log_phi)
                        let diff = tape.sub(etas[i], log_phi);
                        let sp = tape.softplus(diff);
                        let neg_log_p0 = tape.mul(phi, sp);
                        let lp_trunc = tape.log1m_exp_neg(neg_log_p0);
                        let num = tape.add(lp_1mhu, lp_nb);
                        terms.push(tape.sub(num, lp_trunc));
                    }
                }
            }
            Likelihood::ExponentialSurvival => {
                for ((&t, &ev), &ei) in self.y.iter().zip(self.aux_obs.iter()).zip(etas.iter()) {
                    let exp_eta = tape.exp(ei);
                    let surv = tape.mul_const(exp_eta, -t);
                    if ev > 0.5 {
                        terms.push(tape.add(ei, surv));
                    } else {
                        terms.push(surv);
                    }
                }
            }
            Likelihood::WeibullSurvival => {
                let log_shape = theta_vars[self.scalar_pos_offset.unwrap_or(0)];
                let shape = self.positive_gamma_prior(log_shape, tape, &mut terms);
                let shape_m1 = tape.add_const(shape, -1.0);
                for ((&lt, &ev), &ei) in self
                    .log_time
                    .iter()
                    .zip(self.aux_obs.iter())
                    .zip(etas.iter())
                {
                    let k_lt = tape.mul_const(shape, lt);
                    let arg = tape.add(ei, k_lt);
                    let exp_arg = tape.exp(arg);
                    let cum_haz = tape.neg(exp_arg);
                    if ev > 0.5 {
                        let km1_lt = tape.mul_const(shape_m1, lt);
                        let sum_ls_eta = tape.add(log_shape, ei);
                        let log_h = tape.add(sum_ls_eta, km1_lt);
                        terms.push(tape.add(log_h, cum_haz));
                    } else {
                        terms.push(cum_haz);
                    }
                }
            }
            Likelihood::CoxPH => {
                // Suffix cumulative LogSumExp from largest time down to smallest time
                let mut cursor = n;
                let mut running_lse: Option<Var> = None;
                for grp in &self.cox_groups {
                    let mut chunk = Vec::with_capacity(cursor - grp.risk_start_idx + 1);
                    if let Some(prev) = running_lse {
                        chunk.push(prev);
                    }
                    for &obs_idx in &self.cox_order[grp.risk_start_idx..cursor] {
                        chunk.push(etas[obs_idx]);
                    }
                    let lse = tape.log_sum_exp(&chunk);
                    running_lse = Some(lse);
                    cursor = grp.risk_start_idx;

                    let d_j = grp.event_indices.len() as f64;
                    for &ev_idx in &grp.event_indices {
                        terms.push(etas[ev_idx]);
                    }
                    terms.push(tape.mul_const(lse, -d_j));
                }
            }
        }

        let total = tape.sum(&terms);
        let lp = tape.value(total);
        if !lp.is_finite() {
            return Err(NutsError::NumericalError(format!(
                "non-finite log-posterior {lp}"
            )));
        }
        tape.backward(total);
        for (i, &v) in theta_vars.iter().enumerate() {
            let g = tape.grad(v);
            if !g.is_finite() {
                return Err(NutsError::NumericalError(format!(
                    "non-finite gradient at parameter {i}"
                )));
            }
            grad_out[i] = g;
        }
        Ok(lp)
    }

    fn log_lik_pointwise(&self, theta: &[f64]) -> Result<Vec<f64>> {
        self.log_lik_block(theta, 0..self.y.len())
    }

    fn log_lik_block(&self, theta: &[f64], range: std::ops::Range<usize>) -> Result<Vec<f64>> {
        if range.start > range.end
            || range.end > self.y.len()
            || (self.likelihood == Likelihood::CoxPH && range != (0..self.y.len()))
        {
            return Err(NutsError::DimensionMismatch(
                "invalid likelihood block".into(),
            ));
        }
        if theta.len() != self.total_dim {
            return Err(NutsError::DimensionMismatch(format!(
                "expected dim {}, got {}",
                self.total_dim,
                theta.len()
            )));
        }
        let n = range.len();
        let offset = range.start;
        let etas = self.eval_predictor_f64(&self.main_pred, theta, range.clone());
        let aux_etas = self
            .aux_pred
            .as_ref()
            .map(|ap| self.eval_predictor_f64(ap, theta, range));
        let mut ll = vec![0.0; n];

        match &self.likelihood {
            Likelihood::Gaussian => {
                if let Some(ref s_etas) = aux_etas {
                    for i in 0..n {
                        let s = s_etas[i].exp();
                        let z = (self.y[offset + i] - etas[i]) / s;
                        ll[i] = -0.918_938_533_204_672_7 - s.ln() - 0.5 * z * z;
                    }
                } else {
                    let log_s = theta[self.scalar_pos_offset.unwrap_or(0)];
                    let s = log_s.exp();
                    for i in 0..n {
                        let z = (self.y[offset + i] - etas[i]) / s;
                        ll[i] = -0.918_938_533_204_672_7 - log_s - 0.5 * z * z;
                    }
                }
            }
            Likelihood::StudentT => {
                let log_s = theta[self.scalar_pos_offset.unwrap_or(0)];
                let s = log_s.exp();
                let nu = theta[self.scalar_pos2_offset.unwrap_or(0)].exp();
                let c = lgamma(0.5 * (nu + 1.0))
                    - lgamma(0.5 * nu)
                    - 0.5 * (nu * std::f64::consts::PI).ln()
                    - log_s;
                for i in 0..n {
                    let z = (self.y[offset + i] - etas[i]) / s;
                    ll[i] = c - 0.5 * (nu + 1.0) * (z * z / nu).ln_1p();
                }
            }
            Likelihood::BernoulliLogit => {
                for i in 0..n {
                    ll[i] = self.y[offset + i] * log_sigmoid(etas[i])
                        + (1.0 - self.y[offset + i]) * log_sigmoid(-etas[i]);
                }
            }
            Likelihood::BernoulliProbit => {
                for i in 0..n {
                    ll[i] = if self.y[offset + i] > 0.5 {
                        log_normal_cdf(etas[i])
                    } else {
                        log_normal_cdf(-etas[i])
                    };
                }
            }
            Likelihood::BinomialLogit => {
                for i in 0..n {
                    ll[i] = self.log_binom_coeff[offset + i]
                        + self.y[offset + i] * log_sigmoid(etas[i])
                        + (self.aux_obs[offset + i] - self.y[offset + i]) * log_sigmoid(-etas[i]);
                }
            }
            Likelihood::PoissonLog => {
                for i in 0..n {
                    ll[i] =
                        self.y[offset + i] * etas[i] - etas[i].exp() - self.lgamma_y1[offset + i];
                }
            }
            Likelihood::NegativeBinomialLog => {
                let log_phi = theta[self.scalar_pos_offset.unwrap_or(0)];
                let phi = log_phi.exp();
                let lg_phi = lgamma(phi);
                for i in 0..n {
                    let y = self.y[offset + i];
                    let lse = log_sum_exp(&[etas[i], log_phi]);
                    ll[i] = lgamma(y + phi) - lg_phi - self.lgamma_y1[offset + i]
                        + y * etas[i]
                        + phi * log_phi
                        - (y + phi) * lse;
                }
            }
            Likelihood::CumulativeOrdinal { num_categories } => {
                let k_cut = num_categories - 1;
                let off = self.cutpoints_offset.unwrap_or(0);
                let mut cuts = Vec::with_capacity(k_cut);
                cuts.push(theta[off]);
                for m in 1..k_cut {
                    cuts.push(cuts[m - 1] + theta[off + m].exp());
                }
                for i in 0..n {
                    let cat = self.y[offset + i].round() as usize;
                    ll[i] = if cat == 0 {
                        log_sigmoid(cuts[0] - etas[i])
                    } else if cat == k_cut {
                        log_sigmoid(etas[i] - cuts[k_cut - 1])
                    } else {
                        let u = cuts[cat] - etas[i];
                        let v = cuts[cat - 1] - etas[i];
                        log_sigmoid(u) + log_sigmoid(-v) + log1m_exp(-theta[off + cat].exp())
                    };
                }
            }
            Likelihood::ZeroInflatedPoisson => {
                let zi_etas = aux_etas.as_ref().ok_or_else(|| {
                    NutsError::InvalidInput("missing zi linear predictor".to_string())
                })?;
                for i in 0..n {
                    let lp_zi = log_sigmoid(zi_etas[i]);
                    let lp_1mzi = log_sigmoid(-zi_etas[i]);
                    ll[i] = if self.y[offset + i] < 0.5 {
                        log_sum_exp(&[lp_zi, lp_1mzi - etas[i].exp()])
                    } else {
                        lp_1mzi + self.y[offset + i] * etas[i]
                            - etas[i].exp()
                            - self.lgamma_y1[offset + i]
                    };
                }
            }
            Likelihood::ZeroInflatedNegBinomial => {
                let zi_etas = aux_etas.as_ref().ok_or_else(|| {
                    NutsError::InvalidInput("missing zi linear predictor".to_string())
                })?;
                let log_phi = theta[self.scalar_pos_offset.unwrap_or(0)];
                let phi = log_phi.exp();
                let lg_phi = lgamma(phi);
                for i in 0..n {
                    let y = self.y[offset + i];
                    let lp_zi = log_sigmoid(zi_etas[i]);
                    let lp_1mzi = log_sigmoid(-zi_etas[i]);
                    let lse = log_sum_exp(&[etas[i], log_phi]);
                    ll[i] = if y < 0.5 {
                        let lp_nb0 = phi * (log_phi - lse);
                        log_sum_exp(&[lp_zi, lp_1mzi + lp_nb0])
                    } else {
                        let lp_nb = lgamma(y + phi) - lg_phi - self.lgamma_y1[offset + i]
                            + y * etas[i]
                            + phi * log_phi
                            - (y + phi) * lse;
                        lp_1mzi + lp_nb
                    };
                }
            }
            Likelihood::HurdlePoisson => {
                let hu_etas = aux_etas.as_ref().ok_or_else(|| {
                    NutsError::InvalidInput("missing hu linear predictor".to_string())
                })?;
                for i in 0..n {
                    let y = self.y[offset + i];
                    ll[i] = if y < 0.5 {
                        log_sigmoid(hu_etas[i])
                    } else {
                        let lam = etas[i].exp();
                        log_sigmoid(-hu_etas[i]) + y * etas[i]
                            - lam
                            - self.lgamma_y1[offset + i]
                            - log1m_exp(-lam)
                    };
                }
            }
            Likelihood::HurdleNegBinomial => {
                let hu_etas = aux_etas.as_ref().ok_or_else(|| {
                    NutsError::InvalidInput("missing hu linear predictor".to_string())
                })?;
                let log_phi = theta[self.scalar_pos_offset.unwrap_or(0)];
                let phi = log_phi.exp();
                let lg_phi = lgamma(phi);
                for i in 0..n {
                    let y = self.y[offset + i];
                    ll[i] = if y < 0.5 {
                        log_sigmoid(hu_etas[i])
                    } else {
                        let lse = log_sum_exp(&[etas[i], log_phi]);
                        let lp_nb = lgamma(y + phi) - lg_phi - self.lgamma_y1[offset + i]
                            + y * etas[i]
                            + phi * log_phi
                            - (y + phi) * lse;
                        let neg_log_p0 = phi * crate::math::log1p_exp(etas[i] - log_phi);
                        log_sigmoid(-hu_etas[i]) + lp_nb - log1m_exp(-neg_log_p0)
                    };
                }
            }
            Likelihood::ExponentialSurvival => {
                for i in 0..n {
                    let surv = -self.y[offset + i] * etas[i].exp();
                    ll[i] = if self.aux_obs[offset + i] > 0.5 {
                        etas[i] + surv
                    } else {
                        surv
                    };
                }
            }
            Likelihood::WeibullSurvival => {
                let log_shape = theta[self.scalar_pos_offset.unwrap_or(0)];
                let shape = log_shape.exp();
                for i in 0..n {
                    let cum_haz = -(etas[i] + shape * self.log_time[offset + i]).exp();
                    ll[i] = if self.aux_obs[offset + i] > 0.5 {
                        log_shape + etas[i] + (shape - 1.0) * self.log_time[offset + i] + cum_haz
                    } else {
                        cum_haz
                    };
                }
            }
            Likelihood::CoxPH => {
                // Breslow profile hazard pointwise contribution
                let mut cursor = n;
                let mut running_lse = f64::NEG_INFINITY;
                let mut cum_haz = f64::NEG_INFINITY;
                // First accumulate risk sums from largest to smallest time
                let mut group_lse = Vec::with_capacity(self.cox_groups.len());
                for grp in &self.cox_groups {
                    let mut vals = Vec::with_capacity(cursor - grp.risk_start_idx + 1);
                    if running_lse.is_finite() {
                        vals.push(running_lse);
                    }
                    for &obs_idx in &self.cox_order[grp.risk_start_idx..cursor] {
                        vals.push(etas[obs_idx]);
                    }
                    running_lse = log_sum_exp(&vals);
                    cursor = grp.risk_start_idx;
                    group_lse.push(running_lse);
                }
                // Walk from smallest to largest time to accumulate Breslow baseline hazard

                let mut grp_ptr = self.cox_groups.len();
                let mut obs_cum_haz = vec![0.0; n];
                let mut obs_jump = vec![0.0; n];
                for &obs_idx in &self.cox_order {
                    while grp_ptr > 0 {
                        let g_idx = grp_ptr - 1;
                        let grp = &self.cox_groups[g_idx];
                        let t_grp = self.y[grp.event_indices[0]];
                        if t_grp <= self.y[obs_idx] + 1e-12 {
                            let d_j = grp.event_indices.len() as f64;
                            let log_jump = d_j.ln() - group_lse[g_idx];
                            cum_haz = log_sum_exp(&[cum_haz, log_jump]);
                            for &ev_idx in &grp.event_indices {
                                obs_jump[ev_idx] = log_jump;
                            }
                            grp_ptr -= 1;
                        } else {
                            break;
                        }
                    }

                    obs_cum_haz[obs_idx] = cum_haz;
                }
                for i in 0..n {
                    let h = (obs_cum_haz[i] + etas[i]).exp();
                    ll[i] = if self.aux_obs[offset + i] > 0.5 {
                        obs_jump[i] + etas[i] - h
                    } else {
                        -h
                    };
                }
            }
        }
        Ok(ll)
    }

    fn constrained_names_and_values(&self, theta: &[f64]) -> Result<(Vec<String>, Vec<f64>)> {
        if theta.len() != self.total_dim {
            return Err(NutsError::DimensionMismatch(
                "theta dimension mismatch".to_string(),
            ));
        }
        let mut out_names = Vec::new();
        let mut out_vals = Vec::new();

        let mut emit_pred = |layout: &PredictorLayout, prefix: &str| {
            for (j, fname) in layout.compiled.fixed_names.iter().enumerate() {
                out_names.push(format!("{prefix}_{fname}"));
                out_vals.push(theta[layout.beta_offset + j]);
            }
            for (b_idx, block) in layout.compiled.random_blocks.iter().enumerate() {
                let bl = &layout.random_layouts[b_idx];
                let k = block.effect_names.len();
                for (j, ename) in block.effect_names.iter().enumerate() {
                    out_names.push(format!("tau_{}[{prefix}:{ename}]", block.group_name));
                    out_vals.push(theta[bl.log_tau_offset + j].exp());
                }
                if block.correlated && k > 1 {
                    let mut l_mat = vec![0.0; k * k];
                    l_mat[0] = 1.0;
                    let mut idx = 0;
                    for i in 1..k {
                        let mut acc: f64 = 1.0;
                        for j in 0..i {
                            let raw = theta[bl.raw_lkj_offset + idx];
                            let z = raw.tanh();
                            idx += 1;
                            l_mat[i * k + j] = z * acc.sqrt();
                            acc *=
                                (4.0_f64.ln() + log_sigmoid(2.0 * raw) + log_sigmoid(-2.0 * raw))
                                    .exp();
                        }
                        l_mat[i * k + i] = acc.sqrt();
                    }
                    for i in 1..k {
                        for j in 0..i {
                            let mut rho = 0.0;
                            for m in 0..=j {
                                rho += l_mat[i * k + m] * l_mat[j * k + m];
                            }
                            out_names.push(format!(
                                "cor_{}[{prefix}:{}__{}]",
                                block.group_name, block.effect_names[j], block.effect_names[i]
                            ));
                            out_vals.push(rho);
                        }
                    }
                }
            }
        };

        emit_pred(&self.main_pred, "b");
        if let Some(ref ap) = self.aux_pred {
            let pfx = match self.likelihood {
                Likelihood::Gaussian => "b_sigma",
                Likelihood::ZeroInflatedPoisson | Likelihood::ZeroInflatedNegBinomial => "b_zi",
                Likelihood::HurdlePoisson | Likelihood::HurdleNegBinomial => "b_hu",
                _ => "b_aux",
            };
            emit_pred(ap, pfx);
        }
        if let Some(off) = self.scalar_pos_offset {
            let nm = match self.likelihood {
                Likelihood::Gaussian | Likelihood::StudentT => "sigma",
                Likelihood::NegativeBinomialLog
                | Likelihood::ZeroInflatedNegBinomial
                | Likelihood::HurdleNegBinomial => "phi",
                Likelihood::WeibullSurvival => "shape",
                _ => "scale",
            };
            out_names.push(nm.to_string());
            out_vals.push(theta[off].exp());
        }
        if let Some(off2) = self.scalar_pos2_offset {
            out_names.push("nu".to_string());
            out_vals.push(theta[off2].exp());
        }
        if let (Some(off_c), Likelihood::CumulativeOrdinal { num_categories }) =
            (self.cutpoints_offset, &self.likelihood)
        {
            let k_cut = num_categories - 1;
            let mut prev = theta[off_c];
            out_names.push("cutpoint[0]".to_string());
            out_vals.push(prev);
            for m in 1..k_cut {
                prev += theta[off_c + m].exp();
                out_names.push(format!("cutpoint[{m}]"));
                out_vals.push(prev);
            }
        }
        let _ = sigmoid(0.0);
        Ok((out_names, out_vals))
    }
}
