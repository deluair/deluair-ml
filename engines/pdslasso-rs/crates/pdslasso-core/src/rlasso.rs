//! Rigorous plugin Lasso (`rlasso`) implementing Belloni-Chernozhukov-Hansen (2012, 2014)
//! with homoskedastic, heteroskedastic, and cluster-robust loadings, X-independent
//! asymptotic penalties, Chernozhukov-Chetverikov-Kato Gaussian multiplier bootstrap
//! sup-score quantiles, shared SoA `PreparedX` reuse, and Post-Lasso OLS.

use crate::error::{PdslassoError, Result};
use crate::lasso::{LassoConfig, LassoFit, LassoMethod, PreparedDesign, PreparedX};
use crate::linalg::{
    absorb_hdfe, dot, norm2_sq, norm_ppf, ols_fit, partial_out_controls, remap_ids,
    validate_clusters, validate_xy, SplitMix64,
};

/// Loading / score variance structure for `rlasso`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RlassoScoreMode {
    /// Homoskedastic loading `sigma * sd(x_j)`.
    Homoskedastic,
    /// Heteroskedasticity-robust loading `sqrt(mean((x_{ij} * e_i)^2))` (BCH 2012, 2014).
    #[default]
    Heteroskedastic,
    /// Cluster-robust loading `sqrt((1/n) sum_g (sum_{i in g} x_{ij} * e_i)^2)`.
    Cluster,
}

/// Sup-score quantile mode for `rlasso`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RlassoPenaltyMode {
    /// Asymptotic X-independent bound: `Phi^{-1}(1 - gamma / (2 * p))`.
    #[default]
    XIndependent,
    /// Chernozhukov-Chetverikov-Kato (CCK) Gaussian multiplier bootstrap over score maxima.
    XDependentBootstrap,
}

/// Configuration for `rlasso`.
#[derive(Debug, Clone)]
pub struct RlassoConfig {
    /// Penalty multiplier `c > 1.0` (BCH standard: `1.1`).
    pub c: f64,
    /// Significance level `gamma in (0, 1)` (if `None`, uses `0.1 / ln(n.max(4))`).
    pub gamma: Option<f64>,
    /// Score variance / loading structure.
    pub score_mode: RlassoScoreMode,
    /// Penalty quantile calculation mode.
    pub penalty_mode: RlassoPenaltyMode,
    /// Number of Gaussian multiplier bootstrap draws when `penalty_mode == XDependentBootstrap`.
    pub bootstrap_reps: usize,
    /// Maximum iterative BCH loading updates.
    pub max_loading_iter: usize,
    /// Whether to include an intercept.
    pub intercept: bool,
    /// Whether to standardize covariates before computing loadings/penalties.
    pub standardize: bool,
    /// Whether to use Post-Lasso OLS residuals for updating BCH loadings (recommended by BCH).
    pub post_ols_update: bool,
    /// Coordinate descent tolerance.
    pub tol: f64,
    /// Deterministic PRNG seed for multiplier bootstrap.
    pub seed: u64,
}

impl Default for RlassoConfig {
    fn default() -> Self {
        Self {
            c: 1.1,
            gamma: None,
            score_mode: RlassoScoreMode::Heteroskedastic,
            penalty_mode: RlassoPenaltyMode::XIndependent,
            bootstrap_reps: 1000,
            max_loading_iter: 15,
            intercept: true,
            standardize: true,
            post_ols_update: true,
            tol: 1e-10,
            seed: 42,
        }
    }
}

/// Output from rigorous plugin Lasso (`rlasso`).
#[derive(Debug, Clone)]
pub struct RlassoResult {
    /// Coordinate-descent penalty `lambda_cd = (c / sqrt(n)) * quantile`.
    pub lambda_cd: f64,
    /// BCH objective-2 penalty `lambda_bch = 2 * c * sqrt(n) * quantile`.
    pub lambda_bch: f64,
    /// Effective significance level `gamma` used.
    pub gamma: f64,
    /// Critical quantile (`Phi^{-1}(1 - gamma / (2 * p))` or CCK multiplier quantile).
    pub critical_quantile: f64,
    /// Fitted Lasso intercept.
    pub intercept: f64,
    /// Fitted penalized coefficients (length `p`).
    pub coef: Vec<f64>,
    /// Post-Lasso OLS coefficients (length `p`).
    pub post_coef: Vec<f64>,
    /// Post-Lasso OLS intercept.
    pub post_intercept: f64,
    /// Selected variable indices (`0..p`).
    pub active_set: Vec<usize>,
    /// Final penalty loadings `psi_j` (in working standardized scale).
    pub loadings: Vec<f64>,
    /// Residuals from Lasso fit.
    pub residuals: Vec<f64>,
    /// Residuals from Post-Lasso OLS fit.
    pub post_residuals: Vec<f64>,
    /// Number of BCH loading iterations executed.
    pub loading_iterations: usize,
    /// Maximum KKT stationarity violation on the final fit.
    pub kkt_violation: f64,
}

/// Fits Belloni-Chernozhukov-Hansen (2012, 2014) rigorous plugin Lasso (`rlasso`),
/// optionally absorbing `fe_ids` and partialling out unpenalized `controls`.
pub fn fit_rlasso(
    x_cols: &[Vec<f64>],
    y: &[f64],
    controls: Option<&[Vec<f64>]>,
    fe_ids: Option<&[Vec<usize>]>,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &RlassoConfig,
) -> Result<RlassoResult> {
    let (n, p) = validate_xy(y, x_cols)?;
    if !config.c.is_finite() || config.c <= 0.0 {
        return Err(PdslassoError::InvalidInput(format!(
            "rlasso c={} must be > 0",
            config.c
        )));
    }
    if config.score_mode == RlassoScoreMode::Cluster {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("RlassoScoreMode::Cluster requires cluster IDs".to_string())
        })?;
        let _ = validate_clusters(cl, n)?;
    }

    let gamma = match config.gamma {
        Some(g) => {
            if !g.is_finite() || g <= 0.0 || g >= 1.0 {
                return Err(PdslassoError::InvalidInput(format!(
                    "rlasso gamma={g} must lie in (0, 1)"
                )));
            }
            g
        }
        None => (0.1 / ((n.max(4) as f64).ln())).clamp(1e-4, 0.2),
    };

    // Absorb HDFE and partial out unpenalized controls if supplied
    let mut y_work = y.to_vec();
    let mut x_work = x_cols.to_vec();
    let mut effective_intercept = config.intercept;

    if let Some(fes) = fe_ids {
        if !fes.is_empty() {
            let mut all_cols = Vec::with_capacity(1 + p);
            all_cols.push(y_work);
            all_cols.extend(x_work);
            let _ = absorb_hdfe(fes, &mut all_cols, weights, 1e-10, 5000)?;
            y_work = all_cols.remove(0);
            x_work = all_cols;
            effective_intercept = false;
        }
    }
    if let Some(ctrls) = controls {
        if !ctrls.is_empty() {
            let mut c_work = ctrls.to_vec();
            if let Some(fes) = fe_ids {
                if !fes.is_empty() {
                    let _ = absorb_hdfe(fes, &mut c_work, weights, 1e-10, 5000)?;
                }
            }
            let mut all_cols = Vec::with_capacity(1 + p);
            all_cols.push(y_work);
            all_cols.extend(x_work);
            partial_out_controls(&c_work, &mut all_cols, weights, effective_intercept)?;
            y_work = all_cols.remove(0);
            x_work = all_cols;
            effective_intercept = false;
        }
    }

    if p == 0 {
        let ols = ols_fit(&[], &y_work, weights, effective_intercept, false)?;
        return Ok(RlassoResult {
            lambda_cd: 0.0,
            lambda_bch: 0.0,
            gamma,
            critical_quantile: 0.0,
            intercept: ols.intercept,
            coef: Vec::new(),
            post_coef: Vec::new(),
            post_intercept: ols.intercept,
            active_set: Vec::new(),
            loadings: Vec::new(),
            residuals: ols.residuals.clone(),
            post_residuals: ols.residuals,
            loading_iterations: 0,
            kkt_violation: 0.0,
        });
    }

    let px = PreparedX::build(
        &x_work,
        n,
        weights,
        effective_intercept,
        config.standardize,
        None,
    )?;
    fit_rlasso_with_prepared_x(
        &px,
        &x_work,
        &y_work,
        weights,
        clusters,
        config,
        effective_intercept,
        gamma,
        None,
    )
}

/// Internal fast-path `rlasso` reusing a pre-built SoA `PreparedX` across multiple equations
/// (e.g. `Y ~ X` and `D_k ~ X` in `dsregress` / `poregress`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_rlasso_with_prepared_x(
    px: &PreparedX,
    x_orig: &[Vec<f64>],
    y_work: &[f64],
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &RlassoConfig,
    effective_intercept: bool,
    gamma: f64,
    threads: Option<usize>,
) -> Result<RlassoResult> {
    let n = px.n;
    let p = px.p;

    let base_lcfg = LassoConfig {
        method: LassoMethod::ElasticNet { alpha: 1.0 },
        intercept: effective_intercept,
        standardize: config.standardize,
        tol: config.tol,
        max_iter: 10_000,
        use_screening: true,
        penalty_loadings: None,
        post_ols: true,
    };
    let mut prep = PreparedDesign::from_prepared_x(px, y_work, weights, &base_lcfg, None, threads)?;
    let w_sum = prep.w_sum();

    // Initial residual estimate via top-k correlation screening using already-computed xty
    let mut e_cur = initial_pilot_residuals(px, &prep.yw, &prep.xty, n, p)?;

    let mapped_clusters: Option<(Vec<usize>, usize)> = match clusters {
        Some(cl) if config.score_mode == RlassoScoreMode::Cluster => Some(remap_ids(cl)),
        _ => None,
    };

    let p_eff = px.p_eff;
    let mut loadings = compute_loadings(
        px,
        &e_cur,
        w_sum,
        config.score_mode,
        mapped_clusters.as_ref(),
        threads,
    );

    let mut final_fit: Option<LassoFit> = None;
    let mut final_crit = 0.0;
    let mut final_lambda_cd = 0.0;
    let mut loading_iters = 0usize;
    let mut prev_active: Option<Vec<usize>> = None;
    let mut beta_warm = vec![0.0; p];
    let mut r_warm = Vec::new();
    let tail_prob = 1.0 - gamma / (2.0 * (p_eff as f64));
    let asym_crit = norm_ppf(tail_prob.clamp(0.5 + 1e-12, 1.0 - 1e-15))?;

    for iter in 0..config.max_loading_iter.max(1) {
        loading_iters = iter + 1;

        let crit = match config.penalty_mode {
            RlassoPenaltyMode::XIndependent => asym_crit,
            RlassoPenaltyMode::XDependentBootstrap => multiplier_bootstrap_quantile(
                px,
                &e_cur,
                &loadings,
                w_sum,
                gamma,
                config.bootstrap_reps,
                mapped_clusters.as_ref(),
                config.seed.wrapping_add(iter as u64),
            )?,
        };

        let lambda_cd = (config.c / (n as f64).sqrt()) * crit;
        prep.set_loadings(&loadings);
        let fit = prep.solve_warm_lasso(
            lambda_cd,
            &mut beta_warm,
            &mut r_warm,
            x_orig,
            y_work,
            weights,
            &base_lcfg,
        )?;

        let src_res = if config.post_ols_update {
            fit.post_residuals.as_ref().unwrap_or(&fit.residuals)
        } else {
            &fit.residuals
        };
        let next_e: Vec<f64> = if weights.is_some() {
            src_res
                .iter()
                .zip(px.sqrt_w.iter())
                .map(|(&ri, &sw)| ri * sw)
                .collect()
        } else {
            src_res.clone()
        };

        let next_loadings = compute_loadings(
            px,
            &next_e,
            w_sum,
            config.score_mode,
            mapped_clusters.as_ref(),
            threads,
        );

        let mut max_rel_change = 0.0f64;
        for j in 0..p {
            let diff = (next_loadings[j] - loadings[j]).abs() / loadings[j].max(1e-12);
            if diff > max_rel_change {
                max_rel_change = diff;
            }
        }
        let same_support = prev_active.as_ref().is_some_and(|pa| pa == &fit.active_set);

        final_crit = crit;
        final_lambda_cd = lambda_cd;
        final_fit = Some(fit.clone());
        e_cur = next_e;
        loadings = next_loadings;

        if same_support && max_rel_change <= 1e-6 {
            break;
        }
        prev_active = Some(fit.active_set);
    }

    let fit = final_fit
        .ok_or_else(|| PdslassoError::InvalidInput("rlasso failed to produce a fit".to_string()))?;
    let post_coef = fit.post_coef.unwrap_or_else(|| fit.coef.clone());
    let post_intercept = fit.post_intercept.unwrap_or(fit.intercept);
    let post_residuals = fit.post_residuals.unwrap_or_else(|| fit.residuals.clone());

    Ok(RlassoResult {
        lambda_cd: final_lambda_cd,
        lambda_bch: 2.0 * (n as f64) * final_lambda_cd,
        gamma,
        critical_quantile: final_crit,
        intercept: fit.intercept,
        coef: fit.coef,
        post_coef,
        post_intercept,
        active_set: fit.active_set,
        loadings,
        residuals: fit.residuals,
        post_residuals,
        loading_iterations: loading_iters,
        kkt_violation: fit.kkt_violation,
    })
}

fn initial_pilot_residuals(
    px: &PreparedX,
    y_cent: &[f64],
    xty: &[f64],
    n: usize,
    p: usize,
) -> Result<Vec<f64>> {
    let k_pilot = 5usize.min(p).min((n / 4).max(1));
    if k_pilot == 0 {
        return Ok(y_cent.to_vec());
    }
    let mut corrs: Vec<(usize, f64)> = (0..p)
        .filter_map(|j| {
            let cn = px.col_norm[j];
            if cn <= 1e-12 {
                return None;
            }
            Some((j, xty[j].abs() / cn))
        })
        .collect();
    corrs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_cols: Vec<Vec<f64>> = corrs
        .into_iter()
        .take(k_pilot)
        .map(|(j, _)| px.col(j).to_vec())
        .collect();
    if top_cols.is_empty() {
        return Ok(y_cent.to_vec());
    }
    let ols = ols_fit(&top_cols, y_cent, None, false, false)?;
    Ok(ols.residuals)
}

#[inline]
fn sum_sq_prod(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut i = 0usize;
    let limit = len & !3;
    while i < limit {
        let p0 = a[i] * b[i];
        let p1 = a[i + 1] * b[i + 1];
        let p2 = a[i + 2] * b[i + 2];
        let p3 = a[i + 3] * b[i + 3];
        s0 += p0 * p0;
        s1 += p1 * p1;
        s2 += p2 * p2;
        s3 += p3 * p3;
        i += 4;
    }
    let mut tail = 0.0;
    while i < len {
        let p = a[i] * b[i];
        tail += p * p;
        i += 1;
    }
    (s0 + s1) + (s2 + s3) + tail
}

fn compute_loadings(
    px: &PreparedX,
    e: &[f64],
    w_sum: f64,
    mode: RlassoScoreMode,
    clusters: Option<&(Vec<usize>, usize)>,
    threads: Option<usize>,
) -> Vec<f64> {
    let p = px.p;
    let n = e.len();
    let inv_w = 1.0 / w_sum;
    let mut out = vec![1.0; p];

    match mode {
        RlassoScoreMode::Homoskedastic => {
            let sigma = (norm2_sq(e) * inv_w).sqrt().max(1e-12);
            for (j, slot) in out.iter_mut().enumerate() {
                *slot = (sigma * px.col_norm[j]).max(1e-12);
            }
        }
        RlassoScoreMode::Heteroskedastic => {
            let n_threads = if n * p >= 120_000 {
                threads
                    .unwrap_or_else(|| {
                        std::thread::available_parallelism()
                            .map(|t| t.get())
                            .unwrap_or(1)
                    })
                    .max(1)
                    .min(p.max(1))
            } else {
                1
            };
            if n_threads <= 1 {
                for (j, slot) in out.iter_mut().enumerate() {
                    let acc = sum_sq_prod(px.col(j), e);
                    *slot = (acc * inv_w).sqrt().max(1e-12);
                }
            } else {
                let chunk = p.div_ceil(n_threads);
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let mut offset = 0usize;
                    for slice in out.chunks_mut(chunk) {
                        let start = offset;
                        offset += slice.len();
                        handles.push(scope.spawn(move || {
                            for (local, slot) in slice.iter_mut().enumerate() {
                                let acc = sum_sq_prod(px.col(start + local), e);
                                *slot = (acc * inv_w).sqrt().max(1e-12);
                            }
                        }));
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                });
            }
        }
        RlassoScoreMode::Cluster => {
            if let Some((cl_ids, g_cnt)) = clusters {
                let mut grp_sums = vec![0.0; *g_cnt];
                for (j, slot) in out.iter_mut().enumerate() {
                    grp_sums.fill(0.0);
                    let xj = px.col(j);
                    for i in 0..n {
                        grp_sums[cl_ids[i]] += xj[i] * e[i];
                    }
                    let acc: f64 = grp_sums.iter().map(|&s| s * s).sum();
                    *slot = (acc * inv_w).sqrt().max(1e-12);
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn multiplier_bootstrap_quantile(
    px: &PreparedX,
    e: &[f64],
    loadings: &[f64],
    w_sum: f64,
    gamma: f64,
    reps: usize,
    clusters: Option<&(Vec<usize>, usize)>,
    seed: u64,
) -> Result<f64> {
    let b_reps = reps.max(100);
    let n = e.len();
    let p = px.p;
    let inv_sqrt_w = 1.0 / w_sum.sqrt();
    let mut rng = SplitMix64::new(seed);
    let mut maxima = Vec::with_capacity(b_reps);

    if let Some((cl_ids, g_cnt)) = clusters {
        let mut c_scores = vec![0.0; (*g_cnt) * p];
        for j in 0..p {
            let inv_l = inv_sqrt_w / loadings[j].max(1e-12);
            let xj = px.col(j);
            for i in 0..n {
                c_scores[cl_ids[i] * p + j] += xj[i] * e[i] * inv_l;
            }
        }
        let mut mult = vec![0.0; *g_cnt];
        let mut scores = vec![0.0; p];
        for _ in 0..b_reps {
            for m in &mut mult {
                *m = rng.next_standard_normal();
            }
            scores.fill(0.0);
            for g in 0..*g_cnt {
                let mg = mult[g];
                let row = &c_scores[g * p..(g + 1) * p];
                for j in 0..p {
                    scores[j] += mg * row[j];
                }
            }
            let max_s = scores.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            maxima.push(max_s);
        }
    } else {
        let mut ge = vec![0.0; n];
        for _ in 0..b_reps {
            for i in 0..n {
                ge[i] = rng.next_standard_normal() * e[i];
            }
            let mut max_s = 0.0f64;
            for (j, &load_j) in loadings.iter().enumerate().take(p) {
                let s = (dot(px.col(j), &ge) * inv_sqrt_w / load_j.max(1e-12)).abs();
                if s > max_s {
                    max_s = s;
                }
            }
            maxima.push(max_s);
        }
    }

    maxima.sort_by(|a, b| a.total_cmp(b));
    let q_idx = (((1.0 - gamma) * (b_reps as f64)).ceil() as usize)
        .saturating_sub(1)
        .min(b_reps - 1);
    Ok(maxima[q_idx].max(1.0))
}
