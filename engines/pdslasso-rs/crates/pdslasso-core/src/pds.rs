//! Post-Double-Selection (`pdslasso`, `dsregress`), Partialling-Out (`poregress`, `xporegress`),
//! and Nonlinear High-Dimensional Logit/Poisson (`dslogit`, `dspois`) inference engines
//! (Belloni-Chernozhukov-Hansen 2014; Belloni-Chernozhukov-Wei 2016).

use crate::error::{PdslassoError, Result};
use crate::lasso::PreparedX;
use crate::linalg::{
    absorb_hdfe, chi2_sf, invert_matrix, norm_cdf, ols_fit, ols_vcov, partial_out_controls,
    remap_ids, solve_linear_system, t_two_sided_pvalue, validate_clusters, validate_xy,
    weighted_mean_sd, SplitMix64, VceType,
};
use crate::rlasso::{fit_rlasso, fit_rlasso_with_prepared_x, RlassoConfig, RlassoScoreMode};

/// Estimation strategy for high-dimensional treatment-effect linear models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PdsMethod {
    /// Post-Double-Selection (Belloni-Chernozhukov-Hansen 2014): union of `Y ~ X` and `D_k ~ X` supports.
    #[default]
    DoubleSelection,
    /// Partialling-Out (`poregress`): OLS of residualized `Y` on residualized `D`.
    PartiallingOut,
    /// K-fold Cross-Fitted Partialling-Out (`xporegress`).
    CrossFitPartiallingOut,
}

/// Configuration for `pdslasso` / `dsregress` / `poregress` / `xporegress`.
#[derive(Debug, Clone)]
pub struct PdsConfig {
    /// Estimation strategy.
    pub method: PdsMethod,
    /// Rigorous plugin Lasso configuration used for nuisance equations.
    pub rlasso: RlassoConfig,
    /// Variance-covariance estimator for treatment effect inference.
    pub vce: VceType,
    /// Number of cross-fitting folds (used when `method == CrossFitPartiallingOut`).
    pub n_folds: usize,
    /// Whether to include an intercept.
    pub intercept: bool,
    /// PRNG seed for cross-fitting folds.
    pub seed: u64,
    /// Optional explicit worker thread count for cross-fitting.
    pub threads: Option<usize>,
}

impl Default for PdsConfig {
    fn default() -> Self {
        Self {
            method: PdsMethod::DoubleSelection,
            rlasso: RlassoConfig::default(),
            vce: VceType::Hc1,
            n_folds: 5,
            intercept: true,
            seed: 42,
            threads: None,
        }
    }
}

/// Output from `pdslasso` / `dsregress` / `poregress` / `xporegress`.
#[derive(Debug, Clone)]
pub struct PdsResult {
    /// Estimated treatment coefficients (length `K_d`).
    pub coef: Vec<f64>,
    /// Standard errors for each treatment coefficient (length `K_d`).
    pub se: Vec<f64>,
    /// t / z statistics (`coef / se`).
    pub t_stat: Vec<f64>,
    /// Two-sided p-values.
    pub p_value: Vec<f64>,
    /// 95% confidence interval lower bounds.
    pub ci_low: Vec<f64>,
    /// 95% confidence interval upper bounds.
    pub ci_high: Vec<f64>,
    /// Full `K_d x K_d` treatment covariance matrix (row-major).
    pub vcov: Vec<f64>,
    /// Joint Wald chi-squared statistic testing all treatment coefficients = 0.
    pub wald_chi2: f64,
    /// Joint Wald p-value.
    pub wald_pvalue: f64,
    /// Control indices selected in the outcome equation `Y ~ X`.
    pub selected_y: Vec<usize>,
    /// Control indices selected in each treatment equation `D_k ~ X`.
    pub selected_d: Vec<Vec<usize>>,
    /// Sorted union of all selected control indices.
    pub selected_union: Vec<usize>,
    /// Number of observations.
    pub n_obs: usize,
    /// Total number of high-dimensional controls `p`.
    pub p_controls: usize,
    /// Residual degrees of freedom in the final inference step.
    pub df_resid: usize,
}

/// Fits `pdslasso` / `dsregress` / `poregress` / `xporegress` for single or multiple treatments `d_cols`.
#[allow(clippy::too_many_arguments)]
pub fn fit_pds_ols(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    controls: Option<&[Vec<f64>]>,
    fe_ids: Option<&[Vec<usize>]>,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &PdsConfig,
) -> Result<PdsResult> {
    let n = y.len();
    if d_cols.is_empty() {
        return Err(PdslassoError::InvalidInput(
            "d_cols must contain at least one treatment variable".to_string(),
        ));
    }
    let _ = validate_xy(y, d_cols)?;
    let (_, p) = validate_xy(y, x_cols)?;
    let k_d = d_cols.len();

    if config.vce.requires_clusters() || config.rlasso.score_mode == RlassoScoreMode::Cluster {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
        })?;
        let _ = validate_clusters(cl, n)?;
    }

    // Absorb HDFE and partial out always-included unpenalized controls
    let mut y_w = y.to_vec();
    let mut d_w = d_cols.to_vec();
    let mut x_w = x_cols.to_vec();
    let mut eff_intercept = config.intercept;

    if let Some(fes) = fe_ids {
        if !fes.is_empty() {
            let mut all = Vec::with_capacity(1 + k_d + p);
            all.push(y_w);
            all.extend(d_w);
            all.extend(x_w);
            let _ = absorb_hdfe(fes, &mut all, weights, 1e-10, 5000)?;
            y_w = all.remove(0);
            d_w = all.drain(0..k_d).collect();
            x_w = all;
            eff_intercept = false;
        }
    }
    if let Some(ctrls) = controls {
        if !ctrls.is_empty() {
            let mut c_w = ctrls.to_vec();
            if let Some(fes) = fe_ids {
                if !fes.is_empty() {
                    let _ = absorb_hdfe(fes, &mut c_w, weights, 1e-10, 5000)?;
                }
            }
            let mut all = Vec::with_capacity(1 + k_d + p);
            all.push(y_w);
            all.extend(d_w);
            all.extend(x_w);
            partial_out_controls(&c_w, &mut all, weights, eff_intercept)?;
            y_w = all.remove(0);
            d_w = all.drain(0..k_d).collect();
            x_w = all;
            eff_intercept = false;
        }
    }

    let mut rlasso_cfg = config.rlasso.clone();
    rlasso_cfg.intercept = eff_intercept;
    if config.vce.requires_clusters() && rlasso_cfg.score_mode != RlassoScoreMode::Cluster {
        rlasso_cfg.score_mode = RlassoScoreMode::Cluster;
    }

    let gamma = match rlasso_cfg.gamma {
        Some(g) => g,
        None => (0.1 / ((n.max(4) as f64).ln())).clamp(1e-4, 0.2),
    };

    match config.method {
        PdsMethod::DoubleSelection => {
            let (selected_y, selected_d) = if p == 0 {
                (Vec::new(), vec![Vec::new(); k_d])
            } else {
                // Build standardized SoA PreparedX ONCE and share across Y ~ X and all D_k ~ X
                let px = PreparedX::build(
                    &x_w,
                    n,
                    weights,
                    eff_intercept,
                    rlasso_cfg.standardize,
                    config.threads,
                )?;
                let res_y = fit_rlasso_with_prepared_x(
                    &px,
                    &x_w,
                    &y_w,
                    weights,
                    clusters,
                    &rlasso_cfg,
                    eff_intercept,
                    gamma,
                    config.threads,
                )?;
                let mut sel_d = Vec::with_capacity(k_d);
                for dk in &d_w {
                    let rd = fit_rlasso_with_prepared_x(
                        &px,
                        &x_w,
                        dk,
                        weights,
                        clusters,
                        &rlasso_cfg,
                        eff_intercept,
                        gamma,
                        config.threads,
                    )?;
                    sel_d.push(rd.active_set);
                }
                (res_y.active_set, sel_d)
            };

            let mut union_mask = vec![false; p];
            for &j in &selected_y {
                union_mask[j] = true;
            }
            for sd in &selected_d {
                for &j in sd {
                    union_mask[j] = true;
                }
            }
            let selected_union: Vec<usize> = (0..p).filter(|&j| union_mask[j]).collect();

            // Final post-double-selection OLS: Y ~ D + X_{union}
            let mut final_cols = Vec::with_capacity(k_d + selected_union.len());
            final_cols.extend(d_w.iter().cloned());
            for &j in &selected_union {
                final_cols.push(x_w[j].clone());
            }
            let compute_lev = matches!(config.vce, VceType::Hc2 | VceType::Hc3);
            let ols = ols_fit(&final_cols, &y_w, weights, eff_intercept, compute_lev)?;
            let vcov_full = ols_vcov(&ols, &final_cols, eff_intercept, config.vce, clusters)?;
            extract_pds_result(
                &ols.coef[..k_d],
                &vcov_full,
                ols.rank,
                eff_intercept,
                &ols.kept_cols,
                k_d,
                ols.df_resid,
                n,
                p,
                selected_y,
                selected_d,
                selected_union,
            )
        }
        PdsMethod::PartiallingOut => {
            let (selected_y, y_tilde, selected_d, d_tilde) = if p == 0 {
                let oy = ols_fit(&[], &y_w, weights, eff_intercept, false)?;
                let mut dt = Vec::with_capacity(k_d);
                for dk in &d_w {
                    dt.push(ols_fit(&[], dk, weights, eff_intercept, false)?.residuals);
                }
                (Vec::new(), oy.residuals, vec![Vec::new(); k_d], dt)
            } else {
                let px = PreparedX::build(
                    &x_w,
                    n,
                    weights,
                    eff_intercept,
                    rlasso_cfg.standardize,
                    config.threads,
                )?;
                let res_y = fit_rlasso_with_prepared_x(
                    &px,
                    &x_w,
                    &y_w,
                    weights,
                    clusters,
                    &rlasso_cfg,
                    eff_intercept,
                    gamma,
                    config.threads,
                )?;
                let mut dt = Vec::with_capacity(k_d);
                let mut sd = Vec::with_capacity(k_d);
                for dk in &d_w {
                    let rd = fit_rlasso_with_prepared_x(
                        &px,
                        &x_w,
                        dk,
                        weights,
                        clusters,
                        &rlasso_cfg,
                        eff_intercept,
                        gamma,
                        config.threads,
                    )?;
                    sd.push(rd.active_set);
                    dt.push(rd.post_residuals);
                }
                (res_y.active_set, res_y.post_residuals, sd, dt)
            };

            let mut union_mask = vec![false; p];
            for &j in &selected_y {
                union_mask[j] = true;
            }
            for sd in &selected_d {
                for &j in sd {
                    union_mask[j] = true;
                }
            }
            let selected_union: Vec<usize> = (0..p).filter(|&j| union_mask[j]).collect();

            let compute_lev = matches!(config.vce, VceType::Hc2 | VceType::Hc3);
            let ols = ols_fit(&d_tilde, &y_tilde, weights, false, compute_lev)?;
            let vcov_full = ols_vcov(&ols, &d_tilde, false, config.vce, clusters)?;
            // Note: degrees of freedom adjusted cleanly for selected nuisance controls if < n
            let df_adj = n
                .saturating_sub(k_d + selected_union.len() + usize::from(eff_intercept))
                .max(1);
            extract_pds_result(
                &ols.coef,
                &vcov_full,
                ols.rank,
                false,
                &ols.kept_cols,
                k_d,
                df_adj,
                n,
                p,
                selected_y,
                selected_d,
                selected_union,
            )
        }
        PdsMethod::CrossFitPartiallingOut => {
            if config.n_folds < 2 || config.n_folds > n {
                return Err(PdslassoError::InvalidInput(format!(
                    "n_folds={} must lie in 2..={n}",
                    config.n_folds
                )));
            }
            let mut rng = SplitMix64::new(config.seed);
            let perm = rng.shuffled_indices(n);
            let mut fold_of = vec![0usize; n];
            for (pos, &idx) in perm.iter().enumerate() {
                fold_of[idx] = pos % config.n_folds;
            }

            let n_threads = config
                .threads
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|v| v.get())
                        .unwrap_or(1)
                })
                .max(1)
                .min(config.n_folds);

            type CrossFitFoldOut = (
                Vec<usize>,
                Vec<f64>,
                Vec<Vec<f64>>,
                Vec<usize>,
                Vec<Vec<usize>>,
            );
            let run_fold = |f: usize| -> Result<CrossFitFoldOut> {
                let mut tr_idx = Vec::with_capacity(n);
                let mut va_idx = Vec::with_capacity(n / config.n_folds + 1);
                for (i, &f_i) in fold_of.iter().enumerate() {
                    if f_i == f {
                        va_idx.push(i);
                    } else {
                        tr_idx.push(i);
                    }
                }
                let y_tr: Vec<f64> = tr_idx.iter().map(|&i| y_w[i]).collect();
                let x_tr: Vec<Vec<f64>> = (0..p)
                    .map(|j| tr_idx.iter().map(|&i| x_w[j][i]).collect())
                    .collect();
                let w_tr: Option<Vec<f64>> =
                    weights.map(|w| tr_idx.iter().map(|&i| w[i]).collect());
                let cl_tr: Option<Vec<usize>> =
                    clusters.map(|c| tr_idx.iter().map(|&i| c[i]).collect());

                let ry = fit_rlasso(
                    &x_tr,
                    &y_tr,
                    None,
                    None,
                    w_tr.as_deref(),
                    cl_tr.as_deref(),
                    &rlasso_cfg,
                )?;
                let mut y_tilde_va = Vec::with_capacity(va_idx.len());
                for &i in &va_idx {
                    let mut pred = ry.post_intercept;
                    for &j in &ry.active_set {
                        pred += ry.post_coef[j] * x_w[j][i];
                    }
                    y_tilde_va.push(y_w[i] - pred);
                }

                let mut d_tilde_va = Vec::with_capacity(k_d);
                let mut sel_d_f = Vec::with_capacity(k_d);
                for dk in &d_w {
                    let d_tr: Vec<f64> = tr_idx.iter().map(|&i| dk[i]).collect();
                    let rd = fit_rlasso(
                        &x_tr,
                        &d_tr,
                        None,
                        None,
                        w_tr.as_deref(),
                        cl_tr.as_deref(),
                        &rlasso_cfg,
                    )?;
                    let mut dt = Vec::with_capacity(va_idx.len());
                    for &i in &va_idx {
                        let mut pred = rd.post_intercept;
                        for &j in &rd.active_set {
                            pred += rd.post_coef[j] * x_w[j][i];
                        }
                        dt.push(dk[i] - pred);
                    }
                    d_tilde_va.push(dt);
                    sel_d_f.push(rd.active_set);
                }
                Ok((va_idx, y_tilde_va, d_tilde_va, ry.active_set, sel_d_f))
            };

            let mut fold_outputs = Vec::with_capacity(config.n_folds);
            if n_threads == 1 {
                for f in 0..config.n_folds {
                    fold_outputs.push(run_fold(f)?);
                }
            } else {
                let mut slots: Vec<Option<Result<_>>> = (0..config.n_folds).map(|_| None).collect();
                std::thread::scope(|scope| {
                    let chunk = config.n_folds.div_ceil(n_threads);
                    let mut handles = Vec::new();
                    let mut offset = 0usize;
                    for slice in slots.chunks_mut(chunk) {
                        let start = offset;
                        offset += slice.len();
                        handles.push(scope.spawn(move || {
                            for (local, s) in slice.iter_mut().enumerate() {
                                *s = Some(run_fold(start + local));
                            }
                        }));
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                });
                for slot in slots {
                    let res = slot.ok_or_else(|| {
                        PdslassoError::InvalidInput("cross-fit thread failed".to_string())
                    })??;
                    fold_outputs.push(res);
                }
            }

            let mut y_tilde = vec![0.0; n];
            let mut d_tilde = vec![vec![0.0; n]; k_d];
            let mut sel_y_mask = vec![false; p];
            let mut sel_d_masks = vec![vec![false; p]; k_d];
            for (va_idx, yt, dt, sy, sd) in fold_outputs {
                for (pos, &i) in va_idx.iter().enumerate() {
                    y_tilde[i] = yt[pos];
                    for k in 0..k_d {
                        d_tilde[k][i] = dt[k][pos];
                    }
                }
                for j in sy {
                    sel_y_mask[j] = true;
                }
                for k in 0..k_d {
                    for &j in &sd[k] {
                        sel_d_masks[k][j] = true;
                    }
                }
            }
            let selected_y: Vec<usize> = (0..p).filter(|&j| sel_y_mask[j]).collect();
            let selected_d: Vec<Vec<usize>> = (0..k_d)
                .map(|k| (0..p).filter(|&j| sel_d_masks[k][j]).collect())
                .collect();
            let selected_union: Vec<usize> = (0..p)
                .filter(|&j| sel_y_mask[j] || sel_d_masks.iter().any(|m| m[j]))
                .collect();

            let compute_lev = matches!(config.vce, VceType::Hc2 | VceType::Hc3);
            let ols = ols_fit(&d_tilde, &y_tilde, weights, false, compute_lev)?;
            let vcov_full = ols_vcov(&ols, &d_tilde, false, config.vce, clusters)?;
            extract_pds_result(
                &ols.coef,
                &vcov_full,
                ols.rank,
                false,
                &ols.kept_cols,
                k_d,
                ols.df_resid,
                n,
                p,
                selected_y,
                selected_d,
                selected_union,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_pds_result(
    treat_coef: &[f64],
    vcov_full: &[f64],
    rank: usize,
    has_intercept: bool,
    kept_cols: &[usize],
    k_d: usize,
    df_resid: usize,
    n_obs: usize,
    p_controls: usize,
    selected_y: Vec<usize>,
    selected_d: Vec<Vec<usize>>,
    selected_union: Vec<usize>,
) -> Result<PdsResult> {
    let offset = usize::from(has_intercept && rank > kept_cols.len());
    let mut vcov = vec![0.0; k_d * k_d];
    let mut treat_pos: Vec<Option<usize>> = vec![None; k_d];
    for (pos, &col_idx) in kept_cols.iter().enumerate() {
        if col_idx < k_d {
            treat_pos[col_idx] = Some(offset + pos);
        }
    }
    for a in 0..k_d {
        for b in 0..k_d {
            if let (Some(ra), Some(rb)) = (treat_pos[a], treat_pos[b]) {
                vcov[a * k_d + b] = vcov_full[ra * rank + rb];
            }
        }
    }

    let mut se = Vec::with_capacity(k_d);
    let mut t_stat = Vec::with_capacity(k_d);
    let mut p_value = Vec::with_capacity(k_d);
    let mut ci_low = Vec::with_capacity(k_d);
    let mut ci_high = Vec::with_capacity(k_d);
    let z_crit = 1.959_963_984_540_054;
    for k in 0..k_d {
        let v = vcov[k * k_d + k].max(0.0);
        let s = v.sqrt();
        let t = if s > 1e-15 { treat_coef[k] / s } else { 0.0 };
        let pv = t_two_sided_pvalue(t.abs(), df_resid as f64);
        se.push(s);
        t_stat.push(t);
        p_value.push(pv);
        ci_low.push(treat_coef[k] - z_crit * s);
        ci_high.push(treat_coef[k] + z_crit * s);
    }

    let (wald_chi2, wald_pvalue) = if k_d > 0 && treat_pos.iter().all(Option::is_some) {
        if let Ok(v_inv) = invert_matrix(&vcov, k_d) {
            let mut w2 = 0.0;
            for a in 0..k_d {
                for b in 0..k_d {
                    w2 += treat_coef[a] * v_inv[a * k_d + b] * treat_coef[b];
                }
            }
            let w2 = w2.max(0.0);
            (w2, chi2_sf(w2, k_d as f64))
        } else {
            (0.0, 1.0)
        }
    } else {
        (0.0, 1.0)
    };

    Ok(PdsResult {
        coef: treat_coef.to_vec(),
        se,
        t_stat,
        p_value,
        ci_low,
        ci_high,
        vcov,
        wald_chi2,
        wald_pvalue,
        selected_y,
        selected_d,
        selected_union,
        n_obs,
        p_controls,
        df_resid,
    })
}

/// GLM family for high-dimensional double-selection (`dslogit` / `dspois`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsGlmFamily {
    /// Binary Logistic regression (`dslogit`).
    Logit,
    /// Poisson count regression (`dspois`).
    Poisson,
}

/// Configuration for `dslogit` / `dspois`.
#[derive(Debug, Clone)]
pub struct DsGlmConfig {
    /// Rigorous plugin settings (`c`, `gamma`, `score_mode`, etc.).
    pub rlasso: RlassoConfig,
    /// Covariance estimator (`Hc0`, `Hc1`, `Cluster`, or `Homoskedastic` = model-based Fisher info).
    pub vce: VceType,
    /// Whether to include an intercept.
    pub intercept: bool,
    /// Whether to use cross-fitted / partialling-out orthogonalized GLM score instead of post-double-selection GLM refit.
    pub cross_fit_orthogonal: bool,
    /// Number of cross-fitting folds when `cross_fit_orthogonal == true`.
    pub n_folds: usize,
    /// Maximum IRLS / proximal-Newton iterations.
    pub max_iter: usize,
    /// Convergence tolerance.
    pub tol: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for DsGlmConfig {
    fn default() -> Self {
        Self {
            rlasso: RlassoConfig::default(),
            vce: VceType::Hc1,
            intercept: true,
            cross_fit_orthogonal: false,
            n_folds: 5,
            max_iter: 100,
            tol: 1e-8,
            seed: 42,
        }
    }
}

/// Output from `dslogit` or `dspois`.
#[derive(Debug, Clone)]
pub struct DsGlmResult {
    /// GLM family (`Logit` or `Poisson`).
    pub family: DsGlmFamily,
    /// Estimated treatment coefficients on link scale (log-odds for Logit, log-rate for Poisson).
    pub coef: Vec<f64>,
    /// Exponentiated coefficients (Odds Ratios for Logit, Incidence Rate Ratios for Poisson).
    pub exp_coef: Vec<f64>,
    /// Standard errors on link scale.
    pub se: Vec<f64>,
    /// z-statistics.
    pub z_stat: Vec<f64>,
    /// Two-sided normal p-values.
    pub p_value: Vec<f64>,
    /// 95% confidence interval lower bounds (link scale).
    pub ci_low: Vec<f64>,
    /// 95% confidence interval upper bounds (link scale).
    pub ci_high: Vec<f64>,
    /// Treatment covariance matrix (`K_d x K_d`, row-major).
    pub vcov: Vec<f64>,
    /// Control indices selected in the penalized GLM outcome equation.
    pub selected_y: Vec<usize>,
    /// Control indices selected in each weighted treatment equation `D_k ~ X`.
    pub selected_d: Vec<Vec<usize>>,
    /// Union of selected control indices.
    pub selected_union: Vec<usize>,
    /// Final log-likelihood of the post-selection GLM (or orthogonal score fit).
    pub log_likelihood: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of high-dimensional controls `p`.
    pub p_controls: usize,
}

/// Fits `dslogit` (when `family == Logit`) or `dspois` (when `family == Poisson`).
#[allow(clippy::too_many_arguments)]
pub fn fit_ds_glm(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    family: DsGlmFamily,
    controls: Option<&[Vec<f64>]>,
    clusters: Option<&[usize]>,
    config: &DsGlmConfig,
) -> Result<DsGlmResult> {
    let n = y.len();
    if d_cols.is_empty() {
        return Err(PdslassoError::InvalidInput(
            "d_cols must contain at least one treatment variable".to_string(),
        ));
    }
    let _ = validate_xy(y, d_cols)?;
    let (_, p) = validate_xy(y, x_cols)?;
    let k_d = d_cols.len();

    for (i, &yi) in y.iter().enumerate() {
        match family {
            DsGlmFamily::Logit => {
                if !(0.0..=1.0).contains(&yi) {
                    return Err(PdslassoError::InvalidInput(format!(
                        "dslogit requires y[{i}] in [0, 1], got {yi}"
                    )));
                }
            }
            DsGlmFamily::Poisson => {
                if yi < 0.0 {
                    return Err(PdslassoError::InvalidInput(format!(
                        "dspois requires y[{i}] >= 0, got {yi}"
                    )));
                }
            }
        }
    }

    if config.vce.requires_clusters() || config.rlasso.score_mode == RlassoScoreMode::Cluster {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
        })?;
        let _ = validate_clusters(cl, n)?;
    }

    // Include any always-included controls into the unpenalized set alongside D
    let always_cols: Vec<Vec<f64>> = controls.map(<[Vec<f64>]>::to_vec).unwrap_or_default();
    let mut unpen_cols = d_cols.to_vec();
    unpen_cols.extend(always_cols.iter().cloned());
    let k_unpen = unpen_cols.len();

    if config.cross_fit_orthogonal {
        return fit_cross_fit_orthogonal_glm(
            y,
            d_cols,
            x_cols,
            &always_cols,
            family,
            clusters,
            config,
        );
    }

    // Step 1: Fit L1-penalized GLM of Y on (unpenalized D + controls, penalized X) with BCH plugin penalty
    let (selected_y, mu_hat, _b0, _alpha_hat, _gamma_hat) =
        fit_l1_plugin_glm(y, &unpen_cols, x_cols, family, clusters, config)?;

    // Step 2: Weighted rlasso for each D_k on (X, optional unpenalized controls) with GLM working weights
    let glm_weights: Vec<f64> = mu_hat
        .iter()
        .map(|&m| match family {
            DsGlmFamily::Logit => (m * (1.0 - m)).max(1e-8),
            DsGlmFamily::Poisson => m.max(1e-8),
        })
        .collect();

    let mut rlasso_cfg = config.rlasso.clone();
    rlasso_cfg.intercept = config.intercept;
    if config.vce.requires_clusters() && rlasso_cfg.score_mode != RlassoScoreMode::Cluster {
        rlasso_cfg.score_mode = RlassoScoreMode::Cluster;
    }

    let mut selected_d = Vec::with_capacity(k_d);
    let mut union_mask = vec![false; p];
    for &j in &selected_y {
        union_mask[j] = true;
    }
    for dk in d_cols {
        let rd = fit_rlasso(
            x_cols,
            dk,
            if always_cols.is_empty() {
                None
            } else {
                Some(always_cols.as_slice())
            },
            None,
            Some(&glm_weights),
            clusters,
            &rlasso_cfg,
        )?;
        for &j in &rd.active_set {
            union_mask[j] = true;
        }
        selected_d.push(rd.active_set);
    }
    let selected_union: Vec<usize> = (0..p).filter(|&j| union_mask[j]).collect();

    // Step 3: Post-double-selection unpenalized GLM on [D, controls, X_union]
    let mut design = Vec::with_capacity(k_unpen + selected_union.len());
    design.extend(unpen_cols);
    for &j in &selected_union {
        design.push(x_cols[j].clone());
    }

    let fit = fit_unpenalized_glm(
        y,
        &design,
        family,
        config.intercept,
        config.vce,
        clusters,
        config.max_iter,
        config.tol,
    )?;

    let offset = usize::from(config.intercept);
    let coef: Vec<f64> = fit.beta[offset..offset + k_d].to_vec();
    let exp_coef: Vec<f64> = coef.iter().map(|&b| b.exp()).collect();
    let k_tot = fit.beta.len();
    let mut vcov = vec![0.0; k_d * k_d];
    for a in 0..k_d {
        for b in 0..k_d {
            vcov[a * k_d + b] = fit.vcov[(offset + a) * k_tot + (offset + b)];
        }
    }

    let z_crit = 1.959_963_984_540_054;
    let mut se = Vec::with_capacity(k_d);
    let mut z_stat = Vec::with_capacity(k_d);
    let mut p_value = Vec::with_capacity(k_d);
    let mut ci_low = Vec::with_capacity(k_d);
    let mut ci_high = Vec::with_capacity(k_d);
    for k in 0..k_d {
        let s = vcov[k * k_d + k].max(0.0).sqrt();
        let z = if s > 1e-15 { coef[k] / s } else { 0.0 };
        let pv = 2.0 * (1.0 - norm_cdf(z.abs()));
        se.push(s);
        z_stat.push(z);
        p_value.push(pv);
        ci_low.push(coef[k] - z_crit * s);
        ci_high.push(coef[k] + z_crit * s);
    }

    Ok(DsGlmResult {
        family,
        coef,
        exp_coef,
        se,
        z_stat,
        p_value,
        ci_low,
        ci_high,
        vcov,
        selected_y,
        selected_d,
        selected_union,
        log_likelihood: fit.log_likelihood,
        n_obs: n,
        p_controls: p,
    })
}

fn fit_cross_fit_orthogonal_glm(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    always_cols: &[Vec<f64>],
    family: DsGlmFamily,
    clusters: Option<&[usize]>,
    config: &DsGlmConfig,
) -> Result<DsGlmResult> {
    let n = y.len();
    let k_d = d_cols.len();
    let p = x_cols.len();
    if config.n_folds < 2 || config.n_folds > n {
        return Err(PdslassoError::InvalidInput(format!(
            "n_folds={} must lie in 2..={n}",
            config.n_folds
        )));
    }

    let mut rng = SplitMix64::new(config.seed);
    let perm = rng.shuffled_indices(n);
    let mut fold_of = vec![0usize; n];
    for (pos, &idx) in perm.iter().enumerate() {
        fold_of[idx] = pos % config.n_folds;
    }

    // Out-of-fold nuisance offset eta0_i (from controls + X) and weighted orthogonalized treatments d_tilde_i
    let mut eta_nuis = vec![0.0; n];
    let mut d_tilde = vec![vec![0.0; n]; k_d];
    let mut sel_y_mask = vec![false; p];
    let mut sel_d_masks = vec![vec![false; p]; k_d];
    let mut alpha_init_acc = vec![0.0; k_d];

    let mut rlasso_cfg = config.rlasso.clone();
    rlasso_cfg.intercept = config.intercept;

    for f in 0..config.n_folds {
        let mut tr_idx = Vec::with_capacity(n);
        let mut va_idx = Vec::with_capacity(n / config.n_folds + 1);
        for (i, &f_i) in fold_of.iter().enumerate() {
            if f_i == f {
                va_idx.push(i);
            } else {
                tr_idx.push(i);
            }
        }
        let y_tr: Vec<f64> = tr_idx.iter().map(|&i| y[i]).collect();
        let mut unpen_tr: Vec<Vec<f64>> = d_cols
            .iter()
            .map(|c| tr_idx.iter().map(|&i| c[i]).collect())
            .collect();
        for c in always_cols {
            unpen_tr.push(tr_idx.iter().map(|&i| c[i]).collect());
        }
        let x_tr: Vec<Vec<f64>> = (0..p)
            .map(|j| tr_idx.iter().map(|&i| x_cols[j][i]).collect())
            .collect();
        let cl_tr: Option<Vec<usize>> = clusters.map(|c| tr_idx.iter().map(|&i| c[i]).collect());

        let (sy, mu_tr, b0_tr, alpha_tr, gamma_tr) =
            fit_l1_plugin_glm(&y_tr, &unpen_tr, &x_tr, family, cl_tr.as_deref(), config)?;
        for &j in &sy {
            sel_y_mask[j] = true;
        }
        for k in 0..k_d {
            alpha_init_acc[k] += alpha_tr[k] / (config.n_folds as f64);
        }

        // Compute out-of-fold nuisance linear index b0 + C * alpha_c + X * gamma
        for &i in &va_idx {
            let mut eta_c = b0_tr;
            for (c_idx, col) in always_cols.iter().enumerate() {
                eta_c += alpha_tr[k_d + c_idx] * col[i];
            }
            for &j in &sy {
                eta_c += gamma_tr[j] * x_cols[j][i];
            }
            eta_nuis[i] = eta_c;
        }

        let w_tr: Vec<f64> = mu_tr
            .iter()
            .map(|&m| match family {
                DsGlmFamily::Logit => (m * (1.0 - m)).max(1e-8),
                DsGlmFamily::Poisson => m.max(1e-8),
            })
            .collect();

        for k in 0..k_d {
            let d_tr: Vec<f64> = tr_idx.iter().map(|&i| d_cols[k][i]).collect();
            let c_tr: Vec<Vec<f64>> = always_cols
                .iter()
                .map(|c| tr_idx.iter().map(|&i| c[i]).collect())
                .collect();
            let rd = fit_rlasso(
                &x_tr,
                &d_tr,
                if c_tr.is_empty() { None } else { Some(&c_tr) },
                None,
                Some(&w_tr),
                cl_tr.as_deref(),
                &rlasso_cfg,
            )?;
            for &j in &rd.active_set {
                sel_d_masks[k][j] = true;
            }
            // Note: fit_rlasso with controls partials out controls; evaluate residual on X+C via OLS on tr_idx
            // Simpler & exact: run post-OLS of d_tr on [1, C_tr, X_tr[active]]
            let mut reg_tr: Vec<Vec<f64>> = c_tr;
            for &j in &rd.active_set {
                reg_tr.push(x_tr[j].clone());
            }
            let ols_d = ols_fit(&reg_tr, &d_tr, Some(&w_tr), config.intercept, false)?;
            for &i in &va_idx {
                let mut pred = ols_d.intercept;
                for (c_idx, col) in always_cols.iter().enumerate() {
                    pred += ols_d.coef[c_idx] * col[i];
                }
                for (pos, &j) in rd.active_set.iter().enumerate() {
                    pred += ols_d.coef[always_cols.len() + pos] * x_cols[j][i];
                }
                d_tilde[k][i] = d_cols[k][i] - pred;
            }
        }
    }

    // Solve orthogonal score sum_i (Y_i - g(eta_nuis_i + d_i^T alpha_hat ...)) * d_tilde_i = 0
    // Using exact Neyman-orthogonal score with offset eta_nuis_i + sum_k (d_{ik} - d_tilde_{ik}) * alpha_init_k
    let mut offset_i = vec![0.0; n];
    for i in 0..n {
        let mut s = eta_nuis[i];
        for k in 0..k_d {
            s += (d_cols[k][i] - d_tilde[k][i]) * alpha_init_acc[k];
        }
        offset_i[i] = s;
    }

    let mut alpha = alpha_init_acc;
    let mut mu_final = vec![0.0; n];
    let mut w_final = vec![0.0; n];
    let mut log_lik = 0.0;
    for _iter in 0..config.max_iter {
        let mut grad = vec![0.0; k_d];
        let mut hess = vec![0.0; k_d * k_d];
        log_lik = 0.0;
        for i in 0..n {
            let mut eta = offset_i[i];
            for k in 0..k_d {
                eta += d_tilde[k][i] * alpha[k];
            }
            let (mu, w, ll) = match family {
                DsGlmFamily::Logit => {
                    let ec = eta.clamp(-30.0, 30.0);
                    let p_i = 1.0 / (1.0 + (-ec).exp());
                    let ll_i = y[i] * ec - (1.0 + ec.exp()).ln();
                    (p_i, (p_i * (1.0 - p_i)).max(1e-10), ll_i)
                }
                DsGlmFamily::Poisson => {
                    let ec = eta.clamp(-20.0, 20.0);
                    let lam_i = ec.exp();
                    let ll_i = y[i] * ec - lam_i;
                    (lam_i, lam_i.max(1e-10), ll_i)
                }
            };
            mu_final[i] = mu;
            w_final[i] = w;
            log_lik += ll;
            let resid = y[i] - mu;
            for a in 0..k_d {
                let da = d_tilde[a][i];
                grad[a] += da * resid;
                for b in 0..=a {
                    hess[a * k_d + b] += w * da * d_tilde[b][i];
                }
            }
        }
        for a in 0..k_d {
            for b in 0..a {
                hess[b * k_d + a] = hess[a * k_d + b];
            }
            hess[a * k_d + a] += 1e-12;
        }
        let mut step = grad.clone();
        solve_linear_system(&mut hess, &mut step, k_d)?;
        let mut max_s = 0.0f64;
        for k in 0..k_d {
            alpha[k] += step[k];
            max_s = max_s.max(step[k].abs());
        }
        if max_s <= config.tol {
            break;
        }
    }

    // Sandwich covariance J^{-1} Omega J^{-1}
    let mut jac = vec![0.0; k_d * k_d];
    let mut meat = vec![0.0; k_d * k_d];
    for i in 0..n {
        let w = w_final[i];
        for a in 0..k_d {
            for b in 0..=a {
                jac[a * k_d + b] += w * d_tilde[a][i] * d_tilde[b][i];
            }
        }
    }
    for a in 0..k_d {
        for b in 0..a {
            jac[b * k_d + a] = jac[a * k_d + b];
        }
    }
    let j_inv = invert_matrix(&jac, k_d)?;

    match config.vce {
        VceType::Homoskedastic => {
            meat.copy_from_slice(&jac);
        }
        VceType::Cluster | VceType::Crv2 | VceType::Crv3 => {
            let cl = clusters.ok_or_else(|| {
                PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
            })?;
            let (mapped, g_cnt) = remap_ids(cl);
            let mut c_scores = vec![0.0; g_cnt * k_d];
            for i in 0..n {
                let g = mapped[i];
                let resid = y[i] - mu_final[i];
                for a in 0..k_d {
                    c_scores[g * k_d + a] += d_tilde[a][i] * resid;
                }
            }
            let scale = (g_cnt as f64) / ((g_cnt - 1).max(1) as f64);
            for g in 0..g_cnt {
                for a in 0..k_d {
                    let sa = scale * c_scores[g * k_d + a];
                    for b in 0..=a {
                        meat[a * k_d + b] += sa * c_scores[g * k_d + b];
                    }
                }
            }
            for a in 0..k_d {
                for b in 0..a {
                    meat[b * k_d + a] = meat[a * k_d + b];
                }
            }
        }
        _ => {
            let hc1_scale = if config.vce == VceType::Hc1 {
                (n as f64) / (n.saturating_sub(k_d).max(1) as f64)
            } else {
                1.0
            };
            for i in 0..n {
                let r2 = (y[i] - mu_final[i]).powi(2) * hc1_scale;
                for a in 0..k_d {
                    for b in 0..=a {
                        meat[a * k_d + b] += r2 * d_tilde[a][i] * d_tilde[b][i];
                    }
                }
            }
            for a in 0..k_d {
                for b in 0..a {
                    meat[b * k_d + a] = meat[a * k_d + b];
                }
            }
        }
    }

    let mut tmp = vec![0.0; k_d * k_d];
    for a in 0..k_d {
        for c in 0..k_d {
            let mut s = 0.0;
            for b in 0..k_d {
                s += j_inv[a * k_d + b] * meat[b * k_d + c];
            }
            tmp[a * k_d + c] = s;
        }
    }
    let mut vcov = vec![0.0; k_d * k_d];
    for a in 0..k_d {
        for d in 0..=a {
            let mut s = 0.0;
            for c in 0..k_d {
                s += tmp[a * k_d + c] * j_inv[c * k_d + d];
            }
            vcov[a * k_d + d] = s;
            vcov[d * k_d + a] = s;
        }
    }

    let selected_y: Vec<usize> = (0..p).filter(|&j| sel_y_mask[j]).collect();
    let selected_d: Vec<Vec<usize>> = (0..k_d)
        .map(|k| (0..p).filter(|&j| sel_d_masks[k][j]).collect())
        .collect();
    let selected_union: Vec<usize> = (0..p)
        .filter(|&j| sel_y_mask[j] || sel_d_masks.iter().any(|m| m[j]))
        .collect();

    let exp_coef: Vec<f64> = alpha.iter().map(|&b| b.exp()).collect();
    let z_crit = 1.959_963_984_540_054;
    let mut se = Vec::with_capacity(k_d);
    let mut z_stat = Vec::with_capacity(k_d);
    let mut p_value = Vec::with_capacity(k_d);
    let mut ci_low = Vec::with_capacity(k_d);
    let mut ci_high = Vec::with_capacity(k_d);
    for k in 0..k_d {
        let s = vcov[k * k_d + k].max(0.0).sqrt();
        let z = if s > 1e-15 { alpha[k] / s } else { 0.0 };
        let pv = 2.0 * (1.0 - norm_cdf(z.abs()));
        se.push(s);
        z_stat.push(z);
        p_value.push(pv);
        ci_low.push(alpha[k] - z_crit * s);
        ci_high.push(alpha[k] + z_crit * s);
    }

    Ok(DsGlmResult {
        family,
        coef: alpha,
        exp_coef,
        se,
        z_stat,
        p_value,
        ci_low,
        ci_high,
        vcov,
        selected_y,
        selected_d,
        selected_union,
        log_likelihood: log_lik,
        n_obs: n,
        p_controls: p,
    })
}

struct GlmFit {
    beta: Vec<f64>,
    vcov: Vec<f64>,
    log_likelihood: f64,
}

#[allow(clippy::too_many_arguments)]
fn fit_unpenalized_glm(
    y: &[f64],
    x_cols: &[Vec<f64>],
    family: DsGlmFamily,
    intercept: bool,
    vce: VceType,
    clusters: Option<&[usize]>,
    max_iter: usize,
    tol: f64,
) -> Result<GlmFit> {
    let n = y.len();
    let offset = usize::from(intercept);
    let mut cols = Vec::with_capacity(offset + x_cols.len());
    if intercept {
        cols.push(vec![1.0; n]);
    }
    cols.extend(x_cols.iter().cloned());
    let k = cols.len();
    if k == 0 {
        return Ok(GlmFit {
            beta: Vec::new(),
            vcov: Vec::new(),
            log_likelihood: 0.0,
        });
    }

    let mut beta = vec![0.0; k];
    if intercept {
        let y_mean = (y.iter().sum::<f64>() / (n as f64)).clamp(1e-4, 1e6);
        beta[0] = match family {
            DsGlmFamily::Logit => {
                let p0 = y_mean.clamp(1e-4, 1.0 - 1e-4);
                (p0 / (1.0 - p0)).ln()
            }
            DsGlmFamily::Poisson => y_mean.max(1e-4).ln(),
        };
    }

    let mut mu = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut log_lik: f64;
    let mut info = vec![0.0; k * k];

    for _ in 0..max_iter {
        let mut grad = vec![0.0; k];
        info.fill(0.0);
        log_lik = 0.0;
        for i in 0..n {
            let mut eta = 0.0;
            for a in 0..k {
                eta += cols[a][i] * beta[a];
            }
            let (m, wi, ll) = match family {
                DsGlmFamily::Logit => {
                    let ec = eta.clamp(-30.0, 30.0);
                    let p_i = 1.0 / (1.0 + (-ec).exp());
                    (
                        p_i,
                        (p_i * (1.0 - p_i)).max(1e-10),
                        y[i] * ec - (1.0 + ec.exp()).ln(),
                    )
                }
                DsGlmFamily::Poisson => {
                    let ec = eta.clamp(-20.0, 20.0);
                    let lam = ec.exp();
                    (lam, lam.max(1e-10), y[i] * ec - lam)
                }
            };
            mu[i] = m;
            w[i] = wi;
            log_lik += ll;
            let resid = y[i] - m;
            for a in 0..k {
                let ca = cols[a][i];
                grad[a] += ca * resid;
                for b in 0..=a {
                    info[a * k + b] += wi * ca * cols[b][i];
                }
            }
        }
        for a in 0..k {
            for b in 0..a {
                info[b * k + a] = info[a * k + b];
            }
            info[a * k + a] += 1e-11;
        }
        let mut info_copy = info.clone();
        let mut step = grad;
        solve_linear_system(&mut info_copy, &mut step, k)?;

        // Backtracking line search to guarantee monotone log-likelihood ascent
        let mut step_size = 1.0;
        let mut accepted = false;
        for _ls in 0..20 {
            let cand: Vec<f64> = (0..k).map(|a| beta[a] + step_size * step[a]).collect();
            let cand_ll = eval_glm_ll(y, &cols, &cand, family);
            if cand_ll >= log_lik - 1e-10 {
                beta = cand;
                accepted = true;
                break;
            }
            step_size *= 0.5;
        }
        if !accepted {
            for a in 0..k {
                beta[a] += 0.1 * step[a];
            }
        }
        let max_step = step
            .iter()
            .fold(0.0f64, |acc, &v| acc.max((v * step_size).abs()));
        if max_step <= tol {
            break;
        }
    }

    // Recompute final mu, w, info, ll at converged beta
    info.fill(0.0);
    log_lik = 0.0;
    for i in 0..n {
        let mut eta = 0.0;
        for a in 0..k {
            eta += cols[a][i] * beta[a];
        }
        let (m, wi, ll) = match family {
            DsGlmFamily::Logit => {
                let ec = eta.clamp(-30.0, 30.0);
                let p_i = 1.0 / (1.0 + (-ec).exp());
                (
                    p_i,
                    (p_i * (1.0 - p_i)).max(1e-10),
                    y[i] * ec - (1.0 + ec.exp()).ln(),
                )
            }
            DsGlmFamily::Poisson => {
                let ec = eta.clamp(-20.0, 20.0);
                let lam = ec.exp();
                (lam, lam.max(1e-10), y[i] * ec - lam)
            }
        };
        mu[i] = m;
        w[i] = wi;
        log_lik += ll;
        for a in 0..k {
            let ca = cols[a][i];
            for b in 0..=a {
                info[a * k + b] += wi * ca * cols[b][i];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            info[b * k + a] = info[a * k + b];
        }
    }
    let bread = invert_matrix(&info, k).or_else(|_| {
        for a in 0..k {
            info[a * k + a] += 1e-8;
        }
        invert_matrix(&info, k)
    })?;

    let vcov = if vce == VceType::Homoskedastic {
        bread
    } else {
        let mut meat = vec![0.0; k * k];
        if vce.requires_clusters() {
            let cl = clusters.ok_or_else(|| {
                PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
            })?;
            let (mapped, g_cnt) = remap_ids(cl);
            let mut scores = vec![0.0; g_cnt * k];
            for i in 0..n {
                let g = mapped[i];
                let resid = y[i] - mu[i];
                for a in 0..k {
                    scores[g * k + a] += cols[a][i] * resid;
                }
            }
            let scale = ((g_cnt as f64) / ((g_cnt - 1).max(1) as f64))
                * (((n - 1) as f64) / (n.saturating_sub(k).max(1) as f64));
            for g in 0..g_cnt {
                for a in 0..k {
                    let sa = scale * scores[g * k + a];
                    for b in 0..=a {
                        meat[a * k + b] += sa * scores[g * k + b];
                    }
                }
            }
        } else {
            let hc1_scale = if vce == VceType::Hc1 {
                (n as f64) / (n.saturating_sub(k).max(1) as f64)
            } else {
                1.0
            };
            for i in 0..n {
                let r2 = (y[i] - mu[i]).powi(2) * hc1_scale;
                for a in 0..k {
                    for b in 0..=a {
                        meat[a * k + b] += r2 * cols[a][i] * cols[b][i];
                    }
                }
            }
        }
        for a in 0..k {
            for b in 0..a {
                meat[b * k + a] = meat[a * k + b];
            }
        }
        let mut tmp = vec![0.0; k * k];
        for a in 0..k {
            for c in 0..k {
                let mut s = 0.0;
                for b in 0..k {
                    s += bread[a * k + b] * meat[b * k + c];
                }
                tmp[a * k + c] = s;
            }
        }
        let mut vc = vec![0.0; k * k];
        for a in 0..k {
            for d in 0..=a {
                let mut s = 0.0;
                for c in 0..k {
                    s += tmp[a * k + c] * bread[c * k + d];
                }
                vc[a * k + d] = s;
                vc[d * k + a] = s;
            }
        }
        vc
    };

    Ok(GlmFit {
        beta,
        vcov,
        log_likelihood: log_lik,
    })
}

fn eval_glm_ll(y: &[f64], cols: &[Vec<f64>], beta: &[f64], family: DsGlmFamily) -> f64 {
    let n = y.len();
    let k = cols.len();
    let mut ll = 0.0;
    for i in 0..n {
        let mut eta = 0.0;
        for a in 0..k {
            eta += cols[a][i] * beta[a];
        }
        match family {
            DsGlmFamily::Logit => {
                let ec = eta.clamp(-30.0, 30.0);
                ll += y[i] * ec - (1.0 + ec.exp()).ln();
            }
            DsGlmFamily::Poisson => {
                let ec = eta.clamp(-20.0, 20.0);
                ll += y[i] * ec - ec.exp();
            }
        }
    }
    ll
}

type L1PluginGlmOut = (Vec<usize>, Vec<f64>, f64, Vec<f64>, Vec<f64>);

/// Fits L1-penalized GLM (unpenalized intercept + `unpen_cols`, penalized `x_cols`)
/// using proximal-Newton / IRLS coordinate descent with iterative BCH plugin penalty.
fn fit_l1_plugin_glm(
    y: &[f64],
    unpen_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    family: DsGlmFamily,
    clusters: Option<&[usize]>,
    config: &DsGlmConfig,
) -> Result<L1PluginGlmOut> {
    let n = y.len();
    let k_u = unpen_cols.len();
    let p = x_cols.len();

    // Standardize X columns for penalized solver
    let mut x_means = vec![0.0; p];
    let mut x_scales = vec![1.0; p];
    let mut x_std = Vec::with_capacity(p);
    for (j, col) in x_cols.iter().enumerate() {
        let (xm, sd) = weighted_mean_sd(col, None);
        let sc = if sd > 1e-13 { sd } else { 1.0 };
        x_means[j] = xm;
        x_scales[j] = sc;
        let inv_s = 1.0 / sc;
        x_std.push(col.iter().map(|&v| (v - xm) * inv_s).collect());
    }

    // Initialize with unpenalized GLM on [1, unpen_cols]
    let init_fit = fit_unpenalized_glm(
        y,
        unpen_cols,
        family,
        config.intercept,
        VceType::Homoskedastic,
        None,
        50,
        1e-8,
    )?;
    let offset = usize::from(config.intercept);
    let mut b0 = if config.intercept {
        init_fit.beta[0]
    } else {
        0.0
    };
    let mut alpha = init_fit.beta[offset..].to_vec();
    let mut gamma_std = vec![0.0; p];

    if p == 0 {
        let mu = compute_mu(n, b0, unpen_cols, &alpha, &x_std, &gamma_std, family);
        return Ok((Vec::new(), mu, b0, alpha, Vec::new()));
    }

    let gamma_sig = config
        .rlasso
        .gamma
        .unwrap_or_else(|| (0.1 / ((n.max(4) as f64).ln())).clamp(1e-4, 0.2));
    let tail = (1.0 - gamma_sig / (2.0 * (p as f64))).clamp(0.5 + 1e-12, 1.0 - 1e-15);
    let crit = crate::linalg::norm_ppf(tail)?;
    let lambda_cd = (config.rlasso.c / (n as f64).sqrt()) * crit;

    let mapped_cl: Option<(Vec<usize>, usize)> = clusters
        .filter(|_| config.rlasso.score_mode == RlassoScoreMode::Cluster)
        .map(remap_ids);

    // Outer proximal-Newton + BCH loading updates
    let mut mu = compute_mu(n, b0, unpen_cols, &alpha, &x_std, &gamma_std, family);
    let inv_n = 1.0 / (n as f64);

    for _outer in 0..20 {
        // Compute BCH score loadings from current GLM score residuals r_i = y_i - mu_i
        let mut loadings = vec![1.0; p];
        if let Some((ref cl_ids, g_cnt)) = mapped_cl {
            let mut g_sums = vec![0.0; g_cnt];
            for j in 0..p {
                g_sums.fill(0.0);
                for i in 0..n {
                    g_sums[cl_ids[i]] += x_std[j][i] * (y[i] - mu[i]);
                }
                let ss: f64 = g_sums.iter().map(|&v| v * v).sum();
                loadings[j] = (ss * inv_n).sqrt().max(1e-8);
            }
        } else {
            for j in 0..p {
                let mut ss = 0.0;
                for i in 0..n {
                    let s = x_std[j][i] * (y[i] - mu[i]);
                    ss += s * s;
                }
                loadings[j] = (ss * inv_n).sqrt().max(1e-8);
            }
        }

        // Quadratic IRLS subproblem around current (b0, alpha, gamma_std)
        let mut w_vec = vec![0.0; n];
        let mut resid_w = vec![0.0; n]; // (y_i - mu_i) / w_i, so w_i * resid_w[i] = y_i - mu_i
        for i in 0..n {
            let wi = match family {
                DsGlmFamily::Logit => (mu[i] * (1.0 - mu[i])).max(1e-6),
                DsGlmFamily::Poisson => mu[i].max(1e-6),
            };
            w_vec[i] = wi;
            resid_w[i] = (y[i] - mu[i]) / wi;
        }

        let mut d_b0 = 0.0;
        let mut d_alpha = vec![0.0; k_u];
        let mut d_gamma = vec![0.0; p];
        let w_sum_n = inv_n;

        // Coordinate descent on delta = (d_b0, d_alpha, d_gamma) minimizing quadratic approximation
        // (1/(2n)) sum_i w_i (resid_w_i - delta_eta_i)^2 + lambda_cd sum_j loading_j |gamma_j + d_gamma_j|
        let mut r_quad = resid_w;
        for _cd_pass in 0..100 {
            let mut max_chg = 0.0f64;
            if config.intercept {
                let num: f64 = (0..n).map(|i| w_vec[i] * r_quad[i]).sum();
                let den: f64 = w_vec.iter().sum();
                let step = if den > 1e-12 { num / den } else { 0.0 };
                if step != 0.0 {
                    d_b0 += step;
                    for ri in &mut r_quad {
                        *ri -= step;
                    }
                    max_chg = max_chg.max(step.abs());
                }
            }
            for k in 0..k_u {
                let uk = &unpen_cols[k];
                let mut num = 0.0;
                let mut den = 0.0;
                for i in 0..n {
                    let wu = w_vec[i] * uk[i];
                    num += wu * r_quad[i];
                    den += wu * uk[i];
                }
                let step = if den > 1e-12 { num / den } else { 0.0 };
                if step != 0.0 {
                    d_alpha[k] += step;
                    for i in 0..n {
                        r_quad[i] -= step * uk[i];
                    }
                    max_chg = max_chg.max(step.abs());
                }
            }
            for j in 0..p {
                let xj = &x_std[j];
                let mut g_corr = 0.0;
                let mut hess_j = 0.0;
                for i in 0..n {
                    let wx = w_vec[i] * xj[i];
                    g_corr += wx * r_quad[i];
                    hess_j += wx * xj[i];
                }
                let hj = hess_j * w_sum_n;
                if hj <= 1e-13 {
                    continue;
                }
                let cur_g = gamma_std[j] + d_gamma[j];
                let z = (g_corr * w_sum_n) + hj * cur_g;
                let thresh = lambda_cd * loadings[j];
                let next_g = if z > thresh {
                    (z - thresh) / hj
                } else if z < -thresh {
                    (z + thresh) / hj
                } else {
                    0.0
                };
                let step = next_g - cur_g;
                if step != 0.0 {
                    d_gamma[j] += step;
                    for i in 0..n {
                        r_quad[i] -= step * xj[i];
                    }
                    max_chg = max_chg.max(step.abs());
                }
            }
            if max_chg <= 1e-7 {
                break;
            }
        }

        // Backtracking line search on penalized negative log-likelihood
        let cur_obj = eval_pen_glm_obj(
            y, unpen_cols, &x_std, b0, &alpha, &gamma_std, lambda_cd, &loadings, family,
        );
        let mut step_sz = 1.0;
        let mut moved = false;
        for _ls in 0..15 {
            let nb0 = b0 + step_sz * d_b0;
            let na: Vec<f64> = (0..k_u).map(|k| alpha[k] + step_sz * d_alpha[k]).collect();
            let ng: Vec<f64> = (0..p)
                .map(|j| gamma_std[j] + step_sz * d_gamma[j])
                .collect();
            let nobj = eval_pen_glm_obj(
                y, unpen_cols, &x_std, nb0, &na, &ng, lambda_cd, &loadings, family,
            );
            if nobj <= cur_obj + 1e-10 {
                b0 = nb0;
                alpha = na;
                gamma_std = ng;
                moved = true;
                break;
            }
            step_sz *= 0.5;
        }
        mu = compute_mu(n, b0, unpen_cols, &alpha, &x_std, &gamma_std, family);
        let max_d = d_b0
            .abs()
            .max(d_alpha.iter().fold(0.0f64, |a, &v| a.max(v.abs())))
            .max(d_gamma.iter().fold(0.0f64, |a, &v| a.max(v.abs())))
            * step_sz;
        if !moved || max_d <= config.tol {
            break;
        }
    }

    let mut selected_y = Vec::new();
    let mut gamma_orig = vec![0.0; p];
    let mut b0_orig = b0;
    for j in 0..p {
        if gamma_std[j] != 0.0 {
            selected_y.push(j);
            let go = gamma_std[j] / x_scales[j];
            gamma_orig[j] = go;
            if config.intercept {
                b0_orig -= x_means[j] * go;
            }
        }
    }
    Ok((selected_y, mu, b0_orig, alpha, gamma_orig))
}

fn compute_mu(
    n: usize,
    b0: f64,
    unpen_cols: &[Vec<f64>],
    alpha: &[f64],
    x_std: &[Vec<f64>],
    gamma_std: &[f64],
    family: DsGlmFamily,
) -> Vec<f64> {
    let mut mu = Vec::with_capacity(n);
    for i in 0..n {
        let mut eta = b0;
        for (k, col) in unpen_cols.iter().enumerate() {
            eta += alpha[k] * col[i];
        }
        for (j, col) in x_std.iter().enumerate() {
            if gamma_std[j] != 0.0 {
                eta += gamma_std[j] * col[i];
            }
        }
        let m = match family {
            DsGlmFamily::Logit => {
                let ec = eta.clamp(-30.0, 30.0);
                1.0 / (1.0 + (-ec).exp())
            }
            DsGlmFamily::Poisson => eta.clamp(-20.0, 20.0).exp(),
        };
        mu.push(m);
    }
    mu
}

#[allow(clippy::too_many_arguments)]
fn eval_pen_glm_obj(
    y: &[f64],
    unpen_cols: &[Vec<f64>],
    x_std: &[Vec<f64>],
    b0: f64,
    alpha: &[f64],
    gamma_std: &[f64],
    lambda_cd: f64,
    loadings: &[f64],
    family: DsGlmFamily,
) -> f64 {
    let n = y.len();
    let mut nll = 0.0;
    for i in 0..n {
        let mut eta = b0;
        for (k, col) in unpen_cols.iter().enumerate() {
            eta += alpha[k] * col[i];
        }
        for (j, col) in x_std.iter().enumerate() {
            if gamma_std[j] != 0.0 {
                eta += gamma_std[j] * col[i];
            }
        }
        match family {
            DsGlmFamily::Logit => {
                let ec = eta.clamp(-30.0, 30.0);
                nll += (1.0 + ec.exp()).ln() - y[i] * ec;
            }
            DsGlmFamily::Poisson => {
                let ec = eta.clamp(-20.0, 20.0);
                nll += ec.exp() - y[i] * ec;
            }
        }
    }
    let mut pen = 0.0;
    for (j, &g) in gamma_std.iter().enumerate() {
        pen += loadings[j] * g.abs();
    }
    nll / (n as f64) + lambda_cd * pen
}
