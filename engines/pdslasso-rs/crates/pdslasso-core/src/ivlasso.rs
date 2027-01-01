//! High-dimensional Instrumental Variables inference (`ivlasso`, `poivregress`, `xpoivregress`):
//! Belloni-Chen-Chernozhukov-Hansen (2012) sparse optimal-instrument selection,
//! partialling-out and cross-fitted IV, first-stage diagnostics, CHS (2015) sup-score
//! weak-IV test, and Anderson-Rubin (AR) weak-IV-robust test/CI.

use crate::error::{PdslassoError, Result};
use crate::lasso::PreparedX;
use crate::linalg::{
    absorb_hdfe, chi2_sf, dot, invert_matrix, norm2_sq, norm_cdf, ols_fit, partial_out_controls,
    remap_ids, solve_linear_system, t_two_sided_pvalue, validate_clusters, validate_xy, SplitMix64,
    VceType,
};
use crate::rlasso::{fit_rlasso, fit_rlasso_with_prepared_x, RlassoConfig, RlassoScoreMode};

/// Estimation method for high-dimensional IV regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IvLassoMethod {
    /// Post-double-selection + optimal-instrument 2SLS (`ivlasso`).
    #[default]
    PostDoubleSelection,
    /// Partialling-out IV (`poivregress`): residualize `Y`, `D`, `Z` against `X` via `rlasso`.
    PartiallingOut,
    /// K-fold Cross-Fitted Partialling-Out IV (`xpoivregress`).
    CrossFitPartiallingOut,
}

/// Configuration for `ivlasso` / `poivregress` / `xpoivregress`.
#[derive(Debug, Clone)]
pub struct IvLassoConfig {
    /// Estimation strategy.
    pub method: IvLassoMethod,
    /// Rigorous plugin Lasso configuration.
    pub rlasso: RlassoConfig,
    /// Variance-covariance estimator (`Homoskedastic`, `Hc0`, `Hc1`, `Cluster`).
    pub vce: VceType,
    /// Number of cross-fitting folds (for `CrossFitPartiallingOut`).
    pub n_folds: usize,
    /// Whether to include an intercept.
    pub intercept: bool,
    /// Whether to compute CHS (2015) sup-score weak-IV test at `H_0: alpha = 0` with Gaussian bootstrap.
    pub compute_chs_sup_score: bool,
    /// Number of bootstrap draws for CHS sup-score test.
    pub chs_bootstrap_reps: usize,
    /// PRNG seed for cross-fitting & CHS bootstrap.
    pub seed: u64,
    /// Optional worker thread count for cross-fitting.
    pub threads: Option<usize>,
}

impl Default for IvLassoConfig {
    fn default() -> Self {
        Self {
            method: IvLassoMethod::PostDoubleSelection,
            rlasso: RlassoConfig::default(),
            vce: VceType::Hc1,
            n_folds: 5,
            intercept: true,
            compute_chs_sup_score: true,
            chs_bootstrap_reps: 500,
            seed: 42,
            threads: None,
        }
    }
}

/// Weak-IV robust CHS sup-score & Anderson-Rubin diagnostics.
#[derive(Debug, Clone)]
pub struct WeakIvDiagnostics {
    /// CHS (2015) sup-score statistic `max_m |S_m|` testing `H_0: alpha = 0`.
    pub chs_sup_score: f64,
    /// Asymptotic Bonferroni bound p-value `min(1, 2 * p_z * (1 - Phi(S_sup)))`.
    pub chs_asymptotic_pvalue: f64,
    /// CCK Gaussian multiplier bootstrap p-value for `chs_sup_score`.
    pub chs_bootstrap_pvalue: f64,
    /// Anderson-Rubin statistic testing `H_0: alpha = 0` using the optimal instrument(s).
    pub ar_chi2: f64,
    /// Anderson-Rubin p-value (`df = K_d`).
    pub ar_pvalue: f64,
    /// Anderson-Rubin 95% CI `(low, high)` for single treatment (`None` if `K_d != 1` or unbounded).
    pub ar_ci_95: Option<(f64, f64)>,
    /// Whether the 95% AR confidence set is unbounded (entire real line or union of rays).
    pub ar_ci_unbounded: bool,
}

/// Output from `ivlasso` / `poivregress` / `xpoivregress`.
#[derive(Debug, Clone)]
pub struct IvLassoResult {
    /// Estimated causal coefficients on endogenous treatments `D` (length `K_d`).
    pub coef: Vec<f64>,
    /// Standard errors (length `K_d`).
    pub se: Vec<f64>,
    /// t / z statistics.
    pub t_stat: Vec<f64>,
    /// Two-sided p-values.
    pub p_value: Vec<f64>,
    /// 95% Wald confidence interval lower bounds.
    pub ci_low: Vec<f64>,
    /// 95% Wald confidence interval upper bounds.
    pub ci_high: Vec<f64>,
    /// Full `K_d x K_d` treatment covariance matrix (row-major).
    pub vcov: Vec<f64>,
    /// Joint Wald chi-squared statistic (`H_0: alpha = 0`).
    pub wald_chi2: f64,
    /// Joint Wald p-value.
    pub wald_pvalue: f64,
    /// First-stage effective F-statistic(s) of excluded optimal instruments for each treatment.
    pub first_stage_f: Vec<f64>,
    /// Control indices selected in `Y ~ X`.
    pub selected_y_x: Vec<usize>,
    /// Control indices selected in each `D_k ~ X`.
    pub selected_d_x: Vec<Vec<usize>>,
    /// Instrument indices selected in each optimal-instrument equation `D_tilde_k ~ Z_tilde`.
    pub selected_z_for_d: Vec<Vec<usize>>,
    /// Weak-IV robust CHS sup-score & Anderson-Rubin diagnostics.
    pub weak_iv: WeakIvDiagnostics,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of high-dimensional controls `p_x`.
    pub p_controls: usize,
    /// Number of candidate excluded instruments `p_z`.
    pub p_instruments: usize,
}

/// Fits `ivlasso` / `poivregress` / `xpoivregress` with high-dimensional controls `x_cols`
/// and high-dimensional instruments `z_cols` for one or more endogenous treatments `d_cols`.
#[allow(clippy::too_many_arguments)]
pub fn fit_iv_lasso(
    y: &[f64],
    d_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    controls: Option<&[Vec<f64>]>,
    fe_ids: Option<&[Vec<usize>]>,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &IvLassoConfig,
) -> Result<IvLassoResult> {
    let n = y.len();
    if d_cols.is_empty() {
        return Err(PdslassoError::InvalidInput(
            "d_cols must contain at least one endogenous treatment".to_string(),
        ));
    }
    if z_cols.len() < d_cols.len() {
        return Err(PdslassoError::InvalidInput(format!(
            "number of candidate instruments ({}) must be >= number of endogenous treatments ({})",
            z_cols.len(),
            d_cols.len()
        )));
    }
    let _ = validate_xy(y, d_cols)?;
    let (_, p_z) = validate_xy(y, z_cols)?;
    let (_, p_x) = validate_xy(y, x_cols)?;
    let k_d = d_cols.len();

    if config.vce.requires_clusters() || config.rlasso.score_mode == RlassoScoreMode::Cluster {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
        })?;
        let _ = validate_clusters(cl, n)?;
    }

    // Absorb HDFE and always-included unpenalized controls from Y, D, Z, X
    let mut y_w = y.to_vec();
    let mut d_w = d_cols.to_vec();
    let mut z_w = z_cols.to_vec();
    let mut x_w = x_cols.to_vec();
    let mut eff_intercept = config.intercept;

    if let Some(fes) = fe_ids {
        if !fes.is_empty() {
            let mut all = Vec::with_capacity(1 + k_d + p_z + p_x);
            all.push(y_w);
            all.extend(d_w);
            all.extend(z_w);
            all.extend(x_w);
            let _ = absorb_hdfe(fes, &mut all, weights, 1e-10, 5000)?;
            y_w = all.remove(0);
            d_w = all.drain(0..k_d).collect();
            z_w = all.drain(0..p_z).collect();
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
            let mut all = Vec::with_capacity(1 + k_d + p_z + p_x);
            all.push(y_w);
            all.extend(d_w);
            all.extend(z_w);
            all.extend(x_w);
            partial_out_controls(&c_w, &mut all, weights, eff_intercept)?;
            y_w = all.remove(0);
            d_w = all.drain(0..k_d).collect();
            z_w = all.drain(0..p_z).collect();
            x_w = all;
            eff_intercept = false;
        }
    }

    let mut rlasso_cfg = config.rlasso.clone();
    rlasso_cfg.intercept = eff_intercept;
    if config.vce.requires_clusters() && rlasso_cfg.score_mode != RlassoScoreMode::Cluster {
        rlasso_cfg.score_mode = RlassoScoreMode::Cluster;
    }

    // Build orthogonalized (y_tilde, d_tilde, z_opt) and selection sets
    let (
        y_tilde,
        d_tilde,
        z_opt,
        z_tilde_all,
        selected_y_x,
        selected_d_x,
        selected_z_for_d,
        pds_union_x,
    ) = match config.method {
        IvLassoMethod::PostDoubleSelection | IvLassoMethod::PartiallingOut => {
            let gamma = match rlasso_cfg.gamma {
                Some(g) => g,
                None => (0.1 / ((n.max(4) as f64).ln())).clamp(1e-4, 0.2),
            };
            let px_opt = if p_x > 0 {
                Some(PreparedX::build(
                    &x_w,
                    n,
                    weights,
                    eff_intercept,
                    rlasso_cfg.standardize,
                    config.threads,
                )?)
            } else {
                None
            };

            // 1. Residualize Y on X
            let (sel_y, y_res) = if let Some(ref px) = px_opt {
                let ry = fit_rlasso_with_prepared_x(
                    px,
                    &x_w,
                    &y_w,
                    weights,
                    clusters,
                    &rlasso_cfg,
                    eff_intercept,
                    gamma,
                    config.threads,
                )?;
                (ry.active_set, ry.post_residuals)
            } else {
                let oy = ols_fit(&[], &y_w, weights, eff_intercept, false)?;
                (Vec::new(), oy.residuals)
            };

            // 2. Residualize each Z_m on X (parallelized across instruments sharing PreparedX)
            let mut z_res = Vec::with_capacity(p_z);
            let mut x_union_mask = vec![false; p_x];
            for &j in &sel_y {
                x_union_mask[j] = true;
            }
            if let Some(ref px) = px_opt {
                let n_threads = config
                    .threads
                    .unwrap_or_else(|| {
                        std::thread::available_parallelism()
                            .map(|v| v.get())
                            .unwrap_or(1)
                    })
                    .max(1)
                    .min(p_z);
                if n_threads == 1 {
                    for zm in &z_w {
                        let rz = fit_rlasso_with_prepared_x(
                            px,
                            &x_w,
                            zm,
                            weights,
                            clusters,
                            &rlasso_cfg,
                            eff_intercept,
                            gamma,
                            Some(1),
                        )?;
                        for &j in &rz.active_set {
                            x_union_mask[j] = true;
                        }
                        z_res.push(rz.post_residuals);
                    }
                } else {
                    type ZSlot = Option<Result<(Vec<usize>, Vec<f64>)>>;
                    let mut slots: Vec<ZSlot> = (0..p_z).map(|_| None).collect();
                    let x_ref = &x_w;
                    let z_ref = &z_w;
                    let cfg_ref = &rlasso_cfg;
                    std::thread::scope(|scope| {
                        let chunk = p_z.div_ceil(n_threads);
                        let mut handles = Vec::new();
                        let mut offset = 0usize;
                        for slice in slots.chunks_mut(chunk) {
                            let start = offset;
                            offset += slice.len();
                            handles.push(scope.spawn(move || {
                                for (local, s) in slice.iter_mut().enumerate() {
                                    let zm = &z_ref[start + local];
                                    *s = Some(
                                        fit_rlasso_with_prepared_x(
                                            px,
                                            x_ref,
                                            zm,
                                            weights,
                                            clusters,
                                            cfg_ref,
                                            eff_intercept,
                                            gamma,
                                            Some(1),
                                        )
                                        .map(|rz| (rz.active_set, rz.post_residuals)),
                                    );
                                }
                            }));
                        }
                        for h in handles {
                            let _ = h.join();
                        }
                    });
                    for slot in slots {
                        let (act, res) = slot.ok_or_else(|| {
                            PdslassoError::InvalidInput("ivlasso Z~X thread failed".to_string())
                        })??;
                        for j in act {
                            x_union_mask[j] = true;
                        }
                        z_res.push(res);
                    }
                }
            } else {
                for zm in &z_w {
                    let oz = ols_fit(&[], zm, weights, eff_intercept, false)?;
                    z_res.push(oz.residuals);
                }
            }

            // 3. Optimal instrument selection: D_k on X (reusing PreparedX), then D_res_k ~ Z_res
            let mut d_res = Vec::with_capacity(k_d);
            let mut sel_d_x = Vec::with_capacity(k_d);
            let mut sel_z_d = Vec::with_capacity(k_d);
            let mut z_opt_cols = Vec::with_capacity(k_d);

            for dk in &d_w {
                let (sdx, d_after_x) = if let Some(ref px) = px_opt {
                    let rd = fit_rlasso_with_prepared_x(
                        px,
                        &x_w,
                        dk,
                        weights,
                        clusters,
                        &rlasso_cfg,
                        eff_intercept,
                        gamma,
                        config.threads,
                    )?;
                    for &j in &rd.active_set {
                        x_union_mask[j] = true;
                    }
                    (rd.active_set, rd.post_residuals)
                } else {
                    let od = ols_fit(&[], dk, weights, eff_intercept, false)?;
                    (Vec::new(), od.residuals)
                };

                // Select optimal instruments from Z_res for d_after_x
                let mut r_iv_cfg = rlasso_cfg.clone();
                r_iv_cfg.intercept = false;
                let rz_d =
                    fit_rlasso(&z_res, &d_after_x, None, None, weights, clusters, &r_iv_cfg)?;
                let chosen_z = if rz_d.active_set.is_empty() {
                    // Weak-IV fallback: select single highest-correlation instrument so 2SLS matrix stays formed
                    let best_z = best_correlated_col(&z_res, &d_after_x).unwrap_or(0);
                    vec![best_z]
                } else {
                    rz_d.active_set.clone()
                };

                // Optimal instrument prediction z_opt_k = Z_res[chosen_z] * post_coef
                let sub_z: Vec<Vec<f64>> = chosen_z.iter().map(|&m| z_res[m].clone()).collect();
                let fs_ols = ols_fit(&sub_z, &d_after_x, weights, false, false)?;
                let z_hat = fs_ols.fitted;

                d_res.push(d_after_x);
                sel_d_x.push(sdx);
                sel_z_d.push(chosen_z);
                z_opt_cols.push(z_hat);
            }

            let union_x: Vec<usize> = (0..p_x).filter(|&j| x_union_mask[j]).collect();
            (
                y_res, d_res, z_opt_cols, z_res, sel_y, sel_d_x, sel_z_d, union_x,
            )
        }
        IvLassoMethod::CrossFitPartiallingOut => {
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

            type IvFoldOut = (
                Vec<usize>,
                Vec<f64>,
                Vec<Vec<f64>>,
                Vec<Vec<f64>>,
                Vec<Vec<f64>>,
                Vec<usize>,
                Vec<Vec<usize>>,
                Vec<Vec<usize>>,
            );
            let run_fold = |f: usize| -> Result<IvFoldOut> {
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
                let x_tr: Vec<Vec<f64>> = (0..p_x)
                    .map(|j| tr_idx.iter().map(|&i| x_w[j][i]).collect())
                    .collect();
                let z_tr: Vec<Vec<f64>> = (0..p_z)
                    .map(|m| tr_idx.iter().map(|&i| z_w[m][i]).collect())
                    .collect();
                let w_tr: Option<Vec<f64>> =
                    weights.map(|w| tr_idx.iter().map(|&i| w[i]).collect());
                let cl_tr: Option<Vec<usize>> =
                    clusters.map(|c| tr_idx.iter().map(|&i| c[i]).collect());

                // Y ~ X
                let (sel_y, y_va) = if p_x > 0 {
                    let ry = fit_rlasso(
                        &x_tr,
                        &y_tr,
                        None,
                        None,
                        w_tr.as_deref(),
                        cl_tr.as_deref(),
                        &rlasso_cfg,
                    )?;
                    let va: Vec<f64> = va_idx
                        .iter()
                        .map(|&i| {
                            let mut pred = ry.post_intercept;
                            for &j in &ry.active_set {
                                pred += ry.post_coef[j] * x_w[j][i];
                            }
                            y_w[i] - pred
                        })
                        .collect();
                    (ry.active_set, va)
                } else {
                    let oy = ols_fit(&[], &y_tr, w_tr.as_deref(), eff_intercept, false)?;
                    let va: Vec<f64> = va_idx.iter().map(|&i| y_w[i] - oy.intercept).collect();
                    (Vec::new(), va)
                };

                // Z ~ X
                let mut z_res_tr = Vec::with_capacity(p_z);
                let mut z_res_va = Vec::with_capacity(p_z);
                for (m, zm) in z_w.iter().enumerate() {
                    if p_x > 0 {
                        let rz = fit_rlasso(
                            &x_tr,
                            &z_tr[m],
                            None,
                            None,
                            w_tr.as_deref(),
                            cl_tr.as_deref(),
                            &rlasso_cfg,
                        )?;
                        let va: Vec<f64> = va_idx
                            .iter()
                            .map(|&i| {
                                let mut pred = rz.post_intercept;
                                for &j in &rz.active_set {
                                    pred += rz.post_coef[j] * x_w[j][i];
                                }
                                zm[i] - pred
                            })
                            .collect();
                        z_res_tr.push(rz.post_residuals);
                        z_res_va.push(va);
                    } else {
                        let oz = ols_fit(&[], &z_tr[m], w_tr.as_deref(), eff_intercept, false)?;
                        let va: Vec<f64> = va_idx.iter().map(|&i| zm[i] - oz.intercept).collect();
                        z_res_tr.push(oz.residuals);
                        z_res_va.push(va);
                    }
                }

                // D ~ X and optimal instrument D_res ~ Z_res
                let mut d_va_all = Vec::with_capacity(k_d);
                let mut z_opt_va_all = Vec::with_capacity(k_d);
                let mut sel_d_f = Vec::with_capacity(k_d);
                let mut sel_z_f = Vec::with_capacity(k_d);

                let mut r_iv_cfg = rlasso_cfg.clone();
                r_iv_cfg.intercept = false;

                for dk in &d_w {
                    let d_tr: Vec<f64> = tr_idx.iter().map(|&i| dk[i]).collect();
                    let (sdx, d_res_tr, d_res_va) = if p_x > 0 {
                        let rd = fit_rlasso(
                            &x_tr,
                            &d_tr,
                            None,
                            None,
                            w_tr.as_deref(),
                            cl_tr.as_deref(),
                            &rlasso_cfg,
                        )?;
                        let va: Vec<f64> = va_idx
                            .iter()
                            .map(|&i| {
                                let mut pred = rd.post_intercept;
                                for &j in &rd.active_set {
                                    pred += rd.post_coef[j] * x_w[j][i];
                                }
                                dk[i] - pred
                            })
                            .collect();
                        (rd.active_set, rd.post_residuals, va)
                    } else {
                        let od = ols_fit(&[], &d_tr, w_tr.as_deref(), eff_intercept, false)?;
                        let va: Vec<f64> = va_idx.iter().map(|&i| dk[i] - od.intercept).collect();
                        (Vec::new(), od.residuals, va)
                    };

                    let rzd = fit_rlasso(
                        &z_res_tr,
                        &d_res_tr,
                        None,
                        None,
                        w_tr.as_deref(),
                        cl_tr.as_deref(),
                        &r_iv_cfg,
                    )?;
                    let chosen_z = if rzd.active_set.is_empty() {
                        vec![best_correlated_col(&z_res_tr, &d_res_tr).unwrap_or(0)]
                    } else {
                        rzd.active_set.clone()
                    };
                    let sub_z_tr: Vec<Vec<f64>> =
                        chosen_z.iter().map(|&m| z_res_tr[m].clone()).collect();
                    let fs_ols = ols_fit(&sub_z_tr, &d_res_tr, w_tr.as_deref(), false, false)?;
                    let z_hat_va: Vec<f64> = (0..va_idx.len())
                        .map(|pos| {
                            let mut s = 0.0;
                            for (c_idx, &m) in chosen_z.iter().enumerate() {
                                s += fs_ols.coef[c_idx] * z_res_va[m][pos];
                            }
                            s
                        })
                        .collect();
                    d_va_all.push(d_res_va);
                    z_opt_va_all.push(z_hat_va);
                    sel_d_f.push(sdx);
                    sel_z_f.push(chosen_z);
                }

                Ok((
                    va_idx,
                    y_va,
                    d_va_all,
                    z_opt_va_all,
                    z_res_va,
                    sel_y,
                    sel_d_f,
                    sel_z_f,
                ))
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
                        PdslassoError::InvalidInput("xpoivregress thread failed".to_string())
                    })??;
                    fold_outputs.push(res);
                }
            }

            let mut y_tilde = vec![0.0; n];
            let mut d_tilde = vec![vec![0.0; n]; k_d];
            let mut z_opt = vec![vec![0.0; n]; k_d];
            let mut z_tilde_all = vec![vec![0.0; n]; p_z];
            let mut sy_mask = vec![false; p_x];
            let mut sdx_masks = vec![vec![false; p_x]; k_d];
            let mut szd_masks = vec![vec![false; p_z]; k_d];

            for (va_idx, yv, dv, zov, zv, sy, sdx, szd) in fold_outputs {
                for (pos, &i) in va_idx.iter().enumerate() {
                    y_tilde[i] = yv[pos];
                    for k in 0..k_d {
                        d_tilde[k][i] = dv[k][pos];
                        z_opt[k][i] = zov[k][pos];
                    }
                    for m in 0..p_z {
                        z_tilde_all[m][i] = zv[m][pos];
                    }
                }
                for j in sy {
                    sy_mask[j] = true;
                }
                for k in 0..k_d {
                    for &j in &sdx[k] {
                        sdx_masks[k][j] = true;
                    }
                    for &m in &szd[k] {
                        szd_masks[k][m] = true;
                    }
                }
            }
            let sel_y: Vec<usize> = (0..p_x).filter(|&j| sy_mask[j]).collect();
            let sel_dx: Vec<Vec<usize>> = (0..k_d)
                .map(|k| (0..p_x).filter(|&j| sdx_masks[k][j]).collect())
                .collect();
            let sel_zd: Vec<Vec<usize>> = (0..k_d)
                .map(|k| (0..p_z).filter(|&m| szd_masks[k][m]).collect())
                .collect();
            (
                y_tilde,
                d_tilde,
                z_opt,
                z_tilde_all,
                sel_y,
                sel_dx,
                sel_zd,
                Vec::new(),
            )
        }
    };

    // Final IV estimation & inference
    let (coef, vcov, first_stage_f, df_resid) =
        if config.method == IvLassoMethod::PostDoubleSelection {
            // Post-Double-Selection 2SLS: Y ~ D + X_union instrumented by Z_opt + X_union
            let k_x_sel = pds_union_x.len();
            let k_tot = k_d + k_x_sel;

            // Regressors: [D_1..D_{K_d}, X_{union}]
            let mut endog_and_exog = d_w.clone();
            for &j in &pds_union_x {
                endog_and_exog.push(x_w[j].clone());
            }
            // Instruments: [Z_opt_1..Z_opt_{K_d}, X_{union}]
            let mut inst_and_exog = z_opt.clone();
            for &j in &pds_union_x {
                inst_and_exog.push(x_w[j].clone());
            }

            let iv = exact_iv_2sls(
                &y_w,
                &endog_and_exog,
                &inst_and_exog,
                weights,
                eff_intercept,
                config.vce,
                clusters,
            )?;
            let offset = usize::from(eff_intercept);
            let mut vc_d = vec![0.0; k_d * k_d];
            for a in 0..k_d {
                for b in 0..k_d {
                    vc_d[a * k_d + b] = iv.vcov[(offset + a) * iv.k_full + (offset + b)];
                }
            }
            let fs_f = compute_first_stage_f(&d_tilde, &z_opt, weights, config.vce, clusters)?;
            let df_r = n.saturating_sub(k_tot + offset).max(1);
            (iv.beta[offset..offset + k_d].to_vec(), vc_d, fs_f, df_r)
        } else {
            // Partialling-Out / Cross-Fitted Partialling-Out IV: Y_tilde ~ D_tilde with instruments Z_opt
            let iv = exact_iv_2sls(
                &y_tilde, &d_tilde, &z_opt, weights, false, config.vce, clusters,
            )?;
            let fs_f = compute_first_stage_f(&d_tilde, &z_opt, weights, config.vce, clusters)?;
            let df_r = n.saturating_sub(k_d).max(1);
            (iv.beta, iv.vcov, fs_f, df_r)
        };

    // Inference vectors
    let z_crit = 1.959_963_984_540_054;
    let mut se = Vec::with_capacity(k_d);
    let mut t_stat = Vec::with_capacity(k_d);
    let mut p_value = Vec::with_capacity(k_d);
    let mut ci_low = Vec::with_capacity(k_d);
    let mut ci_high = Vec::with_capacity(k_d);
    for k in 0..k_d {
        let s = vcov[k * k_d + k].max(0.0).sqrt();
        let t = if s > 1e-15 { coef[k] / s } else { 0.0 };
        let pv = t_two_sided_pvalue(t.abs(), df_resid as f64);
        se.push(s);
        t_stat.push(t);
        p_value.push(pv);
        ci_low.push(coef[k] - z_crit * s);
        ci_high.push(coef[k] + z_crit * s);
    }

    let (wald_chi2, wald_pvalue) = if let Ok(vinv) = invert_matrix(&vcov, k_d) {
        let mut w2 = 0.0;
        for a in 0..k_d {
            for b in 0..k_d {
                w2 += coef[a] * vinv[a * k_d + b] * coef[b];
            }
        }
        let w2 = w2.max(0.0);
        (w2, chi2_sf(w2, k_d as f64))
    } else {
        (0.0, 1.0)
    };

    // Weak-IV robust CHS sup-score + Anderson-Rubin test & CI
    let weak_iv = compute_weak_iv_diagnostics(
        &y_tilde,
        &d_tilde,
        &z_tilde_all,
        &z_opt,
        weights,
        clusters,
        config,
    )?;

    Ok(IvLassoResult {
        coef,
        se,
        t_stat,
        p_value,
        ci_low,
        ci_high,
        vcov,
        wald_chi2,
        wald_pvalue,
        first_stage_f,
        selected_y_x,
        selected_d_x,
        selected_z_for_d,
        weak_iv,
        n_obs: n,
        p_controls: p_x,
        p_instruments: p_z,
    })
}

fn best_correlated_col(cols: &[Vec<f64>], target: &[f64]) -> Option<usize> {
    let mut best_idx = None;
    let mut best_corr = -1.0f64;
    for (m, col) in cols.iter().enumerate() {
        let nn = norm2_sq(col);
        if nn <= 1e-14 {
            continue;
        }
        let c = dot(col, target).abs() / nn.sqrt();
        if c > best_corr {
            best_corr = c;
            best_idx = Some(m);
        }
    }
    best_idx
}

struct ExactIvFit {
    beta: Vec<f64>,
    vcov: Vec<f64>,
    k_full: usize,
}

/// Just-identified / over-identified 2SLS with `k` regressors and `k` optimal instruments:
/// solves `(Z^T W X) beta = Z^T W y` (or general 2SLS `X^T W P_Z W X` if `m > k`)
/// with Homoskedastic, HC0/HC1, or Cluster sandwich covariance.
fn exact_iv_2sls(
    y: &[f64],
    x_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    weights: Option<&[f64]>,
    intercept: bool,
    vce: VceType,
    clusters: Option<&[usize]>,
) -> Result<ExactIvFit> {
    let n = y.len();
    let offset = usize::from(intercept);
    let mut x_all = Vec::with_capacity(offset + x_cols.len());
    let mut z_all = Vec::with_capacity(offset + z_cols.len());
    if intercept {
        x_all.push(vec![1.0; n]);
        z_all.push(vec![1.0; n]);
    }
    x_all.extend(x_cols.iter().cloned());
    z_all.extend(z_cols.iter().cloned());

    let k = x_all.len();
    let m = z_all.len();
    if m < k {
        return Err(PdslassoError::DimensionMismatch {
            expected: k,
            got: m,
            context: "exact_iv_2sls requires #instruments >= #regressors".to_string(),
        });
    }

    // If over-identified (m > k), project each regressor onto Z via weighted OLS: X_hat = P_Z X
    let z_eff: Vec<Vec<f64>> = if m > k {
        let mut x_hat = Vec::with_capacity(k);
        for xk in &x_all {
            let fs = ols_fit(&z_all, xk, weights, false, false)?;
            x_hat.push(fs.fitted);
        }
        x_hat
    } else {
        z_all
    };
    let z_all = z_eff;

    let w: Vec<f64> = weights.map(<[f64]>::to_vec).unwrap_or_else(|| vec![1.0; n]);

    // Solve (Z^T W X) beta = Z^T W y (exact IV / 2SLS when #instruments == #regressors)
    let mut ztx = vec![0.0; k * k];
    let mut zty = vec![0.0; k];
    for a in 0..k {
        let za = &z_all[a];
        let mut sy = 0.0;
        for i in 0..n {
            sy += w[i] * za[i] * y[i];
        }
        zty[a] = sy;
        for b in 0..k {
            let xb = &x_all[b];
            let mut sx = 0.0;
            for i in 0..n {
                sx += w[i] * za[i] * xb[i];
            }
            ztx[a * k + b] = sx;
        }
    }

    let mut ztx_solve = ztx.clone();
    let mut beta = zty;
    if solve_linear_system(&mut ztx_solve, &mut beta, k).is_err() {
        // Fallback ridge regularization on weak/collinear instrument matrix
        for a in 0..k {
            ztx[a * k + a] += 1e-8;
        }
        let mut ztx_r = ztx.clone();
        beta = (0..k)
            .map(|a| (0..n).map(|i| w[i] * z_all[a][i] * y[i]).sum::<f64>())
            .collect();
        solve_linear_system(&mut ztx_r, &mut beta, k)?;
    }

    let mut resid = y.to_vec();
    for b in 0..k {
        let bb = beta[b];
        if bb != 0.0 {
            for i in 0..n {
                resid[i] -= bb * x_all[b][i];
            }
        }
    }

    // Bread B = (Z^T W X)^{-1}
    let bread = invert_matrix(&ztx, k)?;
    let df_resid = n.saturating_sub(k).max(1);

    // Meat M = sum_i w_i^2 e_i^2 z_i z_i^T (or cluster / homoskedastic)
    let mut meat = vec![0.0; k * k];
    match vce {
        VceType::Homoskedastic => {
            let rss: f64 = (0..n).map(|i| w[i] * resid[i] * resid[i]).sum();
            let s2 = rss / (df_resid as f64);
            for a in 0..k {
                for b in 0..=a {
                    let mut s = 0.0;
                    for i in 0..n {
                        s += w[i] * w[i] * z_all[a][i] * z_all[b][i];
                    }
                    meat[a * k + b] = s2 * s;
                }
            }
        }
        VceType::Cluster | VceType::Crv2 | VceType::Crv3 => {
            let cl = clusters.ok_or_else(|| {
                PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
            })?;
            let (mapped, g_cnt) = remap_ids(cl);
            let mut scores = vec![0.0; g_cnt * k];
            for i in 0..n {
                let g = mapped[i];
                let wei = w[i] * resid[i];
                for a in 0..k {
                    scores[g * k + a] += z_all[a][i] * wei;
                }
            }
            let scale = ((g_cnt as f64) / ((g_cnt - 1).max(1) as f64))
                * (((n - 1) as f64) / (df_resid as f64));
            for g in 0..g_cnt {
                for a in 0..k {
                    let sa = scale * scores[g * k + a];
                    for b in 0..=a {
                        meat[a * k + b] += sa * scores[g * k + b];
                    }
                }
            }
        }
        _ => {
            let scale = if vce == VceType::Hc1 {
                (n as f64) / (df_resid as f64)
            } else {
                1.0
            };
            for i in 0..n {
                let factor = scale * w[i] * w[i] * resid[i] * resid[i];
                for a in 0..k {
                    let za = factor * z_all[a][i];
                    for b in 0..=a {
                        meat[a * k + b] += za * z_all[b][i];
                    }
                }
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            meat[b * k + a] = meat[a * k + b];
        }
    }

    // Sandwich: B * M * B^T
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
    let mut vcov = vec![0.0; k * k];
    for a in 0..k {
        for d in 0..=a {
            let mut s = 0.0;
            for c in 0..k {
                s += tmp[a * k + c] * bread[d * k + c];
            }
            vcov[a * k + d] = s;
            vcov[d * k + a] = s;
        }
    }

    Ok(ExactIvFit {
        beta,
        vcov,
        k_full: k,
    })
}

fn compute_first_stage_f(
    d_tilde: &[Vec<f64>],
    z_opt: &[Vec<f64>],
    weights: Option<&[f64]>,
    vce: VceType,
    clusters: Option<&[usize]>,
) -> Result<Vec<f64>> {
    let k_d = d_tilde.len();
    let mut fs_f = Vec::with_capacity(k_d);
    for dk in d_tilde {
        let ols = ols_fit(z_opt, dk, weights, false, false)?;
        let vc = crate::linalg::ols_vcov(&ols, z_opt, false, vce, clusters)?;
        let k = ols.rank;
        if k > 0 {
            if let Ok(vinv) = invert_matrix(&vc, k) {
                let mut w2 = 0.0;
                for a in 0..k {
                    for b in 0..k {
                        w2 += ols.coef[ols.kept_cols[a]]
                            * vinv[a * k + b]
                            * ols.coef[ols.kept_cols[b]];
                    }
                }
                fs_f.push((w2 / (k as f64)).max(0.0));
            } else {
                fs_f.push(0.0);
            }
        } else {
            fs_f.push(0.0);
        }
    }
    Ok(fs_f)
}

fn compute_weak_iv_diagnostics(
    y_tilde: &[f64],
    d_tilde: &[Vec<f64>],
    z_tilde_all: &[Vec<f64>],
    z_opt: &[Vec<f64>],
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &IvLassoConfig,
) -> Result<WeakIvDiagnostics> {
    let n = y_tilde.len();
    let p_z = z_tilde_all.len();
    let k_d = d_tilde.len();
    let w: Vec<f64> = weights.map(<[f64]>::to_vec).unwrap_or_else(|| vec![1.0; n]);
    let w_sum: f64 = w.iter().sum::<f64>().max(1e-12);

    // 1. CHS (2015) sup-score test for H_0: alpha = 0 (u_i = y_tilde_i)
    let mut chs_sup = 0.0f64;
    let mut chs_boot_p = 1.0f64;
    if config.compute_chs_sup_score && p_z > 0 {
        let mapped_cl = if config.vce.requires_clusters() {
            clusters.map(remap_ids)
        } else {
            None
        };
        let mut sigmas = vec![1.0; p_z];
        let mut scores = vec![0.0; p_z];
        if let Some((ref cl_ids, g_cnt)) = mapped_cl {
            let mut g_sums = vec![0.0; g_cnt];
            for m in 0..p_z {
                g_sums.fill(0.0);
                let mut total = 0.0;
                for i in 0..n {
                    let s = w[i] * z_tilde_all[m][i] * y_tilde[i];
                    g_sums[cl_ids[i]] += s;
                    total += s;
                }
                let var = g_sums.iter().map(|&v| v * v).sum::<f64>() / w_sum;
                let sd = var.sqrt().max(1e-12);
                sigmas[m] = sd;
                scores[m] = (total / w_sum.sqrt()) / sd;
                chs_sup = chs_sup.max(scores[m].abs());
            }
            // Cluster-level Gaussian multiplier bootstrap
            let reps = config.chs_bootstrap_reps.max(100);
            let mut rng = SplitMix64::new(config.seed ^ 0x55AA_55AA);
            let mut c_mat = vec![0.0; g_cnt * p_z];
            for m in 0..p_z {
                let inv_sd = 1.0 / (sigmas[m] * w_sum.sqrt());
                for i in 0..n {
                    c_mat[cl_ids[i] * p_z + m] += w[i] * z_tilde_all[m][i] * y_tilde[i] * inv_sd;
                }
            }
            let mut mult = vec![0.0; g_cnt];
            let mut boot_s = vec![0.0; p_z];
            let mut exceed = 0usize;
            for _ in 0..reps {
                for mv in &mut mult {
                    *mv = rng.next_standard_normal();
                }
                boot_s.fill(0.0);
                for g in 0..g_cnt {
                    let mg = mult[g];
                    let row = &c_mat[g * p_z..(g + 1) * p_z];
                    for m in 0..p_z {
                        boot_s[m] += mg * row[m];
                    }
                }
                let b_sup = boot_s.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
                if b_sup >= chs_sup {
                    exceed += 1;
                }
            }
            chs_boot_p = ((exceed + 1) as f64) / ((reps + 1) as f64);
        } else {
            for m in 0..p_z {
                let mut total = 0.0;
                let mut sq = 0.0;
                for i in 0..n {
                    let s = w[i] * z_tilde_all[m][i] * y_tilde[i];
                    total += s;
                    sq += s * s;
                }
                let sd = (sq / w_sum).sqrt().max(1e-12);
                sigmas[m] = sd;
                scores[m] = (total / w_sum.sqrt()) / sd;
                chs_sup = chs_sup.max(scores[m].abs());
            }
            let reps = config.chs_bootstrap_reps.max(100);
            let mut rng = SplitMix64::new(config.seed ^ 0x55AA_55AA);
            let mut gu = vec![0.0; n];
            let mut exceed = 0usize;
            for _ in 0..reps {
                for i in 0..n {
                    gu[i] = rng.next_standard_normal() * w[i] * y_tilde[i];
                }
                let mut b_sup = 0.0f64;
                for m in 0..p_z {
                    let val = (dot(&z_tilde_all[m], &gu) / (w_sum.sqrt() * sigmas[m])).abs();
                    if val > b_sup {
                        b_sup = val;
                    }
                }
                if b_sup >= chs_sup {
                    exceed += 1;
                }
            }
            chs_boot_p = ((exceed + 1) as f64) / ((reps + 1) as f64);
        }
    }
    let chs_asym_p = (2.0 * (p_z.max(1) as f64) * (1.0 - norm_cdf(chs_sup))).clamp(0.0, 1.0);

    // 2. Anderson-Rubin test at alpha = 0 and exact quadratic 95% AR CI for single treatment
    let ar_chi2 = eval_ar_stat(
        y_tilde,
        d_tilde,
        z_opt,
        &vec![0.0; k_d],
        &w,
        config.vce,
        clusters,
    )?;
    let ar_pvalue = chi2_sf(ar_chi2, k_d as f64);

    let (ar_ci_95, ar_ci_unbounded) = if k_d == 1 {
        compute_single_ar_ci_95(y_tilde, &d_tilde[0], &z_opt[0], &w, config.vce, clusters)?
    } else {
        (None, false)
    };

    Ok(WeakIvDiagnostics {
        chs_sup_score: chs_sup,
        chs_asymptotic_pvalue: chs_asym_p,
        chs_bootstrap_pvalue: chs_boot_p,
        ar_chi2,
        ar_pvalue,
        ar_ci_95,
        ar_ci_unbounded,
    })
}

fn eval_ar_stat(
    y_tilde: &[f64],
    d_tilde: &[Vec<f64>],
    z_opt: &[Vec<f64>],
    theta: &[f64],
    w: &[f64],
    vce: VceType,
    clusters: Option<&[usize]>,
) -> Result<f64> {
    let n = y_tilde.len();
    let k_d = z_opt.len();
    let mut u = y_tilde.to_vec();
    for k in 0..k_d {
        if theta[k] != 0.0 {
            for i in 0..n {
                u[i] -= theta[k] * d_tilde[k][i];
            }
        }
    }
    let mut g_bar = vec![0.0; k_d];
    for a in 0..k_d {
        let mut s = 0.0;
        for i in 0..n {
            s += w[i] * z_opt[a][i] * u[i];
        }
        g_bar[a] = s;
    }

    let mut omega = vec![0.0; k_d * k_d];
    if vce.requires_clusters() {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("Cluster AR requires cluster IDs".to_string())
        })?;
        let (mapped, g_cnt) = remap_ids(cl);
        let mut c_scores = vec![0.0; g_cnt * k_d];
        for i in 0..n {
            let g = mapped[i];
            for a in 0..k_d {
                c_scores[g * k_d + a] += w[i] * z_opt[a][i] * u[i];
            }
        }
        let adj = (g_cnt as f64) / ((g_cnt - 1).max(1) as f64);
        for g in 0..g_cnt {
            for a in 0..k_d {
                for b in 0..=a {
                    omega[a * k_d + b] += adj * c_scores[g * k_d + a] * c_scores[g * k_d + b];
                }
            }
        }
    } else if vce == VceType::Homoskedastic {
        let w_sum: f64 = w.iter().sum::<f64>().max(1e-12);
        let s2 = (0..n).map(|i| w[i] * u[i] * u[i]).sum::<f64>() / w_sum;
        for a in 0..k_d {
            for b in 0..=a {
                let mut s = 0.0;
                for i in 0..n {
                    s += w[i] * w[i] * z_opt[a][i] * z_opt[b][i];
                }
                omega[a * k_d + b] = s2 * s;
            }
        }
    } else {
        for i in 0..n {
            let f = w[i] * w[i] * u[i] * u[i];
            for a in 0..k_d {
                for b in 0..=a {
                    omega[a * k_d + b] += f * z_opt[a][i] * z_opt[b][i];
                }
            }
        }
    }
    for a in 0..k_d {
        for b in 0..a {
            omega[b * k_d + a] = omega[a * k_d + b];
        }
        omega[a * k_d + a] = omega[a * k_d + a].max(1e-14);
    }

    let inv = invert_matrix(&omega, k_d)?;
    let mut stat = 0.0;
    for a in 0..k_d {
        for b in 0..k_d {
            stat += g_bar[a] * inv[a * k_d + b] * g_bar[b];
        }
    }
    Ok(stat.max(0.0))
}

/// Exact Anderson-Rubin 95% confidence interval for scalar treatment by solving the quadratic
/// `(sum w z (y - theta d))^2 <= chi2_{1,0.95} * Var(sum w z (y - theta d))`.
fn compute_single_ar_ci_95(
    y_tilde: &[f64],
    d_tilde: &[f64],
    z_opt: &[f64],
    w: &[f64],
    vce: VceType,
    clusters: Option<&[usize]>,
) -> Result<(Option<(f64, f64)>, bool)> {
    let n = y_tilde.len();
    let crit = 3.841_458_820_694_124; // chi2_{1, 0.95}

    // Numerator: (num_0 - theta * num_1)^2
    let mut num_0 = 0.0;
    let mut num_1 = 0.0;
    for i in 0..n {
        let wz = w[i] * z_opt[i];
        num_0 += wz * y_tilde[i];
        num_1 += wz * d_tilde[i];
    }

    // Variance quadratic: v_0 - 2 * v_{01} * theta + v_1 * theta^2
    let (v_0, v_01, v_1) = if vce.requires_clusters() {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("Cluster AR CI requires cluster IDs".to_string())
        })?;
        let (mapped, g_cnt) = remap_ids(cl);
        let mut sy = vec![0.0; g_cnt];
        let mut sd = vec![0.0; g_cnt];
        for i in 0..n {
            let g = mapped[i];
            let wz = w[i] * z_opt[i];
            sy[g] += wz * y_tilde[i];
            sd[g] += wz * d_tilde[i];
        }
        let adj = (g_cnt as f64) / ((g_cnt - 1).max(1) as f64);
        let mut s0 = 0.0;
        let mut s01 = 0.0;
        let mut s1 = 0.0;
        for g in 0..g_cnt {
            s0 += sy[g] * sy[g];
            s01 += sy[g] * sd[g];
            s1 += sd[g] * sd[g];
        }
        (adj * s0, adj * s01, adj * s1)
    } else if vce == VceType::Homoskedastic {
        let w_sum: f64 = w.iter().sum::<f64>().max(1e-12);
        let z2_sum: f64 = (0..n).map(|i| w[i] * w[i] * z_opt[i] * z_opt[i]).sum();
        let yy: f64 = (0..n).map(|i| w[i] * y_tilde[i] * y_tilde[i]).sum();
        let yd: f64 = (0..n).map(|i| w[i] * y_tilde[i] * d_tilde[i]).sum();
        let dd: f64 = (0..n).map(|i| w[i] * d_tilde[i] * d_tilde[i]).sum();
        let scale = z2_sum / w_sum;
        (scale * yy, scale * yd, scale * dd)
    } else {
        let mut s0 = 0.0;
        let mut s01 = 0.0;
        let mut s1 = 0.0;
        for i in 0..n {
            let wz2 = w[i] * w[i] * z_opt[i] * z_opt[i];
            s0 += wz2 * y_tilde[i] * y_tilde[i];
            s01 += wz2 * y_tilde[i] * d_tilde[i];
            s1 += wz2 * d_tilde[i] * d_tilde[i];
        }
        (s0, s01, s1)
    };

    // Inequality: A * theta^2 + B * theta + C <= 0
    let a = num_1 * num_1 - crit * v_1;
    let b = -2.0 * num_0 * num_1 + 2.0 * crit * v_01;
    let c = num_0 * num_0 - crit * v_0;

    if a <= 0.0 {
        // Weak instruments: confidence set is unbounded (entire line or two infinite rays)
        return Ok((None, true));
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return Ok((None, false));
    }
    let sqrt_d = disc.sqrt();
    let r1 = (-b - sqrt_d) / (2.0 * a);
    let r2 = (-b + sqrt_d) / (2.0 * a);
    Ok((Some((r1.min(r2), r1.max(r2))), false))
}
