//! High-dimensional covariate basis expansion (standardized polynomials, empirical
//! quantile hinge splines, and pairwise/higher-order interactions) following
//! Belloni-Chernozhukov-Hansen (2014) and Chernozhukov et al. (2018).

use crate::error::{PdslassoError, Result};
use crate::linalg::weighted_mean_sd;

/// Configuration for automatic high-dimensional covariate dictionary construction.
#[derive(Debug, Clone)]
pub struct BasisConfig {
    /// Maximum polynomial degree for continuous covariates (`>= 1`; e.g., `4`).
    pub poly_degree: usize,
    /// Number of interior empirical quantile hinge knots per continuous covariate (e.g., `5`).
    pub n_spline_knots: usize,
    /// Whether to include all pairwise interactions `x_a * x_b`.
    pub include_interactions: bool,
    /// Whether to include quadratic-by-linear interactions `x_a^2 * x_b` when expanding further.
    pub include_quad_interactions: bool,
    /// Optional cap on total generated features (`None` = keep all non-degenerate features).
    pub max_features: Option<usize>,
    /// Minimum column standard deviation required to keep a generated basis feature.
    pub min_sd: f64,
}

impl Default for BasisConfig {
    fn default() -> Self {
        Self {
            poly_degree: 4,
            n_spline_knots: 5,
            include_interactions: true,
            include_quad_interactions: true,
            max_features: None,
            min_sd: 1e-10,
        }
    }
}

/// Expanded high-dimensional design dictionary.
#[derive(Debug, Clone)]
pub struct BasisExpansion {
    /// Generated basis columns (`p` vectors, each of length `n`).
    pub cols: Vec<Vec<f64>>,
    /// Human-readable column names matching `cols`.
    pub names: Vec<String>,
}

/// Expands raw covariates into a standardized high-dimensional polynomial, hinge-spline,
/// and interaction dictionary suitable for `rlasso`, `dsregress`, `ivlasso`, and `ddml`.
pub fn expand_basis(
    raw_cols: &[Vec<f64>],
    raw_names: &[String],
    config: &BasisConfig,
) -> Result<BasisExpansion> {
    if raw_cols.is_empty() {
        return Ok(BasisExpansion {
            cols: Vec::new(),
            names: Vec::new(),
        });
    }
    if raw_cols.len() != raw_names.len() {
        return Err(PdslassoError::DimensionMismatch {
            expected: raw_cols.len(),
            got: raw_names.len(),
            context: "expand_basis raw_names".to_string(),
        });
    }
    let n = raw_cols[0].len();
    if n == 0 {
        return Err(PdslassoError::InvalidInput(
            "expand_basis requires n > 0".to_string(),
        ));
    }
    for (j, col) in raw_cols.iter().enumerate() {
        if col.len() != n {
            return Err(PdslassoError::DimensionMismatch {
                expected: n,
                got: col.len(),
                context: format!("expand_basis raw_cols[{j}]"),
            });
        }
        for (i, &v) in col.iter().enumerate() {
            if !v.is_finite() {
                return Err(PdslassoError::InvalidInput(format!(
                    "expand_basis col[{j}] row {i} is non-finite"
                )));
            }
        }
    }

    let k = raw_cols.len();
    let mut is_binary = vec![false; k];
    let mut z_cols: Vec<Vec<f64>> = Vec::with_capacity(k);

    for j in 0..k {
        let col = &raw_cols[j];
        let binary = is_effectively_binary(col);
        is_binary[j] = binary;
        if binary {
            z_cols.push(col.clone());
        } else {
            let (m, sd) = weighted_mean_sd(col, None);
            let inv_s = if sd > config.min_sd { 1.0 / sd } else { 1.0 };
            z_cols.push(col.iter().map(|&v| (v - m) * inv_s).collect());
        }
    }

    let mut cols: Vec<Vec<f64>> = Vec::new();
    let mut names: Vec<String> = Vec::new();

    let push_if_valid =
        |cols: &mut Vec<Vec<f64>>, names: &mut Vec<String>, col: Vec<f64>, name: String| -> bool {
            if let Some(cap) = config.max_features {
                if cols.len() >= cap {
                    return false;
                }
            }
            let (_, sd) = weighted_mean_sd(&col, None);
            if sd > config.min_sd {
                cols.push(col);
                names.push(name);
            }
            true
        };

    // 1. Main standardized linear terms
    for j in 0..k {
        if !push_if_valid(
            &mut cols,
            &mut names,
            z_cols[j].clone(),
            raw_names[j].clone(),
        ) {
            return Ok(BasisExpansion { cols, names });
        }
    }

    // 2. Polynomial terms for continuous covariates (degree 2..=poly_degree)
    if config.poly_degree >= 2 {
        for deg in 2..=config.poly_degree {
            let p_pow = deg as i32;
            for j in 0..k {
                if is_binary[j] {
                    continue;
                }
                let poly: Vec<f64> = z_cols[j].iter().map(|&v| v.powi(p_pow)).collect();
                let (m, sd) = weighted_mean_sd(&poly, None);
                if sd <= config.min_sd {
                    continue;
                }
                let inv_s = 1.0 / sd;
                let norm_poly: Vec<f64> = poly.into_iter().map(|v| (v - m) * inv_s).collect();
                if !push_if_valid(
                    &mut cols,
                    &mut names,
                    norm_poly,
                    format!("{}_pow{}", raw_names[j], deg),
                ) {
                    return Ok(BasisExpansion { cols, names });
                }
            }
        }
    }

    // 3. Empirical quantile linear hinge splines max(0, z - q_m) for continuous covariates
    if config.n_spline_knots > 0 {
        for j in 0..k {
            if is_binary[j] {
                continue;
            }
            let mut sorted = z_cols[j].clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let mut prev_knot = f64::NEG_INFINITY;
            for m_idx in 1..=config.n_spline_knots {
                let q_pos = ((m_idx as f64) / ((config.n_spline_knots + 1) as f64)
                    * ((n - 1) as f64))
                    .round() as usize;
                let knot = sorted[q_pos.min(n - 1)];
                if (knot - prev_knot).abs() <= 1e-10 {
                    continue;
                }
                prev_knot = knot;
                let hinge: Vec<f64> = z_cols[j].iter().map(|&v| (v - knot).max(0.0)).collect();
                let (hm, hsd) = weighted_mean_sd(&hinge, None);
                if hsd <= config.min_sd {
                    continue;
                }
                let inv_s = 1.0 / hsd;
                let norm_h: Vec<f64> = hinge.into_iter().map(|v| (v - hm) * inv_s).collect();
                if !push_if_valid(
                    &mut cols,
                    &mut names,
                    norm_h,
                    format!("{}_spl{}", raw_names[j], m_idx),
                ) {
                    return Ok(BasisExpansion { cols, names });
                }
            }
        }
    }

    // 4. All pairwise interactions z_a * z_b (a < b)
    if config.include_interactions {
        for a in 0..k {
            for b in (a + 1)..k {
                let prod: Vec<f64> = (0..n).map(|i| z_cols[a][i] * z_cols[b][i]).collect();
                let (pm, psd) = weighted_mean_sd(&prod, None);
                if psd <= config.min_sd {
                    continue;
                }
                let inv_s = 1.0 / psd;
                let norm_p: Vec<f64> = prod.into_iter().map(|v| (v - pm) * inv_s).collect();
                if !push_if_valid(
                    &mut cols,
                    &mut names,
                    norm_p,
                    format!("{}_x_{}", raw_names[a], raw_names[b]),
                ) {
                    return Ok(BasisExpansion { cols, names });
                }
            }
        }
    }

    // 5. Quadratic-by-linear interactions z_a^2 * z_b (continuous a != b)
    if config.include_quad_interactions {
        for a in 0..k {
            if is_binary[a] {
                continue;
            }
            for b in 0..k {
                if a == b {
                    continue;
                }
                let prod: Vec<f64> = (0..n)
                    .map(|i| z_cols[a][i] * z_cols[a][i] * z_cols[b][i])
                    .collect();
                let (pm, psd) = weighted_mean_sd(&prod, None);
                if psd <= config.min_sd {
                    continue;
                }
                let inv_s = 1.0 / psd;
                let norm_p: Vec<f64> = prod.into_iter().map(|v| (v - pm) * inv_s).collect();
                if !push_if_valid(
                    &mut cols,
                    &mut names,
                    norm_p,
                    format!("{}_sq_x_{}", raw_names[a], raw_names[b]),
                ) {
                    return Ok(BasisExpansion { cols, names });
                }
            }
        }
    }

    // 6. Cubic-by-linear interactions if more features requested and under cap
    if config.include_quad_interactions && config.poly_degree >= 3 {
        for a in 0..k {
            if is_binary[a] {
                continue;
            }
            for b in 0..k {
                if a == b {
                    continue;
                }
                let prod: Vec<f64> = (0..n)
                    .map(|i| z_cols[a][i] * z_cols[a][i] * z_cols[a][i] * z_cols[b][i])
                    .collect();
                let (pm, psd) = weighted_mean_sd(&prod, None);
                if psd <= config.min_sd {
                    continue;
                }
                let inv_s = 1.0 / psd;
                let norm_p: Vec<f64> = prod.into_iter().map(|v| (v - pm) * inv_s).collect();
                if !push_if_valid(
                    &mut cols,
                    &mut names,
                    norm_p,
                    format!("{}_cb_x_{}", raw_names[a], raw_names[b]),
                ) {
                    return Ok(BasisExpansion { cols, names });
                }
            }
        }
    }

    Ok(BasisExpansion { cols, names })
}

fn is_effectively_binary(col: &[f64]) -> bool {
    let mut vals: [Option<f64>; 2] = [None, None];
    for &v in col {
        let mut matched = false;
        for slot in &mut vals {
            match *slot {
                Some(u) if (u - v).abs() <= 1e-12 => {
                    matched = true;
                    break;
                }
                None => {
                    *slot = Some(v);
                    matched = true;
                    break;
                }
                _ => {}
            }
        }
        if !matched {
            return false;
        }
    }
    true
}
