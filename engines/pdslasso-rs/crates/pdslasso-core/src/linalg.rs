//! Linear algebra, sparse CSC matrices, QR/OLS, Ridge, NNLS, HDFE absorption,
//! and special statistical distributions in pure `std` Rust.

use crate::error::{PdslassoError, Result};
use std::collections::BTreeMap;

/// Variance-covariance estimator type for post-selection / orthogonal inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VceType {
    /// Homoskedastic variance estimator.
    Homoskedastic,
    /// Heteroskedasticity-consistent HC0 (White).
    Hc0,
    /// Heteroskedasticity-consistent HC1 (`n / (n - k)` degrees-of-freedom adjustment).
    #[default]
    Hc1,
    /// Heteroskedasticity-consistent HC2 (`1 / (1 - h_ii)` leverage adjustment).
    Hc2,
    /// Heteroskedasticity-consistent HC3 (`1 / (1 - h_ii)^2` jackknife leverage adjustment).
    Hc3,
    /// One-way cluster-robust CRV1 sandwich covariance (with Stata small-sample adjustment).
    Cluster,
    /// Bell-McCaffrey (2002) / Pustejovsky-Tipton (2018) CRV2 bias-reduced linearization
    /// cluster covariance `(I - H_gg)^{-1/2}` computed in `O(G k^3)` via compact eigendecomposition.
    Crv2,
    /// MacKinnon-Nielsen-Webb (2023) CRV3 cluster-jackknife covariance
    /// `((G - 1) / G) sum_g (beta_{(-g)} - beta)(beta_{(-g)} - beta)^T` in `O(G k^3)`.
    Crv3,
    /// Newey-West (1987) Bartlett-kernel HAC covariance (`lags = None` uses automatic
    /// `floor(4 * (n / 100)^(2/9))`, with `n / (n - k)` small-sample adjustment).
    Hac {
        /// Optional explicit maximum lag truncation `L` (`None` = automatic Newey-West plug-in).
        lags: Option<usize>,
    },
    /// Rademacher wild (or wild-cluster when cluster IDs supplied) bootstrap variance estimator.
    WildBootstrap {
        /// Number of Rademacher multiplier replications (e.g., `499`).
        reps: usize,
        /// Deterministic PRNG seed.
        seed: u64,
    },
}

impl VceType {
    /// Returns `true` if this VCE requires cluster IDs (`Cluster`, `Crv2`, or `Crv3`).
    #[inline]
    pub const fn requires_clusters(self) -> bool {
        matches!(self, Self::Cluster | Self::Crv2 | Self::Crv3)
    }
}

/// Column-oriented Compressed Sparse Column (CSC) matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct CscMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Column pointers (`ncols + 1`).
    pub col_ptr: Vec<usize>,
    /// Row indices (`nnz`).
    pub row_idx: Vec<usize>,
    /// Nonzero values (`nnz`).
    pub values: Vec<f64>,
}

impl CscMatrix {
    /// Constructs a validated CSC matrix from raw arrays.
    pub fn new(
        nrows: usize,
        ncols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        if col_ptr.len() != ncols + 1 {
            return Err(PdslassoError::DimensionMismatch {
                expected: ncols + 1,
                got: col_ptr.len(),
                context: "CscMatrix::col_ptr".to_string(),
            });
        }
        if row_idx.len() != values.len() {
            return Err(PdslassoError::DimensionMismatch {
                expected: row_idx.len(),
                got: values.len(),
                context: "CscMatrix::values".to_string(),
            });
        }
        if col_ptr[0] != 0 || col_ptr[ncols] != values.len() {
            return Err(PdslassoError::InvalidInput(
                "invalid CSC col_ptr endpoints".to_string(),
            ));
        }
        for c in 0..ncols {
            if col_ptr[c] > col_ptr[c + 1] {
                return Err(PdslassoError::InvalidInput(
                    "CSC col_ptr must be non-decreasing".to_string(),
                ));
            }
            for idx in col_ptr[c]..col_ptr[c + 1] {
                if row_idx[idx] >= nrows {
                    return Err(PdslassoError::InvalidInput(format!(
                        "CSC row index {} >= nrows {}",
                        row_idx[idx], nrows
                    )));
                }
                if !values[idx].is_finite() {
                    return Err(PdslassoError::InvalidInput(
                        "CSC matrix contains non-finite value".to_string(),
                    ));
                }
            }
        }
        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Converts dense column vectors (`ncols` vectors each of length `nrows`) into CSC.
    pub fn from_dense_cols(cols: &[Vec<f64>], drop_tol: f64) -> Result<Self> {
        let ncols = cols.len();
        let nrows = cols.first().map_or(0, Vec::len);
        let mut col_ptr = Vec::with_capacity(ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);
        for (c, col) in cols.iter().enumerate() {
            if col.len() != nrows {
                return Err(PdslassoError::DimensionMismatch {
                    expected: nrows,
                    got: col.len(),
                    context: format!("CscMatrix::from_dense_cols[{c}]"),
                });
            }
            for (r, &v) in col.iter().enumerate() {
                if !v.is_finite() {
                    return Err(PdslassoError::InvalidInput(format!(
                        "non-finite value at row {r}, col {c}"
                    )));
                }
                if v.abs() > drop_tol {
                    row_idx.push(r);
                    values.push(v);
                }
            }
            col_ptr.push(values.len());
        }
        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Extracts column `j` as a dense vector of length `nrows`.
    pub fn col_to_dense(&self, j: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.nrows];
        let start = self.col_ptr[j];
        let end = self.col_ptr[j + 1];
        for idx in start..end {
            out[self.row_idx[idx]] = self.values[idx];
        }
        out
    }

    /// Dot product of column `j` with dense vector `v`.
    #[inline]
    pub fn col_dot(&self, j: usize, v: &[f64]) -> f64 {
        let start = self.col_ptr[j];
        let end = self.col_ptr[j + 1];
        let mut acc = 0.0;
        for idx in start..end {
            acc += self.values[idx] * v[self.row_idx[idx]];
        }
        acc
    }

    /// Weighted dot product of column `j` with dense vector `v`: `sum_i w_i X_{ij} v_i`.
    #[inline]
    pub fn col_weighted_dot(&self, j: usize, v: &[f64], w: &[f64]) -> f64 {
        let start = self.col_ptr[j];
        let end = self.col_ptr[j + 1];
        let mut acc = 0.0;
        for idx in start..end {
            let r = self.row_idx[idx];
            acc += w[r] * self.values[idx] * v[r];
        }
        acc
    }

    /// Adds `alpha * X[:, j]` into `y`.
    #[inline]
    pub fn axpy_col(&self, j: usize, alpha: f64, y: &mut [f64]) {
        if alpha == 0.0 {
            return;
        }
        let start = self.col_ptr[j];
        let end = self.col_ptr[j + 1];
        for idx in start..end {
            y[self.row_idx[idx]] += alpha * self.values[idx];
        }
    }

    /// Converts back to dense column vectors.
    pub fn to_dense_cols(&self) -> Vec<Vec<f64>> {
        (0..self.ncols).map(|j| self.col_to_dense(j)).collect()
    }
}

/// Validates that `y` and `x_cols` are non-empty, finite, and dimension-matched.
pub fn validate_xy(y: &[f64], x_cols: &[Vec<f64>]) -> Result<(usize, usize)> {
    let n = y.len();
    if n == 0 {
        return Err(PdslassoError::InvalidInput(
            "number of observations n must be > 0".to_string(),
        ));
    }
    for (i, &v) in y.iter().enumerate() {
        if !v.is_finite() {
            return Err(PdslassoError::InvalidInput(format!("y[{i}] is non-finite")));
        }
    }
    let p = x_cols.len();
    for (j, col) in x_cols.iter().enumerate() {
        if col.len() != n {
            return Err(PdslassoError::DimensionMismatch {
                expected: n,
                got: col.len(),
                context: format!("x_cols[{j}]"),
            });
        }
        for (i, &v) in col.iter().enumerate() {
            if !v.is_finite() {
                return Err(PdslassoError::InvalidInput(format!(
                    "x[{i}][{j}] is non-finite"
                )));
            }
        }
    }
    Ok((n, p))
}

/// Validates cluster labels match `n` and contain at least 2 clusters.
pub fn validate_clusters(clusters: &[usize], n: usize) -> Result<usize> {
    if clusters.len() != n {
        return Err(PdslassoError::DimensionMismatch {
            expected: n,
            got: clusters.len(),
            context: "clusters".to_string(),
        });
    }
    let mut seen = BTreeMap::new();
    for &c in clusters {
        let next = seen.len();
        seen.entry(c).or_insert(next);
    }
    if seen.len() < 2 {
        return Err(PdslassoError::InvalidInput(
            "cluster-robust inference requires at least 2 distinct clusters".to_string(),
        ));
    }
    Ok(seen.len())
}

/// Remaps arbitrary cluster IDs to contiguous `0..G`.
pub fn remap_ids(ids: &[usize]) -> (Vec<usize>, usize) {
    let mut map = BTreeMap::new();
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        let next = map.len();
        let mapped = *map.entry(id).or_insert(next);
        out.push(mapped);
    }
    (out, map.len())
}

/// Dot product of two equal-length slices (8-wide unrolled for SIMD FMA auto-vectorization).
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut s4 = 0.0;
    let mut s5 = 0.0;
    let mut s6 = 0.0;
    let mut s7 = 0.0;
    let mut i = 0usize;
    let limit = len & !7;
    while i < limit {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
        i += 8;
    }
    let mut tail = 0.0;
    while i < len {
        tail += a[i] * b[i];
        i += 1;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// Fused in-place vector update `y[i] += alpha * x[i]` (8-wide unrolled for SIMD FMA).
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    let len = x.len().min(y.len());
    let x = &x[..len];
    let y = &mut y[..len];
    let mut i = 0usize;
    let limit = len & !7;
    while i < limit {
        y[i] += alpha * x[i];
        y[i + 1] += alpha * x[i + 1];
        y[i + 2] += alpha * x[i + 2];
        y[i + 3] += alpha * x[i + 3];
        y[i + 4] += alpha * x[i + 4];
        y[i + 5] += alpha * x[i + 5];
        y[i + 6] += alpha * x[i + 6];
        y[i + 7] += alpha * x[i + 7];
        i += 8;
    }
    while i < len {
        y[i] += alpha * x[i];
        i += 1;
    }
}

/// Symmetric Jacobi eigendecomposition of a `k x k` real symmetric matrix `a = V diag(vals) V^T`.
///
/// Returns `(eigenvalues, eigenvectors_row_major)` where column `j` of `V` (`v[i * k + j]`)
/// is the unit eigenvector for `eigenvalues[j]`.
pub fn symmetric_eigen(a: &[f64], k: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.len() != k * k {
        return Err(PdslassoError::DimensionMismatch {
            expected: k * k,
            got: a.len(),
            context: "symmetric_eigen".to_string(),
        });
    }
    if k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut mat = a.to_vec();
    for i in 0..k {
        for j in 0..i {
            let avg = 0.5 * (mat[i * k + j] + mat[j * k + i]);
            mat[i * k + j] = avg;
            mat[j * k + i] = avg;
        }
    }
    let mut v = vec![0.0; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    let max_sweeps = (50 * k * k).max(100);
    for _ in 0..max_sweeps {
        let mut p_idx = 0usize;
        let mut q_idx = 0usize;
        let mut max_off = 0.0f64;
        for i in 0..k {
            for j in (i + 1)..k {
                let val = mat[i * k + j].abs();
                if val > max_off {
                    max_off = val;
                    p_idx = i;
                    q_idx = j;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
        let app = mat[p_idx * k + p_idx];
        let aqq = mat[q_idx * k + q_idx];
        let apq = mat[p_idx * k + q_idx];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        mat[p_idx * k + p_idx] = app - t * apq;
        mat[q_idx * k + q_idx] = aqq + t * apq;
        mat[p_idx * k + q_idx] = 0.0;
        mat[q_idx * k + p_idx] = 0.0;

        for r in 0..k {
            if r != p_idx && r != q_idx {
                let arp = mat[r * k + p_idx];
                let arq = mat[r * k + q_idx];
                let nrp = c * arp - s * arq;
                let nrq = s * arp + c * arq;
                mat[r * k + p_idx] = nrp;
                mat[p_idx * k + r] = nrp;
                mat[r * k + q_idx] = nrq;
                mat[q_idx * k + r] = nrq;
            }
            let vrp = v[r * k + p_idx];
            let vrq = v[r * k + q_idx];
            v[r * k + p_idx] = c * vrp - s * vrq;
            v[r * k + q_idx] = s * vrp + c * vrq;
        }
    }
    let vals: Vec<f64> = (0..k).map(|i| mat[i * k + i]).collect();
    Ok((vals, v))
}

/// Weighted dot product `sum_i w[i] * a[i] * b[i]`.
#[inline]
pub fn weighted_dot(a: &[f64], b: &[f64], w: &[f64]) -> f64 {
    let len = a.len().min(b.len()).min(w.len());
    let mut s = 0.0;
    for i in 0..len {
        s += w[i] * a[i] * b[i];
    }
    s
}

/// Squared Euclidean norm.
#[inline]
pub fn norm2_sq(a: &[f64]) -> f64 {
    dot(a, a)
}

/// Euclidean norm.
#[inline]
pub fn norm2(a: &[f64]) -> f64 {
    norm2_sq(a).sqrt()
}

/// Weighted mean and population standard deviation (`sqrt(sum w_i (x_i - mu)^2 / sum w_i)`).
pub fn weighted_mean_sd(x: &[f64], w: Option<&[f64]>) -> (f64, f64) {
    let n = x.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    match w {
        None => {
            let inv_n = 1.0 / (n as f64);
            let mean = x.iter().sum::<f64>() * inv_n;
            let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() * inv_n;
            (mean, var.sqrt())
        }
        Some(wt) => {
            let wsum: f64 = wt.iter().sum();
            if wsum <= 0.0 {
                return (0.0, 0.0);
            }
            let mean = x.iter().zip(wt.iter()).map(|(&v, &wi)| wi * v).sum::<f64>() / wsum;
            let var = x
                .iter()
                .zip(wt.iter())
                .map(|(&v, &wi)| wi * (v - mean) * (v - mean))
                .sum::<f64>()
                / wsum;
            (mean, var.sqrt())
        }
    }
}

/// Result of an OLS regression fit.
#[derive(Debug, Clone)]
pub struct OlsFit {
    /// Coefficient vector for `x_cols` (length `p`, zero if column dropped for collinearity).
    pub coef: Vec<f64>,
    /// Fitted intercept (`0.0` if `intercept == false`).
    pub intercept: f64,
    /// Residuals `y - y_hat`.
    pub residuals: Vec<f64>,
    /// Fitted values `y_hat`.
    pub fitted: Vec<f64>,
    /// Effective rank (including intercept if fitted).
    pub rank: usize,
    /// Residual degrees of freedom `n - rank`.
    pub df_resid: usize,
    /// Residual sum of squares (weighted if weights supplied).
    pub rss: f64,
    /// R-squared.
    pub r2: f64,
    /// Kept non-collinear column indices into `x_cols`.
    pub kept_cols: Vec<usize>,
    /// Inverse Gram matrix `(X_kept^T W X_kept)^{-1}` (including intercept row/col at index 0 if `intercept`), row-major `rank x rank`.
    pub xtx_inv: Vec<f64>,
    /// Hat-matrix diagonal `h_ii` (`None` if not requested or rank=0).
    pub leverage: Vec<f64>,
}

/// Solves a dense `k x k` linear system `A x = b` in place via partial-pivoted Gaussian elimination.
pub fn solve_linear_system(a: &mut [f64], b: &mut [f64], k: usize) -> Result<()> {
    if a.len() != k * k || b.len() != k {
        return Err(PdslassoError::DimensionMismatch {
            expected: k,
            got: b.len(),
            context: "solve_linear_system".to_string(),
        });
    }
    if k == 0 {
        return Ok(());
    }
    for col in 0..k {
        let mut pivot_row = col;
        let mut max_val = a[col * k + col].abs();
        for row in (col + 1)..k {
            let v = a[row * k + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if max_val <= 1e-14 {
            return Err(PdslassoError::SingularMatrix(format!(
                "singular matrix at pivot {col} (max_val={max_val:.3e})"
            )));
        }
        if pivot_row != col {
            for c in col..k {
                a.swap(col * k + c, pivot_row * k + c);
            }
            b.swap(col, pivot_row);
        }
        let piv = a[col * k + col];
        for row in (col + 1)..k {
            let factor = a[row * k + col] / piv;
            if factor == 0.0 {
                continue;
            }
            a[row * k + col] = 0.0;
            for c in (col + 1)..k {
                a[row * k + c] -= factor * a[col * k + c];
            }
            b[row] -= factor * b[col];
        }
    }
    for row in (0..k).rev() {
        let mut sum = b[row];
        for c in (row + 1)..k {
            sum -= a[row * k + c] * b[c];
        }
        b[row] = sum / a[row * k + row];
    }
    Ok(())
}

/// Inverts a symmetric or general `k x k` matrix via Gauss-Jordan with partial pivoting.
pub fn invert_matrix(a: &[f64], k: usize) -> Result<Vec<f64>> {
    if a.len() != k * k {
        return Err(PdslassoError::DimensionMismatch {
            expected: k * k,
            got: a.len(),
            context: "invert_matrix".to_string(),
        });
    }
    if k == 0 {
        return Ok(Vec::new());
    }
    let mut mat = a.to_vec();
    let mut inv = vec![0.0; k * k];
    for i in 0..k {
        inv[i * k + i] = 1.0;
    }
    for col in 0..k {
        let mut pivot_row = col;
        let mut max_val = mat[col * k + col].abs();
        for row in (col + 1)..k {
            let v = mat[row * k + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if max_val <= 1e-14 {
            return Err(PdslassoError::SingularMatrix(format!(
                "non-invertible matrix at pivot {col}"
            )));
        }
        if pivot_row != col {
            for c in 0..k {
                mat.swap(col * k + c, pivot_row * k + c);
                inv.swap(col * k + c, pivot_row * k + c);
            }
        }
        let piv = mat[col * k + col];
        for c in 0..k {
            mat[col * k + c] /= piv;
            inv[col * k + c] /= piv;
        }
        for row in 0..k {
            if row == col {
                continue;
            }
            let factor = mat[row * k + col];
            if factor == 0.0 {
                continue;
            }
            for c in 0..k {
                mat[row * k + c] -= factor * mat[col * k + c];
                inv[row * k + c] -= factor * inv[col * k + c];
            }
        }
    }
    Ok(inv)
}

/// Solves a symmetric positive-definite `k x k` system `A x = b` via Cholesky `L L^T`.
pub fn cholesky_solve(a: &[f64], b: &[f64], k: usize) -> Result<Vec<f64>> {
    if a.len() != k * k || b.len() != k {
        return Err(PdslassoError::DimensionMismatch {
            expected: k,
            got: b.len(),
            context: "cholesky_solve".to_string(),
        });
    }
    if k == 0 {
        return Ok(Vec::new());
    }
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = a[i * k + j];
            for m in 0..j {
                sum -= l[i * k + m] * l[j * k + m];
            }
            if i == j {
                if sum <= 1e-14 {
                    return Err(PdslassoError::SingularMatrix(format!(
                        "Cholesky non-PD at diagonal {i} ({sum:.3e})"
                    )));
                }
                l[i * k + j] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    let mut y = vec![0.0; k];
    for i in 0..k {
        let mut sum = b[i];
        for j in 0..i {
            sum -= l[i * k + j] * y[j];
        }
        y[i] = sum / l[i * k + i];
    }
    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let mut sum = y[i];
        for j in (i + 1)..k {
            sum -= l[j * k + i] * x[j];
        }
        x[i] = sum / l[i * k + i];
    }
    Ok(x)
}

/// Fast well-conditioned OLS via diagonally preconditioned Cholesky + 1-step iterative refinement.
/// Returns `None` if rank-deficient or ill-conditioned (falling back to column-pivoted MGS QR).
fn try_cholesky_ols_fast(
    x_cols: &[Vec<f64>],
    y: &[f64],
    weights: Option<&[f64]>,
    sqrt_w: &[f64],
    yw: &[f64],
    intercept: bool,
) -> Option<OlsFit> {
    let n = y.len();
    let p = x_cols.len();
    let offset = usize::from(intercept);
    let k = offset + p;

    // Build weighted views (zero column copy for unweighted case except intercept)
    let weighted_storage: Vec<Vec<f64>> = if weights.is_some() {
        let mut ws = Vec::with_capacity(k);
        if intercept {
            ws.push(sqrt_w.to_vec());
        }
        for col in x_cols {
            ws.push(
                col.iter()
                    .zip(sqrt_w.iter())
                    .map(|(&xij, &sw)| xij * sw)
                    .collect(),
            );
        }
        ws
    } else {
        Vec::new()
    };

    let ones_opt: Option<Vec<f64>> = if weights.is_none() && intercept {
        Some(vec![1.0; n])
    } else {
        None
    };

    let col_slice = |idx: usize| -> &[f64] {
        if weights.is_some() {
            &weighted_storage[idx]
        } else if intercept {
            if idx == 0 {
                ones_opt.as_deref().unwrap_or(&[])
            } else {
                &x_cols[idx - 1]
            }
        } else {
            &x_cols[idx]
        }
    };

    // Compute Gram G = X^T W X and rhs = X^T W y (parallelized when n * k >= 200_000)
    let mut gram = vec![0.0; k * k];
    let mut rhs = vec![0.0; k];
    let n_threads = if n * k * k >= 10_000_000 {
        std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1)
            .min(k)
    } else {
        1
    };

    if n_threads <= 1 {
        for a in 0..k {
            let ca = col_slice(a);
            rhs[a] = dot(ca, yw);
            for b in 0..=a {
                let d = dot(ca, col_slice(b));
                gram[a * k + b] = d;
                gram[b * k + a] = d;
            }
        }
    } else {
        // Compute rows of lower triangle + rhs in parallel
        let col_refs: Vec<&[f64]> = (0..k).map(&col_slice).collect();
        let mut rows: Vec<(f64, Vec<f64>)> = (0..k).map(|a| (0.0, vec![0.0; a + 1])).collect();
        std::thread::scope(|scope| {
            let chunk = k.div_ceil(n_threads);
            let mut handles = Vec::new();
            let mut offset_r = 0usize;
            for slice in rows.chunks_mut(chunk) {
                let start_a = offset_r;
                offset_r += slice.len();
                let cref = &col_refs;
                handles.push(scope.spawn(move || {
                    for (local, (r_slot, row_vec)) in slice.iter_mut().enumerate() {
                        let a = start_a + local;
                        let ca = cref[a];
                        *r_slot = dot(ca, yw);
                        for (b, slot) in row_vec.iter_mut().enumerate() {
                            *slot = dot(ca, cref[b]);
                        }
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        for (a, (ra, row_vec)) in rows.into_iter().enumerate() {
            rhs[a] = ra;
            for (b, v) in row_vec.into_iter().enumerate() {
                gram[a * k + b] = v;
                gram[b * k + a] = v;
            }
        }
    }

    // Diagonal preconditioning D^{-1/2} G D^{-1/2} for scale-invariant conditioning check
    let mut d_inv = vec![0.0; k];
    for a in 0..k {
        let diag = gram[a * k + a];
        if !diag.is_finite() || diag <= 1e-13 {
            return None;
        }
        d_inv[a] = 1.0 / diag.sqrt();
    }

    let mut l_mat = vec![0.0; k * k];
    let mut min_l = f64::INFINITY;
    for i in 0..k {
        for j in 0..=i {
            let mut sum = gram[i * k + j] * d_inv[i] * d_inv[j];
            for m in 0..j {
                sum -= l_mat[i * k + m] * l_mat[j * k + m];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-10 {
                    return None;
                }
                let s = sum.sqrt();
                if s < min_l {
                    min_l = s;
                }
                l_mat[i * k + j] = s;
            } else {
                l_mat[i * k + j] = sum / l_mat[j * k + j];
            }
        }
    }
    // Condition guard: if scaled Cholesky diagonal drops below 1e-5, fall back to pivoted QR
    if min_l < 1e-5 {
        return None;
    }

    // Helper: solve G x = b using scaled Cholesky L L^T
    let solve_with_l = |b_vec: &[f64]| -> Vec<f64> {
        let mut z = vec![0.0; k];
        for i in 0..k {
            let mut s = b_vec[i] * d_inv[i];
            for j in 0..i {
                s -= l_mat[i * k + j] * z[j];
            }
            z[i] = s / l_mat[i * k + i];
        }
        let mut x = vec![0.0; k];
        for i in (0..k).rev() {
            let mut s = z[i];
            for j in (i + 1)..k {
                s -= l_mat[j * k + i] * x[j];
            }
            x[i] = s / l_mat[i * k + i];
        }
        for i in 0..k {
            x[i] *= d_inv[i];
        }
        x
    };

    let mut theta = solve_with_l(&rhs);

    // Compute fitted values & residuals + 1 step of iterative refinement for full QR-level precision
    let mut rw = yw.to_vec();
    for (a, &th_a) in theta.iter().enumerate().take(k) {
        if th_a != 0.0 {
            axpy(-th_a, col_slice(a), &mut rw);
        }
    }
    let mut grad_r = vec![0.0; k];
    for (a, slot) in grad_r.iter_mut().enumerate().take(k) {
        *slot = dot(col_slice(a), &rw);
    }
    let delta = solve_with_l(&grad_r);
    for a in 0..k {
        if !delta[a].is_finite() {
            return None;
        }
        theta[a] += delta[a];
    }

    let intercept_val = if intercept { theta[0] } else { 0.0 };
    let coef: Vec<f64> = theta[offset..].to_vec();
    let kept_cols: Vec<usize> = (0..p).collect();

    let mut fitted = vec![intercept_val; n];
    for j in 0..p {
        let b = coef[j];
        if b != 0.0 {
            axpy(b, &x_cols[j], &mut fitted);
        }
    }
    let mut residuals = vec![0.0; n];
    let mut rss = 0.0;
    let mut y_mean = 0.0;
    let mut w_sum = 0.0;
    if let Some(w) = weights {
        for i in 0..n {
            let r = y[i] - fitted[i];
            residuals[i] = r;
            rss += w[i] * r * r;
            y_mean += w[i] * y[i];
            w_sum += w[i];
        }
    } else {
        for i in 0..n {
            let r = y[i] - fitted[i];
            residuals[i] = r;
            rss += r * r;
            y_mean += y[i];
        }
        w_sum = n as f64;
    }
    let tss = if w_sum > 0.0 {
        let ym = y_mean / w_sum;
        if let Some(w) = weights {
            y.iter()
                .zip(w.iter())
                .map(|(&yi, &wi)| {
                    let d = if intercept { yi - ym } else { yi };
                    wi * d * d
                })
                .sum::<f64>()
        } else {
            y.iter()
                .map(|&yi| {
                    let d = if intercept { yi - ym } else { yi };
                    d * d
                })
                .sum::<f64>()
        }
    } else {
        0.0
    };
    let r2 = if tss > 1e-15 {
        (1.0 - rss / tss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Compute (X^T W X)^{-1} = D^{-1/2} L^{-T} L^{-1} D^{-1/2}
    let mut l_inv = vec![0.0; k * k];
    for j in 0..k {
        l_inv[j * k + j] = 1.0 / l_mat[j * k + j];
        for i in (j + 1)..k {
            let mut sum = 0.0;
            for m in j..i {
                sum -= l_mat[i * k + m] * l_inv[m * k + j];
            }
            l_inv[i * k + j] = sum / l_mat[i * k + i];
        }
    }
    let mut xtx_inv = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = 0.0;
            for m in i.max(j)..k {
                sum += l_inv[m * k + i] * l_inv[m * k + j];
            }
            let v = sum * d_inv[i] * d_inv[j];
            xtx_inv[i * k + j] = v;
            xtx_inv[j * k + i] = v;
        }
    }

    Some(OlsFit {
        coef,
        intercept: intercept_val,
        residuals,
        fitted,
        rank: k,
        df_resid: n.saturating_sub(k),
        rss,
        r2,
        kept_cols,
        xtx_inv,
        leverage: Vec::new(),
    })
}

/// Computes weighted/unweighted OLS via column-pivoted modified Gram-Schmidt QR (with fast
/// diagonally-preconditioned Cholesky + iterative refinement for large well-conditioned designs).
///
/// When `compute_leverage` is true, returns hat-matrix diagonals `h_ii` in `OlsFit::leverage`.
pub fn ols_fit(
    x_cols: &[Vec<f64>],
    y: &[f64],
    weights: Option<&[f64]>,
    intercept: bool,
    compute_leverage: bool,
) -> Result<OlsFit> {
    let (n, p) = validate_xy(y, x_cols)?;
    let sqrt_w: Vec<f64> = match weights {
        Some(w) => {
            if w.len() != n {
                return Err(PdslassoError::DimensionMismatch {
                    expected: n,
                    got: w.len(),
                    context: "ols_fit weights".to_string(),
                });
            }
            let mut sw = Vec::with_capacity(n);
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() || wi < 0.0 {
                    return Err(PdslassoError::InvalidInput(format!(
                        "weight[{i}]={wi} must be finite and >= 0"
                    )));
                }
                sw.push(wi.sqrt());
            }
            sw
        }
        None => vec![1.0; n],
    };

    let yw: Vec<f64> = y
        .iter()
        .zip(sqrt_w.iter())
        .map(|(&yi, &sw)| yi * sw)
        .collect();

    // Fast-path Cholesky-QR with 1-step iterative refinement for large well-conditioned designs
    // (`n >= 2048`, `k <= 160`, `!compute_leverage`); automatically falls back to exact
    // column-pivoted MGS QR whenever the design is rank-deficient or ill-conditioned.
    let max_k = p + usize::from(intercept);
    if !compute_leverage && n >= 2048 && max_k > 0 && max_k <= 160 {
        if let Some(fast_fit) = try_cholesky_ols_fast(x_cols, y, weights, &sqrt_w, &yw, intercept) {
            return Ok(fast_fit);
        }
    }

    let mut candidate_cols: Vec<(Option<usize>, Vec<f64>)> = Vec::with_capacity(p + 1);
    if intercept {
        candidate_cols.push((None, sqrt_w.clone()));
    }
    for (j, col) in x_cols.iter().enumerate() {
        let wcol: Vec<f64> = col
            .iter()
            .zip(sqrt_w.iter())
            .map(|(&xij, &sw)| xij * sw)
            .collect();
        candidate_cols.push((Some(j), wcol));
    }

    // Column-pivoted Modified Gram-Schmidt QR (Businger-Golub norm pivoting with
    // unpivoted intercept at position 0 if requested) for rank-deficient numerical stability.
    let max_k = candidate_cols.len();
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(max_k);
    let mut kept_orig: Vec<Option<usize>> = Vec::with_capacity(max_k);
    let mut r_cols: Vec<Vec<f64>> = Vec::with_capacity(max_k);

    let mut work_cols: Vec<Vec<f64>> = candidate_cols.iter().map(|(_, c)| c.clone()).collect();
    let orig_norms: Vec<f64> = work_cols.iter().map(|c| norm2(c)).collect();
    let mut rem_norms_sq: Vec<f64> = orig_norms.iter().map(|&nm| nm * nm).collect();
    let mut used = vec![false; max_k];

    let max_orig_norm = orig_norms.iter().copied().fold(0.0f64, f64::max);

    for step in 0..max_k {
        if q_cols.len() >= n {
            break;
        }
        // Keep intercept first if present; pivot remaining columns by largest residual norm
        let piv_opt = if step == 0 && intercept && !used[0] && orig_norms[0] > 1e-13 {
            Some(0usize)
        } else {
            let mut best_idx = None;
            let mut best_sq = 0.0f64;
            for idx in 0..max_k {
                if !used[idx] && rem_norms_sq[idx] > best_sq {
                    best_sq = rem_norms_sq[idx];
                    best_idx = Some(idx);
                }
            }
            best_idx
        };
        let Some(piv) = piv_opt else {
            break;
        };
        used[piv] = true;

        let orig_norm = orig_norms[piv];
        if orig_norm <= 1e-13 {
            continue;
        }
        let mut v = candidate_cols[piv].1.clone();
        let k_cur = q_cols.len();
        let mut r_col = vec![0.0; k_cur + 1];
        // Two passes of MGS against existing Q basis for machine-precision orthogonality
        for _ in 0..2 {
            for (q_idx, q) in q_cols.iter().enumerate() {
                let proj = dot(q, &v);
                r_col[q_idx] += proj;
                axpy(-proj, q, &mut v);
            }
        }
        let rem_norm = norm2(&v);
        if rem_norm <= 1e-10 * orig_norm || rem_norm <= 1e-12 * max_orig_norm {
            continue;
        }
        let inv_norm = 1.0 / rem_norm;
        for vi in &mut v {
            *vi *= inv_norm;
        }
        r_col[k_cur] = rem_norm;

        // Orthogonalize remaining candidate work columns against new q to keep pivot norms exact
        for idx in 0..max_k {
            if !used[idx] && orig_norms[idx] > 1e-13 {
                let proj = dot(&v, &work_cols[idx]);
                axpy(-proj, &v, &mut work_cols[idx]);
                rem_norms_sq[idx] = norm2_sq(&work_cols[idx]);
            }
        }

        q_cols.push(v);
        kept_orig.push(candidate_cols[piv].0);
        r_cols.push(r_col);
    }

    let rank = q_cols.len();
    let mut qty = Vec::with_capacity(rank);
    for q in &q_cols {
        qty.push(dot(q, &yw));
    }

    // Back-substitution on R * theta = Q^T y
    let mut theta = vec![0.0; rank];
    for i in (0..rank).rev() {
        let mut s = qty[i];
        for j in (i + 1)..rank {
            s -= r_cols[j][i] * theta[j];
        }
        theta[i] = s / r_cols[i][i];
    }

    let mut intercept_val = 0.0;
    let mut coef = vec![0.0; p];
    let mut kept_cols = Vec::new();
    for (idx, orig) in kept_orig.iter().enumerate() {
        match orig {
            None => intercept_val = theta[idx],
            Some(j) => {
                coef[*j] = theta[idx];
                kept_cols.push(*j);
            }
        }
    }

    let mut fitted = vec![intercept_val; n];
    for j in 0..p {
        let b = coef[j];
        if b != 0.0 {
            for i in 0..n {
                fitted[i] += b * x_cols[j][i];
            }
        }
    }
    let mut residuals = vec![0.0; n];
    let mut rss = 0.0;
    let mut y_mean = 0.0;
    let mut w_sum = 0.0;
    for i in 0..n {
        let wi = sqrt_w[i] * sqrt_w[i];
        residuals[i] = y[i] - fitted[i];
        rss += wi * residuals[i] * residuals[i];
        y_mean += wi * y[i];
        w_sum += wi;
    }
    let tss = if w_sum > 0.0 {
        let ym = y_mean / w_sum;
        y.iter()
            .enumerate()
            .map(|(i, &yi)| {
                let wi = sqrt_w[i] * sqrt_w[i];
                let d = if intercept { yi - ym } else { yi };
                wi * d * d
            })
            .sum::<f64>()
    } else {
        0.0
    };
    let r2 = if tss > 1e-15 {
        (1.0 - rss / tss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Compute R^{-1} and (X^T W X)^{-1} = R^{-1} R^{-T}
    let mut r_inv = vec![0.0; rank * rank];
    for j in 0..rank {
        r_inv[j * rank + j] = 1.0 / r_cols[j][j];
        for i in (0..j).rev() {
            let mut sum = 0.0;
            for k in (i + 1)..=j {
                sum -= r_cols[k][i] * r_inv[k * rank + j];
            }
            r_inv[i * rank + j] = sum / r_cols[i][i];
        }
    }
    let mut xtx_inv = vec![0.0; rank * rank];
    for i in 0..rank {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in i.max(j)..rank {
                sum += r_inv[i * rank + k] * r_inv[j * rank + k];
            }
            xtx_inv[i * rank + j] = sum;
            xtx_inv[j * rank + i] = sum;
        }
    }

    let leverage = if compute_leverage {
        let mut h = vec![0.0; n];
        for q in &q_cols {
            for i in 0..n {
                h[i] += q[i] * q[i];
            }
        }
        h
    } else {
        Vec::new()
    };

    Ok(OlsFit {
        coef,
        intercept: intercept_val,
        residuals,
        fitted,
        rank,
        df_resid: n.saturating_sub(rank),
        rss,
        r2,
        kept_cols,
        xtx_inv,
        leverage,
    })
}

/// Computes sandwich covariance `V` (row-major `rank x rank`) from an `OlsFit` and `VceType`.
///
/// The row/column order matches `OlsFit::xtx_inv` (intercept at 0 if fitted, followed by `kept_cols`).
pub fn ols_vcov(
    fit: &OlsFit,
    x_cols: &[Vec<f64>],
    has_intercept: bool,
    vce: VceType,
    clusters: Option<&[usize]>,
) -> Result<Vec<f64>> {
    let n = fit.residuals.len();
    let k = fit.rank;
    if k == 0 {
        return Ok(Vec::new());
    }
    if fit.df_resid == 0 {
        return Err(PdslassoError::SingularMatrix(
            "zero residual degrees of freedom for covariance estimation".to_string(),
        ));
    }

    if vce == VceType::Homoskedastic {
        let s2 = fit.rss / (fit.df_resid as f64);
        return Ok(fit.xtx_inv.iter().map(|&v| v * s2).collect());
    }

    // Build effective design columns corresponding to `fit.xtx_inv`
    let mut eff_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    if has_intercept && k > fit.kept_cols.len() {
        eff_cols.push(vec![1.0; n]);
    }
    for &j in &fit.kept_cols {
        eff_cols.push(x_cols[j].clone());
    }
    if eff_cols.len() != k {
        return Err(PdslassoError::DimensionMismatch {
            expected: k,
            got: eff_cols.len(),
            context: "ols_vcov effective columns".to_string(),
        });
    }

    let mut meat = vec![0.0; k * k];
    match vce {
        VceType::Hc0 | VceType::Hc1 | VceType::Hc2 | VceType::Hc3 => {
            if matches!(vce, VceType::Hc2 | VceType::Hc3) && fit.leverage.len() != n {
                return Err(PdslassoError::InvalidInput(
                    "HC2/HC3 requires leverage vector".to_string(),
                ));
            }
            let hc1_scale = if vce == VceType::Hc1 {
                (n as f64) / (fit.df_resid as f64)
            } else {
                1.0
            };
            // Cache-friendly column-major weighted Gram: scale each column by sqrt(factor_i)
            let sqrt_f: Vec<f64> = fit
                .residuals
                .iter()
                .enumerate()
                .map(|(i, &ei)| match vce {
                    VceType::Hc0 => ei.abs(),
                    VceType::Hc1 => hc1_scale.sqrt() * ei.abs(),
                    VceType::Hc2 => ei.abs() / (1.0 - fit.leverage[i]).max(1e-10).sqrt(),
                    VceType::Hc3 => ei.abs() / (1.0 - fit.leverage[i]).max(1e-10),
                    _ => ei.abs(),
                })
                .collect();
            let w_cols: Vec<Vec<f64>> = eff_cols
                .iter()
                .map(|col| {
                    col.iter()
                        .zip(sqrt_f.iter())
                        .map(|(&xij, &sf)| xij * sf)
                        .collect()
                })
                .collect();
            for a in 0..k {
                for b in 0..=a {
                    let v = dot(&w_cols[a], &w_cols[b]);
                    meat[a * k + b] = v;
                    meat[b * k + a] = v;
                }
            }
        }
        VceType::Cluster => {
            let cl = clusters.ok_or_else(|| {
                PdslassoError::InvalidInput("VceType::Cluster requires cluster IDs".to_string())
            })?;
            let (mapped, g_count) = remap_ids(cl);
            if g_count < 2 {
                return Err(PdslassoError::InvalidInput(
                    "Cluster VCE requires at least 2 clusters".to_string(),
                ));
            }
            let mut scores = vec![0.0; g_count * k];
            for i in 0..n {
                let g = mapped[i];
                let ei = fit.residuals[i];
                for a in 0..k {
                    scores[g * k + a] += eff_cols[a][i] * ei;
                }
            }
            let dof_adj = ((g_count as f64) / ((g_count - 1) as f64))
                * (((n - 1) as f64) / (fit.df_resid as f64));
            for g in 0..g_count {
                for a in 0..k {
                    let sa = dof_adj * scores[g * k + a];
                    for b in 0..=a {
                        meat[a * k + b] += sa * scores[g * k + b];
                    }
                }
            }
            for a in 0..k {
                for b in 0..a {
                    meat[b * k + a] = meat[a * k + b];
                }
            }
        }
        VceType::Crv2 | VceType::Crv3 => {
            let cl = clusters.ok_or_else(|| {
                PdslassoError::InvalidInput("CRV2/CRV3 VCE requires cluster IDs".to_string())
            })?;
            let (mapped, g_count) = remap_ids(cl);
            if g_count < 2 {
                return Err(PdslassoError::InvalidInput(
                    "CRV2/CRV3 VCE requires at least 2 clusters".to_string(),
                ));
            }
            // Build X^T X and symmetric square roots B^{1/2} = (X^T X)^{-1/2}, B^{-1/2} = (X^T X)^{1/2}
            let (b_vals, b_vecs) = symmetric_eigen(&fit.xtx_inv, k)?;
            let mut b_sqrt = vec![0.0; k * k];
            let mut b_inv_sqrt = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..=i {
                    let mut s_pos = 0.0;
                    let mut s_inv = 0.0;
                    for m in 0..k {
                        let ev = b_vals[m].max(1e-15);
                        let vi = b_vecs[i * k + m];
                        let vj = b_vecs[j * k + m];
                        s_pos += vi * ev.sqrt() * vj;
                        s_inv += vi * (1.0 / ev.sqrt()) * vj;
                    }
                    b_sqrt[i * k + j] = s_pos;
                    b_sqrt[j * k + i] = s_pos;
                    b_inv_sqrt[i * k + j] = s_inv;
                    b_inv_sqrt[j * k + i] = s_inv;
                }
            }

            // Accumulate per-cluster Gram matrices G_g = X_g^T X_g and scores s_g = X_g^T e_g
            let mut g_grams = vec![0.0; g_count * k * k];
            let mut g_scores = vec![0.0; g_count * k];
            for i in 0..n {
                let g = mapped[i];
                let ei = fit.residuals[i];
                let gram_off = g * k * k;
                let sc_off = g * k;
                for a in 0..k {
                    let xa = eff_cols[a][i];
                    g_scores[sc_off + a] += xa * ei;
                    for b in 0..=a {
                        g_grams[gram_off + a * k + b] += xa * eff_cols[b][i];
                    }
                }
            }
            for g in 0..g_count {
                let gram_off = g * k * k;
                for a in 0..k {
                    for b in 0..a {
                        g_grams[gram_off + b * k + a] = g_grams[gram_off + a * k + b];
                    }
                }
            }

            // For each cluster g:
            // A_g = B^{1/2} G_g B^{1/2} = Q_g diag(lam) Q_g^T (eigenvalues of H_gg)
            // CRV2: s_tilde_g = B^{-1/2} Q_g (I - lam)^{-1/2} Q_g^T B^{1/2} s_g
            // CRV3 (MNW 2023): s_tilde_g = B^{-1/2} Q_g (I - lam)^{-1} Q_g^T B^{1/2} s_g, scaled by (G-1)/G
            let outer_scale = if vce == VceType::Crv3 {
                ((g_count - 1) as f64) / (g_count as f64)
            } else {
                1.0
            };
            let mut tmp_m = vec![0.0; k * k];
            let mut a_g = vec![0.0; k * k];
            let mut u_vec = vec![0.0; k];
            let mut q_u = vec![0.0; k];
            let mut mid = vec![0.0; k];
            let mut s_adj = vec![0.0; k];

            for g in 0..g_count {
                let gram = &g_grams[g * k * k..(g + 1) * k * k];
                let sc = &g_scores[g * k..(g + 1) * k];

                // tmp_m = B^{1/2} * G_g
                for i in 0..k {
                    for j in 0..k {
                        let mut s = 0.0;
                        for m in 0..k {
                            s += b_sqrt[i * k + m] * gram[m * k + j];
                        }
                        tmp_m[i * k + j] = s;
                    }
                }
                // a_g = tmp_m * B^{1/2}
                for i in 0..k {
                    for j in 0..=i {
                        let mut s = 0.0;
                        for m in 0..k {
                            s += tmp_m[i * k + m] * b_sqrt[m * k + j];
                        }
                        a_g[i * k + j] = s;
                        a_g[j * k + i] = s;
                    }
                }

                let (lams, q_g) = symmetric_eigen(&a_g, k)?;

                // u_vec = B^{1/2} s_g
                for i in 0..k {
                    let mut s = 0.0;
                    for j in 0..k {
                        s += b_sqrt[i * k + j] * sc[j];
                    }
                    u_vec[i] = s;
                }
                // q_u = Q_g^T u_vec, scaled by (1 - lam_m)^{-1/2} (CRV2) or (1 - lam_m)^{-1} (CRV3)
                for m in 0..k {
                    let mut s = 0.0;
                    for i in 0..k {
                        s += q_g[i * k + m] * u_vec[i];
                    }
                    let one_minus = 1.0 - lams[m];
                    let mult = if one_minus > 1e-10 {
                        if vce == VceType::Crv2 {
                            1.0 / one_minus.sqrt()
                        } else {
                            1.0 / one_minus
                        }
                    } else {
                        0.0
                    };
                    q_u[m] = s * mult;
                }
                // mid = Q_g q_u
                for i in 0..k {
                    let mut s = 0.0;
                    for m in 0..k {
                        s += q_g[i * k + m] * q_u[m];
                    }
                    mid[i] = s;
                }
                // s_adj = B^{-1/2} mid
                for i in 0..k {
                    let mut s = 0.0;
                    for j in 0..k {
                        s += b_inv_sqrt[i * k + j] * mid[j];
                    }
                    s_adj[i] = s;
                }
                for a in 0..k {
                    let sa = outer_scale * s_adj[a];
                    for b in 0..=a {
                        meat[a * k + b] += sa * s_adj[b];
                    }
                }
            }
            for a in 0..k {
                for b in 0..a {
                    meat[b * k + a] = meat[a * k + b];
                }
            }
        }
        VceType::Hac { lags } => {
            let max_lag = lags
                .unwrap_or_else(|| (4.0 * ((n as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize)
                .min(n.saturating_sub(1));
            let scale = (n as f64) / (fit.df_resid as f64);
            // Precompute score vectors s_i[a] = eff_cols[a][i] * e_i
            let mut s_mat = vec![0.0; n * k];
            for i in 0..n {
                let ei = fit.residuals[i];
                for a in 0..k {
                    s_mat[i * k + a] = eff_cols[a][i] * ei;
                }
            }
            // Lag 0
            for i in 0..n {
                let row = &s_mat[i * k..(i + 1) * k];
                for a in 0..k {
                    let sa = row[a];
                    for b in 0..=a {
                        meat[a * k + b] += sa * row[b];
                    }
                }
            }
            // Bartlett kernel lags 1..=max_lag
            for l in 1..=max_lag {
                let w_l = 1.0 - (l as f64) / ((max_lag + 1) as f64);
                for i in l..n {
                    let ri = &s_mat[i * k..(i + 1) * k];
                    let rj = &s_mat[(i - l) * k..(i - l + 1) * k];
                    for a in 0..k {
                        for b in 0..=a {
                            meat[a * k + b] += w_l * (ri[a] * rj[b] + rj[a] * ri[b]);
                        }
                    }
                }
            }
            for a in 0..k {
                for b in 0..=a {
                    let v = scale * meat[a * k + b];
                    meat[a * k + b] = v;
                    meat[b * k + a] = v;
                }
            }
        }
        VceType::WildBootstrap { reps, seed } => {
            let b_reps = reps.max(99);
            let mut rng = SplitMix64::new(seed);
            let mapped_cl = clusters.map(remap_ids);
            let mut scores_b = vec![0.0; k];
            let mut mult_g = mapped_cl
                .as_ref()
                .map(|(_, g_cnt)| vec![0.0; *g_cnt])
                .unwrap_or_default();
            for _ in 0..b_reps {
                scores_b.fill(0.0);
                if let Some((ref cl_ids, _)) = mapped_cl {
                    for m in &mut mult_g {
                        *m = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                    }
                    for i in 0..n {
                        let w_e = mult_g[cl_ids[i]] * fit.residuals[i];
                        for a in 0..k {
                            scores_b[a] += eff_cols[a][i] * w_e;
                        }
                    }
                } else {
                    for i in 0..n {
                        let rad = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                        let w_e = rad * fit.residuals[i];
                        for a in 0..k {
                            scores_b[a] += eff_cols[a][i] * w_e;
                        }
                    }
                }
                for a in 0..k {
                    for b in 0..=a {
                        meat[a * k + b] += scores_b[a] * scores_b[b];
                    }
                }
            }
            let inv_b = 1.0 / (b_reps as f64);
            for a in 0..k {
                for b in 0..=a {
                    let v = meat[a * k + b] * inv_b;
                    meat[a * k + b] = v;
                    meat[b * k + a] = v;
                }
            }
        }
        VceType::Homoskedastic => {}
    }

    // Sandwich: B * meat * B where B = xtx_inv
    let mut tmp = vec![0.0; k * k];
    for a in 0..k {
        for c in 0..k {
            let mut s = 0.0;
            for b in 0..k {
                s += fit.xtx_inv[a * k + b] * meat[b * k + c];
            }
            tmp[a * k + c] = s;
        }
    }
    let mut vcov = vec![0.0; k * k];
    for a in 0..k {
        for d in 0..=a {
            let mut s = 0.0;
            for c in 0..k {
                s += tmp[a * k + c] * fit.xtx_inv[c * k + d];
            }
            vcov[a * k + d] = s;
            vcov[d * k + a] = s;
        }
    }
    Ok(vcov)
}

/// Solves Ridge regression: `min_{b0, b} (1/(2n)) sum_i (y_i - b0 - x_i^T b)^2 + (lambda/2) ||b||_2^2`.
///
/// Uses Cholesky on `X^T X + n * lambda * I` when `p <= n` and dual Woodbury
/// `(X X^T + n * lambda * I)^{-1}` when `p > n`.
pub fn ridge_closed_form(
    x_cols: &[Vec<f64>],
    y: &[f64],
    lambda: f64,
    intercept: bool,
) -> Result<(f64, Vec<f64>)> {
    let (n, p) = validate_xy(y, x_cols)?;
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(PdslassoError::InvalidInput(format!(
            "ridge lambda={lambda} must be >= 0"
        )));
    }
    if p == 0 {
        let b0 = if intercept {
            y.iter().sum::<f64>() / (n as f64)
        } else {
            0.0
        };
        return Ok((b0, Vec::new()));
    }

    let inv_n = 1.0 / (n as f64);
    let y_mean = if intercept {
        y.iter().sum::<f64>() * inv_n
    } else {
        0.0
    };
    let yc: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();

    let mut x_means = vec![0.0; p];
    let xc: Vec<Vec<f64>> = if intercept {
        x_cols
            .iter()
            .enumerate()
            .map(|(j, col)| {
                let m = col.iter().sum::<f64>() * inv_n;
                x_means[j] = m;
                col.iter().map(|&v| v - m).collect()
            })
            .collect()
    } else {
        x_cols.to_vec()
    };

    let pen = (n as f64) * lambda;
    let coef = if pen == 0.0 {
        ols_fit(&xc, &yc, None, false, false)?.coef
    } else if p <= n {
        let mut xtx = vec![0.0; p * p];
        let mut xty = vec![0.0; p];
        for j in 0..p {
            xty[j] = dot(&xc[j], &yc);
            xtx[j * p + j] = norm2_sq(&xc[j]) + pen;
            for k in 0..j {
                let d = dot(&xc[j], &xc[k]);
                xtx[j * p + k] = d;
                xtx[k * p + j] = d;
            }
        }
        cholesky_solve(&xtx, &xty, p)?
    } else {
        // Dual formulation: (X X^T + pen * I) alpha = yc; beta = X^T alpha
        let mut xxt = vec![0.0; n * n];
        for col in &xc {
            for i in 0..n {
                let xi = col[i];
                if xi == 0.0 {
                    continue;
                }
                for k in 0..=i {
                    xxt[i * n + k] += xi * col[k];
                }
            }
        }
        for i in 0..n {
            xxt[i * n + i] += pen;
            for k in 0..i {
                xxt[k * n + i] = xxt[i * n + k];
            }
        }
        let alpha = cholesky_solve(&xxt, &yc, n)?;
        xc.iter().map(|col| dot(col, &alpha)).collect()
    };

    let mut b0 = y_mean;
    if intercept {
        for j in 0..p {
            b0 -= x_means[j] * coef[j];
        }
    } else {
        b0 = 0.0;
    }
    Ok((b0, coef))
}

/// Absorbs multi-way high-dimensional fixed effects (`fe_ids`) from every vector in `targets`
/// via symmetric Halperin-Kaczmarz alternating projections.
pub fn absorb_hdfe(
    fe_ids: &[Vec<usize>],
    targets: &mut [Vec<f64>],
    weights: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<usize> {
    if fe_ids.is_empty() || targets.is_empty() {
        return Ok(0);
    }
    let n = targets[0].len();
    for (idx, t) in targets.iter().enumerate() {
        if t.len() != n {
            return Err(PdslassoError::DimensionMismatch {
                expected: n,
                got: t.len(),
                context: format!("absorb_hdfe target[{idx}]"),
            });
        }
    }
    let mut mapped_fe = Vec::with_capacity(fe_ids.len());
    let mut fe_counts = Vec::with_capacity(fe_ids.len());
    for (d, ids) in fe_ids.iter().enumerate() {
        if ids.len() != n {
            return Err(PdslassoError::DimensionMismatch {
                expected: n,
                got: ids.len(),
                context: format!("absorb_hdfe fe_ids[{d}]"),
            });
        }
        let (m, cnt) = remap_ids(ids);
        mapped_fe.push(m);
        fe_counts.push(cnt);
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(PdslassoError::DimensionMismatch {
                expected: n,
                got: w.len(),
                context: "absorb_hdfe weights".to_string(),
            });
        }
    }

    let m_dims = mapped_fe.len();
    if m_dims == 1 {
        let g_cnt = fe_counts[0];
        let ids = &mapped_fe[0];
        let mut sums = vec![0.0; g_cnt];
        let mut wsums = vec![0.0; g_cnt];
        match weights {
            Some(w) => {
                for i in 0..n {
                    wsums[ids[i]] += w[i];
                }
            }
            None => {
                for &g in ids {
                    wsums[g] += 1.0;
                }
            }
        }
        for col in targets.iter_mut() {
            sums.fill(0.0);
            match weights {
                Some(w) => {
                    for i in 0..n {
                        sums[ids[i]] += w[i] * col[i];
                    }
                }
                None => {
                    for i in 0..n {
                        sums[ids[i]] += col[i];
                    }
                }
            }
            for i in 0..n {
                let g = ids[i];
                if wsums[g] > 0.0 {
                    col[i] -= sums[g] / wsums[g];
                }
            }
        }
        return Ok(1);
    }

    // Precompute group weight denominators per FE dimension
    let mut denom_per_dim: Vec<Vec<f64>> = Vec::with_capacity(m_dims);
    for d in 0..m_dims {
        let mut wsums = vec![0.0; fe_counts[d]];
        match weights {
            Some(w) => {
                for i in 0..n {
                    wsums[mapped_fe[d][i]] += w[i];
                }
            }
            None => {
                for &g in &mapped_fe[d] {
                    wsums[g] += 1.0;
                }
            }
        }
        denom_per_dim.push(wsums);
    }

    let max_g = fe_counts.iter().copied().max().unwrap_or(0);
    let mut sums = vec![0.0; max_g];
    let mut max_iters_used = 0usize;

    for col in targets.iter_mut() {
        let mut iters = 0usize;
        for it in 0..max_iter {
            iters = it + 1;
            let mut max_delta = 0.0f64;
            // Forward then backward sweep (symmetric projection)
            for d in (0..m_dims).chain((0..m_dims.saturating_sub(1)).rev()) {
                let g_cnt = fe_counts[d];
                let ids = &mapped_fe[d];
                let denoms = &denom_per_dim[d];
                sums[..g_cnt].fill(0.0);
                match weights {
                    Some(w) => {
                        for i in 0..n {
                            sums[ids[i]] += w[i] * col[i];
                        }
                    }
                    None => {
                        for i in 0..n {
                            sums[ids[i]] += col[i];
                        }
                    }
                }
                for g in 0..g_cnt {
                    if denoms[g] > 0.0 {
                        sums[g] /= denoms[g];
                    }
                }
                for i in 0..n {
                    let delta = sums[ids[i]];
                    col[i] -= delta;
                    let ad = delta.abs();
                    if ad > max_delta {
                        max_delta = ad;
                    }
                }
            }
            if max_delta <= tol {
                break;
            }
        }
        if iters > max_iters_used {
            max_iters_used = iters;
        }
    }
    Ok(max_iters_used)
}

/// Projects unpenalized controls (and intercept when `intercept == true`) out of every column in `targets`.
pub fn partial_out_controls(
    controls: &[Vec<f64>],
    targets: &mut [Vec<f64>],
    weights: Option<&[f64]>,
    intercept: bool,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }
    let n = targets[0].len();
    if controls.is_empty() && !intercept {
        return Ok(());
    }
    let sqrt_w: Vec<f64> = match weights {
        Some(w) => {
            if w.len() != n {
                return Err(PdslassoError::DimensionMismatch {
                    expected: n,
                    got: w.len(),
                    context: "partial_out_controls weights".to_string(),
                });
            }
            w.iter().map(|&wi| wi.sqrt()).collect()
        }
        None => vec![1.0; n],
    };

    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(controls.len() + 1);
    if intercept {
        let mut q0 = sqrt_w.clone();
        let nrm = norm2(&q0);
        if nrm > 1e-13 {
            let inv = 1.0 / nrm;
            for v in &mut q0 {
                *v *= inv;
            }
            q_cols.push(q0);
        }
    }
    for (idx, c) in controls.iter().enumerate() {
        if c.len() != n {
            return Err(PdslassoError::DimensionMismatch {
                expected: n,
                got: c.len(),
                context: format!("partial_out_controls[{idx}]"),
            });
        }
        let mut v: Vec<f64> = c
            .iter()
            .zip(sqrt_w.iter())
            .map(|(&ci, &sw)| ci * sw)
            .collect();
        let orig = norm2(&v);
        if orig <= 1e-13 {
            continue;
        }
        for _ in 0..2 {
            for q in &q_cols {
                let p = dot(q, &v);
                for i in 0..n {
                    v[i] -= p * q[i];
                }
            }
        }
        let rem = norm2(&v);
        if rem > 1e-10 * orig {
            let inv = 1.0 / rem;
            for vi in &mut v {
                *vi *= inv;
            }
            q_cols.push(v);
        }
    }

    for col in targets.iter_mut() {
        if col.len() != n {
            return Err(PdslassoError::DimensionMismatch {
                expected: n,
                got: col.len(),
                context: "partial_out_controls target".to_string(),
            });
        }
        // Project sqrt(w) * col onto Q, then divide residual by sqrt(w) (when w > 0)
        let mut yw: Vec<f64> = col
            .iter()
            .zip(sqrt_w.iter())
            .map(|(&yi, &sw)| yi * sw)
            .collect();
        for q in &q_cols {
            let p = dot(q, &yw);
            for i in 0..n {
                yw[i] -= p * q[i];
            }
        }
        for i in 0..n {
            if sqrt_w[i] > 0.0 {
                col[i] = yw[i] / sqrt_w[i];
            } else {
                col[i] = 0.0;
            }
        }
    }
    Ok(())
}

/// Solves Non-Negative Least Squares `min_{w >= 0} ||A w - b||_2^2` via Lawson-Hanson,
/// optionally projecting / solving over the unit simplex `sum_j w_j = 1, w_j >= 0`.
pub fn solve_nnls(a_cols: &[Vec<f64>], b: &[f64], simplex: bool) -> Result<Vec<f64>> {
    let k = a_cols.len();
    if k == 0 {
        return Ok(Vec::new());
    }
    let n = b.len();
    for (j, col) in a_cols.iter().enumerate() {
        if col.len() != n {
            return Err(PdslassoError::DimensionMismatch {
                expected: n,
                got: col.len(),
                context: format!("solve_nnls col[{j}]"),
            });
        }
    }
    if k == 1 {
        if simplex {
            return Ok(vec![1.0]);
        }
        let denom = norm2_sq(&a_cols[0]);
        let w = if denom > 1e-15 {
            (dot(&a_cols[0], b) / denom).max(0.0)
        } else {
            0.0
        };
        return Ok(vec![w]);
    }

    if !simplex {
        // Lawson-Hanson active-set NNLS
        let mut w = vec![0.0; k];
        let mut passive = vec![false; k];
        let mut res = b.to_vec();
        let mut grad: Vec<f64> = a_cols.iter().map(|col| dot(col, &res)).collect();
        let max_outer = 5 * k + 50;
        let tol = 1e-12 * (norm2(b).max(1.0));

        for _ in 0..max_outer {
            let mut best_idx = None;
            let mut best_grad = tol;
            for j in 0..k {
                if !passive[j] && grad[j] > best_grad {
                    best_grad = grad[j];
                    best_idx = Some(j);
                }
            }
            let Some(t) = best_idx else {
                break;
            };
            passive[t] = true;

            for _inner in 0..(5 * k + 20) {
                let p_idx: Vec<usize> = (0..k).filter(|&j| passive[j]).collect();
                if p_idx.is_empty() {
                    break;
                }
                let m = p_idx.len();
                let mut g_mat = vec![0.0; m * m];
                let mut rhs = vec![0.0; m];
                for (r, &jr) in p_idx.iter().enumerate() {
                    rhs[r] = dot(&a_cols[jr], b);
                    for (c, &jc) in p_idx.iter().enumerate() {
                        g_mat[r * m + c] = dot(&a_cols[jr], &a_cols[jc]);
                    }
                    g_mat[r * m + r] += 1e-14;
                }
                if solve_linear_system(&mut g_mat, &mut rhs, m).is_err() {
                    passive[t] = false;
                    break;
                }
                let mut z = vec![0.0; k];
                for (pos, &j) in p_idx.iter().enumerate() {
                    z[j] = rhs[pos];
                }
                if p_idx.iter().all(|&j| z[j] > 0.0) {
                    w = z;
                    break;
                }
                let mut alpha = f64::INFINITY;
                for &j in &p_idx {
                    if z[j] <= 0.0 {
                        let denom = w[j] - z[j];
                        if denom > 1e-15 {
                            let cand = w[j] / denom;
                            if cand < alpha {
                                alpha = cand;
                            }
                        }
                    }
                }
                if !alpha.is_finite() {
                    alpha = 0.0;
                }
                for j in 0..k {
                    if passive[j] {
                        w[j] += alpha * (z[j] - w[j]);
                        if w[j].abs() <= 1e-14 {
                            w[j] = 0.0;
                            passive[j] = false;
                        }
                    }
                }
            }

            res = b.to_vec();
            for j in 0..k {
                if w[j] != 0.0 {
                    for i in 0..n {
                        res[i] -= w[j] * a_cols[j][i];
                    }
                }
            }
            for j in 0..k {
                grad[j] = dot(&a_cols[j], &res);
            }
        }
        return Ok(w);
    }

    // Simplex-constrained quadratic program: min ||A w - b||^2 s.t. w >= 0, sum w = 1
    // Projected Nesterov accelerated gradient with exact Euclidean simplex projection.
    let mut ata = vec![0.0; k * k];
    let mut atb = vec![0.0; k];
    let mut lip = 0.0f64;
    for j in 0..k {
        atb[j] = dot(&a_cols[j], b);
        let mut row_abs = 0.0;
        for c in 0..k {
            let v = dot(&a_cols[j], &a_cols[c]);
            ata[j * k + c] = v;
            row_abs += v.abs();
        }
        if row_abs > lip {
            lip = row_abs;
        }
    }
    let step = 1.0 / lip.max(1e-12);
    let mut w = vec![1.0 / (k as f64); k];
    let mut y_acc = w.clone();
    let mut t_acc = 1.0f64;

    for _ in 0..2000 {
        let mut grad = vec![0.0; k];
        for j in 0..k {
            let mut s = -atb[j];
            for c in 0..k {
                s += ata[j * k + c] * y_acc[c];
            }
            grad[j] = s;
        }
        let mut cand = vec![0.0; k];
        for j in 0..k {
            cand[j] = y_acc[j] - step * grad[j];
        }
        let w_next = project_simplex(&cand);
        let mut diff = 0.0;
        for j in 0..k {
            let d = (w_next[j] - w[j]).abs();
            if d > diff {
                diff = d;
            }
        }
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_acc * t_acc).sqrt());
        let beta = (t_acc - 1.0) / t_next;
        for j in 0..k {
            y_acc[j] = w_next[j] + beta * (w_next[j] - w[j]);
        }
        w = w_next;
        t_acc = t_next;
        if diff <= 1e-13 {
            break;
        }
    }
    Ok(w)
}

/// Projects vector `v` onto the probability simplex `{w >= 0 : sum w_j = 1}`.
pub fn project_simplex(v: &[f64]) -> Vec<f64> {
    let k = v.len();
    if k == 0 {
        return Vec::new();
    }
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0;
    let mut rho = 0usize;
    for (j, &uj) in u.iter().enumerate() {
        cssv += uj;
        let t = (cssv - 1.0) / ((j + 1) as f64);
        if uj > t {
            rho = j;
        }
    }
    let mut sum_rho = 0.0;
    for &uj in &u[..=rho] {
        sum_rho += uj;
    }
    let theta = (sum_rho - 1.0) / ((rho + 1) as f64);
    v.iter().map(|&vi| (vi - theta).max(0.0)).collect()
}

/// Complementary error function `erfc(x)` accurate to `< 1e-15` (Cody 1969 rational approximation).
pub fn erfc_cody(x: f64) -> f64 {
    const THRESHOLD: f64 = 0.46875;
    const SQRPI: f64 = 0.564_189_583_547_756_3;
    let a = [
        3.161_123_743_870_565_5,
        1.138_641_541_510_501_6e2,
        3.774_852_376_853_02e2,
        3.209_377_589_138_469_4e3,
        1.857_777_061_846_031_5e-1,
    ];
    let b = [
        2.360_129_095_234_412_2e1,
        2.440_246_379_344_441_7e2,
        1.282_616_526_077_372_3e3,
        2.844_236_833_439_171e3,
    ];
    let c = [
        5.641_884_969_886_701e-1,
        8.883_149_794_388_377,
        6.611_919_063_714_163e1,
        2.986_351_381_974_001e2,
        8.819_522_212_417_69e2,
        1.712_047_612_634_070_7e3,
        2.051_078_377_826_071_6e3,
        1.230_339_354_797_997_2e3,
        2.153_115_354_744_038_3e-8,
    ];
    let d = [
        1.574_492_611_070_983_5e1,
        1.176_939_508_913_125e2,
        5.371_811_018_620_099e2,
        1.621_389_574_566_690_3e3,
        3.290_799_235_733_459_7e3,
        4.362_619_090_143_247e3,
        3.439_367_674_143_721_6e3,
        1.230_339_354_803_749_5e3,
    ];
    let p = [
        3.053_266_349_612_323_6e-1,
        3.603_448_999_498_044_5e-1,
        1.257_817_261_112_292_6e-1,
        1.608_378_514_874_227_5e-2,
        6.587_491_615_298_378e-4,
        1.631_538_713_730_209_7e-2,
    ];
    let q = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_4,
        5.279_051_029_514_285e-1,
        6.051_834_131_244_132e-2,
        2.335_204_976_268_691_8e-3,
    ];

    let abs_x = x.abs();
    if abs_x <= THRESHOLD {
        let x2 = x * x;
        let xnum = (((a[4] * x2 + a[0]) * x2 + a[1]) * x2 + a[2]) * x2 + a[3];
        let xden = (((x2 + b[0]) * x2 + b[1]) * x2 + b[2]) * x2 + b[3];
        let erf_x = x * (xnum / xden);
        return 1.0 - erf_x;
    }

    let res = if abs_x <= 4.0 {
        let xnum = (((((((c[8] * abs_x + c[0]) * abs_x + c[1]) * abs_x + c[2]) * abs_x + c[3])
            * abs_x
            + c[4])
            * abs_x
            + c[5])
            * abs_x
            + c[6])
            * abs_x
            + c[7];
        let xden = (((((((abs_x + d[0]) * abs_x + d[1]) * abs_x + d[2]) * abs_x + d[3]) * abs_x
            + d[4])
            * abs_x
            + d[5])
            * abs_x
            + d[6])
            * abs_x
            + d[7];
        let ys = (abs_x * 16.0).trunc() / 16.0;
        let del = (abs_x - ys) * (abs_x + ys);
        (-ys * ys).exp() * (-del).exp() * (xnum / xden)
    } else if abs_x >= 26.6 {
        0.0
    } else {
        let z = 1.0 / (abs_x * abs_x);
        let xnum = ((((p[5] * z + p[0]) * z + p[1]) * z + p[2]) * z + p[3]) * z + p[4];
        let xden = ((((z + q[0]) * z + q[1]) * z + q[2]) * z + q[3]) * z + q[4];
        let prod = z * (xnum / xden);
        let term = (SQRPI - prod) / abs_x;
        let ys = (abs_x * 16.0).trunc() / 16.0;
        let del = (abs_x - ys) * (abs_x + ys);
        (-ys * ys).exp() * (-del).exp() * term
    };

    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Standard normal CDF `Phi(x)`.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc_cody(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Standard normal PDF `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    0.3989422804014327 * (-0.5 * x * x).exp()
}

/// Standard normal quantile `Phi^{-1}(p)` accurate to `< 1e-15` (Acklam + Halley refinement).
pub fn norm_ppf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(PdslassoError::InvalidInput(format!(
            "norm_ppf requires 0 < p < 1, got {p}"
        )));
    }
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383_577_518_672_69e2,
        -3.066479806614716e1,
        2.506628277459239e0,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838e0,
        -2.549732539343734e0,
        4.374664141464968e0,
        2.938163982698783e0,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996e0,
        3.754408661907416e0,
    ];
    const PLOW: f64 = 0.02425;
    const PHIGH: f64 = 1.0 - PLOW;

    let mut x = if p < PLOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= PHIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps
    for _ in 0..2 {
        let e = norm_cdf(x) - p;
        let u = e / norm_pdf(x);
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Lanczos log-gamma function `ln Gamma(z)`.
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        std::f64::consts::PI.ln() - (std::f64::consts::PI * z).sin().ln() - ln_gamma(1.0 - z)
    } else {
        let z1 = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (z1 + i as f64);
        }
        let t = z1 + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z1 + 0.5) * t.ln() - t + x.ln()
    }
}

/// Upper regularized incomplete gamma `Q(a, x)` (`chi2_sf(2*x, 2*a)`).
pub fn gammaincc(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if a <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        // Series for P(a, x), return 1 - P(a, x)
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..500 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - ln_gamma(a)).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Lentz continued fraction for Q(a, x)
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b.max(1e-30);
        let mut h = d;
        for i in 1..=500 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        ((-x + a * x.ln() - ln_gamma(a)).exp() * h).clamp(0.0, 1.0)
    }
}

/// Chi-squared survival function `P(Chi^2_df >= x)`.
#[inline]
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if x <= 0.0 || df <= 0.0 {
        return 1.0;
    }
    gammaincc(0.5 * df, 0.5 * x)
}

/// Regularized incomplete beta `I_x(a, b)` via Lentz continued fraction.
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let mut c = 1.0;
    let mut d = 1.0 - (a + b) * x / (a + 1.0);
    if d.abs() < 1e-30 {
        d = 1e-30;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=300 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((a + m2 - 1.0) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (a + b + mf) * x / ((a + m2) * (a + m2 + 1.0));
        d = 1.0 + aa2 * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    h
}

/// Two-sided Student-t p-value `P(|T_df| >= t_abs)`.
pub fn t_two_sided_pvalue(t_abs: f64, df: f64) -> f64 {
    if !t_abs.is_finite() {
        return 0.0;
    }
    if df <= 0.0 {
        return 2.0 * (1.0 - norm_cdf(t_abs.abs()));
    }
    let x = df / (df + t_abs * t_abs);
    betainc(0.5 * df, 0.5, x).clamp(0.0, 1.0)
}

/// Deterministic `SplitMix64` PRNG for reproducible cross-fitting and Gaussian multiplier bootstraps.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
    spare_normal: Option<f64>,
}

impl SplitMix64 {
    /// Seeds a deterministic `SplitMix64` generator.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            spare_normal: None,
        }
    }

    /// Generates the next pseudo-random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.clamp(1e-16, 1.0 - 1e-16)
    }

    /// Standard normal `N(0, 1)` variate via Box-Muller transform.
    #[inline]
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(s) = self.spare_normal.take() {
            return s;
        }
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Deterministic Fisher-Yates shuffle of `0..n`.
    pub fn shuffled_indices(&mut self, n: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            idx.swap(i, j);
        }
        idx
    }
}
