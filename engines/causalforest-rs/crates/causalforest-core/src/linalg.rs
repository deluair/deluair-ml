//! Dense linear algebra, ridge regression, and heteroskedasticity/cluster-robust OLS sandwich SEs.

use crate::error::{CausalForestError, Result};
use std::collections::BTreeMap;

/// Contiguous row-major `f64` matrix (`rows x cols`).
#[derive(Debug, Clone, PartialEq)]
pub struct Mat {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Flat row-major data (`rows * cols`).
    pub data: Vec<f64>,
}

impl Mat {
    /// Creates a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Creates a matrix from a flat row-major vector after checking length.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(CausalForestError::DimensionMismatch(format!(
                "expected {} elements for {rows}x{cols} matrix, got {}",
                rows * cols,
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a matrix from row slices, checking rectangularity and finiteness.
    pub fn from_rows(rows_data: &[Vec<f64>]) -> Result<Self> {
        let rows = rows_data.len();
        if rows == 0 {
            return Err(CausalForestError::InvalidInput("empty matrix".to_string()));
        }
        let cols = rows_data[0].len();
        if cols == 0 {
            return Err(CausalForestError::InvalidInput(
                "matrix has zero columns".to_string(),
            ));
        }
        let mut data = Vec::with_capacity(rows * cols);
        for (r_idx, row) in rows_data.iter().enumerate() {
            if row.len() != cols {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "row {r_idx} has {} columns, expected {cols}",
                    row.len()
                )));
            }
            for (c_idx, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(CausalForestError::NumericalFailure(format!(
                        "non-finite value at ({r_idx}, {c_idx})"
                    )));
                }
            }
            data.extend_from_slice(row);
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns element `(r, c)`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Sets element `(r, c)`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    /// Adds `delta` to element `(r, c)`.
    #[inline]
    pub fn add_assign(&mut self, r: usize, c: usize, delta: f64) {
        self.data[r * self.cols + c] += delta;
    }

    /// Returns slice of row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let off = r * self.cols;
        &self.data[off..off + self.cols]
    }

    /// Returns `X^T * diag(w) * X`.
    pub fn xtwx(&self, w: &[f64]) -> Result<Self> {
        if w.len() != self.rows {
            return Err(CausalForestError::DimensionMismatch(format!(
                "weight len {} != rows {}",
                w.len(),
                self.rows
            )));
        }
        let p = self.cols;
        let mut out = Self::zeros(p, p);
        for (i, &wi) in w.iter().enumerate() {
            if wi == 0.0 {
                continue;
            }
            let row = self.row(i);
            for j in 0..p {
                let wx = wi * row[j];
                let off = j * p;
                for (k, &xik) in row.iter().enumerate().skip(j) {
                    out.data[off + k] += wx * xik;
                }
            }
        }
        for j in 0..p {
            for k in (j + 1)..p {
                out.data[k * p + j] = out.data[j * p + k];
            }
        }
        Ok(out)
    }

    /// Returns `X^T * (w * y)`.
    pub fn xtwy(&self, w: &[f64], y: &[f64]) -> Result<Vec<f64>> {
        if w.len() != self.rows || y.len() != self.rows {
            return Err(CausalForestError::DimensionMismatch(
                "xtwy length mismatch".to_string(),
            ));
        }
        let mut out = vec![0.0; self.cols];
        for i in 0..self.rows {
            let wy = w[i] * y[i];
            if wy == 0.0 {
                continue;
            }
            let row = self.row(i);
            for (o, &xij) in out.iter_mut().zip(row.iter()) {
                *o += wy * xij;
            }
        }
        Ok(out)
    }

    /// Computes `self * x`.
    pub fn mul_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(CausalForestError::DimensionMismatch(format!(
                "mat-vec mismatch: cols {} vs len {}",
                self.cols,
                x.len()
            )));
        }
        let mut out = vec![0.0; self.rows];
        for (r, yr) in out.iter_mut().enumerate() {
            let row = self.row(r);
            *yr = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        }
        Ok(out)
    }

    /// Computes `self * rhs`.
    pub fn mul_mat(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(CausalForestError::DimensionMismatch(format!(
                "mat-mat mismatch: {}x{} * {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            let a_row = self.row(i);
            let c_off = i * rhs.cols;
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = rhs.row(k);
                for (j, &bkj) in b_row.iter().enumerate() {
                    out.data[c_off + j] += aik * bkj;
                }
            }
        }
        Ok(out)
    }
}

/// Cholesky decomposition `A = L * L^T` for SPD matrix `A`.
pub fn cholesky(a: &Mat) -> Result<Mat> {
    if a.rows != a.cols {
        return Err(CausalForestError::DimensionMismatch(
            "cholesky requires square matrix".to_string(),
        ));
    }
    let n = a.rows;
    let mut l = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l.get(i, k) * l.get(j, k);
            }
            if i == j {
                let diag = a.get(i, i) - sum;
                if !diag.is_finite() || diag <= 1e-15 * a.get(i, i).abs().max(1.0) {
                    return Err(CausalForestError::SingularMatrix(format!(
                        "matrix not SPD at pivot {i} (diag={diag})"
                    )));
                }
                l.set(i, j, diag.sqrt());
            } else {
                l.set(i, j, (a.get(i, j) - sum) / l.get(j, j));
            }
        }
    }
    Ok(l)
}

/// Solves `L * L^T * x = b` given lower Cholesky factor `L`.
pub fn cholesky_solve_vec(l: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.rows;
    if b.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "cholesky_solve_vec length mismatch".to_string(),
        ));
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        let row = l.row(i);
        for k in 0..i {
            s -= row[k] * y[k];
        }
        y[i] = s / row[i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for (k, &xk) in x.iter().enumerate().skip(i + 1) {
            s -= l.get(k, i) * xk;
        }
        x[i] = s / l.get(i, i);
    }
    Ok(x)
}

/// Solves `A * x = b` via Cholesky decomposition.
pub fn spd_solve_vec(a: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    let l = cholesky(a)?;
    cholesky_solve_vec(&l, b)
}

/// Computes `A^-1` for symmetric positive-definite `A`.
pub fn spd_inv(a: &Mat) -> Result<Mat> {
    let l = cholesky(a)?;
    let n = a.rows;
    let mut inv = Mat::zeros(n, n);
    let mut rhs = vec![0.0; n];
    for col in 0..n {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        let x = cholesky_solve_vec(&l, &rhs)?;
        for (row, &val) in x.iter().enumerate() {
            inv.set(row, col, val);
        }
    }
    Ok(inv)
}

/// Partial-pivoted Gaussian elimination solve `A * x = b`.
pub fn lu_solve_vec(a: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    if a.rows != a.cols {
        return Err(CausalForestError::DimensionMismatch(
            "lu_solve_vec requires square matrix".to_string(),
        ));
    }
    let n = a.rows;
    if b.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "lu_solve_vec rhs mismatch".to_string(),
        ));
    }
    let mut mat = a.data.clone();
    let mut rhs = b.to_vec();
    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = mat[k * n + k].abs();
        for r in (k + 1)..n {
            let v = mat[r * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = r;
            }
        }
        if !max_val.is_finite() || max_val <= 1e-14 {
            return Err(CausalForestError::SingularMatrix(format!(
                "singular matrix in LU at col {k}"
            )));
        }
        if piv_row != k {
            for c in k..n {
                mat.swap(k * n + c, piv_row * n + c);
            }
            rhs.swap(k, piv_row);
        }
        let piv = mat[k * n + k];
        for r in (k + 1)..n {
            let factor = mat[r * n + k] / piv;
            if factor == 0.0 {
                continue;
            }
            mat[r * n + k] = 0.0;
            for c in (k + 1)..n {
                mat[r * n + c] -= factor * mat[k * n + c];
            }
            rhs[r] -= factor * rhs[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for c in (i + 1)..n {
            s -= mat[i * n + c] * x[c];
        }
        x[i] = s / mat[i * n + i];
    }
    Ok(x)
}

/// Covariance estimator for least squares on the square-root weighted design.
#[derive(Clone, Copy, Debug)]
pub enum Covariance<'a> {
    /// Unadjusted sandwich.
    Hc0,
    /// Degrees of freedom correction.
    Hc1,
    /// Divide squared residual by one minus leverage.
    Hc2,
    /// Delete-one leverage adjustment.
    Hc3,
    /// Cluster scores with G/(G-1) and (N-1)/(N-rank).
    Crv1(&'a [i64]),
    /// Cluster leverage inverse square root, identity working model.
    Crv2(&'a [i64]),
    /// Cluster delete-one, centered on full fit and scaled by (G-1)/G.
    Crv3(&'a [i64]),
    /// Bartlett kernel with maximum lag, in input order.
    Hac(usize),
    /// Rademacher wild bootstrap covariance (draws, seed).
    WildBootstrap(usize, u64),
}

/// Weighted regression and diagnostics in original column order.
#[derive(Debug, Clone)]
pub struct OlsFit {
    /// Basic solution with aliased coefficients fixed to zero.
    pub coef: Vec<f64>,
    /// Covariance on the retained basis (zero-padded).
    pub vcov: Mat,
    /// NaN for aliased terms.
    pub std_errors: Vec<f64>,
    /// Numerical rank.
    pub rank: usize,
    /// Omitted column indices.
    pub aliased: Vec<usize>,
    /// Diagonal of the weighted hat matrix.
    pub leverage: Vec<f64>,
}

/// HC1 by default, CRV1 if clusters are supplied.
pub fn weighted_ols_sandwich(
    x: &Mat,
    y: &[f64],
    weights: Option<&[f64]>,
    clusters: Option<&[i64]>,
) -> Result<OlsFit> {
    weighted_ols(
        x,
        y,
        weights,
        clusters.map_or(Covariance::Hc1, Covariance::Crv1),
    )
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Reorthogonalized column-pivoted QR after equilibration. Return Q and
// the unpermuted, unscaled triangular inverse mapping Q' y back to beta.
#[allow(clippy::needless_range_loop)]
fn pivoted_qr(x: &Mat, w: &[f64]) -> Result<(Vec<Vec<f64>>, Mat, Vec<usize>)> {
    let (n, p) = (x.rows, x.cols);
    let mut q: Vec<Vec<f64>> = (0..p)
        .map(|j| (0..n).map(|i| w[i] * x.get(i, j)).collect())
        .collect();
    let mut scales = Vec::new();
    for col in &mut q {
        let norm = col.iter().fold(0.0_f64, |a, b| a.hypot(*b));
        scales.push(norm);
        if norm > 0.0 {
            for v in col {
                *v /= norm;
            }
        }
    }
    let mut order: Vec<_> = (0..p).collect();
    let mut r = Mat::zeros(p, p);
    let mut rank = 0;
    for j in 0..p {
        let mut pivot = j;
        let mut norm = 0.0;
        for k in j..p {
            let len = dot(&q[k], &q[k]).sqrt();
            if len > norm + f64::EPSILON * n as f64 {
                pivot = k;
                norm = len;
            }
        }
        if norm == 0.0 {
            break;
        }
        order.swap(j, pivot);
        q.swap(j, pivot);
        for i in 0..j {
            r.data.swap(i * p + j, i * p + pivot);
        }
        r.set(j, j, norm);
        for v in &mut q[j] {
            *v /= norm;
        }
        let (done, rest) = q.split_at_mut(j + 1);
        for (k, col) in rest.iter_mut().enumerate() {
            for _ in 0..2 {
                let alpha = dot(&done[j], col);
                r.add_assign(j, j + 1 + k, alpha);
                for (v, u) in col.iter_mut().zip(&done[j]) {
                    *v -= alpha * u;
                }
            }
        }
        rank += 1;
    }
    if rank == 0 || n <= rank {
        return Err(CausalForestError::SingularMatrix(
            "no estimable terms or residual df".into(),
        ));
    }
    q.truncate(rank);
    let mut map = Mat::zeros(p, rank);
    for k in 0..rank {
        let mut z = vec![0.; rank];
        for j in (0..=k).rev() {
            z[j] = (f64::from(j == k) - dot(&r.row(j)[j + 1..rank], &z[j + 1..])) / r.get(j, j);
            map.set(order[j], k, z[j] / scales[order[j]]);
        }
    }
    Ok((q, map, order[rank..].to_vec()))
}

// Apply (I - Q_g'Q_g)^(-1/2) by symmetric Jacobi rotations in rank space.
fn inverse_root(mut a: Mat, x: &[f64]) -> Result<Vec<f64>> {
    let p = a.cols;
    let mut v = Mat::identity(p);
    for _ in 0..64 {
        let mut converged = true;
        for i in 0..p {
            for j in i + 1..p {
                if a.get(i, j).abs() < 1e-15 {
                    continue;
                }
                converged = false;
                let (s, c) = (0.5 * (2. * a.get(i, j)).atan2(a.get(i, i) - a.get(j, j))).sin_cos();
                for m in [&mut a, &mut v] {
                    for k in 0..p {
                        let (b, d) = (m.get(k, i), m.get(k, j));
                        m.set(k, i, c * b + s * d);
                        m.set(k, j, c * d - s * b);
                    }
                }
                for k in 0..p {
                    let (b, d) = (a.get(i, k), a.get(j, k));
                    a.set(i, k, c * b + s * d);
                    a.set(j, k, c * d - s * b);
                }
            }
        }
        if converged {
            let mut result = vec![0.; p];
            for j in 0..p {
                if a.get(j, j) <= 1e-12 {
                    return Err(CausalForestError::SingularMatrix(
                        "unit cluster leverage".into(),
                    ));
                }
                let t = (0..p).map(|i| x[i] * v.get(i, j)).sum::<f64>() / a.get(j, j).sqrt();
                for (i, r) in result.iter_mut().enumerate() {
                    *r += t * v.get(i, j);
                }
            }
            return Ok(result);
        }
    }
    Err(CausalForestError::SingularMatrix(
        "cluster eigensolver did not converge".into(),
    ))
}

fn outer(m: &mut Mat, x: &[f64], y: &[f64], scale: f64) {
    for (i, a) in x.iter().enumerate() {
        for (j, b) in y.iter().enumerate() {
            m.add_assign(i, j, scale * a * b);
        }
    }
}

/// Weighted least squares with positive weights and a selectable covariance estimator.
#[allow(clippy::needless_range_loop)]
pub fn weighted_ols(
    x: &Mat,
    y: &[f64],
    weights: Option<&[f64]>,
    cov: Covariance<'_>,
) -> Result<OlsFit> {
    use Covariance::*;
    let (n, p) = (x.rows, x.cols);
    let invalid = |msg: &str| CausalForestError::InvalidInput(msg.into());
    if y.len() != n
        || n == 0
        || p == 0
        || x.data.len() != n.saturating_mul(p)
        || y.iter().chain(&x.data).any(|v| !v.is_finite())
        || weights.is_some_and(|w| w.len() != n || w.iter().any(|v| !v.is_finite() || *v <= 0.))
    {
        return Err(invalid("invalid OLS dimensions, data or weights"));
    }
    let w = weights.map_or_else(|| vec![1.; n], |ws| ws.iter().map(|v| v.sqrt()).collect());
    let (q, map, aliased) = pivoted_qr(x, &w)?;
    let rank = q.len();
    let mut e: Vec<_> = y.iter().zip(&w).map(|(a, b)| a * b).collect();
    let gamma: Vec<_> = q.iter().map(|c| dot(c, &e)).collect();
    let coef = map.mul_vec(&gamma)?;
    let mut leverage = vec![0.; n];
    let mut scores = Mat::zeros(n, rank);
    for i in 0..n {
        for j in 0..rank {
            e[i] -= q[j][i] * gamma[j];
            leverage[i] += q[j][i].powi(2);
        }
        let h = 1. - leverage[i];
        if matches!(cov, Hc2 | Hc3) && h <= 1e-12 {
            return Err(invalid("unit leverage in HC2/HC3"));
        }
        let u = match cov {
            Hc2 => e[i] / h.sqrt(),
            Hc3 => e[i] / h,
            _ => e[i],
        };
        for j in 0..rank {
            scores.set(i, j, u * q[j][i]);
        }
    }
    let mut meat = Mat::zeros(rank, rank);
    match cov {
        Crv1(ids) | Crv2(ids) | Crv3(ids) => {
            if ids.len() != n {
                return Err(invalid("wrong cluster count"));
            }
            let mut groups = BTreeMap::<i64, Vec<usize>>::new();
            for (i, id) in ids.iter().enumerate() {
                groups.entry(*id).or_default().push(i);
            }
            let g = groups.len() as f64;
            if g < 2. {
                return Err(invalid("at least two clusters required"));
            }
            for rows in groups.values() {
                let mut a = Mat::identity(rank);
                let mut u = vec![0.; rank];
                for &i in rows {
                    for j in 0..rank {
                        u[j] += scores.get(i, j);
                        if !matches!(cov, Crv1(_)) {
                            for k in 0..rank {
                                a.add_assign(j, k, -q[j][i] * q[k][i]);
                            }
                        }
                    }
                }
                let scale = match cov {
                    Crv2(_) => {
                        u = inverse_root(a, &u)?;
                        1.
                    }
                    Crv3(_) => {
                        u = spd_solve_vec(&a, &u)?;
                        (g - 1.) / g
                    }
                    _ => g / (g - 1.) * (n - 1) as f64 / (n - rank) as f64,
                };
                outer(&mut meat, &u, &u, scale);
            }
        }
        WildBootstrap(draws, seed) => {
            if draws < 2 {
                return Err(invalid("bootstrap needs at least two draws"));
            }
            let mut rng = crate::math::Rng::new(seed);
            let mut avg = vec![0.; rank];
            let mut z = vec![0.; rank];
            for b in 1..=draws {
                z.fill(0.);
                for i in 0..n {
                    let sign = if rng.gen_range(2) == 0 { -1. } else { 1. };
                    for j in 0..rank {
                        z[j] += sign * scores.get(i, j);
                    }
                }
                for j in 0..rank {
                    z[j] -= avg[j];
                    avg[j] += z[j] / b as f64;
                }
                outer(
                    &mut meat,
                    &z,
                    &z,
                    (b - 1) as f64 / b as f64 / (draws - 1) as f64,
                );
            }
        }
        _ => {
            let scale = if matches!(cov, Hc1) {
                n as f64 / (n - rank) as f64
            } else {
                1.
            };
            for i in 0..n {
                outer(&mut meat, scores.row(i), scores.row(i), scale);
            }
            if let Hac(lags) = cov {
                if lags >= n {
                    return Err(invalid("HAC lag must be less than sample size"));
                }
                for l in 1..=lags {
                    let weight = 1. - l as f64 / (lags + 1) as f64;
                    for i in l..n {
                        outer(&mut meat, scores.row(i), scores.row(i - l), weight);
                        outer(&mut meat, scores.row(i - l), scores.row(i), weight);
                    }
                }
            }
        }
    }
    let tmp = map.mul_mat(&meat)?;
    let mut vcov = Mat::zeros(p, p);
    for i in 0..p {
        for j in 0..=i {
            let v = dot(tmp.row(i), map.row(j));
            vcov.set(i, j, v);
            vcov.set(j, i, v);
        }
    }
    if coef.iter().chain(&vcov.data).any(|v| !v.is_finite()) {
        return Err(invalid("OLS overflow"));
    }
    let std_errors = (0..p)
        .map(|j| {
            if aliased.contains(&j) {
                f64::NAN
            } else {
                vcov.get(j, j).max(0.).sqrt()
            }
        })
        .collect();
    Ok(OlsFit {
        coef,
        vcov,
        std_errors,
        rank,
        aliased,
        leverage,
    })
}
/// Solves ridge regression `(X^T diag(w) X + diag(penalties))^-1 X^T diag(w) y`.
pub fn weighted_ridge(
    x: &Mat,
    y: &[f64],
    weights: Option<&[f64]>,
    lambda: f64,
    penalize_first: bool,
) -> Result<Vec<f64>> {
    let n = x.rows;
    let p = x.cols;
    if y.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "ridge y length != rows".to_string(),
        ));
    }
    let w_owned;
    let w = match weights {
        Some(ws) => {
            if ws.len() != n {
                return Err(CausalForestError::DimensionMismatch(
                    "ridge weights length != rows".to_string(),
                ));
            }
            ws
        }
        None => {
            w_owned = vec![1.0; n];
            &w_owned
        }
    };
    let mut xtx = x.xtwx(w)?;
    for j in 0..p {
        if j == 0 && !penalize_first {
            xtx.add_assign(j, j, 1e-10);
        } else {
            xtx.add_assign(j, j, lambda.max(1e-10));
        }
    }
    let xty = x.xtwy(w, y)?;
    spd_solve_vec(&xtx, &xty)
}
