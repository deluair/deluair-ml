//! Minimum-norm least squares and coefficient uncertainty. X includes any intercept.
use super::*;
use nalgebra::{DMatrix, DVector};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

pub type Design = DMatrix<f64>;

pub enum StandardErrors<'a> {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Hac(usize),
    Crv1(&'a [i64]),
    Crv2(&'a [i64]),
    Crv3(&'a [i64]),
    Bootstrap { draws: usize, seed: u64 },
}

pub struct Ols {
    beta: DVector<f64>,
    residual: DVector<f64>,
    basis: DMatrix<f64>,
    inverse: DMatrix<f64>,
    leverage: Vec<f64>,
    design: DMatrix<f64>,
    outcome: DVector<f64>,
    row_space: Option<DMatrix<f64>>,
}

struct Decomposition {
    basis: DMatrix<f64>,
    inverse: DMatrix<f64>,
    row_space: Option<DMatrix<f64>>,
}

fn solve(x: &DMatrix<f64>) -> Result<Decomposition> {
    let svd = x
        .clone()
        .try_svd(true, true, f64::EPSILON * 5., 1000)
        .ok_or("SVD did not converge")?;
    let tol = f64::EPSILON * x.nrows().max(x.ncols()) as f64 * svd.singular_values[0];
    let rank = svd.singular_values.iter().take_while(|&&s| s > tol).count();
    if rank == 0 {
        return Err("zero design rank");
    }
    let u = svd.u.unwrap().columns(0, rank).into_owned();
    let mut v = svd.v_t.unwrap().rows(0, rank).transpose();
    let row_space = (rank < x.ncols()).then(|| v.clone());
    for j in 0..rank {
        v.column_mut(j).unscale_mut(svd.singular_values[j]);
    }
    let pinv = v * u.transpose();
    validate(pinv.as_slice())?;
    Ok(Decomposition {
        basis: u,
        inverse: pinv,
        row_space,
    })
}

impl Ols {
    pub fn fit(x: DMatrix<f64>, y: &[f64]) -> Result<Self> {
        validate(y)?;
        validate(x.as_slice())?;
        if x.nrows() != y.len() {
            return Err("design and response lengths differ");
        }
        let Decomposition {
            basis,
            inverse,
            row_space,
        } = solve(&x)?;
        let leverage = basis.row_iter().map(|r| r.norm_squared()).collect();
        let outcome = DVector::from_column_slice(y);
        let beta = &inverse * &outcome;
        let residual = &outcome - &x * &beta;
        validate(beta.as_slice())?;
        validate(residual.as_slice())?;
        Ok(Self {
            beta,
            residual,
            basis,
            inverse,
            leverage,
            design: x,
            outcome,
            row_space,
        })
    }
    pub fn coefficients(&self) -> &[f64] {
        self.beta.as_slice()
    }
    pub fn rank(&self) -> usize {
        self.basis.ncols()
    }
    pub fn leverage(&self) -> &[f64] {
        &self.leverage
    }
    pub fn predict(&self, row: &[f64]) -> Result<f64> {
        if row.len() != self.beta.len() {
            return Err("wrong predictor count");
        }
        if let Some(v) = &self.row_space {
            let scale = row.iter().map(|v| v.abs()).fold(0., f64::max);
            let coordinates = v.tr_mul(&nalgebra::DVectorView::from_slice(row, row.len()));
            for (j, direction) in v.row_iter().enumerate() {
                let projected = finite(
                    direction
                        .iter()
                        .zip(coordinates.iter())
                        .map(|(a, b)| a * b)
                        .sum(),
                )?;
                if (projected - row[j]).abs() > 1e-8 * scale {
                    return Err("row is outside the estimable design space");
                }
            }
        }
        finite(row.iter().zip(self.beta.iter()).map(|(a, b)| a * b).sum())
    }

    /// Exact deletion formula when leaving out any row preserves the design rank.
    pub fn jackknife(&self) -> Result<LinearJackknife<'_>> {
        let mut deleted = Vec::with_capacity(self.leverage.len());
        for (&h, &r) in self.leverage.iter().zip(self.residual.iter()) {
            if 1. - h <= 1e-12 {
                return Err("unstable leave-one-out leverage");
            }
            deleted.push(finite(r / (1. - h))?);
        }
        let n = deleted.len();
        Ok(LinearJackknife {
            fit: self,
            predictions: vec![0.; n],
            plus: Plus::from_folds(
                deleted.iter().map(|x| x.abs()).collect(),
                (0..n).collect(),
                n,
            ),
            deleted,
        })
    }

    pub fn standard_errors(&self, kind: StandardErrors<'_>) -> Result<Vec<f64>> {
        use StandardErrors::*;
        let n = self.residual.len();
        let rank = self.rank();
        if n <= rank {
            return Err("no residual degrees of freedom");
        }
        let mut variance = DVector::<f64>::zeros(self.beta.len());
        match kind {
            Bootstrap { draws, seed } => {
                if draws < 2 {
                    return Err("need at least two bootstrap draws");
                }
                let mut rng = StdRng::seed_from_u64(seed);
                let mut x = self.design.clone();
                let mut y = self.outcome.clone();
                let mut mean = DVector::<f64>::zeros(self.beta.len());
                for draw in 1..=draws {
                    for i in 0..n {
                        let j = rng.random_range(0..n);
                        x.row_mut(i).copy_from(&self.design.row(j));
                        y[i] = self.outcome[j];
                    }
                    let Decomposition {
                        basis: u,
                        inverse: pinv,
                        ..
                    } = solve(&x)?;
                    if u.ncols() != rank {
                        return Err("bootstrap draw changed rank");
                    }
                    let beta = pinv * &y;
                    let delta = &beta - &mean;
                    mean += &delta / draw as f64;
                    variance += delta.component_mul(&(beta - &mean));
                }
                variance /= (draws - 1) as f64;
            }
            Crv1(labels) | Crv2(labels) | Crv3(labels) => {
                if labels.len() != n {
                    return Err("expected one cluster id per training row");
                }
                let mut groups = BTreeMap::<i64, Vec<usize>>::new();
                for (i, &g) in labels.iter().enumerate() {
                    groups.entry(g).or_default().push(i);
                }
                let g = groups.len();
                if g < 2 {
                    return Err("need multiple clusters");
                }
                for ids in groups.values() {
                    let mut e = self.residual.select_rows(ids);
                    if !matches!(kind, Crv1(_)) {
                        // Apply (I - U_g U_g')^-a in the thin left singular basis.
                        let u = self.basis.select_rows(ids);
                        let svd = u
                            .try_svd(true, false, 5. * f64::EPSILON, 1000)
                            .ok_or("cluster SVD failed")?;
                        let left = svd.u.unwrap();
                        let mut projected = left.transpose() * &e;
                        for (v, s) in projected.iter_mut().zip(svd.singular_values.iter()) {
                            let d = 1. - s * s;
                            if d <= 1e-12 {
                                return Err("cluster deletion is singular");
                            }
                            *v *= if matches!(kind, Crv2(_)) {
                                1. / d.sqrt() - 1.
                            } else {
                                1. / d - 1.
                            };
                        }
                        e += left * projected;
                    }
                    let score = self.inverse.select_columns(ids) * e;
                    variance += score.component_mul(&score);
                }
                if matches!(kind, Crv1(_)) {
                    variance *= g as f64 / (g - 1) as f64 * (n - 1) as f64 / (n - rank) as f64;
                }
            }
            Hac(lags) => {
                if lags >= n {
                    return Err("HAC bandwidth must be below training size");
                }
                let mut scores = vec![0.; n];
                for (j, v) in variance.iter_mut().enumerate() {
                    for (i, s) in scores.iter_mut().enumerate() {
                        *s = self.inverse[(j, i)] * self.residual[i];
                    }
                    for lag in 0..=lags {
                        let weight = if lag == 0 {
                            1.
                        } else {
                            2. * (1. - lag as f64 / (lags + 1) as f64)
                        };
                        *v += weight
                            * scores[lag..]
                                .iter()
                                .zip(&scores)
                                .map(|(a, b)| a * b)
                                .sum::<f64>();
                    }
                }
            }
            Hc0 | Hc1 | Hc2 | Hc3 => {
                for (i, &h) in self.leverage.iter().enumerate() {
                    if matches!(kind, Hc2 | Hc3) && 1. - h <= 1e-12 {
                        return Err("unstable leverage adjustment");
                    }
                    let scale = match kind {
                        Hc1 => n as f64 / (n - rank) as f64,
                        Hc2 => 1. / (1. - h),
                        Hc3 => 1. / (1. - h).powi(2),
                        _ => 1.,
                    };
                    for (j, v) in variance.iter_mut().enumerate() {
                        *v += scale * (self.inverse[(j, i)] * self.residual[i]).powi(2);
                    }
                }
            }
        }
        variance.iter().map(|v| finite(v.sqrt())).collect()
    }
}

pub struct LinearJackknife<'a> {
    fit: &'a Ols,
    deleted: Vec<f64>,
    predictions: Vec<f64>,
    plus: Plus,
}
impl LinearJackknife<'_> {
    /// Return Jackknife+ and Jackknife-minmax for the same test covariates.
    pub fn predict(&mut self, row: &[f64], alpha: f64) -> Result<(Interval, Interval)> {
        let full = self.fit.predict(row)?;
        for (i, p) in self.predictions.iter_mut().enumerate() {
            let influence: f64 = self
                .fit
                .inverse
                .column(i)
                .iter()
                .zip(row)
                .map(|(a, b)| a * b)
                .sum();
            *p = finite(full - influence * self.deleted[i])?;
        }
        Ok((
            self.plus.predict(&self.predictions, alpha)?,
            self.plus.minmax(&self.predictions, alpha)?,
        ))
    }
}
