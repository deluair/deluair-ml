//! Unconstrained least-squares tracking of one series by other panel columns.
use crate::{Error, Result, panel::Panel};
use nalgebra::{DMatrix, DVector, linalg::SVD};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

pub enum Errors<'a> {
    Hc(u8),
    Hac(usize),
    Cluster(u8, &'a [String]),
    Pairs { draws: usize, seed: u64 },
}
pub struct Fit {
    pub coefficients: Vec<f64>,
    pub standard_errors: Vec<f64>,
    pub rank: usize,
    pub rmse: f64,
    pub max_leverage: f64,
}

struct Basis {
    u: DMatrix<f64>,
    // X⁺ = L Uᵀ after discarding numerical null directions.
    l: DMatrix<f64>,
}
impl Basis {
    fn new(x: DMatrix<f64>) -> Result<Self> {
        let size = x.nrows().max(x.ncols());
        let svd = SVD::try_new(x, true, true, f64::EPSILON, 1000).ok_or(Error::Numerical)?;
        let s = svd.singular_values;
        let cutoff = s[0] * f64::EPSILON * (size as f64);
        let rank = s.iter().take_while(|&&v| v > cutoff).count();
        if rank == 0 || !s.iter().all(|v| v.is_finite()) {
            return Err(Error::Numerical);
        }
        let u = svd.u.unwrap().columns(0, rank).into_owned();
        let mut l = svd.v_t.unwrap().rows(0, rank).transpose();
        for j in 0..rank {
            l.column_mut(j).unscale_mut(s[j]);
        }
        Ok(Self { u, l })
    }

    fn clustered(&self, e: &DVector<f64>, kind: u8, groups: &[String]) -> Result<DVector<f64>> {
        let (n, r) = self.u.shape();
        if groups.len() != n || !(1..=3).contains(&kind) {
            return Err(Error::Invalid);
        }
        let mut blocks = BTreeMap::new();
        for (i, g) in groups.iter().enumerate() {
            blocks.entry(g).or_insert_with(Vec::new).push(i);
        }
        let count = blocks.len();
        if count < 2 {
            return Err(Error::Invalid);
        }
        let mut var = DVector::zeros(self.l.nrows());
        for rows in blocks.values() {
            let u = self.u.select_rows(rows);
            let mut score = u.tr_mul(&e.select_rows(rows));
            if kind > 1 {
                // Move the block adjustment through U_gᵀ. The eigensystem
                // has dimension rank, even when a group contains years of data.
                let a = DMatrix::identity(r, r) - u.tr_mul(&u);
                let eig = a.symmetric_eigen();
                let mut z = eig.eigenvectors.tr_mul(&score);
                for (v, &d) in z.iter_mut().zip(eig.eigenvalues.iter()) {
                    if d <= 64. * f64::EPSILON {
                        return Err(Error::Numerical);
                    }
                    *v /= if kind == 2 { d.sqrt() } else { d };
                }
                score = eig.eigenvectors * z;
            }
            let b = &self.l * score;
            var += b.component_mul(&b);
        }
        if kind == 1 {
            var *= count as f64 / (count - 1) as f64 * ((n - 1) as f64 / (n - r) as f64);
        }
        Ok(var)
    }
}

fn bootstrap(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    rank: usize,
    draws: usize,
    seed: u64,
) -> Result<DVector<f64>> {
    if draws < 2 {
        return Err(Error::Invalid);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut mean = DVector::zeros(x.ncols());
    let mut m2 = DVector::zeros(x.ncols());
    let mut rows = vec![0; x.nrows()];
    for i in 1..=draws {
        for j in &mut rows {
            *j = rng.random_range(0..x.nrows());
        }
        let basis = Basis::new(x.select_rows(&rows))?;
        if basis.u.ncols() != rank {
            return Err(Error::Numerical);
        }
        let b = basis.l * basis.u.tr_mul(&y.select_rows(&rows));
        let delta = &b - &mean;
        mean += &delta / (i as f64);
        m2 += delta.component_mul(&(b - &mean));
    }
    Ok(m2 / (draws - 1) as f64)
}

/// Fit an intercept and the requested predictors in order. With collinearity,
/// uncertainty refers to the minimum-norm coefficients under the retained basis.
pub fn fit(panel: &Panel, target: &str, factors: &[String], errors: Errors) -> Result<Fit> {
    let (n, d) = (panel.keys.len(), panel.columns.len());
    if n < 2
        || factors.is_empty()
        || n.checked_mul(d) != Some(panel.values.len())
        || panel.values.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Invalid);
    }
    let index = |name: &str| {
        panel
            .columns
            .iter()
            .position(|c| c == name)
            .ok_or(Error::Invalid)
    };
    let target = index(target)?;
    let cols = factors
        .iter()
        .map(|name| index(name))
        .collect::<Result<Vec<_>>>()?;
    if cols.contains(&target) {
        return Err(Error::Invalid);
    }
    let y = DVector::from_fn(n, |i, _| panel.values[i * d + target]);
    let x = DMatrix::from_fn(n, cols.len() + 1, |i, j| {
        if j == 0 {
            1.
        } else {
            panel.values[i * d + cols[j - 1]]
        }
    });
    let basis = Basis::new(x.clone())?;
    let rank = basis.u.ncols();
    if n <= rank {
        return Err(Error::Invalid);
    }
    let b = &basis.l * basis.u.tr_mul(&y);
    let e = &y - &x * &b;
    let leverage: Vec<_> = basis.u.row_iter().map(|row| row.norm_squared()).collect();
    let var = match errors {
        Errors::Cluster(k, g) => basis.clustered(&e, k, g)?,
        Errors::Pairs { draws, seed } => bootstrap(&x, &y, rank, draws, seed)?,
        _ => {
            let (hc, lag) = match errors {
                Errors::Hc(k) if k <= 3 => (k, 0),
                Errors::Hac(lag) if lag < n => (0, lag),
                _ => return Err(Error::Invalid),
            };
            let mut scores = &basis.u * basis.l.transpose();
            for (i, mut row) in scores.row_iter_mut().enumerate() {
                let gap = 1. - leverage[i];
                if hc >= 2 && gap <= 64. * f64::EPSILON {
                    return Err(Error::Numerical);
                }
                let scale = match hc {
                    1 => (n as f64 / (n - rank) as f64).sqrt(),
                    2 => gap.sqrt().recip(),
                    3 => gap.recip(),
                    _ => 1.,
                };
                row *= e[i] * scale;
            }
            DVector::from_iterator(
                x.ncols(),
                scores.column_iter().map(|v| {
                    let mut sum = v.norm_squared();
                    for h in 1..=lag {
                        let weight = 1. - h as f64 / (lag + 1) as f64;
                        sum += 2. * weight * v.rows(h, n - h).dot(&v.rows(0, n - h));
                    }
                    sum
                }),
            )
        }
    };
    let rmse = e.norm() / (n as f64).sqrt();
    if !rmse.is_finite()
        || b.iter().any(|v| !v.is_finite())
        || var.iter().any(|&v| !v.is_finite() || v < 0.)
    {
        return Err(Error::Numerical);
    }
    Ok(Fit {
        coefficients: b.as_slice().to_vec(),
        standard_errors: var.iter().map(|v| v.sqrt()).collect(),
        rank,
        rmse,
        max_leverage: leverage.into_iter().fold(0., f64::max),
    })
}
