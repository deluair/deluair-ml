//! Evaluation on held-out observations. Nuisance functions and rankings should be
//! estimated independently of the evaluation outcomes (or cross-fitted).
use crate::{Matrix, Result};
use std::collections::HashMap;

/// Binary-treatment augmented inverse probability scores. `e` is P(W=1|X).
pub fn dr_scores(y: &[f64], w: &[f64], e: &[f64], mu0: &[f64], mu1: &[f64]) -> Result<Vec<f64>> {
    let n = y.len();
    if n == 0 || [w, e, mu0, mu1].iter().any(|a| a.len() != n) {
        return Err("score input lengths differ or are empty");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if !(e[i] > 0. && e[i] < 1.) {
            return Err("propensity must lie strictly between zero and one");
        }
        let correction = match w[i] {
            1. => (y[i] - mu1[i]) / e[i],
            0. => (mu0[i] - y[i]) / (1. - e[i]),
            _ => return Err("expected binary treatment"),
        };
        let score = mu1[i] - mu0[i] + correction;
        if !score.is_finite() {
            return Err("nonfinite treatment score");
        }
        out.push(score);
    }
    Ok(out)
}

pub(crate) fn groups(n: usize, clusters: Option<&[usize]>) -> Result<(Vec<usize>, usize)> {
    let Some(ids) = clusters else {
        return Ok(((0..n).collect(), n));
    };
    if ids.len() != n {
        return Err("wrong cluster vector length");
    }
    let mut map = HashMap::new();
    let rows = ids
        .iter()
        .map(|&id| {
            let next = map.len();
            *map.entry(id).or_insert(next)
        })
        .collect();
    if map.len() < 2 {
        return Err("at least two independent clusters required");
    }
    Ok((rows, map.len()))
}

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, StudentsT};

#[derive(Clone, Copy, Debug)]
pub enum Variance {
    HC0,
    HC1,
    HC2,
    HC3,
    CRV1,
    CRV2,
    CRV3,
    /// Bartlett kernel, row order is time order.
    Hac(usize),
    /// Fixed-design wild bootstrap with one Rademacher draw per independent unit.
    Wild {
        draws: usize,
        seed: u64,
    },
}

#[derive(Debug)]
pub struct Projection {
    /// Minimum-norm solution when some columns are aliased.
    pub coefficients: Vec<f64>,
    pub covariance: Vec<f64>,
    pub se: Vec<f64>,
    pub rank: usize,
    pub max_leverage: f64,
    pub condition: f64,
    pub units: usize,
}

fn default_variance(c: Option<&[usize]>) -> Variance {
    if c.is_some() {
        Variance::CRV1
    } else {
        Variance::HC1
    }
}

pub fn blp(x: Matrix<'_>, scores: &[f64], clusters: Option<&[usize]>) -> Result<Projection> {
    best_linear_projection(x, scores, clusters, default_variance(clusters))
}

/// Column-pivoted QR followed by a QR of the retained R transpose.
/// Compute the sandwich in the retained orthonormal basis.
pub fn best_linear_projection(
    x: Matrix,
    scores: &[f64],
    clusters: Option<&[usize]>,
    variance: Variance,
) -> Result<Projection> {
    use Variance::*;
    let (n, p) = (x.n, x.p);
    if n < 2
        || p == 0
        || n.checked_mul(p) != Some(x.data.len())
        || scores.len() != n
        || !scores.iter().chain(x.data).all(|a| a.is_finite())
    {
        return Err("invalid projection inputs");
    }
    if !matches!(variance, Wild { .. })
        && clusters.is_some() != matches!(variance, CRV1 | CRV2 | CRV3)
    {
        return Err("use a cluster covariance with cluster ids");
    }
    let (group, g) = groups(n, clusters)?;
    let (basis, r, perm) = DMatrix::from_column_slice(n, p, x.data)
        .col_piv_qr()
        .unpack();
    let tol = r[(0, 0)].abs() * n.max(p) as f64 * f64::EPSILON;
    let rank = r.diagonal().iter().take_while(|v| v.abs() > tol).count();
    if rank == 0 || rank >= n {
        return Err("zero rank or no residual degrees of freedom");
    }
    let u = basis.columns(0, rank).into_owned();
    // X P = U R, R' = V T. Minimum-norm inverse maps via P V T^{-T}.
    let (v, t) = r.rows(0, rank).transpose().qr().unpack();
    let inv = t
        .solve_upper_triangular(&DMatrix::identity(rank, rank))
        .ok_or("singular projection")?;
    let condition = t.norm() * inv.norm();
    let mut map = v * inv.transpose();
    perm.inv_permute_rows(&mut map);
    let y = DVector::from_column_slice(scores);
    let fit = u.tr_mul(&y);
    let beta = &map * &fit;
    let residual = y - &u * fit;
    let mut z = DMatrix::<f64>::zeros(rank, g);
    let mut max_leverage = 0_f64;
    for i in 0..n {
        let h = u.row(i).norm_squared();
        max_leverage = max_leverage.max(h);
        let mut r = residual[i];
        if matches!(variance, HC2 | HC3) {
            if 1. - h <= 1e-12 {
                return Err("unit leverage");
            }
            r /= if matches!(variance, HC2) {
                (1. - h).sqrt()
            } else {
                1. - h
            };
        }
        for j in 0..rank {
            z[(j, group[i])] += r * u[(i, j)];
        }
    }
    if matches!(variance, CRV2 | CRV3) {
        // U_g' f(I-U_g U_g') r_g = f(I-U_g' U_g) U_g' r_g.
        // Work with rank x rank blocks even for very large clusters.
        let mut rows = vec![Vec::new(); g];
        for (i, &id) in group.iter().enumerate() {
            rows[id].push(i);
        }
        for (id, idx) in rows.iter().enumerate() {
            let ug = u.select_rows(idx);
            let eig = ug.tr_mul(&ug).symmetric_eigen();
            let mut rotated = eig.eigenvectors.tr_mul(&z.column(id));
            for (v, &h) in rotated.iter_mut().zip(eig.eigenvalues.iter()) {
                if 1. - h <= 1e-12 {
                    return Err("singular cluster leverage");
                }
                *v /= if matches!(variance, CRV2) {
                    (1. - h).sqrt()
                } else {
                    1. - h
                };
            }
            z.set_column(id, &(eig.eigenvectors * rotated));
        }
    }
    let mut meat = &z * z.transpose();
    match variance {
        HC1 | CRV1 => meat *= g as f64 / (g - 1) as f64 * (n - 1) as f64 / (n - rank) as f64,
        Hac(lags) => {
            if lags >= n {
                return Err("HAC lag exceeds sample");
            }
            for lag in 1..=lags {
                let cross = z.columns(lag, n - lag) * z.columns(0, n - lag).transpose();
                meat += (&cross + cross.transpose()) * (1. - lag as f64 / (lags + 1) as f64);
            }
        }
        Wild { draws, seed } => {
            if draws < 2 {
                return Err("need two bootstrap draws");
            }
            let mut rng = crate::forest::Rng(seed);
            let mut mean = DVector::zeros(rank);
            let mut signs = DVector::zeros(g);
            meat.fill(0.);
            for b in 1..=draws {
                for v in signs.iter_mut() {
                    *v = if rng.next() >> 63 == 0 { -1. } else { 1. };
                }
                let delta = &z * &signs - &mean;
                mean += &delta / (b as f64);
                meat += &delta * delta.transpose() * ((b - 1) as f64 / b as f64);
            }
            meat /= (draws - 1) as f64;
        }
        _ => {}
    }
    let cov = &map * meat * map.transpose();
    if !cov.iter().chain(beta.iter()).all(|v| v.is_finite()) {
        return Err("nonfinite projection");
    }
    Ok(Projection {
        coefficients: beta.as_slice().to_vec(),
        covariance: cov.as_slice().to_vec(),
        se: cov.diagonal().iter().map(|v| v.max(0.).sqrt()).collect(),
        rank,
        max_leverage,
        condition,
        units: g,
    })
}

#[derive(Debug)]
pub struct Effect {
    pub estimate: f64,
    pub se: f64,
    pub min_overlap: f64,
    pub max_ipw: f64,
}
pub fn average_treatment_effect(
    y: &[f64],
    w: &[f64],
    e: &[f64],
    mu0: &[f64],
    mu1: &[f64],
    clusters: Option<&[usize]>,
    variance: Variance,
) -> Result<Effect> {
    let scores = dr_scores(y, w, e, mu0, mu1)?;
    let fit = best_linear_projection(
        Matrix::new(&vec![1.; y.len()], y.len())?,
        &scores,
        clusters,
        variance,
    )?;
    Ok(Effect {
        estimate: fit.coefficients[0],
        se: fit.se[0],
        min_overlap: e.iter().map(|&p| p.min(1. - p)).fold(1., f64::min),
        max_ipw: e
            .iter()
            .zip(w)
            .map(|(&p, &a)| 1. / if a == 1. { p } else { 1. - p })
            .fold(1., f64::max),
    })
}

#[derive(Debug)]
pub struct Calibration {
    pub fit: Projection,
    /// Upper-tail tests against zero, in mean and differential order.
    pub p_value: [f64; 2],
}
/// Use held-out or cross-fitted predictions. Inputs are Y-m, W-e and CATE.
pub fn test_calibration(
    y_res: &[f64],
    w_res: &[f64],
    tau: &[f64],
    clusters: Option<&[usize]>,
    variance: Variance,
) -> Result<Calibration> {
    let n = tau.len();
    if n < 3 || w_res.len() != n || y_res.len() != n {
        return Err("invalid calibration inputs");
    }
    let avg = tau.iter().sum::<f64>() / n as f64;
    let design: Vec<_> = w_res
        .iter()
        .map(|w| w * avg)
        .chain(w_res.iter().zip(tau).map(|(w, t)| w * (t - avg)))
        .collect();
    let fit = best_linear_projection(Matrix::new(&design, n)?, y_res, clusters, variance)?;
    if fit.rank != 2 || fit.se.contains(&0.) {
        return Err("unidentified calibration test");
    }
    let df = if clusters.is_some() {
        fit.units - 1
    } else {
        n - 2
    };
    let dist = StudentsT::new(0., 1., df as f64).map_err(|_| "invalid degrees of freedom")?;
    let p_value = std::array::from_fn(|j| dist.sf(fit.coefficients[j] / fit.se[j]));
    Ok(Calibration { fit, p_value })
}

pub use rate as rank_average_treatment_effect;
#[derive(Debug)]
pub struct Rate {
    pub autoc: f64,
    pub autoc_se: f64,
    pub qini: f64,
    pub qini_se: f64,
}

/// Integrals of TOC(u) and u TOC(u) on [0,1], respectively. Higher priority
/// ranks first. Fractional selection within ties is uniform. Standard errors
/// differentiate the empirical functional, including the estimated rank CDF.
pub fn rate(priority: &[f64], scores: &[f64], clusters: Option<&[usize]>) -> Result<Rate> {
    let n = scores.len();
    if n < 2 || priority.len() != n || !priority.iter().chain(scores).all(|x| x.is_finite()) {
        return Err("invalid ranking or treatment scores");
    }
    let (group, g) = groups(n, clusters)?;
    let mut idx: Vec<_> = (0..n).collect();
    idx.sort_unstable_by(|&i, &j| priority[j].partial_cmp(&priority[i]).unwrap());
    let mut influence = vec![[0.; 2]; n];
    let mut shift = [0.; 2];
    let mut center = [0.; 2];
    let mut value = [0.; 2];
    let mut prev_mean = 0.;
    let mut left = 0;
    let size = n as f64;
    while left < n {
        let mut right = left + 1;
        while right < n && priority[idx[right]] == priority[idx[left]] {
            right += 1;
        }
        let rows = &idx[left..right];
        let mean = rows.iter().map(|&i| scores[i]).sum::<f64>() / rows.len() as f64;
        let a = left as f64 / size;
        let b = right as f64 / size;
        // H'(u) = [-ln(u)-1, 1/2-u]. A jump in the conditional mean
        // contributes (previous-current)*H'(a) to all preceding ranks.
        if left != 0 {
            let diff = prev_mean - mean;
            value[0] -= diff * a * a.ln();
            value[1] += diff * 0.5 * a * (1. - a);
            shift[0] += diff * (a.ln() + 1.);
            shift[1] -= diff * (0.5 - a);
        }
        let avg = [
            if left == 0 {
                -b.ln()
            } else {
                -b.ln() - a * ((b - a) / a).ln_1p() / (b - a)
            },
            0.5 * (1. - a - b),
        ];
        for &i in rows {
            for k in 0..2 {
                let v = shift[k] + (scores[i] - mean) * avg[k];
                influence[i][k] = v;
                center[k] += v;
            }
        }
        prev_mean = mean;
        left = right;
    }
    let mut cluster_sum = vec![[0.; 2]; g];
    for (v, id) in influence.iter().zip(group) {
        for k in 0..2 {
            cluster_sum[id][k] += v[k] - center[k] / size;
        }
    }
    let se = |k: usize| {
        (cluster_sum.iter().map(|v| v[k] * v[k]).sum::<f64>() * g as f64 / (g - 1) as f64).sqrt()
            / size
    };
    let (autoc_se, qini_se) = (se(0), se(1));
    if ![value[0], value[1], autoc_se, qini_se]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err("nonfinite rank statistic");
    }
    Ok(Rate {
        autoc: value[0],
        autoc_se,
        qini: value[1],
        qini_se,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} versus {b}");
    }
    #[test]
    fn augmented_scores() {
        assert_eq!(
            dr_scores(&[4., 2.], &[1., 0.], &[0.25, 0.5], &[1., 1.], &[3., 3.]).unwrap(),
            [6., 0.]
        );
        assert!(dr_scores(&[1.], &[1.], &[1.], &[0.], &[1.]).is_err());
    }
    #[test]
    fn two_group_projection() {
        let x = Matrix::new(&[1., 1., 1., 1., 0., 0., 1., 1.], 4).unwrap();
        let y = [1., 3., 4., 8.];
        let p = blp(x, &y, None).unwrap();
        near(p.coefficients[0], 2.);
        near(p.coefficients[1], 4.);
        near(p.covariance[1], -1.);
        near(p.se[1], 5f64.sqrt());
        let c = blp(x, &y, Some(&[42, 9, 42, 9])).unwrap();
        near(c.se[1], 1.5f64.sqrt());
        let alias = blp(Matrix::new(&[1.; 8], 4).unwrap(), &y, None).unwrap();
        assert_eq!(alias.rank, 1);
        near(alias.coefficients[0], 2.);
        near(alias.coefficients[1], 2.);
    }
    #[test]
    fn fractional_ranking() {
        let l = std::f64::consts::LN_2;
        let r = rate(&[1., 0.], &[2., 0.], None).unwrap();
        near(r.autoc, l);
        near(r.autoc_se, 1. - l);
        near(r.qini, 0.25);
        near(r.qini_se, 0.);
        let t = rate(&[1., 1., 0., 0.], &[3., 1., 1., -1.], Some(&[1, 2, 2, 1])).unwrap();
        near(t.autoc, l);
        near(t.autoc_se, l);
        near(t.qini, 0.25);
        near(t.qini_se, 0.25);
        let tied = rate(&[1.; 3], &[3., 1., 2.], None).unwrap();
        near(tied.autoc, 0.);
        near(tied.autoc_se, 0.);
        near(tied.qini, 0.);
        near(tied.qini_se, 0.);
    }
}

#[test]
fn leverage_rank_and_invalid_inference() {
    let x = Matrix::new(&[1., 1., 1., 1., 1., 0., 0., 0.], 4).unwrap();
    let y = [1., 2., 3., 4.];
    assert!(best_linear_projection(x, &y, None, Variance::HC3).is_err());
    assert!(best_linear_projection(x, &y, Some(&[4, 4, 7, 7]), Variance::CRV2).is_err());
    assert!(best_linear_projection(x, &y, None, Variance::Hac(4)).is_err());
    assert!(best_linear_projection(x, &y, None, Variance::CRV1).is_err());
    assert!(test_calibration(&y, &y, &[1.; 4], None, Variance::HC1).is_err());
    assert!(blp(Matrix::new(&[0.; 4], 4).unwrap(), &y, None).is_err());
}
