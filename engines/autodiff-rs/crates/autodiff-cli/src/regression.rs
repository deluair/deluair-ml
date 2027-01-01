//! Thin SVD least squares and uncertainty for the minimum-norm estimator.
use crate::{Result, Table};
use nalgebra::{DMatrix as Matrix, DVector as Vector};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Return coefficient standard errors, conditional on this design and rank.
pub fn fit(t: &Table, method: &str) -> Result<Value> {
    let (kind, option) = method.split_once(':').unwrap_or((method, ""));
    let clustered = matches!(kind, "CRV1" | "CRV2" | "CRV3");
    // For clustered runs, the caller appends the grouping column last.
    if t.columns.len() < 2 + usize::from(clustered) {
        return Err("specify at least one regressor".into());
    }
    let n = t.columns[0].len();
    let p = t.columns.len() - usize::from(clustered);
    let x = Matrix::from_fn(n, p, |i, j| if j == 0 { 1. } else { t.columns[j][i] });
    let y = Vector::from_column_slice(&t.columns[0]);
    let svd = x
        .clone()
        .try_svd(true, true, f64::EPSILON, 1000)
        .ok_or("SVD did not converge")?;
    let s = &svd.singular_values;
    let tol = f64::EPSILON * n.max(p) as f64 * s[0];
    let rank = s.iter().take_while(|&&v| v > tol).count();
    if rank == 0 || rank >= n {
        return Err("no residual degrees of freedom".into());
    }
    let u = svd.u.unwrap().columns(0, rank).into_owned();
    let mut map = svd.v_t.unwrap().rows(0, rank).transpose();
    for j in 0..rank {
        map.column_mut(j).scale_mut(1. / s[j]);
    }
    let pinv = &map * u.transpose();
    let beta = &pinv * &y;
    let resid = y - &x * &beta;
    let leverage = Vector::from_fn(n, |i, _| u.row(i).norm_squared());
    let mut variance = Vector::<f64>::zeros(p);
    let mut clusters = None;
    let df = (n - rank) as f64;
    match kind {
        "HC0" | "HC1" | "HC2" | "HC3" | "HAC" => {
            let lag = if kind == "HAC" {
                option.parse::<usize>()?
            } else {
                0
            };
            if lag >= n {
                return Err("lag must be below row count".into());
            }
            let mut scores = Vector::<f64>::zeros(n);
            for j in 0..p {
                for i in 0..n {
                    let d = 1. - leverage[i];
                    if matches!(kind, "HC2" | "HC3") && d <= 64. * f64::EPSILON {
                        return Err("unit leverage".into());
                    }
                    let scale = match kind {
                        "HC2" => d.sqrt(),
                        "HC3" => d,
                        _ => 1.,
                    };
                    scores[i] = pinv[(j, i)] * resid[i] / scale;
                }
                variance[j] = scores.norm_squared();
                if kind == "HC1" {
                    variance[j] *= n as f64 / df;
                }
                for l in 1..=lag {
                    let weight = 1. - l as f64 / (lag + 1) as f64;
                    variance[j] += 2. * weight * scores.rows(l, n - l).dot(&scores.rows(0, n - l));
                }
            }
        }
        "CRV1" | "CRV2" | "CRV3" => {
            let mut groups = BTreeMap::<u64, Vec<usize>>::new();
            for (i, &g) in t.columns[p].iter().enumerate() {
                groups
                    .entry(if g == 0. { 0 } else { g.to_bits() })
                    .or_default()
                    .push(i);
            }
            let count = groups.len();
            clusters = Some(count);
            if count < 2 {
                return Err("need multiple clusters".into());
            }
            for indices in groups.values() {
                let mut score = Vector::<f64>::zeros(rank);
                let mut gram = Matrix::<f64>::identity(rank, rank);
                for &i in indices {
                    for j in 0..rank {
                        score[j] += u[(i, j)] * resid[i];
                        if kind != "CRV1" {
                            for k in 0..rank {
                                gram[(j, k)] -= u[(i, j)] * u[(i, k)];
                            }
                        }
                    }
                }
                // U_g' f(I-U_g U_g') = f(I-U_g' U_g) U_g'.
                // Use a rank-sized eigendecomposition even for large clusters.
                if kind != "CRV1" {
                    let eig = gram.symmetric_eigen();
                    score = eig.eigenvectors.transpose() * score;
                    for (j, &v) in eig.eigenvalues.iter().enumerate() {
                        if v <= 64. * f64::EPSILON * n as f64 {
                            return Err("singular cluster leverage".into());
                        }
                        score[j] /= if kind == "CRV2" { v.sqrt() } else { v };
                    }
                    score = eig.eigenvectors * score;
                }
                let influence = &map * score;
                variance += influence.component_mul(&influence);
            }
            let g = count as f64;
            variance *= match kind {
                "CRV1" => g / (g - 1.) * (n - 1) as f64 / df,
                "CRV3" => (g - 1.) / g,
                _ => 1.,
            };
        }
        "bootstrap" => {
            let reps = option.parse::<usize>()?;
            if reps < 2 {
                return Err("need at least two bootstrap replicates".into());
            }
            let mut seed = 42_u64;
            let mut draw = Vector::<f64>::zeros(n);
            let mut mean = Vector::<f64>::zeros(p);
            let mut delta = Vector::<f64>::zeros(p);
            let center = resid.mean();
            for rep in 1..=reps {
                for v in draw.iter_mut() {
                    // SplitMix64. Multiply-high maps to an observation index.
                    seed = seed.wrapping_add(0x9e3779b97f4a7c15);
                    let mut z = seed;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    z ^= z >> 31;
                    *v = resid[((z as u128 * n as u128) >> 64) as usize] - center;
                }
                delta.gemv(1., &pinv, &draw, 0.);
                for j in 0..p {
                    let d = delta[j] - mean[j];
                    mean[j] += d / rep as f64;
                    variance[j] += d * (delta[j] - mean[j]);
                }
            }
            variance /= (reps - 1) as f64;
        }
        _ => return Err("unknown covariance estimator".into()),
    }
    if variance.iter().any(|v| !v.is_finite() || *v < 0.)
        || !beta.iter().all(|v| v.is_finite())
        || !resid.norm_squared().is_finite()
    {
        return Err("invalid fit or variance".into());
    }
    let se = variance.map(f64::sqrt);
    Ok(
        json!({"response":t.names[0],"predictors":&t.names[1..p],"n":n,"dropped":t.dropped,"rank":rank,
        "columns":p,"method":method,"clusters":clusters,"condition_retained":s[0]/s[rank-1],
        "max_leverage":leverage.max(),"rss":resid.norm_squared(),"coefficients":beta.as_slice(),"se":se.as_slice()}),
    )
}
