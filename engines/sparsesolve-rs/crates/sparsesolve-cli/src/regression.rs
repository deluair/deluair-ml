//! Dense, rank-revealing least squares for small numbers of regressors.
//! Influence columns are columns of X⁺. Cluster adjustments work in the
//! retained left singular space, never materializing an n by n projector.
use crate::{missing, number, table, Result};
use nalgebra::{DMatrix, DVector, SVD};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub fn fit(path: &str, method: &str) -> Result<Value> {
    let (mut header, rows) = table(path)?;
    let cluster = matches!(method, "crv1" | "crv2" | "crv3");
    let offset = usize::from(cluster);
    if header.len() <= offset {
        return Err("expected response column".into());
    }
    let total = rows.len();
    let mut groups = BTreeMap::<String, Vec<usize>>::new();
    let mut data = Vec::new();
    let mut response = Vec::new();
    for row in rows {
        let fields = row[offset..]
            .iter()
            .map(|s| number(s))
            .collect::<Result<Vec<_>>>()?;
        if fields.contains(&None) || (cluster && missing(&row[0])) {
            continue;
        }
        if cluster {
            groups
                .entry(row[0].clone())
                .or_default()
                .push(response.len());
        }
        response.push(fields[0].unwrap());
        data.push(1.);
        data.extend(fields[1..].iter().flatten());
    }
    let n = response.len();
    let p = header.len() - offset;
    if n == 0 {
        return Err("no complete rows".into());
    }
    let y = DVector::from_vec(response);
    let x = DMatrix::from_row_slice(n, p, &data);
    let svd = SVD::try_new(x.clone(), true, true, f64::EPSILON * 5., 10000)
        .ok_or("SVD did not converge")?;
    let tol = f64::EPSILON * (n.max(p) as f64) * svd.singular_values[0];
    let rank = svd.singular_values.iter().filter(|&&s| s > tol).count();
    if rank == 0 {
        return Err("no numerical rank".into());
    }
    let u = svd.u.as_ref().unwrap().columns(0, rank).into_owned();
    let pinv = svd.pseudo_inverse(tol)?;
    let beta = &pinv * &y;
    let residual = y - &x * &beta;
    let mut var = DVector::<f64>::zeros(p);
    let df = (n - rank) as f64;
    if df == 0. && method != "none" {
        return Err("no residual degrees of freedom".into());
    }
    match method {
        "none" => {}
        "hc0" | "hc1" | "hc2" | "hc3" => {
            for i in 0..n {
                let h = 1. - u.row(i).norm_squared();
                if matches!(method, "hc2" | "hc3") && h <= 1e-12 {
                    return Err("unit leverage".into());
                }
                let weight = match method {
                    "hc1" => n as f64 / df,
                    "hc2" => h.recip(),
                    "hc3" => h.powi(-2),
                    _ => 1.,
                };
                for j in 0..p {
                    var[j] += weight * (pinv[(j, i)] * residual[i]).powi(2);
                }
            }
        }
        "crv1" | "crv2" | "crv3" => {
            let g = groups.len() as f64;
            if g < 2. {
                return Err("need at least two clusters".into());
            }
            for ids in groups.values() {
                let mut e = residual.select_rows(ids);
                if method != "crv1" {
                    // f(I-Ug Ugᵀ)e = e + Ug V diag((f(1-s)-1)/s) Vᵀ Ugᵀe
                    // where V diag(s) Vᵀ = Ugᵀ Ug.
                    let ug = u.select_rows(ids);
                    let eig = (ug.transpose() * &ug).symmetric_eigen();
                    let v = eig.eigenvectors;
                    let mut z = v.transpose() * (ug.transpose() * &e);
                    for (a, s) in z.iter_mut().zip(eig.eigenvalues.iter()) {
                        let h = 1. - s;
                        if h <= 1e-12 {
                            return Err("singular cluster adjustment".into());
                        }
                        *a /= if method == "crv2" {
                            h.sqrt() * (1. + h.sqrt())
                        } else {
                            h
                        };
                    }
                    e += ug * (v * z);
                }
                let score = pinv.select_columns(ids) * e;
                var += score.component_mul(&score);
            }
            var *= match method {
                "crv1" => g / (g - 1.) * ((n - 1) as f64 / df),
                "crv3" => (g - 1.) / g,
                _ => 1.,
            };
        }
        _ if method.starts_with("hac:") => {
            let lag = method[4..].parse::<usize>()?;
            if lag >= n {
                return Err("HAC lag must be smaller than sample".into());
            }
            // Bartlett kernel via zero-padded moving sums in linear time.
            for j in 0..p {
                let score = |i: usize| pinv[(j, i)] * residual[i];
                let mut sum = 0.;
                for i in 0..n + lag {
                    if i < n {
                        sum += score(i)
                    }
                    if i > lag {
                        sum -= score(i - lag - 1)
                    }
                    var[j] += sum * sum;
                }
            }
            var /= (lag + 1) as f64;
        }
        _ if method.starts_with("wild:") => {
            let draws = method[5..].parse::<usize>()?;
            if draws < 2 {
                return Err("need multiple bootstrap draws".into());
            }
            let mut state = 0x4d595df4d0f33173u64;
            let mut mean = DVector::<f64>::zeros(p);
            let mut noise = residual.clone();
            let mut sample = DVector::zeros(p);
            for k in 1..=draws {
                for (v, &e) in noise.iter_mut().zip(&residual) {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    *v = if state >> 63 == 0 { e } else { -e };
                }
                sample.gemv(1., &pinv, &noise, 0.);
                for j in 0..p {
                    let delta = sample[j] - mean[j];
                    mean[j] += delta / (k as f64);
                    var[j] += delta * (sample[j] - mean[j]);
                }
            }
            var /= (draws - 1) as f64;
        }
        _ => return Err("expected none, hc0-3, crv1-3, hac:L or wild:B".into()),
    }
    let se = var.map(f64::sqrt);
    let rss = residual.norm_squared();
    if !rss.is_finite() || beta.iter().chain(se.iter()).any(|x| !x.is_finite()) {
        return Err("nonfinite regression result".into());
    }
    let target = std::mem::replace(&mut header[offset], "(intercept)".into());
    Ok(
        json!({"response":target,"terms":&header[offset..],"n":n,"dropped":total-n,"rank":rank,
        "svd_cutoff":tol,"coefficients":beta.as_slice(),"rss":rss,"method":method,
        "se":(method!="none").then_some(se.as_slice())}),
    )
}
