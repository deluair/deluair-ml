//! Linear adjustment and propensity estimation for a binary exposure.
use crate::random::Rng;
use nalgebra::{DMatrix, DVector};

type Result<T> = std::result::Result<T, &'static str>;

fn basis(x: &[f64], z: &[f64]) -> Result<DMatrix<f64>> {
    let n = z.len();
    if !z.contains(&0.)
        || !z.contains(&1.)
        || z.iter().any(|&v| v != 0. && v != 1.)
        || !x.len().is_multiple_of(n)
        || x.iter().any(|v| !v.is_finite())
    {
        return Err("need finite row-major controls and both binary arms");
    }
    let p = x.len() / n;
    let mut a = DMatrix::from_element(n, p + 1, 1.);
    for j in 0..p {
        let scale = (0..n)
            .map(|i| x[i * p + j].abs())
            .fold(0., f64::max)
            .max(f64::MIN_POSITIVE);
        for i in 0..n {
            a[(i, j + 1)] = x[i * p + j] / scale;
        }
    }
    let svd = a.clone().svd(false, true);
    let tol = f64::EPSILON * n.max(p + 1) as f64 * svd.singular_values[0];
    let rank = svd.singular_values.iter().take_while(|&&v| v > tol).count();
    if rank >= n {
        return Err("saturated control design");
    }
    let estimable = a * svd.v_t.unwrap().rows(0, rank).transpose();
    Ok(estimable.qr().q())
}

/// Logistic maximum likelihood on the estimable column space, including an intercept.
pub fn propensity(x: &[f64], z: &[f64]) -> Result<Vec<f64>> {
    let u = basis(x, z)?;
    let mut eta = DVector::<f64>::zeros(z.len());
    let target = DVector::from_column_slice(z);
    for _ in 0..80 {
        let pi = eta.map(|v| 1. / (1. + (-v).exp()));
        if pi.iter().any(|&v| !(0. < v && v < 1.)) {
            return Err("propensity separation or numerical overflow");
        }
        let mut weighted = u.clone();
        for (i, &p) in pi.iter().enumerate() {
            weighted.row_mut(i).scale_mut(p * (1. - p));
        }
        let h = u.tr_mul(&weighted);
        let grad = u.tr_mul(&(&target - &pi));
        let step = &u
            * h.cholesky()
                .ok_or("singular propensity information")?
                .solve(&grad);
        let size = step.amax();
        if size < 1e-9 {
            return Ok(pi.as_slice().to_vec());
        }
        eta += step / (size / 4.).max(1.);
    }
    Err("logistic propensity did not converge")
}

#[derive(Debug)]
pub struct Adjustment {
    pub coefficient: f64,
    pub rank: usize,
    pub hc: [f64; 4],
    pub crv: Option<[f64; 3]>,
    pub hac: Option<f64>,
    pub bootstrap: Option<f64>,
}

fn residualize(u: &DMatrix<f64>, v: &[f64]) -> DVector<f64> {
    let v = DVector::from_column_slice(v);
    // Reproject to remove roundoff left by the first pass through the SVD basis.
    let residual = &v - u * u.tr_mul(&v);
    &residual - u * u.tr_mul(&residual)
}

fn contrast(u: &DMatrix<f64>, z: &[f64]) -> Result<DVector<f64>> {
    let q = residualize(u, z);
    let s = q.norm_squared();
    if s <= f64::EPSILON * z.len() as f64 {
        return Err("treatment absorbed by controls");
    }
    Ok(q / s)
}

/// OLS exposure contrast with HC0..3, optional CR1..3, Bartlett HAC and iid pairs bootstrap.
pub fn adjust(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    groups: Option<&[usize]>,
    lag: Option<usize>,
    bootstrap: usize,
    seed: u64,
) -> Result<Adjustment> {
    let n = z.len();
    if y.len() != n
        || y.iter().any(|v| !v.is_finite())
        || groups.is_some_and(|g| g.len() != n)
        || lag.is_some_and(|l| l >= n)
        || bootstrap == 1
    {
        return Err("invalid adjustment arguments");
    }
    let u = basis(x, z)?;
    let rank = u.ncols() + 1;
    if rank >= n {
        return Err("no residual degrees of freedom");
    }
    let q = contrast(&u, z)?;
    let beta = q.dot(&DVector::from_column_slice(y));
    let mut design = u.insert_column(rank - 1, 0.);
    design.set_column(rank - 1, &q.normalize());
    let e = residualize(&design, y);
    let influence = q.component_mul(&e);
    let mut hc = [0.; 4];
    for (i, row) in design.row_iter().enumerate() {
        let d = 1. - row.norm_squared();
        if d <= 1e-12 {
            return Err("unit leverage, HC2/3 undefined");
        }
        let v = influence[i].powi(2);
        hc[0] += v;
        hc[2] += v / d;
        hc[3] += v / (d * d);
    }
    let df = n - rank;
    hc[1] = hc[0] * n as f64 / df as f64;
    let hac = lag.map(|l| {
        let mut v = hc[0];
        for k in 1..=l {
            v += 2.
                * (1. - k as f64 / (l + 1) as f64)
                * influence.rows(k, n - k).dot(&influence.rows(0, n - k));
        }
        v.max(0.).sqrt()
    });
    let crv = if let Some(g) = groups {
        let mut ids = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        for (i, &id) in g.iter().enumerate() {
            ids.entry(id).or_default().push(i);
        }
        let count = ids.len() as f64;
        if count < 2. {
            return Err("need at least two clusters");
        }
        let mut v = [0.; 3];
        for idx in ids.values() {
            let a = design.select_rows(idx);
            let y = e.select_rows(idx);
            let w = q.select_rows(idx);
            let raw = w.dot(&y);
            let mut scores = [raw; 3];
            // Apply (I - A A')^(-1/2) and (-1) in the small right singular space.
            let eig = a.tr_mul(&a).symmetric_eigen();
            let left = eig.eigenvectors.tr_mul(&a.tr_mul(&w));
            let right = eig.eigenvectors.tr_mul(&a.tr_mul(&y));
            for (j, &lambda) in eig.eigenvalues.iter().enumerate() {
                let d = 1. - lambda;
                if d <= 1e-12 {
                    return Err("singular cluster leverage, CR2/3 undefined");
                }
                let product = left[j] * right[j];
                scores[1] += product / (d.sqrt() * (1. + d.sqrt()));
                scores[2] += product / d;
            }
            for j in 0..3 {
                v[j] += scores[j].powi(2);
            }
        }
        v[0] *= count / (count - 1.) * (n - 1) as f64 / df as f64;
        v[2] *= (count - 1.) / count;
        Some(v.map(f64::sqrt))
    } else {
        None
    };
    let boot = if bootstrap > 0 {
        let mut rng = Rng(seed);
        let mut mean = 0.;
        let mut ss = 0.;
        let p = x.len() / n;
        let mut xx = Vec::with_capacity(x.len());
        let mut zz = vec![0.; n];
        let mut yy = DVector::zeros(n);
        for j in 1..=bootstrap {
            xx.clear();
            for i in 0..n {
                let k = rng.index(n);
                xx.extend_from_slice(&x[k * p..(k + 1) * p]);
                zz[i] = z[k];
                yy[i] = y[k];
            }
            let b = contrast(&basis(&xx, &zz)?, &zz)?.dot(&yy);
            let delta = b - mean;
            mean += delta / j as f64;
            ss += delta * (b - mean);
        }
        Some((ss / (bootstrap - 1) as f64).sqrt())
    } else {
        None
    };
    if !beta.is_finite()
        || hc
            .iter()
            .chain(crv.iter().flatten())
            .chain(hac.iter())
            .chain(boot.iter())
            .any(|a| !a.is_finite())
    {
        return Err("nonfinite adjustment, rescale outcome");
    }
    Ok(Adjustment {
        coefficient: beta,
        rank,
        hc: hc.map(f64::sqrt),
        crv,
        hac,
        bootstrap: boot,
    })
}
