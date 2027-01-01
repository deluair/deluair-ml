//! Complete-case numeric tables, rank diagnostics and frequentist sensitivity checks.
use crate::{math::Rng, HmcSmcError::InvalidInput, HmcSmcResult as Result};
use nalgebra::{DMatrix as Matrix, DVector as Vector};
use serde_json::Value;
use std::{collections::BTreeMap, fs::File, io::Read};

/// Standardized design including a leading intercept. Coefficients are per population SD.
#[derive(Clone, Debug)]
pub struct Design {
    pub(crate) x: Matrix<f64>,
    pub(crate) y: Vector<f64>,
    groups: Vec<String>,
    /// Names in design order.
    pub names: Vec<String>,
    /// Means of non-intercept columns.
    pub centers: Vec<f64>,
    /// Population SDs of non-intercept columns. Constant columns become zero.
    pub scales: Vec<f64>,
    /// Number of incomplete cases removed.
    pub dropped: usize,
    /// Numerical rank at max(n,p) times machine precision relative tolerance.
    pub rank: usize,
}
fn invalid(e: impl std::fmt::Display) -> crate::HmcSmcError {
    InvalidInput(e.to_string())
}
fn missing(s: &str) -> bool {
    matches!(s, "" | ".")
        || ["na", "nan", "n/a", "null"]
            .iter()
            .any(|x| s.eq_ignore_ascii_case(x))
}
impl Design {
    /// Load CSV with headers or a JSON array of records, optionally gzip compressed.
    pub fn read(
        path: &str,
        response: &str,
        features: &[&str],
        cluster: Option<&str>,
    ) -> Result<Self> {
        let mut keys = vec![response];
        keys.extend(features);
        keys.extend(cluster);
        if keys.iter().any(|s| s.is_empty())
            || features.is_empty()
            || features
                .iter()
                .enumerate()
                .any(|(i, s)| *s == response || features[..i].contains(s))
        {
            return Err(invalid("expected distinct response and predictors"));
        }
        let file = File::open(path).map_err(invalid)?;
        let input: Box<dyn Read> = if path.ends_with(".gz") {
            Box::new(flate2::read::MultiGzDecoder::new(file))
        } else {
            Box::new(file)
        };
        let mut data = Vec::new();
        let mut groups = Vec::new();
        let mut dropped = 0;
        let mut add = |i: usize, values: &[&str]| -> Result<()> {
            let mut skip = false;
            let start = data.len();
            for (&s, name) in values[..features.len() + 1].iter().zip(&keys) {
                if missing(s) {
                    skip = true;
                    continue;
                }
                let v = s
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| invalid(format!("record {i}, {name}: invalid number {s}")))?;
                data.push(v);
            }
            if cluster.is_some() {
                let group = values[features.len() + 1];
                if missing(group) {
                    skip = true
                }
                if !skip {
                    groups.push(group.to_owned())
                }
            }
            if skip {
                data.truncate(start);
                dropped += 1
            }
            Ok(())
        };
        if path.trim_end_matches(".gz").ends_with(".json") {
            let rows: Vec<Value> = serde_json::from_reader(input).map_err(invalid)?;
            for (i, r) in rows.iter().enumerate() {
                let obj = r
                    .as_object()
                    .ok_or_else(|| invalid("expected JSON objects"))?;
                let cells = keys
                    .iter()
                    .map(|k| match obj.get(*k) {
                        None | Some(Value::Null) => Ok(String::new()),
                        Some(Value::String(s)) => Ok(s.clone()),
                        Some(Value::Number(n)) => Ok(n.to_string()),
                        _ => Err(invalid(format!("invalid JSON field {k}"))),
                    })
                    .collect::<Result<Vec<_>>>()?;
                add(i + 1, &cells.iter().map(|s| s.trim()).collect::<Vec<_>>())?;
            }
        } else {
            let mut csv = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(input);
            let headers = csv.headers().map_err(invalid)?;
            let ids = keys
                .iter()
                .map(|k| {
                    let mut matches = headers.iter().enumerate().filter(|(_, v)| v == k);
                    match (matches.next(), matches.next()) {
                        (Some((j, _)), None) => Ok(j),
                        _ => Err(invalid(format!("missing or ambiguous header {k}"))),
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let mut r = csv::StringRecord::new();
            let mut i = 0;
            while csv.read_record(&mut r).map_err(invalid)? {
                i += 1;
                add(i, &ids.iter().map(|&j| &r[j]).collect::<Vec<_>>())?;
            }
        }
        let d = features.len() + 1;
        let n = data.len() / d;
        if n < 2 {
            return Err(invalid("at least two complete observations required"));
        }
        let mut x = Matrix::from_row_slice(n, d, &data);
        let y = x.column(0).into_owned();
        x.column_mut(0).fill(1.);
        let mut centers = Vec::new();
        let mut scales = Vec::new();
        for mut col in x.column_iter_mut().skip(1) {
            let base = col[0];
            let center = base + col.iter().map(|v| v - base).sum::<f64>() / n as f64;
            col.add_scalar_mut(-center);
            let sd = col.norm() / (n as f64).sqrt();
            if !sd.is_finite() {
                return Err(invalid("column cannot be scaled"));
            }
            if sd > 0. {
                col /= sd
            } else {
                col.fill(0.)
            }
            centers.push(center);
            scales.push(sd);
        }
        let rank = rank(&x);
        let mut names = vec!["intercept".into()];
        names.extend(features.iter().map(|s| s.to_string()));
        Ok(Self {
            x,
            y,
            names,
            centers,
            scales,
            rank,
            dropped,
            groups,
        })
    }
    /// Complete cases.
    pub fn rows(&self) -> usize {
        self.y.len()
    }
    /// Row-major standardized predictors without the intercept and unscaled response.
    pub fn logistic(&self) -> Result<crate::BayesianLogisticModel> {
        let p = self.x.ncols() - 1;
        crate::BayesianLogisticModel::new(
            self.x.columns(1, p).transpose().as_slice().to_vec(),
            self.y.as_slice().to_vec(),
            self.rows(),
            p,
            5.,
            2.5,
        )
    }
    /// Minimum-norm OLS and standard errors on the standardized design.
    pub fn ols(&self, method: Variance) -> Result<(Vec<f64>, Vec<f64>)> {
        let (n, d) = self.x.shape();
        if self.rank >= n {
            return Err(invalid("no residual degrees of freedom"));
        }
        let pinv = inverse(&self.x, self.rank)?;
        let b = &pinv * &self.y;
        let e = &self.y - &self.x * &b;
        let mut var = Vector::<f64>::zeros(d);
        match method {
            Variance::Hc(k) if k <= 3 => {
                for i in 0..n {
                    let h = (0..d).map(|j| self.x[(i, j)] * pinv[(j, i)]).sum::<f64>();
                    if k >= 2 && 1. - h <= 1e-12 {
                        return Err(invalid("unit leverage"));
                    }
                    let w = match k {
                        1 => n as f64 / (n - self.rank) as f64,
                        2 => 1. / (1. - h),
                        3 => 1. / (1. - h).powi(2),
                        _ => 1.,
                    };
                    for j in 0..d {
                        var[j] += w * (pinv[(j, i)] * e[i]).powi(2)
                    }
                }
            }
            Variance::Hac(lags) if lags < n => {
                for j in 0..d {
                    let s = pinv.row(j).transpose().component_mul(&e);
                    var[j] = s.norm_squared();
                    for l in 1..=lags {
                        var[j] += 2.
                            * (1. - l as f64 / (lags + 1) as f64)
                            * s.rows(l, n - l).dot(&s.rows(0, n - l));
                    }
                }
            }
            Variance::Cluster(k @ 1..=3) => {
                let mut groups = BTreeMap::new();
                for (i, g) in self.groups.iter().enumerate() {
                    groups.entry(g).or_insert_with(Vec::new).push(i)
                }
                let count = groups.len();
                if count < 2 {
                    return Err(invalid("need at least two clusters"));
                }
                let basis = if k > 1 {
                    Some(
                        self.x
                            .clone()
                            .svd(true, false)
                            .u
                            .ok_or_else(|| invalid("missing SVD basis"))?
                            .columns(0, self.rank)
                            .into_owned(),
                    )
                } else {
                    None
                };
                for idx in groups.values() {
                    let a = pinv.select_columns(idx);
                    let mut residual = e.select_rows(idx);
                    if let Some(u) = &basis {
                        // Hgg = Ug Ug'. Apply (I-Hgg)^(-a) only in the thin left singular basis.
                        let svd = u.select_rows(idx).svd(true, false);
                        let v = svd.u.ok_or_else(|| invalid("missing cluster basis"))?;
                        let mut projected = v.transpose() * &residual;
                        for (z, &s) in projected.iter_mut().zip(svd.singular_values.iter()) {
                            if 1. - s * s <= 1e-12 {
                                return Err(invalid("singular cluster leverage"));
                            }
                            *z *= (1. - s * s).powf(if k == 2 { -0.5 } else { -1. }) - 1.;
                        }
                        residual += v * projected;
                    }
                    let score = a * residual;
                    var += score.component_mul(&score);
                }
                if k == 1 {
                    var *=
                        count as f64 / (count - 1) as f64 * (n - 1) as f64 / (n - self.rank) as f64
                }
                if k == 3 {
                    var *= (count - 1) as f64 / count as f64
                }
            }
            Variance::Bootstrap(reps, seed) if reps >= 2 => {
                let mut rng = Rng::new(seed);
                let mut mean = Vector::zeros(d);
                for t in 1..=reps {
                    let ids = (0..n)
                        .map(|_| (rng.next_f64() * n as f64) as usize)
                        .collect::<Vec<_>>();
                    let x = self.x.select_rows(&ids);
                    let draw = inverse(&x, self.rank)? * self.y.select_rows(&ids);
                    let delta = &draw - &mean;
                    mean += &delta / t as f64;
                    var += delta.component_mul(&(draw - &mean));
                }
                var /= (reps - 1) as f64;
            }
            _ => return Err(invalid("invalid covariance option")),
        }
        if !b.iter().all(|v| v.is_finite()) || var.iter().any(|v| !v.is_finite() || *v < 0.) {
            return Err(invalid("invalid OLS moments"));
        }
        Ok((
            b.as_slice().to_vec(),
            var.iter().map(|v| v.sqrt()).collect(),
        ))
    }
}
fn rank(x: &Matrix<f64>) -> usize {
    let s = x.clone().svd(false, false).singular_values;
    s.iter()
        .filter(|&&v| v > s[0] * x.nrows().max(x.ncols()) as f64 * f64::EPSILON)
        .count()
}
fn inverse(x: &Matrix<f64>, rank: usize) -> Result<Matrix<f64>> {
    let svd = x.clone().svd(true, true);
    let tol = svd.singular_values[0] * x.nrows().max(x.ncols()) as f64 * f64::EPSILON;
    if svd.rank(tol) != rank {
        return Err(invalid("rank changed in resample"));
    }
    svd.pseudo_inverse(tol).map_err(invalid)
}
/// Sensitivity estimators for the OLS companion fit only.
#[derive(Clone, Copy)]
pub enum Variance {
    /// HC0 to HC3.
    Hc(u8),
    /// Bartlett Newey-West, in input order.
    Hac(usize),
    /// One-way CRV1, CRV2 or CRV3.
    Cluster(u8),
    /// Pairs bootstrap with fixed design scaling, repetitions and seed.
    Bootstrap(usize, u64),
}
