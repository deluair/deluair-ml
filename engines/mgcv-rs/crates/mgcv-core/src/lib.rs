//! Dense penalized generalized additive models with streamed design evaluation.
mod basis;
mod family;
mod inference;
pub use inference::Inference;
mod kernel;
mod likelihood;
mod math;
mod selection;
pub use basis::{Basis, Term};
pub use family::Family;
pub use kernel::{accumulate, CubicSums};
use likelihood::Data;
use math::*;
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Criterion {
    Reml,
    Ml,
    Gcv,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Optimizer {
    Newton,
    Bfgs,
}
#[derive(Clone, Debug)]
pub struct Options {
    pub criterion: Criterion,
    pub optimizer: Optimizer,
    pub fixed_lambda: Option<V>,
    /// (column, grid size), only continuous covariates.
    pub discrete: Vec<(usize, usize)>,
    pub chunk_size: usize,
    pub max_iter: usize,
    pub tolerance: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            criterion: Criterion::Reml,
            optimizer: Optimizer::Newton,
            fixed_lambda: None,
            discrete: vec![],
            chunk_size: 4096,
            max_iter: 80,
            tolerance: 1e-7,
        }
    }
}
pub struct Model {
    pub rank: usize,
    pub groups: usize,
    pub outer_iterations: usize,
    pub coefficients: V,
    pub covariance: V,
    pub robust_covariance: Option<V>,
    pub lambda: V,
    pub edf: f64,
    pub objective: f64,
    pub scale: f64,
    pub family: Family,
    bases: Vec<Basis>,
    columns: usize,
    intercept: bool,
}
fn design(bases: &[Basis], intercept: bool, row: &[f64], out: &mut [f64]) {
    let mut k = 0;
    if intercept {
        out[0] = 1.;
        k = 1
    }
    for b in bases {
        let end = k + b.width();
        b.eval(row, &mut out[k..end]);
        k = end
    }
}
pub fn fit(
    x: &[V],
    y: &[f64],
    events: Option<&[bool]>,
    terms: &[Term],
    family: Family,
    options: &Options,
) -> Result<Model, String> {
    fit_with_inference(x, y, events, terms, family, options, Inference::Posterior)
}
pub fn fit_with_inference(
    x: &[V],
    y: &[f64],
    events: Option<&[bool]>,
    terms: &[Term],
    family: Family,
    options: &Options,
    method: Inference,
) -> Result<Model, String> {
    if y.is_empty()
        || x.is_empty()
        || x.iter()
            .any(|c| c.len() != y.len() || c.iter().any(|v| !v.is_finite()))
        || options.chunk_size == 0
        || !(0. ..1.).contains(&options.tolerance)
        || options.tolerance == 0.
    {
        return Err("invalid data dimensions, tolerance or nonfinite predictor".into());
    }
    for &v in y {
        if !v.is_finite() {
            return Err("nonfinite response".into());
        }
        family.validate(v)?
    }
    if (family == Family::Binomial && y.iter().all(|&v| v == y[0]))
        || (matches!(
            family,
            Family::Poisson | Family::NegativeBinomial { .. } | Family::Tweedie { .. }
        ) && y.iter().all(|&v| v == 0.))
    {
        return Err("no finite intercept for this response".into());
    }
    let intercept = !matches!(family, Family::Cox);
    if intercept != events.is_none()
        || events.is_some_and(|e| e.len() != y.len() || !e.contains(&true))
    {
        return Err("provide event indicators only for Cox, with at least one failure".into());
    }
    let bases = terms
        .iter()
        .map(|t| Basis::fit(t, x))
        .collect::<Result<Vec<_>, _>>()?;
    let p = usize::from(intercept) + bases.iter().map(Basis::width).sum::<usize>();
    if p == 0 || y.len() < 2 {
        return Err("require coefficients and at least two observations".into());
    }
    let mut penalties = vec![];
    let mut start = usize::from(intercept);
    for b in &bases {
        let k = b.width();
        for s in b.penalties() {
            let mut m = vec![0.; p * p];
            for i in 0..k {
                let idx = (start + i) * p + start;
                m[idx..idx + k].copy_from_slice(&s[i * k..(i + 1) * k])
            }
            penalties.push(m)
        }
        start += k
    }
    let mut data = Data::new(x, y, events, &bases, p, family, options)?;
    let mut model = selection::optimize(&mut data, penalties, options)?;
    if !matches!(method, Inference::Posterior) {
        model.robust_covariance = Some(inference::sandwich(&data, &model, method)?);
    }
    model.bases = bases;
    model.columns = x.len();
    Ok(model)
}
pub struct Band {
    pub estimate: V,
    pub lower: V,
    pub upper: V,
    pub critical: f64,
}
impl Model {
    pub fn standard_errors(&self) -> V {
        let p = self.coefficients.len();
        self.robust_covariance
            .as_ref()
            .unwrap_or(&self.covariance)
            .chunks(p)
            .enumerate()
            .map(|(i, r)| r[i].max(0.).sqrt())
            .collect()
    }
    fn row(&self, x: &[f64]) -> Result<V, String> {
        if x.len() != self.columns || x.iter().any(|v| !v.is_finite()) {
            return Err("invalid predictor row".into());
        }
        let mut a = vec![0.; self.coefficients.len()];
        design(&self.bases, self.intercept, x, &mut a);
        if a.iter().any(|z| !z.is_finite()) {
            return Err("invalid basis evaluation".into());
        }
        Ok(a)
    }
    pub fn predict_link(&self, x: &[f64]) -> Result<f64, String> {
        Ok(dot(&self.row(x)?, &self.coefficients))
    }
    pub fn predict(&self, x: &[f64]) -> Result<f64, String> {
        Ok(self.family.mean(self.predict_link(x)?))
    }
    /// Conditional joint posterior envelope on the link scale over supplied rows.
    pub fn simultaneous(
        &self,
        rows: &[V],
        level: f64,
        draws: usize,
        mut seed: u64,
    ) -> Result<Band, String> {
        if !(level > 0. && level < 1.) || draws == 0 || rows.is_empty() {
            return Err("invalid level, draws or grid".into());
        }
        let p = self.coefficients.len();
        let l = covariance_root(&self.covariance, p)?;
        let mut grid = vec![];
        let mut estimate = vec![];
        let mut se = vec![];
        for row in rows {
            let a = self.row(row)?;
            estimate.push(dot(&a, &self.coefficients));
            let mut z = vec![0.; p];
            for (&v, r) in a.iter().zip(l.chunks(p)) {
                ax(&mut z, v, r)
            }
            let s = dot(&z, &z).sqrt();
            se.push(s);
            if s > 0. {
                for v in &mut z {
                    *v /= s
                }
            }
            grid.push(z)
        }
        let mut rand = || ((random(&mut seed) >> 12) as f64 + 0.5) / 4503599627370496.;
        let mut z = vec![0.; p];
        let mut maxima = Vec::with_capacity(draws);
        for _ in 0..draws {
            for v in &mut z {
                *v = (-2. * rand().ln()).sqrt() * (std::f64::consts::TAU * rand()).cos()
            }
            maxima.push(grid.iter().map(|r| dot(r, &z).abs()).fold(0., f64::max))
        }
        maxima.sort_by(f64::total_cmp);
        let critical = maxima[(level * draws as f64).ceil() as usize - 1];
        let mut lower = estimate.clone();
        let mut upper = estimate.clone();
        ax(&mut lower, -critical, &se);
        ax(&mut upper, critical, &se);
        Ok(Band {
            estimate,
            lower,
            upper,
            critical,
        })
    }
}
