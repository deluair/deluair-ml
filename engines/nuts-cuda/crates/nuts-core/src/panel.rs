//! Frequentist sensitivity analysis for a pooled Gaussian intercept and slope.
//! These standard errors do not replace posterior SDs or Monte Carlo errors.
use crate::{math::Rng, NutsError, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Default)]
struct Group {
    gram: [f64; 3],
    score: [f64; 2],
}

fn solve([a, b, c]: [f64; 3], [u, v]: [f64; 2]) -> Result<[f64; 2]> {
    let det = a * c - b * b;
    if a <= 0.0 || det <= f64::EPSILON * (a + c).powi(2) || !det.is_finite() {
        return Err(NutsError::NumericalError(
            "singular cluster or bootstrap design".into(),
        ));
    }
    Ok([(c * u - b * v) / det, (a * v - b * u) / det])
}

/// Pooled OLS coefficients and standard errors for paired, balanced, group-major
/// observations. Each group must have the same ordered trading dates. HAC uses
/// a Bartlett kernel on date sums. The bootstrap resamples entire groups.
pub fn panel_standard_errors(
    x: &[f64],
    y: &[f64],
    periods: usize,
    lags: usize,
    replicates: usize,
    seed: u64,
) -> Result<BTreeMap<&'static str, [f64; 2]>> {
    if periods <= lags
        || !x.len().is_multiple_of(periods)
        || x.len() / periods < 2
        || x.len() <= 2
        || replicates < 2
        || x.len() != y.len()
        || x.iter().chain(y).any(|v| !v.is_finite())
    {
        return Err(NutsError::InvalidInput(
            "expected a finite balanced panel, lags < periods, multiple groups and bootstrap draws"
                .into(),
        ));
    }
    let n = x.len() as f64;
    let g = x.len() / periods;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let xx = x.iter().map(|v| (v - mx).powi(2)).sum::<f64>();
    if xx <= 0.0 || !xx.is_finite() {
        return Err(NutsError::InvalidInput(
            "rank-deficient pooled slope".into(),
        ));
    }
    let slope = x
        .iter()
        .zip(y)
        .map(|(a, b)| (a - mx) * (b - my))
        .sum::<f64>()
        / xx;
    let intercept = my - mx * slope;
    // Work in the orthonormal basis Q=[1/sqrt(n), (x-mean)/sqrt(Sxx)].
    let transform = |[a, b]: [f64; 2]| [a / n.sqrt() - mx * b / xx.sqrt(), b / xx.sqrt()];
    let mut groups = vec![Group::default(); g];
    let mut dates = vec![[0.0; 2]; periods];
    let mut var = [[0.0; 2]; 8];
    for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
        let q = 1.0 / n.sqrt();
        let z = (a - mx) / xx.sqrt();
        let r = (b - my) - slope * (a - mx);
        let group = &mut groups[i / periods];
        group.gram[0] += q * q;
        group.gram[1] += q * z;
        group.gram[2] += z * z;
        let score = [q * r, z * r];
        let influence = transform(score);
        let h = 1.0 - q * q - z * z;
        if h <= f64::EPSILON {
            return Err(NutsError::NumericalError("unit leverage".into()));
        }
        for j in 0..2 {
            group.score[j] += score[j];
            dates[i % periods][j] += influence[j];
            let v = influence[j].powi(2);
            var[0][j] += v;
            var[2][j] += v / h;
            var[3][j] += v / (h * h);
        }
    }
    for group in &groups {
        // Q_g' (I-Q_g Q_g')^(-p) = (I-Q_g' Q_g)^(-p) Q_g'.
        let [aa, ab, bb] = group.gram;
        let (a, b, c) = (1.0 - aa, -ab, 1.0 - bb);
        let cr3 = transform(solve([a, b, c], group.score)?);
        let t = (a * c - b * b).sqrt();
        let k = (a + c + 2.0 * t).sqrt();
        let cr2 = transform(solve([(a + t) / k, b / k, (c + t) / k], group.score)?);
        let cr1 = transform(group.score);
        for j in 0..2 {
            var[4][j] += cr1[j] * cr1[j];
            var[5][j] += cr2[j] * cr2[j];
            var[6][j] += cr3[j] * cr3[j];
        }
    }
    for j in 0..2 {
        var[1][j] = var[0][j] * n / (n - 2.0);
        var[4][j] *= g as f64 / (g - 1) as f64 * (n - 1.0) / (n - 2.0);
        var[6][j] *= (g - 1) as f64 / g as f64;
        for lag in 0..=lags {
            let weight = if lag == 0 {
                1.0
            } else {
                2.0 * (1.0 - lag as f64 / (lags + 1) as f64)
            };
            var[7][j] += weight
                * dates[lag..]
                    .iter()
                    .zip(&dates)
                    .map(|(a, b)| a[j] * b[j])
                    .sum::<f64>();
        }
    }
    let mut rng = Rng::from_seed(seed);
    let mut mean = [0.0; 2];
    let mut m2 = [0.0; 2];
    for draw in 1..=replicates {
        let mut total = Group::default();
        for _ in 0..g {
            let pick = groups[rng.gen_index(g)];
            for j in 0..3 {
                total.gram[j] += pick.gram[j];
            }
            for j in 0..2 {
                total.score[j] += pick.score[j];
            }
        }
        let shift = transform(solve(total.gram, total.score)?);
        for j in 0..2 {
            let delta = shift[j] - mean[j];
            mean[j] += delta / draw as f64;
            m2[j] += delta * (shift[j] - mean[j]);
        }
    }
    let mut out = BTreeMap::new();
    out.insert("coefficients", [intercept, slope]);
    out.insert(
        "cluster_bootstrap",
        m2.map(|v| (v / (replicates - 1) as f64).sqrt()),
    );
    for (name, values) in ["HC0", "HC1", "HC2", "HC3", "CRV1", "CRV2", "CRV3", "HAC"]
        .into_iter()
        .zip(var)
    {
        out.insert(name, values.map(f64::sqrt));
    }
    if out.values().flatten().any(|v| !v.is_finite()) {
        return Err(NutsError::NumericalError(
            "non-finite standard error".into(),
        ));
    }
    Ok(out)
}
