use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum Inference<'a> {
    Posterior,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1(&'a [usize]),
    Crv2(&'a [usize]),
    Crv3(&'a [usize]),
    Hac(usize),
    Multiplier { draws: usize, seed: u64 },
}

fn outer(matrix: &mut [f64], v: &[f64], scale: f64) {
    for (row, &x) in matrix.chunks_mut(v.len()).zip(v) {
        ax(row, scale * x, v);
    }
}

// Work in coordinates z = L' x, where LL' is inverse penalized information.
// A cluster adjustment on the observation space then requires only p x p
// matrices, even for clusters with many thousands of observations.
pub(crate) fn sandwich(data: &Data, model: &Model, method: Inference) -> Result<V, String> {
    use Inference::*;
    if model.family == Family::Cox {
        return Err("Cox supports posterior covariance only".into());
    }
    let n = data.y.len();
    let p = data.p;
    let mut root = covariance_root(&model.covariance, p)?;
    for v in &mut root {
        *v /= model.scale.sqrt();
    }
    let mut meat = vec![0.; p * p];
    let mut row = vec![0.; data.predictors()];
    let mut x = vec![0.; p];
    let mut z = vec![0.; p];
    let mut observation = |i: usize, z: &mut [f64]| {
        data.training_row(i, &mut row, &mut x);
        let a = model.family.kernel(data.y[i], dot(&x, &model.coefficients));
        z.fill(0.);
        for (&v, r) in x.iter().zip(root.chunks(p)) {
            ax(z, v, r);
        }
        (a[1], -a[2])
    };
    let nf = n as f64;
    match method {
        Posterior => unreachable!(),
        Crv1(ids) | Crv2(ids) | Crv3(ids) => {
            if ids.len() != n {
                return Err("one cluster ID required per retained row".into());
            }
            let mut groups = BTreeMap::<usize, Vec<usize>>::new();
            for (i, &id) in ids.iter().enumerate() {
                groups.entry(id).or_default().push(i);
            }
            let g = groups.len() as f64;
            if g < 2. {
                return Err("at least two clusters required".into());
            }
            let mut score = vec![0.; p];
            let mut adjusted = score.clone();
            for indices in groups.values() {
                score.fill(0.);
                let mut h = vec![0.; p * p];
                for &i in indices {
                    let (s, w) = observation(i, &mut z);
                    ax(&mut score, s, &z);
                    if !matches!(method, Crv1(_)) {
                        if w < 0. {
                            return Err("cluster adjustment requires nonnegative curvature".into());
                        }
                        outer(&mut h, &z, w);
                    }
                }
                if matches!(method, Crv1(_)) {
                    outer(
                        &mut meat,
                        &score,
                        g / (g - 1.) * (nf - 1.) / (nf - model.edf),
                    );
                    continue;
                }
                let (values, vectors) = eigen(h, p);
                adjusted.fill(0.);
                for (j, v) in values.into_iter().enumerate() {
                    if v >= 1. - 1e-12 {
                        return Err("cluster deletion loses rank".into());
                    }
                    let projection = score
                        .iter()
                        .zip(vectors.chunks(p))
                        .map(|(s, r)| s * r[j])
                        .sum::<f64>();
                    let denom = if matches!(method, Crv2(_)) {
                        (1. - v).sqrt()
                    } else {
                        1. - v
                    };
                    for (a, r) in adjusted.iter_mut().zip(vectors.chunks(p)) {
                        *a += r[j] * (projection / denom);
                    }
                }
                outer(
                    &mut meat,
                    &adjusted,
                    if matches!(method, Crv2(_)) {
                        1.
                    } else {
                        (g - 1.) / g
                    },
                );
            }
        }
        Hac(lags) => {
            if lags >= n {
                return Err("HAC lag must be below sample size".into());
            }
            // Sum outer products of zero-padded rolling scores. Each pair at
            // distance k enters exactly width-k times (Bartlett weights).
            let width = lags + 1;
            let mut sum = vec![0.; p];
            let mut history = vec![0.; width * p];
            for i in 0..n + lags {
                let j = (i % width) * p;
                let slot = &mut history[j..j + p];
                ax(&mut sum, -1., slot);
                if i < n {
                    let (s, _) = observation(i, &mut z);
                    for (a, &v) in slot.iter_mut().zip(&z) {
                        *a = s * v;
                    }
                    ax(&mut sum, 1., slot);
                }
                outer(&mut meat, &sum, 1. / width as f64);
            }
        }
        Multiplier { draws, mut seed } => {
            if draws < 2 {
                return Err("bootstrap needs at least two draws".into());
            }
            let mut samples = vec![0.; draws.checked_mul(p).ok_or("too many draws")?];
            for i in 0..n {
                let (s, _) = observation(i, &mut z);
                for sample in samples.chunks_mut(p) {
                    ax(
                        sample,
                        if random(&mut seed) >> 63 == 0 { s } else { -s },
                        &z,
                    );
                }
            }
            let mut mean = vec![0.; p];
            for sample in samples.chunks(p) {
                ax(&mut mean, 1. / draws as f64, sample);
            }
            for sample in samples.chunks_mut(p) {
                ax(sample, -1., &mean);
                outer(&mut meat, sample, 1. / (draws - 1) as f64);
            }
        }
        Hc0 | Hc1 | Hc2 | Hc3 => {
            for i in 0..n {
                let (s, w) = observation(i, &mut z);
                let complement = 1. - w * dot(&z, &z);
                let correction = match method {
                    Hc0 => 1.,
                    Hc1 => nf / (nf - model.edf),
                    _ if complement <= 1e-12 || w < 0. => {
                        return Err("invalid leverage for HC adjustment".into())
                    }
                    Hc2 => 1. / complement,
                    _ => 1. / complement.powi(2),
                };
                outer(&mut meat, &z, s * s * correction);
            }
        }
    }
    let mut result = mul(&root, &meat, p);
    for r in result.chunks_mut(p) {
        z.copy_from_slice(r);
        for (v, a) in r.iter_mut().zip(root.chunks(p)) {
            *v = dot(a, &z);
        }
    }
    if result.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite covariance".into());
    }
    Ok(result)
}
