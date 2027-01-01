//! Sampling errors for a scalar mean, independent of integration error.
use crate::{sde::mix, Error};

#[derive(Debug)]
pub struct MeanEstimate {
    pub mean: f64,
    pub clusters: usize,
    pub hc: [f64; 4],
    pub crv: [f64; 3],
    pub hac: f64,
    pub bootstrap: f64,
}

/// Intercept-only sandwich estimators with sorted cluster IDs. Bartlett HAC
/// uses observation lags. The pairs bootstrap draws entire clusters.
pub fn mean_estimate(
    x: &[f64],
    ids: &[u32],
    lag: usize,
    draws: usize,
    mut seed: u64,
) -> Result<MeanEstimate, Error> {
    if x.len() < 2
        || x.len() != ids.len()
        || lag >= x.len()
        || draws < 2
        || ids.windows(2).any(|w| w[0] > w[1])
        || !x.iter().all(|v| v.is_finite())
    {
        return Err(Error::InvalidInput);
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let u: Vec<_> = x.iter().map(|v| v - mean).collect();
    let ss = u.iter().map(|e| e * e).sum::<f64>();
    let hc0 = ss.sqrt() / n;
    let correction = n / (n - 1.);
    let hc1 = hc0 * correction.sqrt();
    let hc = [hc0, hc1, hc1, hc0 * correction];

    let mut long_run = ss;
    for k in 1..=lag {
        let cross = u.iter().zip(&u[k..]).map(|(a, b)| a * b).sum::<f64>();
        long_run += 2. * (1. - k as f64 / (lag + 1) as f64) * cross;
    }
    let mut blocks = Vec::new();
    let mut start = 0;
    for end in 1..=ids.len() {
        if end == ids.len() || ids[end] != ids[start] {
            blocks.push(((end - start) as f64, u[start..end].iter().sum::<f64>()));
            start = end;
        }
    }
    let g = blocks.len() as f64;
    if g < 2. {
        return Err(Error::InvalidInput);
    }
    let mut crv = [0.; 3];
    for &(size, score) in &blocks {
        let scale = n / (n - size);
        let v = (score / n).powi(2);
        crv[0] += v;
        crv[1] += v * scale;
        crv[2] += v * scale * scale;
    }
    crv[0] *= g / (g - 1.);
    crv[2] *= (g - 1.) / g;
    let (mut avg, mut m2) = (0., 0.);
    for i in 1..=draws {
        let (mut count, mut sum) = (0., 0.);
        for _ in &blocks {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let j = ((mix(seed) as u128 * blocks.len() as u128) >> 64) as usize;
            let (size, score) = blocks[j];
            count += size;
            sum += score;
        }
        let sample = sum / count;
        let delta = sample - avg;
        avg += delta / i as f64;
        m2 += delta * (sample - avg);
    }
    let bootstrap = (m2 / (draws - 1) as f64).sqrt();
    if ![mean, ss, long_run, bootstrap]
        .iter()
        .chain(&crv)
        .all(|v| v.is_finite())
        || long_run < 0.
    {
        return Err(Error::NonFinite);
    }
    Ok(MeanEstimate {
        mean,
        clusters: blocks.len(),
        hc,
        crv: crv.map(f64::sqrt),
        hac: long_run.sqrt() / n,
        bootstrap,
    })
}
