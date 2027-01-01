//! Groupwise Gaussian intercept and slope likelihood with a shared residual scale.

use crate::{CompiledLinearPredictor, NutsError, Result};
use wide::f64x4;

/// Orthogonal decomposition of a group's response into mean, slope and residual.
/// Keeping the residual norm avoids cancellation near a nearly perfect fit.
#[derive(Clone, Debug)]
pub struct GaussianLine {
    n: f64,
    mx: f64,
    my: f64,
    xx: f64,
    slope: f64,
    rss: f64,
}

/// Normalization and precision reused across groups with common residual scale.
#[derive(Clone, Copy, Debug)]
pub struct GaussianScale {
    constant: f64,
    precision: f64,
}

impl GaussianScale {
    /// Compute the shared terms once per log scale.
    #[inline]
    pub fn new(log_sigma: f64) -> Self {
        Self {
            constant: 0.918_938_533_204_672_7 + log_sigma,
            precision: (-2.0 * log_sigma).exp(),
        }
    }
}

impl GaussianLine {
    /// Compile one group from paired observations. Within-group constants are
    /// allowed even when the population slope is identifiable.
    pub fn new(x: &[f64], y: &[f64]) -> Result<Self> {
        if x.is_empty() || x.len() != y.len() {
            return Err(NutsError::InvalidInput(
                "expected equal nonempty Gaussian columns".into(),
            ));
        }
        let n = x.len() as f64;
        let [sx, sy] = reduce(x, y, |a, b| [a, b]);
        let (mx, my) = (sx / n, sy / n);
        let [xx, xy] = reduce(x, y, |a, b| [(a - mx) * (a - mx), (a - mx) * (b - my)]);
        let slope = if xx > 0.0 { xy / xx } else { 0.0 };
        let [rss, _] = reduce(x, y, |a, b| {
            let r = (b - my) - (a - mx) * slope;
            [r * r, f64x4::ZERO]
        });
        if !rss.is_finite() || !xx.is_finite() {
            return Err(NutsError::NumericalError(
                "non-finite Gaussian group moments".into(),
            ));
        }
        Ok(Self {
            n,
            mx,
            my,
            xx,
            slope,
            rss,
        })
    }

    pub(crate) fn moments(&self) -> [f64; 6] {
        [self.n, self.mx, self.my, self.xx, self.slope, self.rss]
    }

    /// Log likelihood and derivatives w.r.t. intercept, slope and log standard deviation.
    #[inline]
    pub fn evaluate(&self, intercept: f64, slope: f64, scale: GaussianScale) -> [f64; 4] {
        let inv = scale.precision;
        let r = (self.my - intercept) - slope * self.mx;
        let delta = self.slope - slope;
        let dr = self.n * r;
        let db = self.xx * delta;
        let dev = (self.rss + db * delta + dr * r) * inv;
        [
            -self.n * scale.constant - 0.5 * dev,
            dr * inv,
            (db + self.mx * dr) * inv,
            dev - self.n,
        ]
    }
}

// Independent accumulators allow vectorization without reassociating reductions.
#[inline]
fn reduce(x: &[f64], y: &[f64], f: impl Fn(f64x4, f64x4) -> [f64x4; 2]) -> [f64; 2] {
    let (xs, xt) = x.as_chunks::<8>();
    let (ys, yt) = y.as_chunks::<8>();
    let mut a = [f64x4::ZERO; 2];
    let mut b = [f64x4::ZERO; 2];
    for (vx, vy) in xs.iter().zip(ys) {
        for j in 0..2 {
            let [u, v] = f(
                vx.as_chunks::<4>().0[j].into(),
                vy.as_chunks::<4>().0[j].into(),
            );
            a[j] += u;
            b[j] += v;
        }
    }
    let mut a = a.map(f64x4::to_array);
    let mut b = b.map(f64x4::to_array);
    for (j, (&x, &y)) in xt.iter().zip(yt).enumerate() {
        let [u, v] = f(f64x4::splat(x), f64x4::splat(y));
        a[j / 4][j % 4] += u.to_array()[0];
        b[j / 4][j % 4] += v.to_array()[0];
    }
    [a.as_flattened().iter().sum(), b.as_flattened().iter().sum()]
}

pub(crate) fn group_lines(
    design: &CompiledLinearPredictor,
    y: &[f64],
) -> Result<Option<Vec<GaussianLine>>> {
    if design.p_fixed != 2
        || design.fixed_names[0] != "Intercept"
        || design.x_mat.iter().step_by(2).any(|&a| a != 1.0)
        || design.random_blocks.len() > 1
    {
        return Ok(None);
    }
    if let Some(block) = design.random_blocks.first() {
        if block.effect_names != design.fixed_names || block.z_values != design.x_mat {
            return Ok(None);
        }
        let mut groups = vec![(Vec::new(), Vec::new()); block.group_levels.len()];
        for (i, &g) in block.obs_group_idx.iter().enumerate() {
            groups[g].0.push(design.x_mat[i * 2 + 1]);
            groups[g].1.push(y[i]);
        }
        groups
            .iter()
            .map(|(x, y)| GaussianLine::new(x, y))
            .collect::<Result<_>>()
            .map(Some)
    } else {
        let x: Vec<_> = design
            .x_mat
            .as_chunks::<2>()
            .0
            .iter()
            .map(|row| row[1])
            .collect();
        Ok(Some(vec![GaussianLine::new(&x, y)?]))
    }
}
