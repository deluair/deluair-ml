use super::*;

#[derive(Clone, Copy, Debug)]
pub struct Weight {
    pub lower: f64,
    pub upper: f64,
}
impl Weight {
    pub fn exact(w: f64) -> Self {
        Self { lower: w, upper: w }
    }
    fn check(self) -> Result<()> {
        if self.lower >= 0. && self.upper >= self.lower && self.upper.is_finite() {
            Ok(())
        } else {
            Err("invalid likelihood-ratio bounds")
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Target {
    Population,
    OppositeArm,
}

/// p is the probability of membership in the calibration arm.
pub fn sensitivity(p: f64, gamma: f64, target: Target) -> Result<Weight> {
    probability(p)?;
    if finite(gamma)? < 1. {
        return Err("sensitivity parameter must be at least one");
    }
    let odds = (1. - p) / p;
    let base = match target {
        Target::Population => 1.,
        Target::OppositeArm => 0.,
    };
    Ok(Weight {
        lower: base + odds / gamma,
        upper: finite(base + odds * gamma)?,
    })
}

/// Sorted scores with lower prefix and strict upper suffix masses.
pub struct Weighted {
    rows: Vec<(f64, f64, f64)>,
    scale: f64,
}
impl Weighted {
    pub fn new(scores: &[f64], weights: &[Weight]) -> Result<Self> {
        validate(scores)?;
        if scores.len() != weights.len() {
            return Err("misaligned weights");
        }
        let mut rows = Vec::with_capacity(scores.len());
        for (&s, &w) in scores.iter().zip(weights) {
            w.check()?;
            rows.push((s, w.lower, w.upper))
        }
        rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let scale = weights.iter().map(|w| w.upper).fold(0., f64::max);
        if scale == 0. {
            return Ok(Self { rows, scale });
        }
        // Compensated sums after rescaling protect large and small masses.
        let add = |sum: &mut f64, carry: &mut f64, w: f64| -> Result<()> {
            let weight = w / scale;
            if w > 0. && weight == 0. {
                return Err("weight dynamic range exceeds precision");
            }
            let inc = weight - *carry;
            let next = *sum + inc;
            *carry = (next - *sum) - inc;
            *sum = next;
            Ok(())
        };
        let mut carry = 0.;
        let mut prefix = 0.;
        for (_, l, _) in &mut rows {
            add(&mut prefix, &mut carry, *l)?;
            *l = prefix
        }
        carry = 0.;
        let mut suffix = 0.;
        for (_, _, u) in rows.iter_mut().rev() {
            let w = *u;
            *u = suffix;
            add(&mut suffix, &mut carry, w)?;
        }
        Ok(Self { rows, scale })
    }
    pub fn quantile(&self, test: Weight, alpha: f64) -> Result<f64> {
        probability(alpha)?;
        test.check()?;
        if test.upper == 0. {
            return Err("test weight must have positive upper bound");
        }
        let atom = test.upper / self.scale;
        if atom.is_infinite() {
            return Ok(f64::INFINITY);
        }
        if atom == 0. {
            return Err("weight dynamic range exceeds precision");
        }
        let k = self.rows.partition_point(|&(_, l, u)| {
            let right = u + atom;
            right / (l + right) > alpha
        });
        Ok(self.rows.get(k).map_or(f64::INFINITY, |r| r.0))
    }
}

/// Calibrate a point prediction (equal endpoints) or a quantile band for Y(t).
pub struct Counterfactual {
    cal: Weighted,
    gamma: f64,
    target: Target,
}
impl Counterfactual {
    pub fn fit(
        y: &[f64],
        bands: &[Band],
        arm_prob: &[f64],
        gamma: f64,
        target: Target,
    ) -> Result<Self> {
        if y.len() != bands.len() {
            return Err("misaligned bands");
        }
        let scores = bands
            .iter()
            .zip(y)
            .map(|(b, &y)| b.score(y))
            .collect::<Result<Vec<_>>>()?;
        let bounds = arm_prob
            .iter()
            .map(|&p| sensitivity(p, gamma, target))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cal: Weighted::new(&scores, &bounds)?,
            gamma,
            target,
        })
    }
    pub fn predict(&self, test: Band, p: f64, alpha: f64) -> Result<Interval> {
        test.calibrated(
            self.cal
                .quantile(sensitivity(p, self.gamma, self.target)?, alpha)?,
        )
    }
    pub fn observed_ite(
        &self,
        factual: f64,
        treated: bool,
        missing: Band,
        p_missing: f64,
        alpha: f64,
    ) -> Result<Interval> {
        if !matches!(self.target, Target::OppositeArm) {
            return Err("expected opposite-arm calibration");
        }
        let known = Interval::point(finite(factual)?);
        let other = self.predict(missing, p_missing, alpha)?;
        Ok(if treated {
            difference(known, other)
        } else {
            difference(other, known)
        })
    }
}
fn difference(t: Interval, c: Interval) -> Interval {
    if t.is_empty() || c.is_empty() {
        Interval::EMPTY
    } else {
        Interval {
            lower: t.lower - c.upper,
            upper: t.upper - c.lower,
        }
    }
}
/// Arguments are indexed by treatment (control first). e is P(T=1|X).
pub fn population_ite(
    arms: [&Counterfactual; 2],
    tests: [Band; 2],
    e: f64,
    alpha: f64,
) -> Result<Interval> {
    probability(alpha)?;
    probability(e)?;
    if arms.iter().any(|m| !matches!(m.target, Target::Population)) {
        return Err("expected population calibration");
    }
    Ok(difference(
        arms[1].predict(tests[1], e, alpha / 2.)?,
        arms[0].predict(tests[0], 1. - e, alpha / 2.)?,
    ))
}
