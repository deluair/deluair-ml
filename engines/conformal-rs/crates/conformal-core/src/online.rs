use super::*;

/// Fixed-capacity FIFO with a sorted copy for constant-time rank queries.
pub struct Window {
    fifo: Vec<f64>,
    sorted: Vec<f64>,
    head: usize,
}
impl Window {
    pub fn new(scores: &[f64]) -> Result<Self> {
        validate(scores)?;
        let mut sorted = scores.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        Ok(Self {
            fifo: scores.to_vec(),
            sorted,
            head: 0,
        })
    }
    pub fn push(&mut self, x: f64) -> Result<()> {
        finite(x)?;
        let old = self.fifo[self.head];
        self.fifo[self.head] = x;
        self.head += 1;
        if self.head == self.fifo.len() {
            self.head = 0
        }
        if old == x {
            return Ok(());
        }
        let s = &mut self.sorted;
        // Interleave independent lower-bound probes to hide load latency.
        let (mut i, mut j) = (0, 0);
        let mut span = s.len();
        while span > 1 {
            let half = span / 2;
            if s[i + half] < old {
                i += half;
            }
            if s[j + half] < x {
                j += half;
            }
            span -= half;
        }
        i += usize::from(s[i] < old);
        j += usize::from(s[j] < x);
        if old < x {
            s.copy_within(i + 1..j, i);
            s[j - 1] = x
        } else if old > x {
            s.copy_within(j..i, j + 1);
            s[j] = x
        }
        Ok(())
    }
    pub fn quantile(&self, alpha: f64) -> Result<f64> {
        probability(alpha)?;
        Ok(self.corrected(alpha))
    }
    fn corrected(&self, a: f64) -> f64 {
        self.sorted
            .get(index(self.sorted.len(), a))
            .copied()
            .unwrap_or(f64::INFINITY)
    }
}

/// Adaptive conformal inference with immediate feedback and rolling scores.
pub struct Aci {
    window: Window,
    target: f64,
    level: f64,
    step: f64,
}
impl Aci {
    pub fn new(scores: &[f64], alpha: f64, step: f64) -> Result<Self> {
        probability(alpha)?;
        if finite(step)? <= 0. {
            return Err("step must be positive");
        }
        Ok(Self {
            window: Window::new(scores)?,
            target: alpha,
            level: alpha,
            step,
        })
    }
    pub fn level(&self) -> f64 {
        self.level
    }
    pub fn correction(&self) -> f64 {
        if self.level <= 0. {
            f64::INFINITY
        } else if self.level >= 1. {
            f64::NEG_INFINITY
        } else {
            self.window.corrected(self.level)
        }
    }
    pub fn predict(&self, band: Band) -> Result<Interval> {
        band.calibrated(self.correction())
    }
    /// Pass the score of the newly revealed outcome and the issued interval's miss flag.
    pub fn observe(&mut self, score: f64, miss: bool) -> Result<()> {
        let next = finite(self.level + self.step * (self.target - f64::from(miss)))?;
        self.window.push(score)?;
        self.level = next;
        Ok(())
    }
    pub fn advance(&mut self, band: Band, y: f64) -> Result<Interval> {
        let interval = self.predict(band)?;
        self.observe(band.score(y)?, !interval.contains(y))?;
        Ok(interval)
    }
}

/// Xu and Xie (2021), Algorithm 1, mean aggregation. Rows index training times.
pub struct Enbpi {
    members: Vec<usize>,
    offsets: Vec<usize>,
    models: usize,
    scratch: Vec<f64>,
    window: Window,
}
fn mean(p: &[f64], ids: &[usize]) -> Result<f64> {
    let sum = ids.iter().map(|&i| p[i]).sum::<f64>();
    if sum.is_finite() {
        return Ok(sum / ids.len() as f64);
    }
    let scale = ids.iter().map(|&i| p[i].abs()).fold(0., f64::max);
    finite(ids.iter().map(|&i| p[i] / scale).sum::<f64>() / ids.len() as f64 * scale)
}
impl Enbpi {
    /// Row-major n by B predictions and mask. True means excluded from training.
    pub fn fit(y: &[f64], predictions: &[f64], excluded: &[bool]) -> Result<Self> {
        validate(y)?;
        if predictions.len() != excluded.len()
            || predictions.is_empty()
            || !predictions.len().is_multiple_of(y.len())
        {
            return Err("invalid bootstrap matrix");
        }
        let models = predictions.len() / y.len();
        let mut members = Vec::new();
        let mut offsets = vec![0];
        let mut scores = Vec::with_capacity(y.len());
        for ((&v, p), mask) in y
            .iter()
            .zip(predictions.chunks_exact(models))
            .zip(excluded.chunks_exact(models))
        {
            let start = members.len();
            members.extend((0..models).filter(|&i| mask[i]));
            if members.len() == start {
                return Err("row has no out-of-bag predictions");
            }
            scores.push(error(v, mean(p, &members[start..])?)?);
            offsets.push(members.len())
        }
        Ok(Self {
            members,
            offsets,
            models,
            scratch: vec![0.; y.len()],
            window: Window::new(&scores)?,
        })
    }
    pub fn predict(&mut self, p: &[f64], alpha: f64) -> Result<(f64, Interval)> {
        probability(alpha)?;
        if p.len() != self.models {
            return Err("expected one forecast per bootstrap model");
        }
        validate(p)?;
        for (v, ij) in self.scratch.iter_mut().zip(self.offsets.windows(2)) {
            *v = mean(p, &self.members[ij[0]..ij[1]])?;
        }
        let n = self.scratch.len();
        let k = n - 1 - tail_count(n, alpha);
        let center = select(&mut self.scratch, k);
        Ok((
            center,
            Interval::point(center).expand(self.window.sorted[k]),
        ))
    }
    /// For delayed feedback, insert errors in time order after the batch is revealed.
    pub fn observe(&mut self, center: f64, y: f64) -> Result<()> {
        self.window.push(error(y, center)?)
    }
}

/// Backtest a zero forecast on independent contiguous return series.
/// Output is series-major, omitting the warm-up window of each series.
pub fn aci_panel(
    series: &[f64],
    dates: usize,
    window: usize,
    alpha: f64,
    step: f64,
    workers: usize,
    out: &mut [Interval],
) -> Result<()> {
    if window == 0
        || window >= dates
        || series.is_empty()
        || !series.len().is_multiple_of(dates)
        || workers == 0
    {
        return Err("invalid panel dimensions or worker count");
    }
    let paths = series.len() / dates;
    let held = dates - window;
    if out.len() != paths * held {
        return Err("incorrect panel output size");
    }
    let block = paths.div_ceil(workers);
    let run = |ys: &[f64], output: &mut [Interval]| -> Result<()> {
        let mut scores = vec![0.; window];
        let zero = Band {
            lower: 0.,
            upper: 0.,
        };
        for (y, dst) in ys.chunks_exact(dates).zip(output.chunks_exact_mut(held)) {
            for (s, v) in scores.iter_mut().zip(y) {
                *s = v.abs();
            }
            let mut model = Aci::new(&scores, alpha, step)?;
            for (&v, b) in y[window..].iter().zip(dst) {
                *b = model.advance(zero, v)?;
            }
        }
        Ok(())
    };
    if workers == 1 {
        return run(series, out);
    }
    std::thread::scope(|scope| {
        let mut jobs = vec![];
        for (ys, dst) in series
            .chunks(block * dates)
            .zip(out.chunks_mut(block * held))
        {
            jobs.push(scope.spawn(move || run(ys, dst)));
        }
        for job in jobs {
            job.join().map_err(|_| "panel worker failed")??;
        }
        Ok(())
    })
}
