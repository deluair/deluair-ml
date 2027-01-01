#![doc = include_str!("../../../README.md")]
//! Bayesian tree ensembles for regression, classification and causal contrasts.
pub mod adjust;
mod random;
mod tree;
use random::{Rng, cdf};
use tree::{Design, Prior, Scratch, Stat, Tree};
pub use tree::{RootScan, SplitScan};

#[derive(Clone, Copy)]
pub enum Family<'a> {
    Gaussian,
    Probit,
    Logit,
    Survival { event: &'a [bool] },
    Bcf { z: &'a [f64], propensity: &'a [f64] },
}
/// Row-major covariates. Cluster IDs must be dense, starting at zero.
#[derive(Clone, Copy)]
pub struct Data<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub family: Family<'a>,
    pub cluster: Option<&'a [usize]>,
}
#[derive(Clone, Copy)]
pub struct Forest {
    pub trees: usize,
    pub sd: f64,
    pub alpha: f64,
    pub beta: f64,
}
impl Forest {
    fn valid(self) -> bool {
        self.trees > 0
            && self.sd.is_finite()
            && self.sd > 0.
            && self.prior().scale.is_finite()
            && self.prior().scale > 0.
            && self.alpha > 0.
            && self.alpha < 1.
            && self.beta.is_finite()
            && self.beta >= 0.
    }
    fn prior(self) -> Prior {
        Prior {
            scale: self.trees as f64 / self.sd.powi(2),
            precision: false,
            alpha: self.alpha,
            beta: self.beta,
        }
    }
}
#[derive(Clone, Copy)]
pub struct Config {
    pub mean: Forest,
    pub effect: Forest,
    pub variance_trees: usize,
    pub depth: usize,
    pub min_leaf: usize,
    pub cuts: usize,
    /// Adaptive variable subset size for root growth. Zero uses all features.
    pub mtry: usize,
    pub warmup: usize,
    pub burn: usize,
    pub draws: usize,
    pub chains: usize,
    pub seed: u64,
    /// Retain approximate grow-from-root draws instead of switching to MH.
    pub xbart: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            mean: Forest {
                trees: 50,
                sd: 1.,
                alpha: 0.95,
                beta: 2.,
            },
            effect: Forest {
                trees: 20,
                sd: 0.5,
                alpha: 0.25,
                beta: 3.,
            },
            variance_trees: 0,
            depth: 5,
            min_leaf: 5,
            cuts: 32,
            mtry: 0,
            warmup: 5,
            burn: 100,
            draws: 100,
            chains: 1,
            seed: 1,
            xbart: false,
        }
    }
}
#[derive(Debug)]
pub struct Draw {
    pub chain: usize,
    /// Baseline latent predictor including fitted random intercepts.
    pub mu: Vec<f64>,
    pub tau: Vec<f64>,
    pub sigma: Vec<f64>,
    pub intercepts: Vec<f64>,
}
impl Draw {
    /// Conditional response mean, or survival probability at time t for AFT.
    pub fn response(&self, i: usize, z: f64, t: f64, family: Family<'_>) -> f64 {
        let f = self.mu[i] + z * self.tau.get(i).copied().unwrap_or(0.);
        match family {
            Family::Probit => cdf(f),
            Family::Logit => 1. / (1. + (-f).exp()),
            Family::Survival { .. } => cdf((f - t.ln()) / self.sigma[i]),
            _ => f,
        }
    }
}
pub struct Posterior {
    pub samples: Vec<Draw>,
    pub approximate: bool,
}
#[derive(Debug)]
pub struct Interval {
    pub mean: f64,
    pub lower: f64,
    pub upper: f64,
}
#[derive(Debug)]
pub struct Diagnostics {
    pub split_rhat: f64,
    pub ess: f64,
    pub mcse: f64,
}

impl Posterior {
    /// Raw split-chain diagnostics for a joint BCF contrast. Empty indices select the ATE.
    pub fn diagnostics(&self, idx: &[usize]) -> Option<Diagnostics> {
        let n = self.samples.first()?.tau.len();
        if n == 0 || idx.iter().any(|&i| i >= n) {
            return None;
        }
        let mut chains = Vec::new();
        for draws in self.samples.chunk_by(|a, b| a.chain == b.chain) {
            let m = draws.len() / 2;
            if m < 2 {
                return None;
            }
            for half in [&draws[..m], &draws[draws.len() - m..]] {
                let mut series = Vec::with_capacity(m);
                for d in half {
                    if d.tau.len() != n {
                        return None;
                    }
                    series.push(if idx.is_empty() {
                        d.tau.iter().sum::<f64>() / n as f64
                    } else {
                        idx.iter().map(|&i| d.tau[i]).sum::<f64>() / idx.len() as f64
                    });
                }
                chains.push(series);
            }
        }
        let m = chains[0].len();
        let k = chains.len();
        let size = (k * m) as f64;
        let mut means = Vec::new();
        let mut within = 0.;
        for chain in &mut chains {
            if chain.len() != m {
                return None;
            }
            let avg = chain.iter().sum::<f64>() / m as f64;
            means.push(avg);
            for v in chain {
                *v -= avg;
                within += *v * *v;
            }
        }
        within /= (k * (m - 1)) as f64;
        if within <= 0. || !within.is_finite() {
            return None;
        }
        let mean = means.iter().sum::<f64>() / k as f64;
        let between = means.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / (k - 1) as f64;
        let variance = within * (1. - 1. / m as f64) + between;
        let rho = |lag: usize| {
            if lag == 0 {
                return 1.;
            }
            let cov = chains
                .iter()
                .map(|c| c.iter().zip(&c[lag..]).map(|(x, y)| x * y).sum::<f64>())
                .sum::<f64>()
                / size;
            1. - (within - cov) / variance
        };
        let mut time = -1.;
        let mut last = f64::INFINITY;
        for lag in (0..m - 1).step_by(2) {
            last = last.min(rho(lag) + rho(lag + 1));
            if last <= 0. {
                break;
            }
            time += 2. * last;
        }
        let ess = size / time.max(1.);
        Some(Diagnostics {
            split_rhat: (variance / within).sqrt(),
            ess,
            mcse: (variance / ess).sqrt(),
        })
    }
}
impl Posterior {
    pub fn cate(&self, i: usize, level: f64) -> Result<Interval, &'static str> {
        self.subgroup(&[i], level)
    }
    pub fn ate(&self, level: f64) -> Result<Interval, &'static str> {
        let n = self.samples.first().ok_or("empty chain")?.tau.len();
        self.subgroup(&(0..n).collect::<Vec<_>>(), level)
    }
    pub fn subgroup(&self, idx: &[usize], level: f64) -> Result<Interval, &'static str> {
        if !(0. < level && level < 1.) || idx.is_empty() || self.samples.is_empty() {
            return Err("invalid interval or empty group");
        }
        let mut v = Vec::with_capacity(self.samples.len());
        for d in &self.samples {
            let mut total = 0.;
            for i in idx {
                total += d.tau.get(*i).ok_or("requires BCF and valid row indices")?
            }
            v.push(total / idx.len() as f64)
        }
        v.sort_unstable_by(f64::total_cmp);
        let tail = (1. - level) / 2.;
        let trim = tail * v.len() as f64;
        let k = ((trim + f64::EPSILON * v.len() as f64).floor() as usize).min((v.len() - 1) / 2);
        Ok(Interval {
            mean: v.iter().sum::<f64>() / v.len() as f64,
            lower: v[k],
            upper: v[v.len() - 1 - k],
        })
    }
}

pub fn fit(data: Data<'_>, cfg: Config) -> Result<Posterior, &'static str> {
    fit_at(data, cfg, None)
}
/// With prediction rows, return draws there instead of on training rows.
/// For BCF append propensity to each prediction row. Predictions use zero random intercept.
pub fn fit_at(
    data: Data<'_>,
    cfg: Config,
    predict: Option<&[f64]>,
) -> Result<Posterior, &'static str> {
    let n = data.y.len();
    if n == 0
        || data.x.is_empty()
        || !data.x.len().is_multiple_of(n)
        || data.x.iter().chain(data.y).any(|v| !v.is_finite())
    {
        return Err("invalid data matrix");
    }
    let p = data.x.len() / n;
    if !cfg.mean.valid()
        || !cfg.effect.valid()
        || cfg.chains == 0
        || cfg.chains.checked_mul(cfg.draws).is_none()
        || cfg.draws == 0
        || cfg.depth > 12
        || cfg.min_leaf == 0
        || cfg.min_leaf > n
        || !(1..65535).contains(&cfg.cuts)
        || cfg
            .warmup
            .checked_add(cfg.burn)
            .and_then(|x| x.checked_add(cfg.draws))
            .is_none()
    {
        return Err("invalid sampler settings");
    }
    let mut columns = Vec::with_capacity(data.x.len() + n);
    for j in 0..p {
        columns.extend(data.x.chunks_exact(p).map(|row| row[j]))
    }
    let effect = match data.family {
        Family::Bcf { z, propensity } => {
            if z.len() != n
                || !z.contains(&0.)
                || !z.contains(&1.)
                || z.iter().any(|&v| v != 0. && v != 1.)
                || propensity.len() != n
                || propensity.iter().any(|&a| !(0. < a && a < 1.))
            {
                return Err("BCF needs both binary arms and interior propensity scores");
            }
            let x = Design::new(&columns, n, cfg.cuts);
            columns.extend_from_slice(propensity);
            Some(x)
        }
        Family::Survival { event } => {
            if event.len() != n || data.y.iter().any(|&y| y <= 0.) {
                return Err("AFT needs positive times and event indicators");
            }
            None
        }
        Family::Logit | Family::Probit => {
            if cfg.variance_trees > 0 || data.y.iter().any(|&v| v != 0. && v != 1.) {
                return Err("binary outcomes require 0/1 and fixed link scale");
            }
            None
        }
        _ => None,
    };
    if let Some(g) = data.cluster {
        if g.len() != n || g.iter().any(|&i| i >= n) {
            return Err("invalid cluster IDs");
        }
        let mut seen = vec![false; 1 + g.iter().max().unwrap()];
        for &i in g {
            seen[i] = true
        }
        if seen.contains(&false) {
            return Err("cluster IDs must be dense");
        }
    }
    let width = columns.len() / n;
    if predict.is_some_and(|x| {
        x.is_empty()
            || !x.len().is_multiple_of(width)
            || x.iter().any(|a| !a.is_finite())
            || effect.is_some() && x.chunks_exact(width).any(|a| !(0. < a[p] && a[p] < 1.))
    }) {
        return Err("invalid prediction matrix");
    }
    let mean = Design::new(&columns, n, cfg.cuts);
    let samples = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..cfg.chains)
            .map(|id| {
                let (m, e) = (&mean, effect.as_ref());
                scope.spawn(move || chain(id, data, cfg, m, e, predict))
            })
            .collect();
        let mut out = Vec::new();
        for job in jobs {
            out.extend(job.join().map_err(|_| "chain panicked")??)
        }
        Ok::<_, &'static str>(out)
    })?;
    Ok(Posterior {
        samples,
        approximate: cfg.xbart,
    })
}
struct Ensemble<'a> {
    trees: Vec<Tree>,
    x: &'a Design,
    s: Scratch,
    p: Prior,
    fit: Vec<f64>,
}
impl<'a> Ensemble<'a> {
    fn new(x: &'a Design, c: Config, count: usize, p: Prior) -> Self {
        let mut s = Scratch::new(x, c.depth, c.min_leaf);
        s.mtry = c.mtry;
        Self {
            trees: (0..count)
                .map(|_| {
                    let mut t = Tree::new(c.depth, p.precision);
                    t.init_rows(x.n);
                    t
                })
                .collect(),
            x,
            s,
            p,
            fit: vec![if p.precision { 1. } else { 0. }; x.n],
        }
    }
    fn sweep(&mut self, res: &mut [f64], w: &[f64], z: Option<&[f64]>, r: &mut Rng, xb: bool) {
        for tree in &mut self.trees {
            self.s.stats.fill(Stat::default());
            for i in 0..self.x.n {
                let a = z.map_or(1., |v| v[i]);
                let old = tree.at(i);
                self.fit[i] -= old;
                res[i] += a * old;
                tree.accumulate(
                    &mut self.s,
                    i,
                    Stat {
                        n: 1,
                        s: w[i] * a * res[i],
                        w: w[i] * a * a,
                    },
                    xb,
                );
            }
            tree.update(self.x, &mut self.s, self.p, r, xb);
            for i in 0..self.x.n {
                let new = tree.at(i);
                self.fit[i] += new;
                res[i] -= z.map_or(1., |v| v[i]) * new
            }
        }
    }
    fn variance(&mut self, res: &[f64], base: f64, r: &mut Rng, xb: bool) {
        for tree in &mut self.trees {
            self.s.stats.fill(Stat::default());
            for (i, e) in res.iter().enumerate() {
                self.fit[i] /= tree.at(i);
                tree.accumulate(
                    &mut self.s,
                    i,
                    Stat {
                        n: 1,
                        s: base * self.fit[i] * e.powi(2),
                        w: 0.,
                    },
                    xb,
                );
            }
            tree.update(self.x, &mut self.s, self.p, r, xb);
            for i in 0..self.x.n {
                self.fit[i] *= tree.at(i)
            }
        }
    }
    fn values(&self, rows: Option<&[f64]>, width: usize) -> Vec<f64> {
        match rows {
            None => self.fit.clone(),
            Some(v) => v
                .chunks_exact(width)
                .map(|row| {
                    let it = self.trees.iter().map(|t| t.predict(self.x, row));
                    if self.p.precision {
                        it.product()
                    } else {
                        it.sum()
                    }
                })
                .collect(),
        }
    }
}
fn chain(
    id: usize,
    d: Data<'_>,
    c: Config,
    x: &Design,
    tx: Option<&Design>,
    predict: Option<&[f64]>,
) -> Result<Vec<Draw>, &'static str> {
    let mut r = Rng(c.seed ^ (id as u64).wrapping_mul(0xd1342543de82ef95));
    let n = x.n;
    let mut mean = Ensemble::new(x, c, c.mean.trees, c.mean.prior());
    let mut effect = tx.map(|t| Ensemble::new(t, c, c.effect.trees, c.effect.prior()));
    let mut var = Ensemble::new(
        x,
        c,
        c.variance_trees,
        Prior {
            scale: 2. * c.variance_trees.max(1) as f64,
            precision: true,
            alpha: 0.5,
            beta: 2.,
        },
    );
    let groups = d.cluster.map_or(0, |v| 1 + v.iter().max().unwrap());
    let mut b = vec![0.; groups];
    let mut group_stats = vec![Stat::default(); groups];
    let mut res = vec![0.; n];
    let mut w = vec![1.; n];
    let mut base = 1.;
    let mut bp = 1.;
    let mut out = Vec::with_capacity(c.draws);
    let z = if let Family::Bcf { z, .. } = d.family {
        Some(z)
    } else {
        None
    };
    for step in 0..c.warmup + c.burn + c.draws {
        let xb = step < c.warmup || c.xbart;
        for i in 0..n {
            let f = mean.fit[i]
                + effect.as_ref().map_or(0., |t| t.fit[i] * z.unwrap()[i])
                + d.cluster.map_or(0., |g| b[g[i]]);
            w[i] = base * var.fit[i];
            let y = d.y[i];
            if !f.is_finite() || !w[i].is_finite() || w[i] <= 0. {
                return Err("nonfinite state, rescale inputs");
            }
            res[i] = match d.family {
                Family::Probit => {
                    let sign = 2. * y - 1.;
                    sign * r.above(-sign * f)
                }
                Family::Logit => {
                    w[i] = r.pg(f);
                    (y - 0.5) / w[i] - f
                }
                Family::Survival { event } if !event[i] => {
                    let lower = (y.ln() - f) * w[i].sqrt();
                    if !lower.is_finite() {
                        return Err("nonfinite censoring threshold");
                    }
                    r.above(lower) / w[i].sqrt()
                }
                Family::Survival { .. } => y.ln() - f,
                _ => y - f,
            };
        }
        mean.sweep(&mut res, &w, None, &mut r, xb);
        if let Some(t) = &mut effect {
            t.sweep(&mut res, &w, z, &mut r, xb)
        }
        if let Some(g) = d.cluster {
            group_stats.fill(Stat::default());
            for i in 0..n {
                res[i] += b[g[i]];
                let a = &mut group_stats[g[i]];
                a.s += res[i] * w[i];
                a.w += w[i]
            }
            for (v, a) in b.iter_mut().zip(&group_stats) {
                let u = 1. / (bp + a.w);
                *v = u * a.s + u.sqrt() * r.normal()
            }
            for i in 0..n {
                res[i] -= b[g[i]]
            }
            bp =
                r.gamma(2. + groups as f64 / 2.) / (1. + 0.5 * b.iter().map(|v| v * v).sum::<f64>())
        }
        if !matches!(d.family, Family::Logit | Family::Probit) {
            var.variance(&res, base, &mut r, xb);
            base = r.gamma(2. + n as f64 / 2.)
                / (1.
                    + 0.5
                        * res
                            .iter()
                            .zip(&var.fit)
                            .map(|(a, q)| a * a * q)
                            .sum::<f64>());
        }
        if step >= c.warmup + c.burn {
            let width = x.cuts.len();
            let mut mu = mean.values(predict, width);
            if predict.is_none()
                && let Some(g) = d.cluster
            {
                for i in 0..n {
                    mu[i] += b[g[i]]
                }
            }
            let tau = effect
                .as_ref()
                .map_or_else(Vec::new, |t| t.values(predict, width));
            let mut sigma = var.values(predict, width);
            for a in &mut sigma {
                *a = 1. / (base * *a).sqrt()
            }
            if mu.iter().chain(&tau).chain(&sigma).any(|v| !v.is_finite())
                || sigma.iter().any(|&v| v <= 0.)
            {
                return Err("invalid posterior state");
            }
            out.push(Draw {
                chain: id,
                mu,
                tau,
                sigma,
                intercepts: b.clone(),
            })
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    // load_diabetes(scaled=False), first 12 rows. Sex code minus one
    // exercises a binary design column. No causal interpretation.
    const AGE: [f64; 12] = [59., 48., 72., 24., 50., 23., 36., 66., 60., 29., 22., 56.];
    const Z: [f64; 12] = [1., 0., 1., 0., 0., 0., 1., 1., 1., 0., 0., 1.];
    const Y: [f64; 12] = [
        151., 75., 141., 206., 135., 97., 138., 63., 110., 310., 101., 69.,
    ];

    #[test]
    fn prediction_and_joint_contrasts() {
        let y = Y.map(|v| v / 100.);
        let prop = [0.5; 12];
        let data = Data {
            x: &AGE,
            y: &y,
            cluster: None,
            family: Family::Bcf {
                z: &Z,
                propensity: &prop,
            },
        };
        let c = Config {
            chains: 2,
            mtry: 1,
            min_leaf: 2,
            draws: 10,
            burn: 10,
            variance_trees: 2,
            ..Config::default()
        };
        let train = fit(data, c).unwrap();
        let rows: Vec<_> = AGE.iter().flat_map(|&a| [a, 0.5]).collect();
        let pred = fit_at(data, c, Some(&rows)).unwrap();
        let mut means = vec![];
        for (a, b) in train.samples.iter().zip(&pred.samples) {
            for i in 0..12 {
                assert!((a.mu[i] - b.mu[i]).abs() < 1e-10);
                assert!((a.tau[i] - b.tau[i]).abs() < 1e-10);
                assert!((a.sigma[i] - b.sigma[i]).abs() < 1e-10);
            }
            means.push((a.tau[2] + a.tau[7]) / 2.);
        }
        means.sort_by(f64::total_cmp);
        let interval = train.subgroup(&[2, 7], 0.5).unwrap();
        assert_eq!((interval.lower, interval.upper), (means[5], means[14]));
        let avg = (0..12)
            .map(|i| train.cate(i, 0.95).unwrap().mean)
            .sum::<f64>()
            / 12.;
        assert!((train.ate(0.95).unwrap().mean - avg).abs() < 1e-12);
        assert!(train.cate(12, 0.95).is_err());
        assert!(fit_at(data, c, Some(&[AGE[0], 0.])).is_err());
    }
    #[test]
    fn stump_matches_integrated_posterior() {
        // Integrate out Gamma(2,1) noise precision on a dense grid.
        let y = Y.map(|v| v / 100.);
        let data = Data {
            x: &AGE,
            y: &y,
            cluster: None,
            family: Family::Gaussian,
        };
        let mut c = Config {
            depth: 0,
            draws: 30000,
            ..Config::default()
        };
        c.mean.trees = 1;
        let post = fit_at(data, c, Some(&AGE[..1])).unwrap();
        let (mut mass, mut sum, mut second) = (0., 0., 0.);
        for i in -8000..=8000 {
            let m = i as f64 / 1000.;
            let sse = y.iter().map(|v| (v - m).powi(2)).sum::<f64>();
            let w = (-m * m / 2.).exp() * (1. + sse / 2.).powi(-8);
            mass += w;
            sum += w * m;
            second += w * m * m
        }
        let actual = post.samples.iter().map(|d| d.mu[0]).sum::<f64>() / c.draws as f64;
        let v = post
            .samples
            .iter()
            .map(|d| (d.mu[0] - actual).powi(2))
            .sum::<f64>()
            / c.draws as f64;
        assert!((actual - sum / mass).abs() < 0.01);
        assert!((v - (second / mass - (sum / mass).powi(2))).abs() < 0.003);
    }
}
