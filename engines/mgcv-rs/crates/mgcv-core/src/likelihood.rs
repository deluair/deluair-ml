use super::*;
use std::collections::HashMap;
pub struct Data<'a> {
    x: &'a [V],
    pub y: &'a [f64],
    events: Option<&'a [bool]>,
    bases: &'a [Basis],
    pub p: usize,
    pub f: Family,
    order: Vec<usize>,
    ends: Vec<usize>,
    grid: Vec<(usize, f64, f64)>,
    chunk: usize,
    cache: V,
    cubic: Option<(V, V)>,
    rotation: Option<(V, V)>,
    grouped: Vec<(f64, f64)>,
    pub aliases: Vec<usize>,
    pub gaussian: Option<(f64, Eval)>,
    pub saturated: f64,
    pub constant: f64,
}
pub struct Eval {
    pub ll: f64,
    pub g: V,
    pub h: V,
}
impl<'a> Data<'a> {
    pub fn new(
        x: &'a [V],
        y: &'a [f64],
        events: Option<&'a [bool]>,
        bases: &'a [Basis],
        p: usize,
        f: Family,
        opt: &Options,
    ) -> Result<Self, String> {
        let mut used = vec![false; x.len()];
        let mut graph = used.clone();
        for basis in bases {
            basis.mark_columns(&mut used, &mut graph);
        }
        let mut seen = vec![false; x.len()];
        let mut grid = vec![];
        for &(j, k) in &opt.discrete {
            if j >= x.len() || k < 2 || graph[j] || !used[j] || seen[j] {
                return Err("invalid grid column or size".into());
            }
            seen[j] = true;
            let lo = x[j].iter().copied().fold(f64::INFINITY, f64::min);
            let hi = x[j].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if hi > lo {
                let step = (hi - lo) / (k - 1) as f64;
                if !step.is_finite() || step == 0. {
                    return Err("invalid grid spacing".into());
                }
                grid.push((j, lo, step))
            }
        }
        let n = y.len();
        let mut d = Self {
            x,
            y,
            events,
            bases,
            p,
            f,
            order: (0..n).collect(),
            ends: vec![],
            grid,
            chunk: opt.chunk_size.min(n),
            cache: vec![],
            cubic: if events.is_none() && bases.len() == 1 {
                bases[0].cubic_transform()
            } else {
                None
            },
            rotation: None,
            grouped: vec![],
            aliases: vec![],
            gaussian: None,
            saturated: 0.,
            constant: 0.,
        };
        let mut row = vec![0.; x.len()];
        if let Some(event) = events {
            d.order.sort_unstable_by(|&i, &j| y[j].total_cmp(&y[i]));
            if opt.criterion == Criterion::Gcv {
                // At most 1/d of the risk can go to each of d tied events.
                for tied in d.order.chunk_by(|&i, &j| y[i] == y[j]) {
                    let failures = tied.iter().filter(|&&i| event[i]).count() as f64;
                    if failures > 1. {
                        d.saturated -= failures * failures.ln()
                    }
                }
            }
        } else {
            if opt.criterion == Criterion::Gcv {
                d.saturated = y.iter().map(|&v| f.saturated_kernel(v)).sum()
            } else if !matches!(f, Family::Gaussian) {
                d.constant = y.iter().map(|&v| f.constant(v)).sum()
            }
            if !d.constant.is_finite() || !d.saturated.is_finite() {
                return Err("nonfinite likelihood constant".into());
            }
            if !d.grid.is_empty() {
                let mut map = HashMap::<Vec<u64>, usize>::new();
                let cols: Vec<_> = (0..x.len()).filter(|&i| used[i]).collect();
                let mut key = vec![0; cols.len()];
                let mut ids = Vec::with_capacity(n);
                for i in 0..n {
                    d.read(i, &mut row);
                    for (a, &j) in key.iter_mut().zip(&cols) {
                        *a = row[j].to_bits()
                    }
                    let id = if let Some(&id) = map.get(&key) {
                        id
                    } else {
                        let id = d.ends.len();
                        map.insert(key.clone(), id);
                        d.ends.push(0);
                        id
                    };
                    d.ends[id] += 1;
                    ids.push(id)
                }
                let mut pos = 0;
                for end in &mut d.ends {
                    pos += *end;
                    *end = pos
                }
                let mut starts = vec![0];
                starts.extend_from_slice(&d.ends);
                for (i, id) in ids.into_iter().enumerate() {
                    d.order[starts[id]] = i;
                    starts[id] += 1
                }
            }
        }
        if d.ends.is_empty() {
            d.ends = (1..=n).collect()
        }
        d.chunk = d.chunk.min(d.ends.len());
        if d.cubic.is_none() && d.ends.len() * p <= 4_194_304 {
            let mut cache = vec![0.; p * d.ends.len()];
            for (i, r) in cache.chunks_mut(p).enumerate() {
                d.fill(i, &mut row, r)
            }
            if cache.iter().any(|v| !v.is_finite()) {
                return Err("invalid model matrix".into());
            }
            d.cache = cache
        }
        // For affine-in-y kernels the group mean suffices. Gaussian also
        // needs the within-group residual sum of squares.
        if d.ends.len() < n && !matches!(f, Family::Quantile { .. }) {
            let mut start = 0;
            for &end in &d.ends {
                let group = &d.order[start..end];
                if matches!(f, Family::Beta { .. }) {
                    let count = group.len() as f64;
                    d.grouped.push((
                        group.iter().map(|&i| y[i].ln()).sum::<f64>() / count,
                        group.iter().map(|&i| (-y[i]).ln_1p()).sum::<f64>() / count,
                    ));
                    start = end;
                    continue;
                }
                let base = y[group[0]];
                let mean =
                    base + group.iter().map(|&i| y[i] - base).sum::<f64>() / group.len() as f64;
                let ss = if matches!(f, Family::Gaussian) {
                    group.iter().map(|&i| (y[i] - mean).powi(2)).sum()
                } else {
                    0.
                };
                d.grouped.push((mean, ss));
                start = end;
            }
        }
        if matches!(f, Family::Gaussian) {
            let mut origin = vec![0.; p];
            origin[0] = mean(y);
            d.gaussian = Some((origin[0], d.eval(&origin, &[], &[], &[])));
        }
        Ok(d)
    }
    // Stream Givens updates into R instead of forming X'X for the rank test.
    // Only the common penalty null space needs to be identifiable from X.
    pub fn rank_check(&mut self, qt: &[f64], null: usize) -> Result<(), String> {
        if null == 0 || (null == 1 && self.events.is_none()) {
            return Ok(());
        }
        let mut r = vec![0f64; null * null];
        let mut row = vec![0.; self.x.len()];
        let mut x = vec![0.; self.p];
        let mut z = vec![0.; null];
        let mut origin = z.clone();
        let last = self.events.map_or(self.ends.len(), |e| {
            let t = self.order.iter().rev().copied().find(|&i| e[i]).unwrap();
            self.order.partition_point(|&i| self.y[i] >= self.y[t])
        });
        for i in 0..last {
            self.fill(i, &mut row, &mut x);
            for (j, axis) in qt.chunks(self.p).take(null).enumerate() {
                let value = dot(axis, &x);
                if self.events.is_some() && i == 0 {
                    origin[j] = value;
                }
                z[j] = value - origin[j];
            }
            for (j, a) in r.chunks_mut(null).enumerate() {
                if z[j] == 0. {
                    continue;
                }
                let len = a[j].hypot(z[j]);
                let (c, s) = (a[j] / len, z[j] / len);
                a[j] = len;
                for k in j + 1..null {
                    (a[k], z[k]) = (c * a[k] + s * z[k], c * z[k] - s * a[k]);
                }
            }
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite design factor".into());
        }
        self.aliases = dependent(&r, null);
        if self.aliases.len() == self.p || null - self.aliases.len() >= self.y.len() {
            return Err("insufficient observations or no estimable coefficients".into());
        }
        Ok(())
    }
    pub fn training_row(&self, i: usize, row: &mut [f64], out: &mut [f64]) {
        self.read(i, row);
        design(self.bases, self.events.is_none(), row, out);
    }
    pub fn predictors(&self) -> usize {
        self.x.len()
    }
    pub fn groups(&self) -> usize {
        self.ends.len()
    }
    pub fn rotate(&mut self, q: V, qt: V) {
        if let Some((_, stats)) = &mut self.gaussian {
            stats.g = mv(&qt, &stats.g);
            stats.h = mul(&qt, &mul(&stats.h, &q, self.p), self.p);
        }
        self.rotation = Some((q, qt));
    }
    pub fn restore(&self, b: &mut V, cov: &mut V) {
        if let Some((q, qt)) = &self.rotation {
            *b = mv(q, b);
            *cov = mul(q, &mul(cov, qt, self.p), self.p);
        }
    }
    fn read(&self, i: usize, row: &mut [f64]) {
        for (v, c) in row.iter_mut().zip(self.x) {
            *v = c[i]
        }
        for &(j, lo, step) in &self.grid {
            row[j] = lo + ((row[j] - lo) / step).round() * step
        }
    }
    fn fill(&self, i: usize, row: &mut [f64], out: &mut [f64]) {
        if !self.cache.is_empty() {
            out.copy_from_slice(&self.cache[i * self.p..(i + 1) * self.p]);
            return;
        }
        self.read(self.order[self.ends[i] - 1], row);
        design(self.bases, self.events.is_none(), row, out)
    }
    // With directions u,v and mixed coefficient derivative z, return the mixed
    // derivative of observed information. With u alone return its first derivative.
    pub fn eval(&self, b: &[f64], u: &[f64], v: &[f64], z: &[f64]) -> Eval {
        let Some((q, qt)) = &self.rotation else {
            return self.original(b, u, v, z);
        };
        let transform = |x: &[f64]| if x.is_empty() { vec![] } else { mv(q, x) };
        let mut e = self.original(&transform(b), &transform(u), &transform(v), &transform(z));
        e.g = mv(qt, &e.g);
        e.h = mul(qt, &mul(&e.h, q, self.p), self.p);
        e
    }
    fn original(&self, b: &[f64], u: &[f64], v: &[f64], z: &[f64]) -> Eval {
        if let Some(events) = self.events {
            return self.cox(events, b, u, v, z);
        }
        let rows = self.ends.len();
        let workers = if rows >= 131_072 && self.p <= 64 {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
        } else {
            1
        };
        if workers == 1 {
            return self.independent(b, u, v, z, 0..rows);
        }
        // Each worker owns its block scratch. Merge in row order so scheduling
        // never changes the order of floating-point additions.
        std::thread::scope(|scope| {
            let width = rows.div_ceil(workers);
            let mut handles = Vec::new();
            for begin in (width..rows).step_by(width) {
                handles.push(
                    scope.spawn(move || {
                        self.independent(b, u, v, z, begin..(begin + width).min(rows))
                    }),
                );
            }
            let mut e = self.independent(b, u, v, z, 0..width);
            for task in handles {
                let part = task.join().unwrap();
                e.ll += part.ll;
                ax(&mut e.g, 1., &part.g);
                ax(&mut e.h, 1., &part.h);
            }
            e
        })
    }
    fn independent(
        &self,
        b: &[f64],
        u: &[f64],
        v: &[f64],
        z: &[f64],
        range: std::ops::Range<usize>,
    ) -> Eval {
        let p = self.p;
        let mut h = vec![0.; p * p];
        let mut g = vec![0.; p];
        let mut ll = 0.;
        let mut compact = self.cubic.as_ref().map(|(t, _)| {
            let transform = |a: &[f64]| if a.is_empty() { vec![] } else { mv(t, a) };
            (
                CubicSums::new(p),
                vec![0; self.chunk],
                vec![[0.; 4]; self.chunk],
                transform(b),
                transform(u),
                transform(v),
                transform(z),
            )
        });
        let mut buf = if self.cache.is_empty() && compact.is_none() {
            vec![0.; self.chunk * p]
        } else {
            vec![]
        };
        let mut w = vec![0.; self.chunk];
        let mut score = w.clone();
        let mut row = vec![0.; self.x.len()];
        let mut start = if range.start == 0 {
            0
        } else {
            self.ends[range.start - 1]
        };
        let end = range.end;
        for base in range.step_by(self.chunk) {
            let k = self.chunk.min(end - base);
            let x = if compact.is_some() {
                &[][..]
            } else if self.cache.is_empty() {
                for (i, r) in buf.chunks_mut(p).take(k).enumerate() {
                    self.fill(base + i, &mut row, r)
                }
                &buf[..k * p]
            } else {
                &self.cache[base * p..(base + k) * p]
            };
            for i in 0..k {
                let [r, coef, du, dv, dz]: [&[f64]; 5] =
                    if let Some((_, starts, values, cb, cu, cv, cz)) = &mut compact {
                        self.read(self.order[self.ends[base + i] - 1], &mut row);
                        let (offset, active) = self.bases[0].cubic_row(&row);
                        starts[i] = offset;
                        values[i] = active;
                        let range = offset..offset + 4;
                        [
                            &values[i],
                            &cb[range.clone()],
                            cu.get(range.clone()).unwrap_or_default(),
                            cv.get(range.clone()).unwrap_or_default(),
                            cz.get(range).unwrap_or_default(),
                        ]
                    } else {
                        [&x[i * p..(i + 1) * p], b, u, v, z]
                    };
                let eta = dot(r, coef);
                let mut a = [0.; 5];
                let end = self.ends[base + i];
                if let Some(&(mean, ss)) = self.grouped.get(base + i) {
                    a = if let Family::Beta { precision } = self.f {
                        family::beta_logs(mean, ss, eta, precision)
                    } else {
                        self.f.kernel(mean, eta)
                    };
                    for t in &mut a {
                        *t *= (end - start) as f64;
                    }
                    if self.f == Family::Gaussian {
                        a[0] -= 0.5 * ss;
                    }
                } else {
                    for &j in &self.order[start..end] {
                        let t = self.f.kernel(self.y[j], eta);
                        for l in 0..5 {
                            a[l] += t[l]
                        }
                    }
                }
                start = end;
                ll += a[0];
                score[i] = a[1];
                w[i] = if u.is_empty() {
                    -a[2]
                } else if v.is_empty() {
                    -a[3] * dot(r, du)
                } else {
                    -a[4] * dot(r, du) * dot(r, dv) - a[3] * dot(r, dz)
                };
            }
            if let Some((sums, starts, values, ..)) = &mut compact {
                sums.clear();
                sums.add(&starts[..k], &values[..k], &w[..k], &score[..k]);
                sums.accumulate(&mut h, &mut g);
            } else {
                accumulate(x, &w[..k], &score[..k], &mut h, &mut g);
            }
        }
        for i in 0..p {
            for j in 0..i {
                h[j * p + i] = h[i * p + j]
            }
        }
        if let Some((t, tt)) = &self.cubic {
            g = mv(tt, &g);
            h = mul(tt, &mul(&h, t, p), p);
        }
        Eval { ll, g, h }
    }
    fn cox(&self, events: &[bool], b: &[f64], u: &[f64], v: &[f64], z: &[f64]) -> Eval {
        let p = self.p;
        let mut h = vec![0.; p * p];
        let mut g = vec![0.; p];
        let mut ll = 0.;
        let mut row = vec![0.; self.x.len()];
        let mut x = vec![0.; p];
        let mut risk = J::default();
        let mut first = vec![risk; p];
        let mut second = vec![risk; p * p];
        let mut shift = f64::NEG_INFINITY;
        let mut failures = 0.;
        for (idx, &i) in self.order.iter().enumerate() {
            self.fill(idx, &mut row, &mut x);
            let eta = dot(&x, b);
            if eta > shift {
                let scale = (shift - eta).exp();
                shift = eta;
                risk = risk.scale(scale);
                for t in first.iter_mut().chain(&mut second) {
                    *t = t.scale(scale)
                }
            }
            let a = dot(&x, u);
            let c = dot(&x, v);
            let e = J(1., a, c, dot(&x, z) + a * c).scale((eta - shift).exp());
            risk = risk.add(e);
            for j in 0..p {
                let t = e.scale(x[j]);
                first[j] = first[j].add(t);
                for (k, &value) in x[..=j].iter().enumerate() {
                    let ix = j * p + k;
                    second[ix] = second[ix].add(t.scale(value))
                }
            }
            if events[i] {
                ll += eta;
                failures += 1.;
                ax(&mut g, 1., &x)
            }
            if failures > 0.
                && (idx + 1 == self.order.len() || self.y[self.order[idx + 1]] != self.y[i])
            {
                ll -= failures * (risk.0.ln() + shift);
                let inv = risk.recip();
                for j in 0..p {
                    let m = first[j].mul(inv);
                    g[j] -= failures * m.0;
                    for k in 0..=j {
                        let ix = j * p + k;
                        let t = second[ix].add(m.mul(first[k]).scale(-1.)).mul(inv);
                        h[ix] += failures
                            * if u.is_empty() {
                                t.0
                            } else if v.is_empty() {
                                t.1
                            } else {
                                t.3
                            };
                        h[k * p + j] = h[ix]
                    }
                }
                failures = 0.;
            }
        }
        Eval { ll, g, h }
    }
}
// Value, two directional derivatives and their mixed derivative.
#[derive(Clone, Copy, Default)]
struct J(f64, f64, f64, f64);
impl J {
    fn add(self, x: J) -> J {
        J(self.0 + x.0, self.1 + x.1, self.2 + x.2, self.3 + x.3)
    }
    fn scale(self, x: f64) -> J {
        J(self.0 * x, self.1 * x, self.2 * x, self.3 * x)
    }
    fn mul(self, x: J) -> J {
        J(
            self.0 * x.0,
            self.1 * x.0 + self.0 * x.1,
            self.2 * x.0 + self.0 * x.2,
            self.3 * x.0 + self.1 * x.2 + self.2 * x.1 + self.0 * x.3,
        )
    }
    fn recip(self) -> J {
        let a = 1. / self.0;
        J(
            a,
            -self.1 * a * a,
            -self.2 * a * a,
            (2. * self.1 * self.2 * a - self.3) * a * a,
        )
    }
}
