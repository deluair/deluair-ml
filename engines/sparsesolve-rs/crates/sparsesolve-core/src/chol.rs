use crate::{finite, Analysis, Csc, Error};
use std::sync::Arc;

struct Panel {
    first: usize,
    width: usize,
    rows: Vec<usize>,
    offset: usize,
    sources: Vec<(usize, usize)>,
}
struct Layout {
    analysis: Analysis,
    parent: Vec<Option<usize>>,
    panels: Vec<Panel>,
    scatter: Vec<(usize, usize)>,
    size: usize,
}
#[derive(Clone)]
pub struct Symbolic(Arc<Layout>);
impl Symbolic {
    pub(crate) fn build(analysis: Analysis, a: &Csc) -> Self {
        let n = a.n;
        let mut inv = vec![0; n];
        for (j, &old) in analysis.order.iter().enumerate() {
            inv[old] = j
        }
        let mut parent = vec![None; n];
        let mut mark = vec![n; n];
        let mut cols: Vec<_> = (0..n).map(|j| vec![j]).collect();
        // The first row reaching a column below its diagonal is its parent.
        for (r, &old) in analysis.order.iter().enumerate() {
            for k in a.p[old]..a.p[old + 1] {
                let mut j = inv[a.i[k]];
                while j < r && mark[j] != r {
                    mark[j] = r;
                    cols[j].push(r);
                    j = *parent[j].get_or_insert(r);
                }
            }
        }
        let mut panels = Vec::new();
        let mut owner = vec![0; n];
        let mut size = 0;
        let mut first = 0;
        while first < n {
            let mut end = first + 1;
            while end < n
                && parent[end - 1] == Some(end)
                && cols[end - 1].len() == cols[end].len() + 1
            {
                end += 1
            }
            owner[first..end].fill(panels.len());
            let rows = std::mem::take(&mut cols[first]);
            let width = end - first;
            let offset = size;
            size += width * rows.len();
            panels.push(Panel {
                first,
                width,
                rows,
                offset,
                sources: Vec::new(),
            });
            first = end;
        }
        let mut scatter = Vec::new();
        let mut slot = vec![0; n];
        for s in 0..panels.len() {
            let (head, rest) = panels.split_at_mut(s + 1);
            let panel = &head[s];
            let mut last = s;
            for (pos, &r) in panel.rows.iter().enumerate() {
                slot[r] = pos;
                let t = owner[r];
                if t != last {
                    rest[t - s - 1].sources.push((s, pos));
                    last = t
                }
            }
            let panel = &panels[s];
            for j in 0..panel.width {
                let old = analysis.order[panel.first + j];
                for k in a.p[old]..a.p[old + 1] {
                    let r = inv[a.i[k]];
                    if r >= panel.first + j {
                        scatter.push((k, panel.offset + j * panel.rows.len() + slot[r]))
                    }
                }
            }
        }
        Self(Arc::new(Layout {
            analysis,
            parent,
            panels,
            scatter,
            size,
        }))
    }
    pub fn parents(&self) -> &[Option<usize>] {
        &self.0.parent
    }
    pub fn supernodes(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        self.0.panels.iter().map(|p| p.first..p.first + p.width)
    }
    pub fn factor(&self, a: &Csc) -> Result<Cholesky, Error> {
        Ok(Cholesky {
            symbolic: self.clone(),
            l: self.numeric(a)?,
        })
    }
    pub fn mixed(&self, a: &Csc) -> Result<MixedCholesky, Error> {
        self.0.analysis.check(a)?;
        a.symmetric()?;
        // Equilibrate before narrowing. Mirror the same multiplication
        // order in both triangles, even for widely disparate units.
        let mut scaling = Vec::with_capacity(a.n);
        for j in 0..a.n {
            let col = a.p[j]..a.p[j + 1];
            let idx = a.i[col.clone()]
                .binary_search(&j)
                .map_err(|_| Error::NotPositiveDefinite(j))?;
            let d = a.x[col.start + idx];
            if d <= 0. {
                return Err(Error::NotPositiveDefinite(j));
            }
            scaling.push(d.sqrt().recip());
        }
        let mut scaled = a.clone();
        for j in 0..a.n {
            for k in a.p[j]..a.p[j + 1] {
                let i = a.i[k];
                scaled.x[k] = a.x[k] * scaling[i.min(j)] * scaling[i.max(j)];
            }
        }
        Ok(MixedCholesky {
            symbolic: self.clone(),
            l: self.numeric(&scaled)?,
            a: a.clone(),
            scaling,
        })
    }
    fn numeric<T: Real>(&self, a: &Csc) -> Result<Vec<T>, Error> {
        let layout = &self.0;
        layout.analysis.check(a)?;
        a.symmetric()?;
        let mut l = vec![T::default(); layout.size];
        let mut slot = vec![0; a.n];
        for &(k, pos) in &layout.scatter {
            l[pos] = T::cast(a.x[k])
        }
        for b in &layout.panels {
            let h = b.rows.len();
            for (k, &r) in b.rows.iter().enumerate() {
                slot[r] = k
            }
            let (done, tail) = l.split_at_mut(b.offset);
            let block = &mut tail[..h * b.width];
            for &(s, start) in &b.sources {
                let src = &layout.panels[s];
                let m = src.rows.len();
                for c in 0..src.width {
                    let v = &done[src.offset + c * m..src.offset + (c + 1) * m];
                    for j in start..m {
                        let col = src.rows[j] - b.first;
                        if col >= b.width {
                            break;
                        }
                        let out = &mut block[col * h..(col + 1) * h];
                        let scale = v[j];
                        for k in j..m {
                            out[slot[src.rows[k]]] -= v[k] * scale
                        }
                    }
                }
            }
            // Dense panel Cholesky, column-major with contiguous rank-one updates.
            const TILE: usize = 24;
            for start in (0..b.width).step_by(TILE) {
                let end = (start + TILE).min(b.width);
                for j in start..end {
                    let (left, right) = block.split_at_mut((j + 1) * h);
                    let v = &mut left[j * h..];
                    if !v[j].valid() {
                        return Err(Error::NonFinite);
                    }
                    if v[j] <= T::default() {
                        return Err(Error::NotPositiveDefinite(b.first + j));
                    }
                    let diag = v[j].sqrt();
                    v[j] = diag;
                    for x in &mut v[j + 1..] {
                        *x = *x / diag
                    }
                    for (k, out) in (j + 1..end).zip(right.chunks_exact_mut(h)) {
                        let scale = v[k];
                        for (x, &y) in out[k..].iter_mut().zip(&v[k..]) {
                            *x -= scale * y
                        }
                    }
                }
                // Stream each trailing column once per tile. All multipliers
                // for a tile have already been computed above.
                let (tile, remaining) = block.split_at_mut(end * h);
                for (k, out) in (end..b.width).zip(remaining.chunks_exact_mut(h)) {
                    for v in tile[start * h..].chunks_exact(h) {
                        let scale = v[k];
                        for (x, &y) in out[k..].iter_mut().zip(&v[k..]) {
                            *x -= scale * y
                        }
                    }
                }
            }
        }
        if l.iter().any(|x| !x.valid()) {
            return Err(Error::NonFinite);
        }
        Ok(l)
    }
    fn solve<T: Real>(&self, l: &[T], b: &mut [f64], work: &mut [T]) -> Result<(), Error> {
        let order = &self.0.analysis.order;
        if b.len() != order.len() || work.len() != b.len() {
            return Err(Error::Dimension);
        }
        for (x, &j) in work.iter_mut().zip(order) {
            *x = T::cast(b[j])
        }
        for p in &self.0.panels {
            let h = p.rows.len();
            for j in 0..p.width {
                let k = p.first + j;
                let base = p.offset + j * h;
                let x = work[k] / l[base + j];
                work[k] = x;
                for (&r, &v) in p.rows[j + 1..].iter().zip(&l[base + j + 1..base + h]) {
                    work[r] -= v * x
                }
            }
        }
        for p in self.0.panels.iter().rev() {
            let h = p.rows.len();
            for j in (0..p.width).rev() {
                let k = p.first + j;
                let base = p.offset + j * h;
                let mut x = work[k];
                for (&r, &v) in p.rows[j + 1..].iter().zip(&l[base + j + 1..base + h]) {
                    x -= v * work[r]
                }
                work[k] = x / l[base + j];
            }
        }
        for (&x, &j) in work.iter().zip(order) {
            b[j] = x.wide()
        }
        finite(b)
    }
}
trait Real:
    Copy
    + Default
    + PartialOrd
    + std::ops::SubAssign
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
{
    fn cast(x: f64) -> Self;
    fn wide(self) -> f64;
    fn sqrt(self) -> Self;
    fn valid(self) -> bool;
}
macro_rules! real {
    ($t:ty) => {
        impl Real for $t {
            fn cast(x: f64) -> Self {
                x as Self
            }
            fn wide(self) -> f64 {
                self as f64
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn valid(self) -> bool {
                self.is_finite()
            }
        }
    };
}
real!(f32);
real!(f64);

pub struct Cholesky {
    symbolic: Symbolic,
    l: Vec<f64>,
}
impl Cholesky {
    pub fn solve_in_place(&self, b: &mut [f64]) -> Result<(), Error> {
        self.solve_with_workspace(b, &mut vec![0.; b.len()])
    }
    pub fn solve_with_workspace(&self, b: &mut [f64], work: &mut [f64]) -> Result<(), Error> {
        self.symbolic.solve(&self.l, b, work)
    }
    pub fn log_det(&self) -> f64 {
        let mut sum = 0.;
        for p in &self.symbolic.0.panels {
            for j in 0..p.width {
                sum += self.l[p.offset + j * (p.rows.len() + 1)].ln()
            }
        }
        2. * sum
    }
}
pub struct MixedCholesky {
    symbolic: Symbolic,
    l: Vec<f32>,
    scaling: Vec<f64>,
    a: Csc,
}
#[derive(Debug)]
pub struct Refined {
    pub x: Vec<f64>,
    pub corrections: usize,
    pub backward_error: f64,
    pub converged: bool,
}
fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0f64, |m, x| m.max(x.abs()))
}
impl MixedCholesky {
    fn correction(&self, x: &mut [f64], work: &mut [f32]) -> Result<(), Error> {
        if x.len() != self.a.n {
            return Err(Error::Dimension);
        }
        for (v, d) in x.iter_mut().zip(&self.scaling) {
            *v *= d;
        }
        finite(x)?;
        let peak = norm(x);
        if peak == 0. {
            return Ok(());
        }
        for v in x.iter_mut() {
            *v /= peak;
        }
        self.symbolic.solve(&self.l, x, work)?;
        for (v, d) in x.iter_mut().zip(&self.scaling) {
            *v = (*v * peak) * d;
        }
        finite(x)
    }

    pub fn solve(&self, b: &[f64], tol: f64, max_steps: usize) -> Result<Refined, Error> {
        if !tol.is_finite() || tol < 0. {
            return Err(Error::InvalidInput);
        }
        let a = &self.a;
        let mut x = b.to_vec();
        let mut work = vec![0f32; a.n];
        self.correction(&mut x, &mut work)?;
        let mut r = vec![0.; a.n];
        let anorm =
            a.p.windows(2)
                .map(|w| a.x[w[0]..w[1]].iter().map(|v| v.abs()).sum::<f64>())
                .fold(0., f64::max);
        let bnorm = norm(b);
        let mut corrections = 0;
        loop {
            r.copy_from_slice(b);
            for (j, &v) in x.iter().enumerate() {
                for k in a.p[j]..a.p[j + 1] {
                    r[a.i[k]] = (-a.x[k]).mul_add(v, r[a.i[k]])
                }
            }
            finite(&r)?;
            let scale = anorm * norm(&x) + bnorm;
            if !scale.is_finite() {
                return Err(Error::NonFinite);
            }
            let backward_error = if scale == 0. { 0. } else { norm(&r) / scale };
            let converged = backward_error <= tol;
            if converged || corrections == max_steps {
                return Ok(Refined {
                    x,
                    corrections,
                    backward_error,
                    converged,
                });
            }
            self.correction(&mut r, &mut work)?;
            let mut changed = false;
            for (v, &d) in x.iter_mut().zip(&r) {
                let next = *v + d;
                changed |= next != *v;
                *v = next;
            }
            corrections += 1;
            if !changed {
                return Ok(Refined {
                    x,
                    corrections,
                    backward_error,
                    converged: false,
                });
            }
        }
    }
}
