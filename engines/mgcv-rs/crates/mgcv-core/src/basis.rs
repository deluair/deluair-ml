//! Dense smooths with fixed training constraints and row-major quadratic forms.
use crate::eigen;

const MAX: usize = 1024;

/// Zero-based column indices. Dimensions include the constant before centering.
#[derive(Clone, Debug)]
pub enum Term {
    Linear(usize),
    RandomIntercept(usize, usize),
    Tp(Vec<usize>, usize),
    Cr(usize, usize),
    Cc(usize, usize),
    Bs(usize, usize),
    Te(Vec<Term>),
    Ti(Vec<Term>),
    Mrf {
        column: usize,
        levels: usize,
        edges: Vec<(usize, usize)>,
    },
}

#[derive(Clone, Debug)]
enum Raw {
    Linear(usize, f64),
    Cubic {
        col: usize,
        knots: Vec<f64>,
        second: Vec<f64>,
        cyclic: bool,
    },
    BSpline(usize, Vec<f64>),
    Plate {
        cols: Vec<usize>,
        center: Vec<f64>,
        scale: f64,
        sites: Vec<f64>,
        loadings: Vec<f64>,
    },
    Graph(usize),
    Product(Vec<Basis>),
}

#[derive(Clone, Debug)]
pub struct Basis {
    raw: Raw,
    size: usize,
    constraint: Option<(usize, Vec<f64>)>,
    penalties: Vec<Vec<f64>>,
}

impl Basis {
    pub(crate) fn mark_columns(&self, used: &mut [bool], graph: &mut [bool]) {
        match &self.raw {
            Raw::Linear(i, _) | Raw::BSpline(i, _) | Raw::Cubic { col: i, .. } => used[*i] = true,
            Raw::Graph(i) => {
                used[*i] = true;
                graph[*i] = true;
            }
            Raw::Plate { cols, .. } => {
                for &i in cols {
                    used[i] = true;
                }
            }
            Raw::Product(bases) => {
                for b in bases {
                    b.mark_columns(used, graph);
                }
            }
        }
    }

    pub(crate) fn cubic_transform(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        if !matches!(self.raw, Raw::BSpline(..)) {
            return None;
        }
        let (pivot, coef) = self.constraint.as_ref()?;
        let p = self.size;
        let mut t = vec![0.; p * p];
        let mut transpose = t.clone();
        for (i, r) in t.chunks_mut(p).enumerate() {
            r[0] = 1.;
            if i == *pivot {
                for (v, &a) in r[1..].iter_mut().zip(coef) {
                    *v = -a;
                }
            } else {
                r[i + usize::from(i < *pivot)] = 1.;
            }
            for (j, &v) in r.iter().enumerate() {
                transpose[j * p + i] = v;
            }
        }
        Some((t, transpose))
    }
    pub(crate) fn cubic_row(&self, row: &[f64]) -> (usize, [f64; 4]) {
        let Raw::BSpline(i, t) = &self.raw else {
            unreachable!()
        };
        let x = row[*i];
        let span = t.partition_point(|a| *a <= x).clamp(4, self.size) - 1;
        (span - 3, de_boor::<false>(t, span, x))
    }
    pub fn width(&self) -> usize {
        self.size - usize::from(self.constraint.is_some())
    }
    pub fn penalties(&self) -> &[Vec<f64>] {
        &self.penalties
    }

    pub fn fit(term: &Term, data: &[Vec<f64>]) -> Result<Self, String> {
        let n = data.first().map_or(0, Vec::len);
        if n == 0
            || data
                .iter()
                .any(|v| v.len() != n || v.iter().any(|x| !x.is_finite()))
        {
            return Err("expected nonempty, equally sized finite columns".into());
        }
        Self::build(term, data, true)
    }

    fn build(term: &Term, data: &[Vec<f64>], centered: bool) -> Result<Self, String> {
        let col = |i: usize| data.get(i).ok_or_else(|| format!("missing predictor {i}"));
        let n = data[0].len();
        let mut constrain = centered;
        let (raw, size, penalties) = match term {
            Term::Linear(i) => {
                if !centered {
                    return Err("linear terms cannot be tensor margins".into());
                }
                let x = col(*i)?;
                constrain = false;
                (Raw::Linear(*i, crate::math::mean(x)), 1, vec![])
            }
            Term::RandomIntercept(i, k) => {
                if !(2..=MAX).contains(k)
                    || col(*i)?
                        .iter()
                        .any(|x| *x < 0. || *x >= *k as f64 || x.fract() != 0.)
                {
                    return Err("invalid random intercept level or size".into());
                }
                constrain = false;
                (Raw::Graph(*i), *k, vec![crate::math::eye(*k)])
            }
            Term::Mrf {
                column,
                levels: k,
                edges,
            } => {
                if !(2..=MAX).contains(k)
                    || col(*column)?
                        .iter()
                        .any(|x| *x < 0.0 || *x >= *k as f64 || x.fract() != 0.0)
                {
                    return Err("invalid graph level or size".into());
                }
                let mut s = vec![0.; k * k];
                for &(a, b) in edges {
                    if a >= *k || b >= *k || a == b || s[a * k + b] != 0.0 {
                        return Err("invalid or duplicate undirected edge".into());
                    }
                    s[a * k + a] += 1.;
                    s[b * k + b] += 1.;
                    s[a * k + b] = -1.;
                    s[b * k + a] = -1.;
                }
                if edges.is_empty() {
                    return Err("empty graph".into());
                }
                (Raw::Graph(*column), *k, vec![s])
            }
            Term::Te(terms) | Term::Ti(terms) => {
                if terms.len() < 2
                    || terms.iter().any(|t| {
                        matches!(
                            t,
                            Term::Te(_) | Term::Ti(_) | Term::Linear(_) | Term::RandomIntercept(..)
                        )
                    })
                {
                    return Err("a tensor needs at least two simple smooth margins".into());
                }
                let interaction = matches!(term, Term::Ti(_));
                constrain = !interaction;
                let mut bases = Vec::new();
                let mut size = 1;
                for t in terms {
                    let b = Self::build(t, data, interaction)?;
                    size *= b.width();
                    if size > MAX {
                        return Err("tensor exceeds 1024 columns".into());
                    }
                    bases.push(b);
                }
                let mut penalties = vec![];
                let mut stride = size;
                for b in &bases {
                    let w = b.width();
                    stride /= w;
                    let mut s = vec![0.; size * size];
                    for i in 0..size {
                        let r = (i / stride) % w;
                        for j in 0..w {
                            s[i * size + i - r * stride + j * stride] = b.penalties[0][r * w + j];
                        }
                    }
                    penalties.push(s)
                }
                (Raw::Product(bases), size, penalties)
            }
            Term::Cr(i, k) | Term::Cc(i, k) | Term::Bs(i, k) => {
                let x = col(*i)?;
                if !(4..=MAX).contains(k) {
                    return Err("cubic dimension must be 4..=1024".into());
                }
                let mut values = x.clone();
                values.sort_unstable_by(f64::total_cmp);
                values.dedup();
                let cyclic = matches!(term, Term::Cc(..));
                let count = k + usize::from(cyclic);
                if count > values.len() {
                    return Err("too few distinct predictor values for cubic dimension".into());
                }
                if matches!(term, Term::Bs(..)) {
                    let (knots, s) = bspline(values[0], *values.last().unwrap(), *k);
                    (Raw::BSpline(*i, knots), *k, vec![s])
                } else {
                    let knots: Vec<_> = (0..count)
                        .map(|j| values[j * (values.len() - 1) / (count - 1)])
                        .collect();
                    let (second, s) = cardinal(&knots, *k, cyclic);
                    (
                        Raw::Cubic {
                            col: *i,
                            knots,
                            second,
                            cyclic,
                        },
                        *k,
                        vec![s],
                    )
                }
            }
            Term::Tp(cols, k) => {
                if cols.is_empty() || cols.len() > 3 || *k <= cols.len() + 1 || *k > MAX {
                    return Err(
                        "order-two plate requires 1–3 predictors and d+1 < k <= 1024".into(),
                    );
                }
                for &i in cols {
                    col(i)?;
                }
                let (raw, s) = plate(data, cols, *k)?;
                (raw, *k, vec![s])
            }
        };
        let mut b = Self {
            raw,
            size,
            penalties,
            constraint: None,
        };
        if constrain {
            let mut sums = vec![0.; size];
            let mut row = vec![0.; data.len()];
            let mut tmp = vec![0.; size];
            for r in 0..n {
                for (v, col) in row.iter_mut().zip(data) {
                    *v = col[r]
                }
                b.eval(&row, &mut tmp);
                for (a, v) in sums.iter_mut().zip(&tmp) {
                    *a += v;
                }
            }
            // Eliminate the best-scaled coefficient in 1'X beta = 0.
            let p = (0..size)
                .max_by(|&i, &j| sums[i].abs().total_cmp(&sums[j].abs()))
                .unwrap();
            let denom = sums.remove(p);
            if !denom.is_finite() || denom == 0. {
                return Err("singular centering constraint".into());
            }
            for a in &mut sums {
                *a /= denom
            }
            for s in &mut b.penalties {
                let mut t = Vec::with_capacity((size - 1).pow(2));
                for (i, &x) in sums.iter().enumerate() {
                    let r = i + usize::from(i >= p);
                    for (j, &y) in sums.iter().enumerate() {
                        let c = j + usize::from(j >= p);
                        t.push(
                            s[r * size + c] - x * s[p * size + c] - y * s[r * size + p]
                                + x * y * s[p * size + p],
                        );
                    }
                }
                *s = t;
            }
            b.constraint = Some((p, sums));
        }
        Ok(b)
    }

    /// Evaluate one observation into a slice of length width().
    pub fn eval(&self, row: &[f64], out: &mut [f64]) {
        let k = self.size;
        if let Some((p, coef)) = &self.constraint {
            let mut raw = [0.; MAX];
            self.raw.eval(row, &mut raw[..k]);
            for (i, (v, w)) in out.iter_mut().zip(coef).enumerate() {
                *v = raw[i + usize::from(i >= *p)] - w * raw[*p];
            }
        } else {
            self.raw.eval(row, &mut out[..k]);
        }
    }
}

impl Raw {
    fn eval(&self, row: &[f64], out: &mut [f64]) {
        let k = out.len();
        match self {
            Self::Linear(i, m) => out[0] = row[*i] - m,
            Self::Graph(i) => {
                let x = row[*i];
                if x >= 0. && x < k as f64 && x.fract() == 0. {
                    out.fill(0.);
                    out[x as usize] = 1.;
                } else {
                    out.fill(f64::NAN);
                }
            }
            Self::Product(bases) => {
                let mut tmp = [0.; MAX];
                out[0] = 1.;
                let mut n = 1;
                for b in bases {
                    let w = b.width();
                    b.eval(row, &mut tmp[..w]);
                    for i in (0..n).rev() {
                        let x = out[i];
                        for j in 0..w {
                            out[i * w + j] = x * tmp[j]
                        }
                    }
                    n *= w;
                }
            }
            Self::Cubic {
                col,
                knots: t,
                second: m,
                cyclic,
            } => {
                let last = t.len() - 1;
                let mut x = row[*col];
                if *cyclic {
                    x = t[0] + (x - t[0]).rem_euclid(t[last] - t[0]);
                }
                let i = t.partition_point(|&a| a <= x).clamp(1, last) - 1;
                let j = (i + 1) % k;
                let h = t[i + 1] - t[i];
                let b = (x - t[i]) / h;
                let a = 1. - b;
                let (l, r) = if b < 0. {
                    (0., -b * h * h / 6.)
                } else if b > 1. {
                    (-a * h * h / 6., 0.)
                } else {
                    ((a * a - 1.) * a * h * h / 6., (b * b - 1.) * b * h * h / 6.)
                };
                for c in 0..k {
                    out[c] = l * m[i * k + c] + r * m[j * k + c]
                }
                out[i] += a;
                out[j] += b;
            }
            Self::BSpline(i, t) => {
                let x = row[*i];
                let span = t.partition_point(|a| *a <= x).clamp(4, k) - 1;
                out.fill(0.);
                out[span - 3..=span].copy_from_slice(&de_boor::<false>(t, span, x));
            }
            Self::Plate {
                cols,
                center,
                scale,
                sites,
                loadings,
            } => {
                let d = cols.len();
                let q = k - d - 1;
                out.fill(0.);
                out[q] = 1.;
                for (j, &col) in cols.iter().enumerate() {
                    out[q + 1 + j] = (row[col] - center[j]) / scale
                }
                let (radial, poly) = out.split_at_mut(q);
                for (site, weights) in sites.chunks_exact(d).zip(loadings.chunks_exact(q)) {
                    let z = kernel(site, &poly[1..]);
                    for (v, &a) in radial.iter_mut().zip(weights) {
                        *v += a * z;
                    }
                }
            }
        }
    }
}

// Natural or periodic interpolants: R m = Q f and roughness f' Q' R^-1 Q f.
fn cardinal(t: &[f64], k: usize, cyclic: bool) -> (Vec<f64>, Vec<f64>) {
    let mut r = vec![0.; k * k];
    let mut q = vec![0.; k * k];
    for i in 0..k {
        if !cyclic && (i == 0 || i + 1 == k) {
            r[i * k + i] = 1.;
            continue;
        }
        let a = (i + k - 1) % k;
        let b = (i + 1) % k;
        let h = t[a + 1] - t[a];
        let g = t[i + 1] - t[i];
        r[i * k + i] = (h + g) / 3.;
        if cyclic || a != 0 {
            r[i * k + a] = h / 6.;
        }
        if cyclic || b != k - 1 {
            r[i * k + b] = g / 6.;
        }
        q[i * k + a] = 1. / h;
        q[i * k + i] = -1. / h - 1. / g;
        q[i * k + b] = 1. / g;
    }
    let mut m = q.clone();
    for i in 0..k {
        let diag = r[i * k + i];
        for c in i..k {
            r[i * k + c] /= diag
        }
        for c in 0..k {
            m[i * k + c] /= diag
        }
        for j in 0..k {
            let x = r[j * k + i];
            if i == j || x == 0. {
                continue;
            }
            for c in i..k {
                r[j * k + c] -= x * r[i * k + c]
            }
            for c in 0..k {
                m[j * k + c] -= x * m[i * k + c]
            }
        }
    }
    let mut s = vec![0.; k * k];
    for i in 0..k {
        for j in 0..k {
            let x = q[i * k + j];
            if x != 0. {
                for l in 0..k {
                    s[j * k + l] += x * m[i * k + l];
                }
            }
        }
    }
    (m, s)
}

// Cox-de Boor recurrence differentiated twice on a single knot span.
fn de_boor<const SECOND: bool>(t: &[f64], span: usize, x: f64) -> [f64; 4] {
    let mut b = [0.; 4];
    let mut d = [0.; 4];
    let mut dd = [0.; 4];
    b[3] = 1.;
    for p in 1..=3 {
        for j in 3 - p..=3 {
            let i = span - 3 + j;
            let (l, u) = if j > 3 - p {
                ((x - t[i]) / (t[i + p] - t[i]), 1. / (t[i + p] - t[i]))
            } else {
                (0., 0.)
            };
            let (r, v) = if j < 3 {
                (
                    (t[i + p + 1] - x) / (t[i + p + 1] - t[i + 1]),
                    -1. / (t[i + p + 1] - t[i + 1]),
                )
            } else {
                (0., 0.)
            };
            let next = (j + 1).min(3);
            if SECOND {
                dd[j] = l * dd[j] + r * dd[next] + 2. * (u * d[j] + v * d[next]);
                d[j] = l * d[j] + r * d[next] + u * b[j] + v * b[next];
            }
            b[j] = l * b[j] + r * b[next];
        }
    }
    if SECOND {
        dd
    } else {
        b
    }
}

fn bspline(min: f64, max: f64, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut t = vec![min; 4];
    for i in 1..k - 3 {
        t.push(min + (max - min) * (i as f64 / (k - 3) as f64));
    }
    t.extend([max; 4]);
    let mut s = vec![0.; k * k];
    // Two Gauss points integrate products of piecewise linear second derivatives exactly.
    for span in 3..k {
        let h = (t[span + 1] - t[span]) * 0.5;
        for sign in [-1., 1.] {
            let x = t[span] + h * (1. + sign / 3f64.sqrt());
            let dd = de_boor::<true>(&t, span, x);
            for i in 0..4 {
                for j in 0..4 {
                    s[(span - 3 + i) * k + span - 3 + j] += h * dd[i] * dd[j]
                }
            }
        }
    }
    (t, s)
}

fn kernel(a: &[f64], b: &[f64]) -> f64 {
    let r2: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    match a.len() {
        1 => r2 * r2.sqrt() / 12.,
        2 if r2 == 0. => 0.,
        2 => r2 * r2.ln() / (16. * std::f64::consts::PI),
        _ => -r2.sqrt() / (8. * std::f64::consts::PI),
    }
}

fn plate(data: &[Vec<f64>], cols: &[usize], k: usize) -> Result<(Raw, Vec<f64>), String> {
    let d = cols.len();
    let n = data[0].len();
    let mut rows: Vec<_> = (0..n).collect();
    rows.sort_unstable_by(|&i, &j| {
        cols.iter()
            .map(|&c| data[c][i].total_cmp(&data[c][j]))
            .find(|o| !o.is_eq())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    rows.dedup_by(|&mut i, &mut j| cols.iter().all(|&c| data[c][i] == data[c][j]));
    if rows.len() < k {
        return Err("too few distinct thin-plate sites".into());
    }
    let m = rows.len().min(k.max(128));
    let mut center = vec![];
    let mut scale = 0f64;
    for &c in cols {
        let lo = data[c].iter().copied().fold(f64::INFINITY, f64::min);
        let hi = data[c].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        center.push(lo + (hi - lo) * 0.5);
        scale = scale.max(hi - lo);
    }
    let mut sites = Vec::with_capacity(m * d);
    // Lexicographic strides can select only the diagonal of a Cartesian grid.
    // Start with an affine frame, then sample the remaining distinct sites.
    if m < rows.len() && d > 1 {
        let mut directions: Vec<Vec<f64>> = vec![];
        for j in 1..=d {
            let residual = |r: usize| {
                let mut a = [0.; 3];
                for (v, &c) in a.iter_mut().zip(cols) {
                    *v = (data[c][r] - data[c][rows[0]]) / scale;
                }
                for dir in &directions {
                    let t = crate::math::dot(&a, dir);
                    crate::math::ax(&mut a, -t, dir);
                }
                (crate::math::dot(&a, &a), a)
            };
            let (idx, (len, v)) = (j..rows.len())
                .map(|i| (i, residual(rows[i])))
                .max_by(|(_, (a, _)), (_, (b, _))| a.total_cmp(b))
                .unwrap();
            if len <= 1e-24 {
                return Err("rank deficient thin-plate sites".into());
            }
            directions.push(v.map(|x| x / len.sqrt()).to_vec());
            rows.swap(j, idx);
        }
        let mut seed = 0;
        for j in d + 1..m {
            let i = j + crate::math::random(&mut seed) as usize % (rows.len() - j);
            rows.swap(i, j);
        }
    }
    for j in 0..m {
        let r = if d == 1 {
            rows[j * (rows.len() - 1) / (m - 1)]
        } else {
            rows[j]
        };
        for (l, &c) in cols.iter().enumerate() {
            sites.push((data[c][r] - center[l]) / scale)
        }
    }
    let mut e = Vec::with_capacity(m * m);
    for a in sites.chunks_exact(d) {
        for b in sites.chunks_exact(d) {
            e.push(kernel(a, b));
        }
    }
    let (ev, u) = eigen(e, m);
    let mut order: Vec<_> = (0..m).collect();
    order.sort_unstable_by(|&i, &j| ev[j].abs().total_cmp(&ev[i].abs()));
    order.truncate(k);
    // U comprises the k largest absolute eigenmodes. Householder QR of
    // U' [1, sites] gives an orthonormal complement Z satisfying T'UZ = 0.
    let p = d + 1;
    let q = k - p;
    let mut a = vec![0.; k * p];
    let mut z = vec![0.; k * k];
    for (i, &mode) in order.iter().enumerate() {
        z[i * k + i] = 1.;
        for r in 0..m {
            let x = u[r * m + mode];
            a[i * p] += x;
            for j in 0..d {
                a[i * p + j + 1] += sites[r * d + j] * x;
            }
        }
    }
    for j in 0..p {
        let mut v: Vec<_> = (j..k).map(|i| a[i * p + j]).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-11 {
            return Err("rank deficient thin-plate polynomial space".into());
        }
        v[0] += norm.copysign(v[0]);
        let f = 2. / v.iter().map(|x| x * x).sum::<f64>();
        for c in j..p {
            let x = f * v
                .iter()
                .enumerate()
                .map(|(r, &b)| b * a[(j + r) * p + c])
                .sum::<f64>();
            for (r, &b) in v.iter().enumerate() {
                a[(j + r) * p + c] -= b * x;
            }
        }
        for row in z.chunks_exact_mut(k) {
            let x = f * v.iter().zip(&row[j..]).map(|(b, y)| b * y).sum::<f64>();
            for (&b, y) in v.iter().zip(&mut row[j..]) {
                *y -= b * x;
            }
        }
    }
    let mut s = vec![0.; k * k];
    let mut loadings = vec![0.; m * q];
    for (l, &mode) in order.iter().enumerate() {
        let weights = &z[l * k + p..(l + 1) * k];
        for i in 0..q {
            for j in 0..q {
                s[i * k + j] += ev[mode] * weights[i] * weights[j];
            }
        }
        for i in 0..m {
            for j in 0..q {
                loadings[i * q + j] += u[i * m + mode] * weights[j];
            }
        }
    }
    // Scale the radial columns together with the penalty.
    let mut norm = vec![0.; q];
    for i in 0..m {
        for j in 0..q {
            let value = order
                .iter()
                .enumerate()
                .map(|(l, &mode)| u[i * m + mode] * ev[mode] * z[l * k + p + j])
                .sum::<f64>();
            norm[j] += value * value;
        }
    }
    for x in &mut norm {
        if !x.is_finite() || *x <= 0. {
            return Err("degenerate thin-plate eigenspace".into());
        }
        *x = (m as f64 / *x).sqrt();
    }
    for i in 0..m {
        for j in 0..q {
            loadings[i * q + j] *= norm[j]
        }
    }
    for i in 0..q {
        for j in 0..q {
            s[i * k + j] *= norm[i] * norm[j]
        }
    }
    Ok((
        Raw::Plate {
            cols: cols.to_vec(),
            center,
            scale,
            sites,
            loadings,
        },
        s,
    ))
}
