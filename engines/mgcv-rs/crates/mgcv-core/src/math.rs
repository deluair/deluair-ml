pub type V = Vec<f64>;
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn mv(a: &[f64], b: &[f64]) -> V {
    a.chunks_exact(b.len()).map(|row| dot(row, b)).collect()
}
pub fn ax(a: &mut [f64], scale: f64, b: &[f64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += scale * y
    }
}
pub fn eye(n: usize) -> V {
    let mut a = vec![0.; n * n];
    for i in 0..n {
        a[i * n + i] = 1.
    }
    a
}
pub fn mul(a: &[f64], b: &[f64], n: usize) -> V {
    let mut v = vec![0.; n * n];
    for (row, out) in a.chunks(n).zip(v.chunks_mut(n)) {
        for (&x, r) in row.iter().zip(b.chunks(n)) {
            ax(out, x, r)
        }
    }
    v
}
pub fn trace(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut s = 0.;
    for i in 0..n {
        for j in 0..n {
            s += a[i * n + j] * b[j * n + i]
        }
    }
    s
}
pub fn eigen(mut a: V, n: usize) -> (V, V) {
    let mut q = eye(n);
    for _ in 0..80 {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let u = a[i * n + i];
                let v = a[j * n + j];
                let w = a[i * n + j];
                if w.abs() <= 1e-15 * (u.abs() + v.abs()) {
                    continue;
                }
                let t = (v - u) / (2. * w);
                let t = t.signum() / (t.abs() + t.hypot(1.));
                let c = 1. / t.hypot(1.);
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (q[k * n + i], q[k * n + j]);
                    q[k * n + i] = c * x - s * y;
                    q[k * n + j] = s * x + c * y;
                    if k != i && k != j {
                        let (x, y) = (a[k * n + i], a[k * n + j]);
                        a[k * n + i] = c * x - s * y;
                        a[i * n + k] = a[k * n + i];
                        a[k * n + j] = s * x + c * y;
                        a[j * n + k] = a[k * n + j];
                    }
                }
                a[i * n + i] = u - t * w;
                a[j * n + j] = v + t * w;
                a[i * n + j] = 0.;
                a[j * n + i] = 0.;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut ids: Vec<_> = (0..n).collect();
    ids.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let mut out = eye(n);
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = q[i * n + ids[j]]
        }
    }
    (ids.iter().map(|i| a[i * n + i]).collect(), out)
}
pub fn chol(a: &[f64], n: usize) -> Option<(V, f64)> {
    let mut l = vec![0.; n * n];
    let mut det = 0.;
    for i in 0..n {
        for j in 0..=i {
            let x = a[i * n + j] - dot(&l[i * n..i * n + j], &l[j * n..j * n + j]);
            l[i * n + j] = if i == j {
                if x <= 0. || !x.is_finite() {
                    return None;
                }
                det += x.ln();
                x.sqrt()
            } else {
                x / l[j * n + j]
            };
        }
    }
    Some((l, det))
}
pub fn solve(l: &[f64], b: &[f64]) -> V {
    let n = b.len();
    let mut x = b.to_vec();
    for i in 0..n {
        x[i] = (x[i] - dot(&l[i * n..i * n + i], &x[..i])) / l[i * n + i]
    }
    for i in (0..n).rev() {
        x[i] /= l[i * n + i];
        let v = x[i];
        ax(&mut x[..i], -v, &l[i * n..i * n + i])
    }
    x
}
pub fn inverse(a: &[f64], n: usize) -> Result<(V, f64), String> {
    let (l, d) = chol(a, n).ok_or("singular information matrix")?;
    let mut v = eye(n);
    for r in v.chunks_mut(n) {
        r.copy_from_slice(&solve(&l, r))
    }
    Ok((v, d))
}
// Rows span the common penalty range. Lift the restricted inverse back to coefficient space.
pub fn restricted(a: &[f64], q: &[V], p: usize) -> Result<(V, f64), String> {
    let r = q.len();
    if r == 0 {
        return Ok((vec![0.; p * p], 0.));
    }
    if q.iter()
        .enumerate()
        .all(|(i, axis)| axis[p - r + i] == 1. && dot(axis, axis) == 1.)
    {
        let mut block = Vec::with_capacity(r * r);
        for row in a.chunks(p).skip(p - r) {
            block.extend_from_slice(&row[p - r..]);
        }
        let (inv, d) = inverse(&block, r)?;
        let mut out = vec![0.; p * p];
        for (row, v) in out.chunks_mut(p).skip(p - r).zip(inv.chunks(r)) {
            row[p - r..].copy_from_slice(v);
        }
        return Ok((out, d));
    }
    let mut m = Vec::with_capacity(r * r);
    for x in q {
        let t = mv(a, x);
        for y in q {
            m.push(dot(&t, y))
        }
    }
    let (inv, d) = inverse(&m, r)?;
    let mut out = vec![0.; p * p];
    for (x, row) in q.iter().zip(inv.chunks(r)) {
        let mut z = vec![0.; p];
        for (&v, y) in row.iter().zip(q) {
            ax(&mut z, v, y)
        }
        for (&v, o) in x.iter().zip(out.chunks_mut(p)) {
            ax(o, v, &z)
        }
    }
    Ok((out, d))
}

pub fn mean(x: &[f64]) -> f64 {
    let base = x[0];
    base + x.iter().map(|v| v - base).sum::<f64>() / x.len() as f64
}

pub fn random(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *seed;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// Column-pivoted QR of a small triangular factor. Equilibrate before pivoting
// so units alone never cause a direction to disappear.
pub fn dependent(r: &[f64], n: usize) -> Vec<usize> {
    let mut cols: Vec<V> = (0..n)
        .map(|j| (0..n).map(|i| r[i * n + j]).collect())
        .collect();
    for col in &mut cols {
        let norm = col.iter().fold(0f64, |x, &y| x.hypot(y));
        if norm > 0. {
            for v in col {
                *v /= norm;
            }
        }
    }
    let mut ids: Vec<_> = (0..n).collect();
    for j in 0..n {
        let mut pivot = j;
        let mut best = dot(&cols[j], &cols[j]);
        for (i, c) in cols.iter().enumerate().skip(j + 1) {
            let norm = dot(c, c);
            if norm > best + 1e-14 * best {
                pivot = i;
                best = norm;
            }
        }
        if best <= f64::EPSILON * (n as f64) {
            return ids.split_off(j);
        }
        ids.swap(j, pivot);
        cols.swap(j, pivot);
        let (q, rest) = cols[j..].split_first_mut().unwrap();
        for v in &mut *q {
            *v /= best.sqrt();
        }
        for col in rest {
            for _ in 0..2 {
                let projection = dot(col, q);
                ax(col, -projection, q);
            }
        }
    }
    vec![]
}

pub fn covariance_root(a: &[f64], n: usize) -> Result<V, String> {
    if let Some((l, _)) = chol(a, n) {
        return Ok(l);
    }
    let (ev, mut q) = eigen(a.to_vec(), n);
    if ev[0] < -1e-10 * ev[n - 1].abs() {
        return Err("indefinite covariance".into());
    }
    for row in q.chunks_mut(n) {
        for (v, &d) in row.iter_mut().zip(&ev) {
            *v *= d.max(0.).sqrt();
        }
    }
    Ok(q)
}
