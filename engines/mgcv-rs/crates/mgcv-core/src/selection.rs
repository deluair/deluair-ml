use super::*;
struct State {
    b: V,
    s: V,
    si: Vec<V>,
    k: V,
    det_inv: V,
    sp: V,
    objective: f64,
    edf: f64,
    scale: f64,
    residual: f64,
    loss: f64,
}
fn step(h: &[f64], g: &[f64]) -> Result<V, String> {
    let p = g.len();
    let mut a = h.to_vec();
    let mut ridge = 1e-8 * h.iter().copied().map(f64::abs).fold(1., f64::max);
    for _ in 0..16 {
        if let Some((l, _)) = chol(&a, p) {
            return Ok(solve(&l, g));
        }
        for i in 0..p {
            a[i * p + i] += ridge
        }
        ridge *= 10.
    }
    Err("cannot obtain descent direction".into())
}
fn mode(d: &Data, s: &[f64], mut b: V, opt: &Options) -> Result<(V, V, f64), String> {
    if let Some((center, stats)) = &d.gaussian {
        let mut h = stats.h.clone();
        ax(&mut h, 1., s);
        let (l, _) = chol(&h, b.len()).ok_or("singular Gaussian design")?;
        b = solve(&l, &stats.g);
        let mut ll = stats.ll + dot(&b, &stats.g) - 0.5 * dot(&b, &mv(&stats.h, &b));
        b[0] += center;
        if ll >= stats.ll * 1e-6 {
            ll = d.eval(&b, &[], &[], &[]).ll;
        }
        return Ok((b, h, ll));
    }
    let mut e = d.eval(&b, &[], &[], &[]);
    for _ in 0..opt.max_iter {
        let sb = mv(s, &b);
        let old = 0.5 * dot(&b, &sb) - e.ll;
        ax(&mut e.h, 1., s);
        ax(&mut e.g, -1., &sb);
        let delta = step(&e.h, &e.g)?;
        let dec = dot(&delta, &e.g);
        if old.is_finite() && delta.iter().all(|x| x.abs() < opt.tolerance.min(1e-11)) {
            return Ok((b, e.h, e.ll));
        }
        let mut a = 1.;
        loop {
            let mut trial = b.clone();
            ax(&mut trial, a, &delta);
            let next = d.eval(&trial, &[], &[], &[]);
            let new = 0.5 * dot(&trial, &mv(s, &trial)) - next.ll;
            if new.is_finite() && new <= old - 1e-4 * a * dec + 1e-13 * (1. + old.abs()) {
                b = trial;
                e = next;
                break;
            }
            a *= 0.5;
            if a < 1e-12 {
                return Err("PIRLS line search failed".into());
            }
        }
    }
    Err("PIRLS iteration limit reached".into())
}
struct Problem<'a> {
    data: &'a Data<'a>,
    pen: Vec<V>,
    q: Vec<V>,
    opt: &'a Options,
}
impl Problem<'_> {
    fn evaluate(&self, rho: &[f64], initial: V) -> Result<State, String> {
        let d = self.data;
        let p = d.p;
        let n = d.y.len() as f64;
        let mut si = self.pen.clone();
        let mut s = vec![0.; p * p];
        for (a, &r) in si.iter_mut().zip(rho) {
            for v in a.iter_mut() {
                *v *= r.exp()
            }
            ax(&mut s, 1., a)
        }
        // Dropped axes have zero design and unit information. Their log
        // determinant is zero and tr(H^-1 S) removes each from EDF.
        for &i in &d.aliases {
            s[i * p + i] = 1.;
        }
        let (b, h, ll) = mode(d, &s, initial, self.opt)?;
        let (k, logdet) = inverse(&h, p)?;
        let edf = p as f64 - trace(&k, &s, p);
        let (sp, ls) = restricted(&s, &self.q, p)?;
        let (det_inv, lh) = if self.opt.criterion == Criterion::Ml {
            restricted(&h, &self.q, p)?
        } else {
            (k.clone(), logdet)
        };
        let loss = 0.5 * dot(&b, &mv(&s, &b)) - ll;
        let residual = d.saturated - ll;
        let df = if self.opt.criterion == Criterion::Reml {
            n - (p - self.q.len() - d.aliases.len()) as f64
        } else {
            n
        };
        let gaussian = matches!(d.f, Family::Gaussian);
        let scale = if !gaussian {
            1.
        } else if self.opt.criterion == Criterion::Gcv {
            -2. * ll / (n - edf)
        } else {
            2. * loss / df
        };
        let objective = if self.opt.criterion == Criterion::Gcv {
            2. * n * residual / (n - edf).powi(2)
        } else {
            0.5 * (lh - ls)
                + if gaussian {
                    0.5 * df * (1. + (std::f64::consts::TAU * scale).ln())
                } else {
                    loss - d.constant - 0.5 * (n - df) * std::f64::consts::TAU.ln()
                }
        };
        if !objective.is_finite()
            || !scale.is_finite()
            || scale <= 0.
            || !edf.is_finite()
            || edf >= n
            || k.iter().any(|v| !v.is_finite())
        {
            return Err("degenerate criterion or scale".into());
        }
        Ok(State {
            b,
            s,
            si,
            k,
            det_inv,
            sp,
            objective,
            edf,
            scale,
            residual,
            loss,
        })
    }
    // Implicit differentiation of the converged score equation, in log lambda.
    fn derivatives(&self, t: &State, second: bool) -> (V, V) {
        let d = self.data;
        let p = d.p;
        let m = t.si.len();
        let n = d.y.len() as f64;
        let gcv = self.opt.criterion == Criterion::Gcv;
        let c = n - t.edf;
        let sb = mv(&t.s, &t.b);
        let ks = mul(&t.k, &t.s, p);
        let mut db = vec![];
        let mut dh = vec![];
        let mut kh = vec![];
        let mut grad = vec![0.; m];
        let mut hess = vec![0.; m * m];
        let mut dc = vec![];
        let mut dl = vec![];
        let gauss = matches!(d.f, Family::Gaussian);
        for (i, s) in t.si.iter().enumerate() {
            let v = mv(s, &t.b);
            let mut u = mv(&t.k, &v);
            for x in &mut u {
                *x = -*x
            }
            let mut a = s.clone();
            if !gauss {
                ax(&mut a, 1., &d.eval(&t.b, &u, &[], &[]).h)
            }
            if gcv {
                let ka = mul(&t.k, &a, p);
                let ci = trace(&t.k, s, p) - trace(&ka, &ks, p);
                let ri = -dot(&sb, &u);
                grad[i] = 2. * n / (c * c) * (ri - 2. * t.residual * ci / c);
                dc.push(ci);
                dl.push(ri);
                kh.push(ka)
            } else {
                let li = 0.5 * dot(&v, &t.b);
                dl.push(li);
                grad[i] = li / t.scale + 0.5 * (trace(&t.det_inv, &a, p) - trace(&t.sp, s, p));
                kh.push(mul(&t.det_inv, &a, p))
            }
            db.push(u);
            dh.push(a)
        }
        if !second {
            return (grad, hess);
        }
        for i in 0..m {
            for j in 0..=i {
                let same = if i == j { 1. } else { 0. };
                let si = &t.si[i];
                let sj = &t.si[j];
                let mut rhs = mv(&dh[j], &db[i]);
                ax(&mut rhs, 1., &mv(si, &db[j]));
                ax(&mut rhs, same, &mv(si, &t.b));
                let mut bij = mv(&t.k, &rhs);
                for x in &mut bij {
                    *x = -*x
                }
                let mut a = vec![0.; p * p];
                ax(&mut a, same, si);
                if !gauss {
                    ax(&mut a, 1., &d.eval(&t.b, &db[i], &db[j], &bij).h)
                }
                let value = if gcv {
                    let mut cij = same * trace(&t.k, si, p)
                        - trace(&kh[i], &mul(&t.k, sj, p), p)
                        - trace(&kh[j], &mul(&t.k, si, p), p)
                        - trace(&mul(&t.k, &a, p), &ks, p);
                    cij += 2. * trace(&mul(&kh[i], &kh[j], p), &ks, p);
                    let mut r = mv(sj, &t.b);
                    ax(&mut r, 1., &mv(&t.s, &db[j]));
                    let rij = -dot(&sb, &bij) - dot(&db[i], &r);
                    2. * n / (c * c)
                        * (rij - 2. * (dl[i] * dc[j] + dl[j] * dc[i] + t.residual * cij) / c
                            + 6. * t.residual * dc[i] * dc[j] / (c * c))
                } else {
                    let mut lij = same * dl[i] + dot(&db[j], &mv(si, &t.b));
                    if gauss {
                        lij -= dl[i] * dl[j] / t.loss
                    }
                    lij / t.scale
                        + 0.5
                            * (trace(&t.det_inv, &a, p)
                                - trace(&kh[i], &kh[j], p)
                                - same * trace(&t.sp, si, p)
                                + trace(&mul(&t.sp, si, p), &mul(&t.sp, sj, p), p))
                };
                hess[i * m + j] = value;
                hess[j * m + i] = value
            }
        }
        (grad, hess)
    }
}
pub fn optimize(d: &mut Data, mut pen: Vec<V>, opt: &Options) -> Result<Model, String> {
    let p = d.p;
    let m = pen.len();
    // Work in a common orthogonal null/range decomposition. Otherwise a
    // large smoothing weight can erase likelihood curvature in the null space.
    let mut total = vec![0.; p * p];
    let mut units = Vec::with_capacity(m);
    for s in &mut pen {
        let size = s.iter().copied().map(f64::abs).fold(0., f64::max);
        if size == 0. || !size.is_finite() {
            return Err("degenerate penalty".into());
        }
        let unit = if opt.fixed_lambda.is_none() {
            d.y.len() as f64 / (p as f64 * size)
        } else {
            1.
        };
        ax(&mut total, 1. / size, s);
        units.push(unit);
        for x in s {
            *x *= unit
        }
    }
    let mut q = vec![];
    {
        let (vals, vecs) = if m > 0 {
            eigen(total, p)
        } else {
            (vec![0.; p], eye(p))
        };
        let mut indices: Vec<_> = (0..p).collect();
        if !matches!(d.f, Family::Cox) {
            let intercept = vecs[..p]
                .iter()
                .position(|&x| x == 1.)
                .ok_or("missing intercept axis")?;
            indices[..=intercept].rotate_right(1);
        }
        let null = vals.iter().filter(|&&x| x <= vals[p - 1] * 1e-12).count();
        let mut r = vec![0.; p * p];
        let mut rt = r.clone();
        for i in 0..p {
            for (j, &col) in indices.iter().enumerate() {
                r[i * p + j] = vecs[i * p + col];
                rt[j * p + i] = r[i * p + j];
            }
        }
        for s in &mut pen {
            *s = mul(&rt, &mul(s, &r, p), p);
            for i in 0..null {
                for j in 0..p {
                    s[i * p + j] = 0.;
                    s[j * p + i] = 0.
                }
            }
        }
        for i in null..p {
            let mut axis = vec![0.; p];
            axis[i] = 1.;
            q.push(axis)
        }
        d.rank_check(&rt, null)?;
        for &j in &d.aliases {
            rt[j * p..(j + 1) * p].fill(0.);
            for row in r.chunks_mut(p) {
                row[j] = 0.;
            }
        }
        if m > 0 || !d.aliases.is_empty() {
            d.rotate(r, rt);
        }
    }
    let problem = Problem {
        data: d,
        pen,
        q,
        opt,
    };
    let mut rho = vec![0.; m];
    if let Some(l) = &opt.fixed_lambda {
        if l.len() != m || l.iter().any(|&v| v <= 0. || !v.is_finite()) {
            return Err("one positive lambda required per penalty".into());
        }
        for (r, v) in rho.iter_mut().zip(l) {
            *r = v.ln()
        }
    }
    let mut b = vec![0.; p];
    let intercept = !matches!(d.f, Family::Cox);
    if intercept {
        b[0] = d.f.initial(mean(d.y))
    }
    let mut outer_iterations = 0;
    let mut t = problem.evaluate(&rho, b)?;
    if m > 0 && opt.fixed_lambda.is_none() {
        let newton = opt.optimizer == Optimizer::Newton;
        let weight = if opt.criterion == Criterion::Gcv {
            t.objective.max(f64::MIN_POSITIVE)
        } else {
            1.
        };
        let mut inv = eye(m);
        for v in &mut inv {
            *v /= weight;
        }
        let mut prev: Option<(V, V)> = None;
        for iter in 0..=opt.max_iter {
            let (mut g, h) = problem.derivatives(&t, newton);
            for (&r, x) in rho.iter().zip(&mut g) {
                if r.abs() >= 24. && r * *x < 0. {
                    *x = 0.
                }
            }
            if g.iter().all(|x| x.abs() <= opt.tolerance * weight) {
                break;
            }
            if iter == opt.max_iter {
                return Err("outer iteration limit reached".into());
            }
            if let Some((s, old)) = prev.take() {
                let mut y = g.clone();
                ax(&mut y, -1., &old);
                let sy = dot(&s, &y);
                if sy > 1e-14 * weight {
                    let v = mv(&inv, &y);
                    let c = (sy + dot(&y, &v)) / (sy * sy);
                    for i in 0..m {
                        for j in 0..m {
                            inv[i * m + j] += c * s[i] * s[j] - (v[i] * s[j] + s[i] * v[j]) / sy
                        }
                    }
                }
            }
            let mut direction = if newton { step(&h, &g)? } else { mv(&inv, &g) };
            for (v, &r) in direction.iter_mut().zip(&rho) {
                if r.abs() >= 24. && r * *v < 0. {
                    *v = 0.
                }
            }
            if dot(&direction, &g) <= 0. {
                direction = g.clone()
            }
            let mut a = 4. / direction.iter().copied().map(f64::abs).fold(4., f64::max);
            loop {
                let next: V = rho
                    .iter()
                    .zip(&direction)
                    .map(|(r, v)| (r - a * v).clamp(-24., 24.))
                    .collect();
                let mut s = next.clone();
                ax(&mut s, -1., &rho);
                if let Ok(candidate) = problem.evaluate(&next, t.b.clone()) {
                    if candidate.objective
                        <= t.objective + 1e-4 * dot(&s, &g) + 1e-13 * (weight + t.objective.abs())
                    {
                        if !newton {
                            prev = Some((s, g))
                        }
                        outer_iterations += 1;
                        rho = next;
                        t = candidate;
                        break;
                    }
                }
                a *= 0.5;
                if a < 1e-14 {
                    return Err("outer line search failed".into());
                }
            }
        }
    }
    for x in &mut t.k {
        *x *= t.scale
    }
    d.restore(&mut t.b, &mut t.k);
    Ok(Model {
        rank: p - d.aliases.len(),
        groups: d.groups(),
        outer_iterations,
        coefficients: t.b,
        covariance: t.k,
        robust_covariance: None,
        lambda: rho
            .iter()
            .zip(units)
            .map(|(x, unit)| x.exp() * unit)
            .collect(),
        edf: t.edf,
        objective: t.objective,
        scale: t.scale,
        family: d.f,
        bases: vec![],
        columns: 0,
        intercept,
    })
}

#[cfg(test)]
mod parity {
    use super::*;
    // survival::aml, maintained then nonmaintained. Source: therneau/survival data/cancer.rda.
    const TIME: [f64; 23] = [
        9., 13., 13., 18., 23., 28., 31., 34., 45., 48., 161., 5., 5., 8., 8., 12., 16., 23., 27.,
        30., 33., 43., 45.,
    ];
    fn events() -> Vec<bool> {
        (0..23).map(|i| !matches!(i, 2 | 5 | 8 | 10 | 16)).collect()
    }
    fn group() -> V {
        (0..23).map(|i| f64::from(i >= 11)).collect()
    }
    fn graph() -> Term {
        Term::Mrf {
            column: 0,
            levels: 2,
            edges: vec![(0, 1)],
        }
    }
    #[test]
    fn breslow_score_and_bands() {
        let e = events();
        let x = group();
        let m = fit(
            std::slice::from_ref(&x),
            &TIME,
            Some(&e),
            &[Term::Linear(0)],
            Family::Cox,
            &Options::default(),
        )
        .unwrap();
        let hr = m.predict(&[1.]).unwrap() / m.predict(&[0.]).unwrap();
        let mut score = 0.;
        for i in 0..TIME.len() {
            if e[i] {
                let mut risk = [0.; 2];
                for (&time, &g) in TIME.iter().zip(&x) {
                    if time >= TIME[i] {
                        risk[g as usize] += 1.
                    }
                }
                score += x[i] - hr * risk[1] / (risk[0] + hr * risk[1]);
            }
        }
        assert!(score.abs() < 1e-7);
        let band = m
            .simultaneous(&[vec![0.], vec![1.]], 0.95, 30000, 42)
            .unwrap();
        assert!((1.92..2.0).contains(&band.critical));
        for i in 0..2 {
            assert!(band.lower[i] < band.estimate[i] && band.estimate[i] < band.upper[i]);
        }
    }
    #[test]
    fn outer_derivatives_match_perturbed_fits() {
        let e = events();
        let group = group();
        let status: V = e.iter().copied().map(f64::from).collect();
        for f in [Family::Cox, Family::Gaussian, Family::Binomial] {
            let cox = f == Family::Cox;
            let x = vec![group.clone(), TIME.iter().map(|v| v.ln()).collect()];
            let term = if cox { graph() } else { Term::Cr(1, 5) };
            let bases = [Basis::fit(&term, &x).unwrap()];
            let y = if cox { &TIME[..] } else { &status };
            let p = bases[0].width() + usize::from(!cox);
            let mut s = vec![0.; p * p];
            let offset = usize::from(!cox);
            for (i, r) in bases[0].penalties()[0].chunks(p - offset).enumerate() {
                s[(i + offset) * p + offset..(i + offset + 1) * p].copy_from_slice(r);
            }
            let (ev, v) = eigen(s.clone(), p);
            for criterion in [Criterion::Reml, Criterion::Ml, Criterion::Gcv] {
                let opt = Options {
                    criterion,
                    tolerance: 1e-11,
                    chunk_size: 3,
                    ..Options::default()
                };
                let d = Data::new(&x, y, cox.then_some(&e), &bases, p, f, &opt).unwrap();
                let q = (0..p)
                    .filter(|&i| ev[i] > 1e-8)
                    .map(|i| (0..p).map(|j| v[j * p + i]).collect())
                    .collect();
                let problem = Problem {
                    data: &d,
                    pen: vec![s.clone()],
                    q,
                    opt: &opt,
                };
                let eval = |r| {
                    let t = problem.evaluate(&[r], vec![0.; p]).unwrap();
                    let (g, h) = problem.derivatives(&t, true);
                    (t.objective, g[0], h[0])
                };
                let eps = 1e-4;
                let (_, g, h) = eval(0.);
                let (a, b, _) = eval(-eps);
                let (c, d, _) = eval(eps);
                assert!(
                    (g - (c - a) / (2. * eps)).abs() < 1e-6,
                    "{criterion:?} {f:?} gradient"
                );
                assert!(
                    (h - (d - b) / (2. * eps)).abs() < 1e-6,
                    "{criterion:?} {f:?} curvature"
                );
            }
        }
    }
}
