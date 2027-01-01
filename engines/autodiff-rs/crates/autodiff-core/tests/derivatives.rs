use autodiff_core::*;
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12 * (1. + b.abs()), "{a} != {b}")
}
#[test]
fn forward_reverse_and_curvature() {
    let t = Tape::record(2, |x| {
        let (a, b) = (x[0], x[1]);
        vec![a * a * b + a / b - b]
    });
    let x = [2., 4.];
    let mut g = [0.; 2];
    assert_eq!(t.gradient(&x, &mut g, &mut t.work()), 12.5);
    assert_eq!(g, [16.25, 2.875]);
    let mut y = [Dual::<3>::constant(0.)];
    t.forward(
        &[Dual::seed(2., 0), Dual::seed(4., 2)],
        &mut y,
        &mut t.work(),
    );
    assert_eq!(y[0].tangent, [16.25, 0., 2.875]);
    let mut h = [0.; 4];
    t.hessian(&x, &mut h, &mut t.work::<Dual<3>>());
    assert_eq!(h, [8., 3.9375, 3.9375, 0.0625]);
    t.hvp(&x, &[2., -1.], &mut g, &mut t.work());
    assert_eq!(g, [12.0625, 7.8125])
}
#[test]
fn unary_second_derivatives() {
    let t = Tape::record(1, |x| {
        let a = x[0];
        vec![-a.sin() + a.cos() + a.exp() + a.ln() + a.sqrt() + a.tanh()]
    });
    let a = 0.7_f64;
    let u = a.tanh();
    let mut g = [0.];
    t.gradient(&[a], &mut g, &mut t.work());
    close(
        g[0],
        -a.cos() - a.sin() + a.exp() + 1. / a + 0.5 / a.sqrt() + 1. - u * u,
    );
    t.hvp(&[a], &[1.], &mut g, &mut t.work());
    close(
        g[0],
        a.sin() - a.cos() + a.exp() - 1. / (a * a) - 0.25 / (a * a.sqrt()) - 2. * u * (1. - u * u),
    )
}
#[test]
fn repeated_step_adjoint() {
    let t = Tape::record(3, |x| vec![x[0] * x[2] + x[1], x[0]]);
    let x = [1., 2., 0.5];
    let mut a = Dual::<3>::seed(x[0], 0);
    let mut b = Dual::seed(x[1], 1);
    let p = Dual::seed(x[2], 2);
    for k in 0..20 {
        for slots in [0, 1, 3, 8] {
            let mut d = [0.; 3];
            Checkpoints::new(&t, slots).backward(&x, k, &[2., -1.], &mut d);
            assert_eq!(d, (a + a - b).tangent)
        }
        (a, b) = (a * p + b, a)
    }
}
#[test]
fn implicit_derivatives() {
    let lu = Lu::factor(2, vec![0., 2., 1., 3.]).unwrap();
    let mut x = [4., 7.];
    lu.solve(&mut x);
    assert_eq!(x, [1., 2.]);
    let mut seed = [2., 4.];
    let mut da = [0.; 4];
    lu.adjoint(&x, &mut seed, &mut da);
    assert_eq!(seed, [-1., 2.]);
    assert_eq!(da, [1., 2., -2., -4.]);
    let t = Tape::record(3, |x| vec![x[0] * x[1] + x[2]]);
    assert_eq!(
        fixed_point_adjoint(&t, &[6., 0.5, 3.], &[1.]).unwrap(),
        [12., 2.]
    );
    assert_eq!(
        fixed_point_adjoint(&t, &[6., 1., 0.], &[1.]),
        Err(SolveError::Singular)
    )
}
#[test]
fn compressed_jacobian_and_repeated_outputs() {
    let t = Tape::record(4, |x| {
        let z = x[0] * x[2];
        vec![z, x[1] + x[3], z]
    });
    let p = Coloring::jacobian(
        3,
        4,
        &[(0, 0), (0, 2), (1, 1), (1, 3), (2, 0), (2, 2), (0, 0)],
    );
    assert_eq!(p.colors(), 2);
    let x = [2., 3., 4., 5.];
    let mut v = [0.; 6];
    p.evaluate(&t, &x, &[], &mut v, &mut t.work::<Dual<1>>());
    assert_eq!(v, [4., 2., 1., 1., 4., 2.]);
    let mut d = [0.; 4];
    t.vjp(&x, &[1., 2., 3.], &mut d, &mut t.work());
    assert_eq!(d, [16., 2., 8., 2.])
}
#[test]
fn star_recovery_all_five_vertex_graphs() {
    let edges: Vec<_> = (0..5).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
    for mask in 0..1 << edges.len() {
        let mut pattern: Vec<_> = (0..5).map(|i| (i, i)).collect();
        for (k, &e) in edges.iter().enumerate() {
            if mask & (1 << k) != 0 {
                pattern.push(e)
            }
        }
        let t = Tape::record(5, |x| {
            vec![
                x[0] * x[0],
                pattern
                    .iter()
                    .map(|&(i, j)| x[i] * x[j] * ((5 * i + j + 1) as f64))
                    .reduce(|a, b| a + b)
                    .unwrap(),
            ]
        });
        let p = Coloring::hessian(5, &pattern);
        let mut v = vec![0.; p.nnz()];
        p.evaluate(&t, &[1.; 5], &[1., 2.], &mut v, &mut t.work::<Dual<2>>());
        let mut triplets = vec![];
        p.triplets(&v, &mut triplets);
        assert_eq!(triplets.len(), pattern.len());
        for (i, j, y) in triplets {
            assert_eq!(
                y,
                (5 * i + j + 1) as f64 * if i == j { 4. } else { 2. }
                    + if i == 0 { 2. } else { 0. }
            )
        }
    }
}

#[test]
fn time_dependent_ode() {
    let t = Tape::record(3, |v| vec![v[1], -v[2] * v[0] * v[0]]);
    let plan = Coloring::jacobian(2, 2, &[(0, 1), (1, 0)]);
    let mut jac = plan.ode_callback::<2>(&t);
    let mut values = [0.; 2];
    jac(2., &[3., 4.], &mut values);
    assert_eq!(values, [1., -12.]);
    jac(3., &[1., 4.], &mut values);
    assert_eq!(values, [1., -6.]);
}

#[test]
fn wide_gradient_reuses_workspace() {
    let t = Tape::record(1024, |x| {
        vec![x.iter().map(|&a| a * a).reduce(|a, b| a + b).unwrap()]
    });
    let mut w = t.work();
    let mut g = [0.; 1024];
    for sign in [-1., 1.] {
        let x: [f64; 1024] = std::array::from_fn(|i| sign * i as f64);
        let f = t.gradient(&x, &mut g, &mut w);
        assert_eq!(f, 1023. * 1024. * 2047. / 6.);
        assert_eq!(g, x.map(|a| 2. * a))
    }
}

#[test]
fn dense_and_sparse_agree_on_rectangular_map() {
    let t = Tape::record(3, |x| vec![x[2].exp() * x[0], x[2] / x[1]]);
    let mut j = [0.; 6];
    let x = [2., 4., 0.];
    t.jacobian(&x, &mut j, &mut t.work());
    assert_eq!(j, [1., 0., 2., 0., 0., 0.25]);
    let plan = Coloring::jacobian(2, 3, &[(0, 0), (0, 2), (1, 1), (1, 2)]);
    let mut v = [0.; 4];
    plan.evaluate(&t, &x, &[], &mut v, &mut t.work::<Dual<4>>());
    assert_eq!(v, [j[0], j[2], j[4], j[5]])
}

#[test]
fn stable_likelihood_and_inactive_branches() {
    let t = Tape::record(1, |x| {
        let dead = (-x[0]).ln();
        vec![
            x[0].softplus() + dead.constant(1.),
            x[0].sigmoid(),
            (-x[0]).sqrt(),
        ]
    });
    let mut d = [0.];
    t.vjp(&[1000.], &[1., 0., 0.], &mut d, &mut t.work());
    close(d[0], 1.);
    t.weighted_hvp(&[1000.], &[1., 0., 0.], &[1.], &mut d, &mut t.work());
    close(d[0], 0.);
    let f = Tape::record(1, |x| {
        vec![x[0].softplus(), x[0].sigmoid(), x[0].ln_1p(), x[0].exp_m1()]
    });
    let mut h = [0.; 1];
    for (i, v) in [0.25, 0., -1., 1.].into_iter().enumerate() {
        let mut w = [0.; 4];
        w[i] = 1.;
        f.weighted_hvp(&[0.], &w, &[1.], &mut h, &mut f.work());
        close(h[0], v);
    }
    let mut values = [0.; 4];
    f.forward(&[1e-20], &mut values, &mut f.work());
    assert_eq!(&values[2..], &[1e-20; 2]);
    let q = Tape::record(1, |x| vec![x[0].sin() * x[0].sin()]);
    q.hvp(&[0.], &[1.], &mut h, &mut q.work());
    close(h[0], 2.);
}
#[test]
fn trace_support_and_multiple_weights() {
    let t = Tape::record(5, |x| {
        let dead = x[3] * x[4];
        let y = x[0] * x[1];
        vec![
            y,
            y / x[2],
            (x[2] + x[4]).softplus(),
            dead.constant(4.),
            x[3],
        ]
    });
    let x = [0., 1., 2., 3., 4.];
    let mut dense = [0.; 25];
    let mut forward = [0.; 25];
    t.jacobian(&x, &mut dense, &mut t.work());
    t.jacfwd(&x, &mut forward, &mut t.work::<Dual<3>>());
    assert_eq!(dense, forward);
    let plan = Coloring::for_jacobian(&t);
    let mut v = vec![0.; plan.nnz()];
    plan.evaluate(&t, &x, &[], &mut v, &mut t.work::<Dual<2>>());
    for (&(i, j), &value) in t.jacobian_pattern().iter().zip(&v) {
        close(value, dense[5 * i + j]);
    }
    assert_eq!(
        t.hessian_pattern(),
        vec![(1, 0), (2, 0), (2, 1), (2, 2), (4, 2), (4, 4)]
    );
    let h = Coloring::for_hessian(&t);
    let weights = [1., 2., 3., 4., 5.];
    let mut values = vec![0.; h.nnz()];
    h.evaluate(&t, &x, &weights, &mut values, &mut t.work::<Dual<2>>());
    let (row, col) = h.csr();
    let mut product = [0.; 5];
    let direction = [1., 2., 3., 4., 5.];
    t.weighted_hvp(&x, &weights, &direction, &mut product, &mut t.work());
    for i in 0..5 {
        close(
            product[i],
            (row[i]..row[i + 1])
                .map(|k| values[k] * direction[col[k]])
                .sum(),
        );
    }
}
#[test]
fn solve_diagnostics_and_tangent_duality() {
    let r = Tape::record(2, |v| vec![v[0] * v[0] - v[1]]);
    assert_eq!(
        root_adjoint(&r, &[2., 4.], &[1.], 1e-12, 1e-10).unwrap(),
        [0.25]
    );
    assert_eq!(
        root_adjoint(&r, &[2., 5.], &[1.], 1e-12, 1e-10),
        Err(SolveError::NotConverged)
    );
    let f = Tape::record(3, |v| vec![v[0] * (1. - 1e-13), v[2]]);
    assert_eq!(
        checked_fixed_point_adjoint(&f, &[0.; 3], &[1.; 2], 0., 1e-10),
        Err(SolveError::IllConditioned)
    );
    assert!(matches!(
        Lu::factor(1, vec![f64::NAN]),
        Err(SolveError::NonFinite)
    ));
    let lu = Lu::factor(3, vec![0., 2., 1., 1., 0., 2., 3., 4., 5.]).unwrap();
    let x = [1., -2., 3.];
    let da = [2., 0., 1., 0., 1., -1., 0., 2., 0.];
    let b = [1., 2., 3.];
    let g = [3., 4., 1.];
    let mut dx = b;
    lu.tangent(&x, &da, &mut dx);
    let mut db = g;
    let mut adj = [0.; 9];
    lu.adjoint(&x, &mut db, &mut adj);
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    close(dot(&dx, &g), dot(&adj, &da) + dot(&db, &b));
}
#[test]
fn checkpoint_cost_matches_small_dynamic_program() {
    let tape = Tape::record(2, |x| vec![x[0] + x[1]]);
    let mut cost: Vec<_> = (0..=96).map(|n| n * (n + 1) / 2).collect();
    for s in 0..=12 {
        let mut plan = Checkpoints::new(&tape, s);
        let prev = cost.clone();
        for n in 0..=96 {
            if s > 0 && n > 1 {
                cost[n] = (1..n).map(|k| k + cost[k] + prev[n - k]).min().unwrap();
            }
            let mut d = [0.; 2];
            plan.backward(&[0., 1.], n, &[1.], &mut d);
            assert_eq!(d, [1., n as f64]);
            assert_eq!(plan.evaluations(), cost[n], "steps {n}, slots {s}");
        }
    }
    let mut plan = Checkpoints::new(&tape, 9998);
    plan.backward(&[0., 1.], 10000, &[1.], &mut [0.; 2]);
    assert_eq!(plan.evaluations(), 19999);
}
