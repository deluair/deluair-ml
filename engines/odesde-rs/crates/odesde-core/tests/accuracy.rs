use odesde_core::{linear::Linear, *};

#[test]
fn stiff_tracking() {
    for method in [Method::Bdf, Method::Radau, Method::Esdirk, Method::Ros2] {
        for linear in [Linear::Dense, Linear::Krylov] {
            let o = Options {
                method,
                linear,
                rtol: 1e-7,
                atol: 1e-10,
                ..Default::default()
            };
            let s = solve(
                &|t: f64, y: &[f64], f: &mut [f64]| f[0] = -1000. * (y[0] - t.cos()) - t.sin(),
                0.,
                4.,
                &[1.],
                o,
            )
            .unwrap();
            let roots = s.crossings(|_, y| y[0]).unwrap();
            assert_eq!(roots.len(), 1);
            assert!(
                (roots[0] - std::f64::consts::FRAC_PI_2).abs() < 1e-5,
                "{method:?} {roots:?}"
            );
            assert!(
                (s.last()[0] - 4f64.cos()).abs() < 2e-6,
                "{method:?} {:?}",
                s.last()
            );
            if method == Method::Bdf {
                assert_eq!(s.stats.max_order, 5)
            }
        }
    }
}
#[test]
fn singular_mass() {
    let m = [1., 0., 0., 0.];
    let one = |_: f64, y: &[f64], f: &mut [f64]| {
        f[0] = -y[1];
        f[1] = y[1] - y[0] * y[0]
    };
    let two = |t: f64, y: &[f64], f: &mut [f64]| {
        f[0] = y[1];
        f[1] = y[0] - t.sin()
    };
    let a = consistent(&one, 0., &[1., 0.], 1, Index::One, 1e-9).unwrap();
    let b = consistent(&two, 0., &[1., 0.], 1, Index::Two(&[0]), 1e-9).unwrap();
    assert!((b[1] - 1.).abs() < 1e-8);
    for method in [Method::Radau, Method::Bdf] {
        let o = Options {
            method,
            rtol: 1e-7,
            atol: 1e-10,
            ..Default::default()
        };
        let s = solve_mass(&one, &m, 0., 1., &a, o).unwrap();
        assert!(
            (s.last()[0] - 0.5).abs() < 2e-6,
            "{method:?} {:?}",
            s.last()
        );
        assert!((s.last()[1] - 0.25).abs() < 2e-6);
        let s = solve_mass(&two, &m, 0., 1., &b, o).unwrap();
        assert!((s.last()[0] - 1f64.sin()).abs() < 1e-9);
        assert!(
            (s.last()[1] - 1f64.cos()).abs() < 2e-5,
            "{method:?} {:?}",
            s.last()
        );
    }
}
struct Exp;
impl System for Exp {
    fn rhs(&self, _: f64, y: &[f64], f: &mut [f64]) {
        f[0] = -2. * y[0]
    }
}
impl Parametric for Exp {
    fn parameters(&self) -> usize {
        1
    }
    fn partials(&self, _: f64, y: &[f64], v: &mut [f64]) {
        v[0] = y[0]
    }
}
#[test]
fn duality() {
    let o = Options {
        rtol: 1e-9,
        atol: 1e-12,
        ..Default::default()
    };
    let s = solve(&Exp, 0., 2., &[3.], o).unwrap();
    let f = forward(&Exp, 0., 2., &[3.], &[0.], o).unwrap();
    let a = adjoint(&Exp, &s, &[1.], o).unwrap();
    let exact = (-4f64).exp();
    assert!((f.last()[1] - 6. * exact).abs() < 1e-8);
    assert!((a[1] - 6. * exact).abs() < 1e-6, "{a:?}");
    assert!((a[0] - exact).abs() < 1e-8);
}
#[test]
fn rejected_inputs_and_limits() {
    assert_eq!(
        solve(
            &Exp,
            0.,
            1.,
            &[0.],
            Options {
                first_step: 0.,
                ..Default::default()
            }
        )
        .unwrap_err(),
        Error::InvalidInput
    );
    assert_eq!(
        solve(
            &Exp,
            0.,
            1.,
            &[1.],
            Options {
                max_attempts: 1,
                ..Default::default()
            }
        )
        .unwrap_err(),
        Error::AttemptLimit
    );
}

#[test]
fn sparse_heat_eigenmode() {
    // Dirichlet finite differences: the lowest sine mode decays at a known rate.
    let n = 64usize;
    let scale = ((n + 1) * (n + 1)) as f64;
    let angle = std::f64::consts::PI / (n + 1) as f64;
    let initial: Vec<_> = (1..=n).map(|i| (angle * i as f64).sin()).collect();
    let mut rows = vec![0];
    let mut cols = vec![];
    let mut mass = vec![];
    let mut jac = vec![];
    for i in 0..n {
        for j in i.saturating_sub(1)..=(i + 1).min(n - 1) {
            cols.push(j);
            mass.push(f64::from(i == j));
            jac.push(if i == j { -2. * scale } else { scale });
        }
        rows.push(cols.len());
    }
    let rhs = |_: f64, y: &[f64], f: &mut [f64]| {
        for i in 0..n {
            f[i] = scale
                * ((if i == 0 { 0. } else { y[i - 1] }) - 2. * y[i]
                    + y.get(i + 1).copied().unwrap_or(0.));
        }
    };
    for method in [Method::Bdf, Method::Radau, Method::Esdirk, Method::Ros2] {
        let pattern = Sparse {
            offsets: &rows,
            columns: &cols,
            mass: &mass,
            jacobian: &|_, _, v| v.copy_from_slice(&jac),
        };
        let s = solve_sparse(
            &rhs,
            pattern,
            0.,
            0.01,
            &initial,
            Options {
                method,
                rtol: 1e-6,
                ..Default::default()
            },
        )
        .unwrap();
        let decay = (-0.04 * scale * (angle / 2.).sin().powi(2)).exp();
        let err = s
            .last()
            .iter()
            .zip(&initial)
            .map(|(y, x)| (y - decay * x).abs())
            .fold(0., f64::max);
        assert!(err < 2e-5, "{method:?} {err:?}");
    }
}

#[test]
fn one_step_orders() {
    for (method, order) in [(Method::Radau, 5), (Method::Ros2, 2), (Method::Esdirk, 2)] {
        let error = |h| {
            let o = Options {
                method,
                first_step: h,
                max_step: h,
                rtol: 0.01,
                atol: 1e-9,
                ..Default::default()
            };
            let s = solve(&Exp, 0., 1., &[1.], o).unwrap();
            assert_eq!(s.stats.rejected, 0);
            (s.last()[0] - (-2f64).exp()).abs()
        };
        let observed = (error(0.125) / error(0.0625)).log2();
        assert!(
            (observed - order as f64).abs() < 0.15,
            "{method:?} {observed}"
        );
    }
}
