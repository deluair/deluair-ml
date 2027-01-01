use conicopt_core::*;
const INF: f64 = f64::INFINITY;
fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-6, "{x} != {y}")
}
fn lp() -> Qp {
    Qp {
        p: Csc::zeros((2, 2)),
        q: vec![-3., -2.],
        a: Csc::from(&[[1., 1.], [1., 0.], [0., 1.]]),
        lower: vec![-INF, 0., 0.],
        upper: vec![4., 2., 3.],
    }
}
#[test]
fn crossover_basis_and_prices() {
    let mut h = LinearModel::from_qp(&lp()).unwrap();
    let s = h.crossover().unwrap();
    near(s.objective, -10.);
    near(s.shadow_price[0], -2.);
    let r = h.ranges().unwrap();
    near(r.row_up[0], 5.);
    near(r.row_down[0], 2.);
    h.update_row(0, -INF, 4.5).unwrap();
    near(h.simplex(None).unwrap().objective, -11.);
    let mut shifted = lp();
    shifted.upper[0] = 4.5;
    let mut next = LinearModel::from_qp(&shifted).unwrap();
    near(next.simplex(Some(&s.basis)).unwrap().objective, -11.);
}
#[test]
fn mixed_rows_and_warm_qp() {
    let mut m = lp();
    m.p = Csc::identity(2);
    m.lower[0] = 4.;
    near(m.ipm().unwrap().obj_val, -6.);
    let mut solver = Admm::new(m).unwrap();
    solver.warm_start(&[2., 2.], &[0.; 3]).unwrap();
    if let Outcome::Optimal { objective, .. } = solver.solve() {
        near(objective, -6.)
    } else {
        panic!()
    }
    solver.update_cost(&[0., 0.]).unwrap();
    if let Outcome::Optimal { objective, .. } = solver.solve() {
        near(objective, 4.)
    } else {
        panic!()
    }
}
#[test]
fn cones() {
    for (a, b, cone, expected) in [
        (
            [[-1.], [0.], [0.]],
            [0., 3., 4.],
            Cone::SecondOrderConeT(3),
            5.,
        ),
        (
            [[0.], [0.], [-1.]],
            [1., 1., 0.],
            Cone::ExponentialConeT(),
            std::f64::consts::E,
        ),
    ] {
        let s = conic(&Csc::zeros((1, 1)), &[1.], &Csc::from(&a), &b, &[cone]).unwrap();
        assert_eq!(s.status, SolverStatus::Solved);
        near(s.x[0], expected);
    }
}
#[test]
fn exact_rays() {
    let mut m = Qp {
        p: Csc::zeros((1, 1)),
        q: vec![-1.],
        a: Csc::from(&[[3.], [2.]]),
        lower: vec![3., -INF],
        upper: vec![INF, 0.],
    };
    let r = Admm::new(m.clone()).unwrap().solve();
    if let Outcome::PrimalInfeasible(y) = r {
        assert_eq!(
            &y[0] * Rational::from_integer(3.into()) + &y[1] * Rational::from_integer(2.into()),
            Rational::default()
        );
        assert!(y[0] < Rational::default())
    } else {
        panic!("{r:?}")
    }
    m.upper[1] = INF;
    let r = Admm::new(m).unwrap().solve();
    if let Outcome::DualInfeasible(d) = r {
        assert!(d[0] > Rational::default())
    } else {
        panic!("{r:?}")
    }
}
#[test]
fn file_formats() {
    for ext in ["lp", "mps"] {
        let file = std::env::temp_dir().join(format!("conicopt-{}.{ext}", std::process::id()));
        let path = file.to_str().unwrap();
        let mut m = lp();
        m.p = Csc::from(&[[2., 1.], [0., 2.]]);
        LinearModel::from_qp(&m).unwrap().write(path).unwrap();
        let back = LinearModel::read(path).unwrap().export().unwrap();
        std::fs::remove_file(path).unwrap();
        near(back.qp.ipm().unwrap().obj_val, -7. / 3.);
        assert_eq!(back.qp.p.nzval, m.p.nzval);
    }
}
#[test]
fn reject_invalid() {
    let mut m = lp();
    m.a.colptr[1] = usize::MAX;
    assert!(m.ipm().is_err());
    assert!(Admm::new(m).is_err());
    assert!(conic(
        &Csc::zeros((1, 1)),
        &[1.],
        &Csc::identity(1),
        &[0.],
        &[Cone::ExponentialConeT()]
    )
    .is_err());
}

#[test]
fn box_blocks_and_tail_match_scalar() {
    let n = 271;
    let inv: Vec<_> = (0..n).map(|i| 1. / (2. + (i % 5) as f64)).collect();
    let c: Vec<_> = (0..n).map(|i| i as f64 / 13. - 10.).collect();
    let lo = vec![-0.7; n];
    let hi = vec![0.4; n];
    for steps in [0, 1, 2, 9, 12] {
        let mut z = vec![0.2; n];
        let mut y = vec![-0.1; n];
        box_iterations(&inv, &c, &lo, &hi, &mut z, &mut y, steps);
        for i in 0..n {
            let (mut x, mut d) = (0.2, -0.1);
            for _ in 0..steps {
                let w = (x - d + c[i]) * inv[i] + d;
                x = w.clamp(lo[i], hi[i]);
                d = w - x;
            }
            assert_eq!((z[i], y[i]), (x, d));
        }
    }
}

#[test]
fn no_false_exact_certificate() {
    let mut m = lp();
    m.lower[0] = 6.;
    m.upper[0] = 6.;
    assert_eq!(m.ipm().unwrap().status, SolverStatus::PrimalInfeasible);
    assert!(matches!(
        Admm::new(m).unwrap().solve(),
        Outcome::PrimalInfeasible(_)
    ));
    let mut m = lp();
    m.lower[0] = 5.;
    m.upper[0] = 5.;
    assert!(matches!(
        Admm::new(m).unwrap().solve(),
        Outcome::Optimal { .. }
    ));
}
