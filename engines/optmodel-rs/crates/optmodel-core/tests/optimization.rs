use optmodel_core::{decomposition::*, kernel::*, network::*, *};
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6, "{a} vs {b}")
}
#[test]
fn derivatives() {
    let x = Expr::var(0);
    let y = Expr::var(3);
    let f = (x.clone() * y.clone()).exp() + x.clone().ln() + y.clone().sin() / x;
    let j = f.eval(&[2., 0., 0., 0.]).unwrap();
    near(j.grad[&0], 0.5);
    near(j.grad[&3], 2.5);
    near(j.hess[&(0, 3)], 0.75);
    near(j.hess[&(3, 3)], 4.);
    near(j.hess[&(0, 0)], -0.25);
    assert_eq!(j.hess.len(), 3);
    assert!(f.eval(&[0.; 4]).is_err());
}
#[test]
fn linear() {
    for method in [Method::Primal, Method::Dual, Method::Interior, Method::Milp] {
        let mut p = Model::new();
        let x = p.var(0., 10., method == Method::Milp);
        let y = p.var(0., 10., false);
        p.minimize(-x.clone() * 3. - y.clone() + 4.);
        p.le(x.clone() * 2. + y, 5.);
        let s = p.solve(method).unwrap();
        if method == Method::Milp {
            near(s.objective, -3.);
            assert!(s.dual.is_empty())
        } else {
            near(s.objective, -3.5);
            near(s.dual[0], -1.5)
        }
    }
}
#[test]
fn conic() {
    let mut p = Model::new();
    let t = p.var(0., 10., false);
    let x = p.var(-10., 10., false);
    p.minimize(t.clone());
    p.soc(t, [x.clone(), 4.0.into()]);
    p.eq(x, 3.);
    near(p.solve(Method::Interior).unwrap().objective, 5.);
}
#[test]
fn quadratic() {
    let mut p = Model::new();
    let x = p.var(-5., 5., false);
    let y = p.var(-5., 5., false);
    p.minimize((x.clone() + y.clone() - 3.).square() + (x - 1.).square());
    let s = p.solve(Method::Interior).unwrap();
    near(s.x[0], 1.);
    near(s.x[1], 2.);
    near(s.objective, 0.);
}
#[test]
fn nonlinear() {
    let mut p = Model::new();
    let x = p.var(0.1, 5., false);
    let y = p.var(0.1, 5., false);
    p.minimize(x.clone().square() + y.clone().square());
    p.eq(x * y, 1.);
    let s = p.sqp(vec![1.8, 0.8], 1e-7, 100).unwrap();
    near(s.x[0], 1.);
    near(s.x[1], 1.);
}
#[test]
fn nonlinear_inequality() {
    let mut p = Model::new();
    let x = p.var(-4., 4., false);
    p.minimize(-x.clone());
    p.le(x.square(), 2.);
    near(p.sqp(vec![2.], 1e-7, 100).unwrap().x[0], 2f64.sqrt());
}
#[test]
fn statuses() {
    for method in [Method::Primal, Method::Dual, Method::Interior] {
        let mut p = Model::new();
        let x = p.var(0., f64::INFINITY, false);
        p.minimize(-x.clone());
        assert_eq!(p.solve(method).unwrap_err(), Error::Unbounded);
        p.le(x, -1.);
        assert_eq!(p.solve(method).unwrap_err(), Error::Infeasible);
    }
}
#[test]
fn flow_against_lp() {
    for seed in 0..80usize {
        let arcs: Vec<_> = (0..15)
            .map(|i| Arc {
                from: i % 5,
                to: (i * 7 + i / 5 + seed) % 5,
                capacity: ((seed * 13 + i * 3) % 8) as i64,
                cost: ((seed * 17 + i * 11) % 19) as i64 - 9,
            })
            .collect();
        let supply = [3, 1, 0, -2, -2];
        let mut p = Model::new();
        let mut rows = vec![Expr::from(0.); 5];
        let mut obj = Expr::from(0.);
        for a in &arcs {
            let x = p.var(0., a.capacity as f64, false);
            obj = obj + x.clone() * a.cost as f64;
            rows[a.from] = rows[a.from].clone() + x.clone();
            rows[a.to] = rows[a.to].clone() - x
        }
        p.minimize(obj);
        for (r, v) in rows.into_iter().zip(supply) {
            p.eq(r, v as f64)
        }
        match p.solve(Method::Dual) {
            Ok(s) => {
                let f = min_cost(&supply, &arcs).unwrap();
                near(s.objective, f.cost as f64);
                let mut balance = [0; 5];
                for (a, v) in arcs.iter().zip(f.flow) {
                    assert!((0..=a.capacity).contains(&v));
                    balance[a.from] += v;
                    balance[a.to] -= v
                }
                assert_eq!(balance, supply)
            }
            Err(Error::Infeasible) => {
                assert_eq!(min_cost(&supply, &arcs).unwrap_err(), Error::Infeasible)
            }
            e => panic!("{e:?}"),
        }
    }
}
#[test]
fn cuts() {
    let mut p = Model::new();
    let x = p.var(0., 5., true);
    let t = p.var(0., 20., false);
    p.minimize(x.clone() + t);
    let s = benders(p, 1, Method::Milp, 1e-8, 10, |s| {
        Ok(if s.x[0] < 1. {
            Cut::Feasibility(-x.clone() + 1.)
        } else {
            Cut::Optimality(-x.clone() * 2. + 7.)
        })
    })
    .unwrap();
    near(s.objective, 4.);
}
#[test]
fn columns() {
    let seed = vec![
        Column {
            cost: 3.,
            entries: vec![(0, 1.)],
        },
        Column {
            cost: 4.,
            entries: vec![(1, 1.)],
        },
    ];
    let (s, c) = dantzig_wolfe(&[2., 3.], seed, 1e-8, 5, |_| {
        Ok(Some(Column {
            cost: 5.,
            entries: vec![(0, 1.), (1, 1.)],
        }))
    })
    .unwrap();
    near(s.objective, 14.);
    assert_eq!(c.len(), 3);
}
#[test]
fn allocation() {
    let p = Allocation::new(&[2., 3., 4.], &[1.; 3], &[2.; 3]).unwrap();
    let mut out = [0.; 3];
    near(p.solve(3., &mut out).unwrap(), 2.);
    assert_eq!(out, [0., 1., 2.]);
    assert_eq!(p.solve(7., &mut out), Err(Error::Infeasible));
}
#[test]
fn rejects_indefinite_objectives() {
    let mut p = Model::new();
    let x = p.var(-1., 1., false);
    let y = p.var(-1., 1., false);
    for f in [
        -x.clone().square(),
        x.clone() * y.clone(),
        x.clone().square() + y.clone().square() + x.clone() * y.clone() * 3.,
    ] {
        p.minimize(f);
        assert_eq!(p.solve(Method::Interior).unwrap_err(), Error::Unsupported);
    }
    p.minimize((x + y).square());
    near(p.solve(Method::Interior).unwrap().objective, 0.);
}
#[test]
fn invalid_models() {
    let mut p = Model::new();
    let x = p.var(0., 1., true);
    p.minimize(x.clone());
    assert_eq!(p.solve(Method::Dual).unwrap_err(), Error::Unsupported);
    p.le(x.square(), 1.);
    assert_eq!(p.solve(Method::Milp).unwrap_err(), Error::Unsupported);
    assert_eq!(Expr::var(2).eval(&[0.]).unwrap_err(), Error::Invalid);
    assert_eq!(Expr::var(0).sqrt().eval(&[0.]).unwrap_err(), Error::Domain);
}
#[test]
fn sparse_chain_rule() {
    let x = Expr::var(0);
    let y = Expr::var(1);
    let f = ((x.clone() * y.clone() + 2.).ln() + x.clone().cos()) / (y.square() + 1.).sqrt();
    let a = [0.7, 0.4];
    let j = f.eval(&a).unwrap();
    for i in 0..2 {
        let mut u = a;
        let mut v = a;
        u[i] += 1e-5;
        v[i] -= 1e-5;
        let (l, r) = (f.eval(&u).unwrap(), f.eval(&v).unwrap());
        near(j.grad[&i], (l.value - r.value) / 2e-5);
        for k in i..2 {
            near(j.hess[&(i, k)], (l.grad[&k] - r.grad[&k]) / 2e-5)
        }
    }
}
#[test]
fn allocation_matches_general_qp() {
    let m = [1.5, 0.6, 2.3, 0.7, 1.8, 2.2, 4.];
    let w = [0.5, 2., 3., 4., 0.1, 1., 2.];
    let c = [1., 2., 3., 2., 1., 2., 1.];
    let mut x = [0.; 7];
    let p = Allocation::new(&m, &w, &c).unwrap();
    p.solve(5., &mut x).unwrap();
    let mut model = Model::new();
    let mut f = Expr::from(0.);
    let mut total = Expr::from(0.);
    for i in 0..7 {
        let y = model.var(0., c[i], false);
        total = total + y.clone();
        f = f + y.clone().square() / (2. * w[i]) - y * m[i];
    }
    model.minimize(f);
    model.eq(total, 5.);
    let s = model.solve(Method::Interior).unwrap();
    for (a, b) in x.into_iter().zip(s.x) {
        near(a, b)
    }
}
#[test]
fn network_infeasible_and_negative_cycle() {
    let a = [
        Arc {
            from: 0,
            to: 1,
            capacity: 5,
            cost: 2,
        },
        Arc {
            from: 1,
            to: 0,
            capacity: 3,
            cost: -4,
        },
    ];
    assert_eq!(min_cost(&[6, -6], &a).unwrap_err(), Error::Infeasible);
    let f = min_cost(&[0, 0], &a).unwrap();
    assert_eq!(f.cost, -6);
    assert_eq!(f.flow, [3, 3]);
}
#[test]
fn oracle_errors() {
    let seed = vec![Column {
        cost: 1.,
        entries: vec![(0, 1.)],
    }];
    assert_eq!(
        dantzig_wolfe(&[1.], seed, 1e-8, 4, |_| Ok(Some(Column {
            cost: 0.,
            entries: vec![(2, 1.)]
        })))
        .unwrap_err(),
        Error::Invalid
    );
    let mut p = Model::new();
    let t = p.var(0., 10., false);
    p.minimize(t);
    assert_eq!(
        benders(p, 0, Method::Dual, 1e-8, 1, |_| Ok(Cut::Optimality(
            1.0.into()
        )))
        .unwrap_err(),
        Error::Limit
    );
}
