use sparsesolve_core::*;

#[test]
fn strided_ldl_matches_general_cholesky_including_tails() {
    for s in [1, 3, 15, 16, 17, 32, 49, 121] {
        let n = 121;
        let d: Vec<_> = (0..n).map(|i| 3. + (i as f64).cos()).collect();
        let e: Vec<_> = (0..n - s)
            .map(|i| if i % 7 == 0 { 0. } else { -0.75 })
            .collect();
        let mut entries: Vec<_> = d.iter().enumerate().map(|(i, &v)| (i, i, v)).collect();
        for (j, &v) in e.iter().enumerate() {
            entries.extend([(j + s, j, v), (j, j + s, v)]);
        }
        let a = Csc::from_triplets(n, entries).unwrap();
        let b: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
        let mut reference = b.clone();
        a.analyze(Ordering::Amd)
            .symbolic(&a)
            .unwrap()
            .factor(&a)
            .unwrap()
            .solve_in_place(&mut reference)
            .unwrap();
        let mut x = vec![0.; n];
        let mut y = x.clone();
        ChainLdl::from_csc(&a, s)
            .unwrap()
            .solve_into(&b, &mut x)
            .unwrap();
        ChainLdl::factor_solve(&d, &e, &b, &mut y, &mut vec![0.; n]).unwrap();
        for ((u, v), w) in x.into_iter().zip(y).zip(reference) {
            assert!((u - w).abs() < 1e-14 && (v - w).abs() < 1e-14);
        }
    }
}

#[test]
fn invalid_chain_inputs() {
    assert!(matches!(
        ChainLdl::factor(vec![1., 1.], vec![2.]),
        Err(Error::NotPositiveDefinite(1))
    ));
    assert!(matches!(
        ChainLdl::factor(vec![f64::NAN], vec![]),
        Err(Error::NonFinite)
    ));
    let solve =
        |d: &[f64], e: &[f64]| ChainLdl::factor_solve(d, e, &[1.; 2], &mut [0.; 2], &mut [0.; 2]);
    assert_eq!(solve(&[1., 1.], &[1.]), Err(Error::NotPositiveDefinite(1)));
    assert_eq!(solve(&[1., 1.], &[f64::INFINITY]), Err(Error::NonFinite));
    assert_eq!(solve(&[1.], &[]), Err(Error::Dimension));
    let a = Csc::from_triplets(3, vec![(0, 2, 1.), (2, 0, 1.)]).unwrap();
    assert!(matches!(
        ChainLdl::from_csc(&a, 1),
        Err(Error::InvalidInput)
    ));
}

#[test]
fn transpose_and_multiple_rhs_with_remote_pivots() {
    let n = 43;
    let mut cols = Vec::new();
    let mut b = vec![0.; n];
    let mut bt = vec![0.; n];
    for (i, rhs) in b.iter_mut().enumerate() {
        for (j, v) in [((i + 3) % n, 4.), ((i + 8) % n, -1.), (i, 0.5)] {
            cols.push((i, j, v));
            *rhs += v * (j + 1) as f64;
            bt[j] += v * (i + 1) as f64;
        }
    }
    let a = Csc::from_triplets(n, cols).unwrap();
    for order in [
        Ordering::Natural,
        Ordering::Colamd,
        Ordering::NestedDissection,
    ] {
        for method in [LuMethod::GilbertPeierls, LuMethod::Multifrontal] {
            let f = a.analyze(order).lu(&a, method).unwrap();
            let mut t = bt.clone();
            f.solve_transpose_in_place(&mut t).unwrap();
            let mut many = b.repeat(5);
            f.solve_many(&mut many, 3).unwrap();
            let mut rows: Vec<_> = b.iter().map(|&v| [v, -v, 2. * v]).collect();
            f.solve_interleaved(&mut rows).unwrap();
            for (i, v) in t.iter().enumerate() {
                let target = (i + 1) as f64;
                assert!((v - target).abs() < 1e-12);
                for k in 0..5 {
                    assert!((many[k * n + i] - target).abs() < 1e-12)
                }
                for (x, scale) in rows[i].iter().zip([1., -1., 2.]) {
                    assert!((x - scale * target).abs() < 1e-12)
                }
            }
            assert!(f.solve_many(&mut many, 0).is_err());
            let err = a
                .residual(&many[..n], &b, &mut vec![0.; n], &mut vec![0.; n])
                .unwrap();
            assert!(err.normwise < 1e-14 && err.componentwise < 1e-14);
        }
    }
}

#[test]
fn conditioning_and_backward_error() {
    let a = Csc::from_triplets(2, vec![(0, 0, 1e-9), (1, 1, 2.)]).unwrap();
    let f = a
        .analyze(Ordering::Natural)
        .lu(&a, LuMethod::GilbertPeierls)
        .unwrap();
    assert!((f.rcond_one(&a).unwrap() - 5e-10).abs() < 1e-22);
    let mut r = [0.; 2];
    let err = a
        .residual(&[1., 0.], &[0.; 2], &mut r, &mut [0.; 2])
        .unwrap();
    assert_eq!(r, [-1e-9, 0.]);
    assert_eq!(err.normwise, 5e-10);
    assert_eq!(err.componentwise, 1.);
    assert!(a
        .residual(&[f64::NAN, 0.], &[0.; 2], &mut r, &mut [0.; 2])
        .is_err());
}

#[test]
fn dense_supernode_crosses_tile_boundaries() {
    let n = 57;
    let mut b = vec![0.; n];
    let mut entries = Vec::new();
    for (i, v) in b.iter_mut().enumerate() {
        for j in 0..n {
            let a = if i == j { 100. } else { ((i + j) as f64).sin() };
            entries.push((i, j, a));
            *v += a * (j + 1) as f64;
        }
    }
    let a = Csc::from_triplets(n, entries).unwrap();
    let plan = a.analyze(Ordering::Natural).symbolic(&a).unwrap();
    assert_eq!(plan.supernodes().count(), 1);
    let mix = plan.mixed(&a).unwrap().solve(&b, 1e-14, 10).unwrap();
    assert!(mix.converged);
    plan.factor(&a).unwrap().solve_in_place(&mut b).unwrap();
    for (j, (&u, &v)) in b.iter().zip(&mix.x).enumerate() {
        assert!((u - v).abs() < 1e-10 && (u - (j + 1) as f64).abs() < 1e-10);
    }
}

#[test]
fn mixed_handles_extreme_units() {
    for v in [1e-200, 1e200] {
        let a = Csc::from_triplets(2, vec![(0, 0, v), (1, 1, 2. * v)]).unwrap();
        let mixed = a
            .analyze(Ordering::Natural)
            .symbolic(&a)
            .unwrap()
            .mixed(&a)
            .unwrap();
        let result = mixed.solve(&[v, -4. * v], 1e-14, 8).unwrap();
        assert!(result.converged);
        assert!((result.x[0] - 1.).abs() < 1e-12 && (result.x[1] + 2.).abs() < 1e-12);
        assert!(mixed.solve(&[0.; 2], 0., 0).unwrap().converged);
    }
}

#[test]
fn block_lu_checks_edges_and_handles_short_tail() {
    let a = Csc::from_triplets(
        5,
        vec![(0, 1, 2.), (1, 0, 1.), (2, 2, 3.), (3, 3, 4.), (4, 4, 5.)],
    )
    .unwrap();
    let factor = |size| BlockLu::factor(&a, size, Ordering::Colamd, LuMethod::GilbertPeierls);
    assert!(matches!(factor(1), Err(Error::PatternMismatch)));
    let f = factor(2).unwrap();
    for threads in [1, 2, 3, 8] {
        let mut x = [[0.; 2]; 5];
        f.solve_into(
            &[[2., 4.], [1., 2.], [3., 6.], [4., 8.], [5., 10.]],
            &mut x,
            threads,
        )
        .unwrap();
        assert_eq!(x, [[1., 2.]; 5]);
    }
}
