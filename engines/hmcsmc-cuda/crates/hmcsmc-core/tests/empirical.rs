use hmcsmc_core::{
    empirical::{Design, Variance::*},
    regression::{Family::*, Regression},
    *,
};

fn sipp() -> Design {
    Design::read(
        "../../data/sipp1991_401k.csv",
        "net_tfa",
        &["e401", "age", "inc", "educ"],
        None,
    )
    .unwrap()
}
fn fixture(
    text: &str,
    ext: &str,
    features: &[&str],
    cluster: Option<&str>,
) -> HmcSmcResult<Design> {
    let path = std::env::temp_dir().join(format!(
        "hmcsmc-{}-{:?}.{ext}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, text).unwrap();
    let res = Design::read(path.to_str().unwrap(), "y", features, cluster);
    std::fs::remove_file(path).unwrap();
    res
}
#[test]
fn complete_cases_rank_and_formats() {
    let d = fixture(
        "y,\"x,1\",z,k\r\n1,0,0,4\r\n2,1,2,4\r\n3,NA,4,4\r\n4,2,4,4\r\nNaN,3,6,4\r\n5,4,8,4\r\n",
        "csv",
        &["x,1", "z", "k"],
        None,
    )
    .unwrap();
    assert_eq!((d.rows(), d.dropped, d.rank), (4, 2, 2));
    let (b, _) = d.ols(Hc(3)).unwrap();
    assert!((b[1] - b[2]).abs() < 1e-12 && b[3].abs() < 1e-12);
    let (_, sd, _) = Regression::new(d, Gaussian, 2.).unwrap().exact().unwrap();
    assert!((sd[3] - 2.).abs() < 1e-12);
    let json = r#"[{"y":1,"x":0,"z":1},{"y":2,"x":1,"z":2},{"y":3,"z":4},{"x":2,"y":null,"z":0}]"#;
    let wide = fixture(json, "json", &["x", "z"], None).unwrap();
    assert_eq!((wide.rows(), wide.dropped, wide.rank), (2, 2, 2));
    assert!(Regression::new(wide, Gaussian, 1.)
        .unwrap()
        .exact()
        .unwrap()
        .2
        .is_finite());
    for bad in [
        "y,x,x\n1,2,3\n2,3,4",
        "y,x\n0,Inf\n1,2",
        "y,x\n1,2\n2",
        "y,x\n2,nope\n4,5",
    ] {
        assert!(fixture(bad, "csv", &["x"], None).is_err());
    }
    assert!(sipp().logistic().is_err());
    let ff = Design::read(
        "../../data/ff49_daily_2000_2026.csv.gz",
        "Agric",
        &["Food", "Soda"],
        None,
    )
    .unwrap();
    assert_eq!((ff.rows(), ff.rank), (6748, 3));
}

#[test]
fn covariance_identities_and_bootstrap() {
    let mut rows = "y,x,g\n".to_string();
    for i in 0..40 {
        rows.push_str(&format!("{},{},{}\n", i * i % 17, i, i))
    }
    let d = fixture(&rows, "csv", &["x"], Some("g")).unwrap();
    for (a, b, scale) in [
        (Hc(0), Hac(0), 1.),
        (Hc(1), Cluster(1), 1.),
        (Hc(2), Cluster(2), 1.),
        (Hc(3), Cluster(3), (39.0_f64 / 40.).sqrt()),
    ] {
        for (s, t) in d.ols(a).unwrap().1.iter().zip(d.ols(b).unwrap().1) {
            assert!((s * scale - t).abs() < 1e-12)
        }
    }
    assert_eq!(
        d.ols(Bootstrap(50, 7)).unwrap(),
        d.ols(Bootstrap(50, 7)).unwrap()
    );
    assert!(d.ols(Hac(40)).is_err());
    assert!(d.ols(Hac(3)).unwrap().1[1] > 0.);
    let singular = fixture(
        "y,x,g\n1,1,a\n2,1,a\n3,2,b\n4,2,b",
        "csv",
        &["x"],
        Some("g"),
    )
    .unwrap();
    assert!(singular.ols(Cluster(2)).is_err());
}

#[test]
fn qr_evidence_and_derivatives() {
    let small = fixture("y,x\n1,-1\n-1,1", "csv", &["x"], None).unwrap();
    let model = Regression::new(small, Gaussian, 1.).unwrap();
    // X X' = 2 I, y ~ N(0,3 I)
    let (b, sd, z) = model.exact().unwrap();
    assert!((model.exact_loo().unwrap().iter().sum::<f64>() - z).abs() < 1e-12);
    assert!((z + (6. * std::f64::consts::PI).ln() + 1. / 3.).abs() < 1e-12);
    assert!((b[1] + 2. / 3.).abs() < 1e-12 && (sd[0].powi(2) - 1. / 3.).abs() < 1e-12);
    let d = sipp();
    assert_eq!((d.rows(), d.rank), (9915, 5));
    let q = [0.1, -0.4, 0.2, 0.5, 0.01];
    let mut t = Tape::default();
    for family in [Gaussian, Student] {
        let m = Regression::new(d.clone(), family, 60000.).unwrap();
        let mut direct = [0.; 5];
        let (target, _, ll) = m.log_tempered_grad(&mut t, &q, 0.3, &mut direct).unwrap();
        let mut ad = [0.; 5];
        let taped = eval_tape_fn(&mut t, &q, &mut ad, |t, v| {
            let lp = m.log_prior_tape(t, v)?;
            let l = m.log_lik_tape(t, v)?;
            let l = t.mul_const(l, 0.3);
            Ok(t.add(lp, l))
        })
        .unwrap();
        assert!((target - taped).abs() < 1e-8);
        for (x, y) in ad.iter().zip(direct) {
            assert!((x - y).abs() < 1e-8)
        }
        let mut obs = vec![0.; d.rows()];
        m.log_lik_pointwise(&q, &mut obs).unwrap();
        assert!((ll - obs.iter().sum::<f64>()).abs() < 1e-8);
        let mut block = [0.; 5];
        m.log_lik_block(&q, 12, &mut block).unwrap();
        assert_eq!(&block, &obs[12..17]);
    }
}

#[test]
fn trajectories_match_scalar_and_reverse() {
    let m = Regression::new(sipp(), Student, 60000.).unwrap();
    let start = [0.1, -0.4, 0.2, 0.5, 0.01, 0.2, -0.7, 0.1, 0.3, -0.2];
    let mut states = [start; 13];
    let eps = 0.002;
    m.trajectories(&mut states, eps, 4, 3).unwrap();
    let mut expected = start;
    let (q, p) = expected.split_at_mut(5);
    let mut g = [0.; 5];
    for i in 0..=4 {
        m.log_prob_grad(&mut Tape::default(), q, &mut g).unwrap();
        for j in 0..5 {
            p[j] += eps * g[j] * if i == 0 || i == 4 { 0.5 } else { 1. };
            if i < 4 {
                q[j] += eps * p[j]
            }
        }
    }
    for row in states {
        for (x, y) in row.iter().zip(expected) {
            assert!((x - y).abs() < 1e-10)
        }
    }
    m.trajectories(&mut states, -eps, 4, 1).unwrap();
    for row in states {
        for (x, y) in row.iter().zip(start) {
            assert!((x - y).abs() < 1e-10)
        }
    }
}

#[test]
fn adaptive_smc_respects_threshold_and_seed() {
    let m = ConjugateNormalModel::default_instance();
    let mut cfg = SmcConfig {
        n_particles: 1024,
        threads: 1,
        resample_threshold: 0.,
        ess_target_ratio: 0.8,
        ..Default::default()
    };
    let a = run_smc(&m, &cfg).unwrap();
    cfg.threads = 4;
    let b = run_smc(&m, &cfg).unwrap();
    assert_eq!(a.weights, b.weights);
    assert_eq!(a.particles, b.particles);
    assert!((a.weights.iter().sum::<f64>() - 1.).abs() < 1e-12);
    for pair in a.stages.windows(2) {
        assert!(pair[1].phi > pair[0].phi && !pair[1].resampled);
        if pair[1].phi < 1. {
            assert!((pair[1].ess / pair[0].ess - 0.8).abs() < 1e-6)
        }
    }
    cfg.n_leapfrog = 0;
    assert!(run_smc(&m, &cfg).is_err());
    assert!(run_pathfinder(
        &m,
        &PathfinderConfig {
            history_size: 0,
            ..Default::default()
        }
    )
    .is_err());
    assert!(summarize_parameter("stuck", &[&[1.; 16]]).is_err());
    assert!(summarize_parameter("nonfinite", &[&[f64::NAN; 16]]).is_err());
}

#[test]
fn logistic_tails_and_model_guards() {
    let m = BayesianLogisticModel::new(vec![1., -1.], vec![1., 0.], 2, 1, 5., 2.5).unwrap();
    let mut t = Tape::default();
    let mut g = [0.; 2];
    let (_, _, ll) = m
        .log_tempered_grad(&mut t, &[0., 50.], 0.1, &mut g)
        .unwrap();
    assert!(ll < 0. && (ll / (-2. * (-50.0_f64).exp()) - 1.).abs() < 1e-14);
    let mut obs = [0.; 2];
    m.log_lik_pointwise(&[0., 50.], &mut obs).unwrap();
    assert_eq!(obs.iter().sum::<f64>(), ll);
    assert!(
        GraphModel::from_json_str(r#"{"parameters":[{"prior":{"dist":"gamma","alpha":-1}}]}"#)
            .is_err()
    );
    let bad = GraphModel::from_json_str(
        r#"{"parameters":[{"constraint":"positive","prior":{"dist":"normal"}}]}"#,
    )
    .unwrap();
    assert!(run_smc(&bad, &SmcConfig::default()).is_err());
}
