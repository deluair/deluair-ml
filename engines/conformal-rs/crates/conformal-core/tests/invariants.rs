use conformal_core::*;

fn series() -> Vec<f64> {
    include_str!("../../../benchmarks/realgdp.txt")
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}

#[test]
fn rolling_ranks_match_recomputation_with_ties() {
    let series = series();
    let x: Vec<_> = series.windows(2).map(|w| (w[0] - w[1]).round()).collect();
    for n in [1, 2, 31, 100] {
        let mut window = Window::new(&x[..n]).unwrap();
        for i in n..x.len() {
            for a in [0.001, 0.125, 0.5, 0.99] {
                assert_eq!(window.quantile(a), quantile(&mut x[i - n..i].to_vec(), a));
            }
            window.push(x[i]).unwrap();
        }
    }
}

#[test]
fn uniform_weights_reproduce_test_atom() {
    let x = series();
    let w = Weight::exact(1.);
    let model = Weighted::new(&x, &vec![w; x.len()]).unwrap();
    for a in [0.001, 0.125, 0.25, 0.5, 0.75] {
        assert_eq!(model.quantile(w, a), quantile(&mut x.clone(), a));
    }
}

#[test]
fn signed_scores_can_yield_empty_sets() {
    let x = series();
    let wide = Band {
        lower: x[0],
        upper: x[x.len() - 1],
    };
    let narrow = Band {
        lower: x[1],
        upper: x[1],
    };
    let interval = cqr(&x[1..64], &[wide; 63], narrow, 0.25).unwrap();
    assert!(interval.is_empty());
    assert!(!interval.contains(x[1]));
}

#[test]
fn observed_ite_uses_the_correct_sign_and_sensitivity_is_nested() {
    let x = series();
    let bands: Vec<_> = x[..63]
        .iter()
        .map(|&p| Band { lower: p, upper: p })
        .collect();
    let mut previous = Interval::EMPTY;
    for gamma in [1., 2., 4., 8.] {
        let model =
            Counterfactual::fit(&x[1..64], &bands, &[0.5; 63], gamma, Target::OppositeArm).unwrap();
        let t = model
            .observed_ite(x[64], true, bands[62], 0.5, 0.25)
            .unwrap();
        let c = model
            .observed_ite(x[64], false, bands[62], 0.5, 0.25)
            .unwrap();
        assert_eq!((t.lower, t.upper), (-c.upper, -c.lower));
        assert!(t.lower <= previous.lower && t.upper >= previous.upper);
        previous = t;
    }
    assert_eq!(previous, Interval::FULL);
}

#[test]
fn adaptive_extremes_recover_without_clipping() {
    let x = series();
    let mut a = Aci::new(&x[..31], 0.5, 2.).unwrap();
    a.observe(x[31], true).unwrap();
    assert_eq!(a.correction(), f64::INFINITY);
    a.observe(x[32], false).unwrap();
    a.observe(x[33], false).unwrap();
    assert_eq!(a.correction(), f64::NEG_INFINITY);
    a.observe(x[34], true).unwrap();
    assert_eq!(a.level(), 0.5);
}
