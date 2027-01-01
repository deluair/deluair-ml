//! GJR variance forecast loss. Input is one contiguous series per industry.
use autodiff_core::{Dual, Scalar};
pub const PARAMETERS: [f64; 4] = [0.0005, 0.05, 0.08, 0.86];

/// Mean squared one-step forecast error and its parameter gradient per series.
pub fn evaluate(series: &[Vec<f64>], p: [f64; 4], out: &mut [Dual<4>]) {
    assert_eq!(series.len(), out.len());
    let [omega, alpha, gamma, beta] = std::array::from_fn(|i| Dual::seed(p[i], i));
    for (path, result) in series.iter().zip(out) {
        let mut h = Dual::constant(0.01);
        let mut loss = Dual::constant(0.);
        for &r in path {
            let x = 10. * r;
            let q = x * x;
            let shock = gamma.scale_add(if x < 0. { q } else { 0. }, alpha.scale_add(q, omega));
            let e = h - q;
            loss = e.square_add(loss);
            h = h.mul_add(beta, shock);
        }
        *result = loss.scale_add(1. / path.len() as f64, Dual::constant(0.));
    }
}
