//! Independent, untimed check of the forward kernel via reverse and mixed mode.
use autodiff_cli::{Result, Table, variance::PARAMETERS};
use autodiff_core::{Coloring, Dual, Tape};
use serde_json::json;
const DIRECTION: [f64; 4] = [0.001, 0.1, -0.1, 0.05];
fn audit(path: &[f64]) -> [f64; 9] {
    let t = Tape::record(4, |p| {
        let mut h = p[0].constant(0.01);
        let mut sum = p[0].constant(0.);
        for &r in path {
            let q = (10. * r).powi(2);
            let e = h - q;
            sum = sum + e * e;
            h = p[0] + (p[1] + if r < 0. { p[2] } else { p[0].constant(0.) }) * q + p[3] * h;
        }
        vec![sum / path.len() as f64]
    });
    let mut result = [0.; 9];
    result[0] = t.gradient(&PARAMETERS, &mut result[1..5], &mut t.work());
    t.hvp(&PARAMETERS, &DIRECTION, &mut result[5..], &mut t.work());
    result
}
// Log variance path with Gaussian observations and a first-difference penalty.
fn sparse(path: &[f64]) -> serde_json::Value {
    let n = path.len();
    let x: Vec<_> = path
        .iter()
        .map(|r| (0.01 + (10. * r).powi(2)).ln())
        .collect();
    let tape = Tape::record(n, |z| {
        path.iter()
            .enumerate()
            .map(|(i, &r)| {
                let term = z[i] + (10. * r).powi(2) * (-z[i]).exp();
                if i == 0 {
                    0.5 * term
                } else {
                    let d = z[i] - z[i - 1];
                    0.5 * (term + d * d)
                }
            })
            .collect()
    });
    let mut work = tape.work::<Dual<4>>();
    let mut recover = |plan: Coloring, weights: &[f64]| {
        let mut values = vec![0.; plan.nnz()];
        plan.evaluate(&tape, &x, weights, &mut values, &mut work);
        let (rows, cols) = plan.csr();
        json!({"colors":plan.colors(),"rows":rows,"cols":cols,"values":values})
    };
    let jac = recover(Coloring::for_jacobian(&tape), &[]);
    let hess = recover(Coloring::for_hessian(&tape), &vec![1.; n]);
    json!({"jacobian":jac,"hessian":hess})
}
fn main() -> Result<()> {
    let t = Table::read(&std::env::args().nth(1).ok_or("usage: audit FILE")?, &[])?;
    let mut out = vec![[0.; 9]; t.columns.len()];
    let block = out.len().div_ceil(4);
    std::thread::scope(|scope| {
        for (series, values) in t.columns.chunks(block).zip(out.chunks_mut(block)) {
            scope.spawn(move || {
                for (path, row) in series.iter().zip(values) {
                    *row = audit(path);
                }
            });
        }
    });
    let series = std::env::args()
        .nth(2)
        .ok_or("expected series for sparse audit")?;
    let index = t
        .names
        .iter()
        .position(|name| name == &series)
        .ok_or("missing audit series")?;
    println!(
        "{}",
        json!({"direction":DIRECTION,"values":out, "sparse":sparse(&t.columns[index])})
    );
    Ok(())
}
