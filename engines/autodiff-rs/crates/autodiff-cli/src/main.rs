use autodiff_core::{Dual, Tape};
fn main() {
    let args: Result<Vec<f64>, _> = std::env::args().skip(1).map(|a| a.parse()).collect();
    let Ok(x) = args else { usage() };
    if x.len() < 2 || x.iter().any(|v| !v.is_finite()) {
        usage()
    }
    let t = Tape::record(x.len(), |v| {
        let f = v
            .windows(2)
            .map(|p| {
                let a = 1. - p[0];
                let b = p[1] - p[0] * p[0];
                a * a + 100. * b * b
            })
            .reduce(|a, b| a + b)
            .unwrap();
        vec![f]
    });
    let mut g = vec![0.; x.len()];
    let f = t.gradient(&x, &mut g, &mut t.work());
    let mut hv = vec![0.; x.len()];
    t.hvp(&x, &vec![1.; x.len()], &mut hv, &mut t.work::<Dual<1>>());
    println!("Rosenbrock = {f}\ngradient = {g:?}\nH times ones = {hv:?}")
}
fn usage() -> ! {
    eprintln!("usage: autodiff X0 X1 [X2 ...]");
    std::process::exit(2)
}
