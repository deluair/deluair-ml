mod fit;
use nlpopt_core::{minimize, Method, Options, Problem, Sparse, Status};

struct Rosenbrock {
    disk: bool,
}
impl Problem for Rosenbrock {
    fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let d = x[1] - x[0] * x[0];
        g[0] = 2. * (x[0] - 1.) - 400. * x[0] * d;
        g[1] = 200. * d;
        (1. - x[0]).powi(2) + 100. * d * d
    }
    fn dimensions(&self) -> (usize, usize) {
        (0, self.disk as usize)
    }
    fn constraints(&self, x: &[f64], c: &mut [f64], j: &mut Sparse) {
        if self.disk {
            c[0] = 1. - x[0] * x[0] - x[1] * x[1];
            j.extend([(0, 0, -2. * x[0]), (0, 1, -2. * x[1])]);
        }
    }
    fn hessian(&self, x: &[f64], l: &[f64], h: &mut Sparse) -> bool {
        let shift = 2. * l.first().copied().unwrap_or(0.);
        h.extend([
            (0, 0, 1200. * x[0] * x[0] - 400. * x[1] + 2. - shift),
            (1, 0, -400. * x[0]),
            (1, 1, 200. - shift),
        ]);
        true
    }
}
fn usage() -> ! {
    eprintln!("usage: nlpopt variance FILE RETURN DATE\n       nlpopt fit METHOD FILE TARGET X1,X2,... [SE]\n       nlpopt <ip|slsqp|lbfgsb|trust> [x0 y0]\nRosenbrock with unit disk (ip/slsqp), x <= 0.8 (lbfgsb), or unconstrained (trust)");
    std::process::exit(2)
}
fn report(result: Result<serde_json::Value, Box<dyn std::error::Error>>) {
    match result {
        Ok(value) => println!("{value}"),
        Err(e) => {
            eprintln!("nlpopt: {e}");
            std::process::exit(1);
        }
    }
}
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [command, path, series, date] = args.as_slice() {
        if command == "variance" {
            report(fit::variance(path, series, date));
            return;
        }
    }
    let fit = args.first().is_some_and(|v| v == "fit");
    let method = match args.get(usize::from(fit)).map(String::as_str) {
        Some("ip") => Method::InteriorPoint,
        Some("lbfgsb") => Method::Lbfgsb,
        Some("slsqp") => Method::Slsqp,
        Some("trust") => Method::TrustRegion,
        _ => usage(),
    };
    if fit {
        if !(5..=6).contains(&args.len()) {
            usage();
        }
        report(fit::run(&args[2..], method));
        return;
    }
    let start = match args.len() {
        1 => vec![0., 0.],
        3 => args[1..]
            .iter()
            .map(|s| s.parse::<f64>().unwrap_or_else(|_| usage()))
            .collect(),
        _ => usage(),
    };
    let mut upper = [f64::INFINITY; 2];
    if method == Method::Lbfgsb {
        upper[0] = 0.8;
    }
    let p = Rosenbrock {
        disk: matches!(method, Method::Slsqp | Method::InteriorPoint),
    };
    let s = minimize(
        &p,
        method,
        start,
        &[f64::NEG_INFINITY; 2],
        &upper,
        Options {
            tol: 1e-11,
            ..Options::default()
        },
    );
    println!(
        "{:?} {} {} {} {} {}",
        s.status, s.iterations, s.value, s.residual, s.x[0], s.x[1]
    );
    if s.status != Status::Converged {
        std::process::exit(1)
    }
}
