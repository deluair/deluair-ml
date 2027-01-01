use fmincon_core::*;
use std::io::{self, Read};

fn fit(nonnegative: bool) -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(2).collect();
    if args.len() < 3 {
        return Err("usage: fmincon-cli fit|nnls FILE RESPONSE PREDICTOR...".into());
    }
    let n = args.len() - 2;
    let mut design = Vec::new();
    let mut target = Vec::new();
    let mut skipped = 0;
    fmincon_cli::read_rows(&args[0], &args[1..], |row| {
        if row.iter().any(Option::is_none) {
            skipped += 1;
            return;
        }
        target.push(row[0].unwrap());
        design.extend(row[1..].iter().flatten().copied());
    })
    .map_err(|e| e.to_string())?;
    if target.is_empty() {
        return Err("no complete observations".into());
    }
    let lower = if nonnegative { 0. } else { f64::NEG_INFINITY };
    let sol = lsqlin(
        &design,
        &target,
        Linear {
            a: &[],
            b: &[],
            eq: 0,
        },
        Bounds {
            lower: &vec![lower; n],
            upper: &vec![f64::INFINITY; n],
        },
        &vec![0.; n],
        QpMethod::ActiveSet,
        Options::default(),
    );
    if sol.status != Status::Converged {
        return Err(format!("{:?} (optimality {})", sol.status, sol.optimality));
    }
    println!(
        "{}",
        serde_json::json!({"x":sol.x,"predictors":args[2..],"observations":target.len(),
        "skipped":skipped,"half_sse":sol.value,"optimality":sol.optimality,"iterations":sol.iterations})
    );
    Ok(())
}

fn run() -> Result<(), String> {
    let arg = std::env::args().nth(1);
    let method = match arg.as_deref() {
        Some("fit") => return fit(false),
        Some("nnls") => return fit(true),
        Some("active") => QpMethod::ActiveSet,
        Some("ip") => QpMethod::InteriorPoint,
        _ => return Err("usage: fmincon-cli fit|nnls FILE RESPONSE PREDICTOR...\n       fmincon-cli active|ip < qp.txt\nstdin: n m eq H g A b lower upper x0 (row-major)".into()),
    };
    let mut s = String::new();
    io::stdin()
        .read_to_string(&mut s)
        .map_err(|e| e.to_string())?;
    let mut it = s.split_whitespace();
    let mut size = || {
        it.next()
            .and_then(|t| t.parse::<usize>().ok())
            .ok_or("invalid dimension")
    };
    let (n, m, eq) = (size()?, size()?, size()?);
    let mut take = |len: usize| -> Result<Vec<f64>, String> {
        if len > s.len() {
            return Err("invalid length".into());
        }
        (0..len)
            .map(|_| {
                it.next()
                    .and_then(|t| t.parse().ok())
                    .ok_or_else(|| "invalid or missing coefficient".into())
            })
            .collect()
    };
    let h = take(n.checked_mul(n).ok_or("dimension overflow")?)?;
    let g = take(n)?;
    let a = take(m.checked_mul(n).ok_or("dimension overflow")?)?;
    let b = take(m)?;
    let lower = take(n)?;
    let upper = take(n)?;
    let x = take(n)?;
    if it.next().is_some() {
        return Err("extra input".into());
    }
    let r = quadprog(
        &h,
        &g,
        Linear { a: &a, b: &b, eq },
        Bounds {
            lower: &lower,
            upper: &upper,
        },
        &x,
        method,
        Options::default(),
    );
    if r.status != Status::Converged {
        return Err(format!("{:?}", r.status));
    }
    println!("{:?}", r.x);
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
