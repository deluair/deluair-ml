use sparsesolve_core::{Csc, LuMethod, Ordering, Pivot};
use std::io::Read;
fn main() {
    if let Err(e) = run() {
        eprintln!("sparsesolve: {e}");
        std::process::exit(1)
    }
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let method = args
        .next()
        .ok_or("expected chol, mixed, bk, rook, gp or mf")?;
    if method == "smooth" || method == "ols" {
        let path = args.next().ok_or("expected CSV or JSON path")?;
        if method == "ols" {
            let mode = args.next().unwrap_or_else(|| "none".into());
            if args.next().is_some() {
                return Err("unexpected argument".into());
            }
            println!("{}", sparsesolve_cli::regression::fit(&path, &mode)?);
            return Ok(());
        }
        let lambda = args.next().ok_or("expected lambda")?.parse()?;
        let scale = args.next().ok_or("expected scale")?.parse()?;
        if args.next().is_some() {
            return Err("unexpected argument".into());
        }
        return sparsesolve_cli::Panel::read(&path, lambda, scale)?.solve_csv();
    }
    let order = match args.next().as_deref() {
        None if matches!(method.as_str(), "gp" | "mf") => Ordering::Colamd,
        None | Some("amd") => Ordering::Amd,
        Some("colamd") => Ordering::Colamd,
        Some("nd") => Ordering::NestedDissection,
        Some("natural") => Ordering::Natural,
        _ => return Err("unknown ordering".into()),
    };
    let path = args.next();
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let (a, mut b) = if let Some(path) = path {
        sparsesolve_cli::system(&path)?
    } else {
        let mut input = String::new();
        std::io::stdin().read_to_string(&mut input)?;
        let mut tokens = input.split_whitespace();
        let mut field = || tokens.next().ok_or("incomplete input");
        let n: usize = field()?.parse()?;
        let nnz: usize = field()?.parse()?;
        let mut entries = Vec::new();
        for _ in 0..nnz {
            entries.push((field()?.parse()?, field()?.parse()?, field()?.parse()?))
        }
        let mut b = Vec::new();
        for _ in 0..n {
            b.push(field()?.parse()?)
        }
        if tokens.next().is_some() {
            return Err("trailing input".into());
        }
        let a = Csc::from_triplets(n, entries)?;
        (a, b)
    };
    let plan = a.analyze(order);
    match method.as_str() {
        "chol" => plan.symbolic(&a)?.factor(&a)?.solve_in_place(&mut b)?,
        "mixed" => {
            let res = plan.symbolic(&a)?.mixed(&a)?.solve(&b, 1e-13, 10)?;
            if !res.converged {
                return Err("refinement failed to converge".into());
            }
            b = res.x;
        }
        "bk" | "rook" => plan
            .ldl(
                &a,
                if method == "bk" {
                    Pivot::BunchKaufman
                } else {
                    Pivot::Rook
                },
                Default::default(),
            )?
            .solve_in_place(&mut b)?,
        "gp" | "mf" => plan
            .lu(
                &a,
                if method == "gp" {
                    LuMethod::GilbertPeierls
                } else {
                    LuMethod::Multifrontal
                },
            )?
            .solve_in_place(&mut b)?,
        _ => return Err("unknown factorization".into()),
    }
    for v in b {
        println!("{v:.17e}")
    }
    Ok(())
}
