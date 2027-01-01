use optmodel_core::{Expr, Method, Model};
use std::io::{self, BufRead};
fn expression(tokens: &[&str], vars: &[Expr]) -> Option<Expr> {
    let mut stack = Vec::<Expr>::new();
    for &t in tokens {
        let e = match t {
            "+" | "-" | "*" | "/" => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                match t {
                    "+" => a + b,
                    "-" => a - b,
                    "*" => a * b,
                    _ => a / b,
                }
            }
            "ln" => stack.pop()?.ln(),
            "exp" => stack.pop()?.exp(),
            "sqrt" => stack.pop()?.sqrt(),
            "sin" => stack.pop()?.sin(),
            "cos" => stack.pop()?.cos(),
            _ if t.starts_with('x') => vars.get(t[1..].parse::<usize>().ok()?)?.clone(),
            _ => Expr::from(t.parse::<f64>().ok()?),
        };
        stack.push(e)
    }
    if stack.len() == 1 { stack.pop() } else { None }
}
fn empirical(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use optmodel_core::{
        kernel::Batch,
        panel::Panel,
        tracking::{Errors, fit},
    };
    use serde_json::json;
    use std::io::Write;
    let panel = Panel::read(args.get(1).ok_or("missing panel path")?)?;
    let n = panel.keys.len();
    let d = panel.columns.len();
    let mut out = io::BufWriter::new(io::stdout().lock());
    match args {
        [method, _, budget, cap] if method == "allocate" => {
            let mut x = vec![0.; panel.values.len()];
            let mut t = vec![0.; n];
            let threads = std::thread::available_parallelism()?
                .get()
                .min(n.div_ceil(1024));
            Batch::new(&panel.values, &vec![1.; d], &vec![cap.parse()?; d])?.solve(
                budget.parse()?,
                threads,
                &mut x,
                &mut t,
            )?;
            writeln!(
                out,
                "{}",
                json!({"columns":panel.columns,"rows":n,"dropped":panel.dropped})
            )?;
            for ((key, row), dual) in panel.keys.iter().zip(x.chunks_exact(d)).zip(t) {
                writeln!(
                    out,
                    "{}",
                    json!({"date":key,"weights":row,"multiplier":dual})
                )?;
            }
        }
        [method, _, se, target, factors @ ..] if method == "track" => {
            let opts: Vec<_> = se.split(':').collect();
            let groups;
            let errors = match opts.as_slice() {
                ["hc0"] => Errors::Hc(0),
                ["hc1"] => Errors::Hc(1),
                ["hc2"] => Errors::Hc(2),
                ["hc3"] => Errors::Hc(3),
                ["hac", lag] => Errors::Hac(lag.parse()?),
                ["pairs", draws, seed] => Errors::Pairs {
                    draws: draws.parse()?,
                    seed: seed.parse()?,
                },
                [kind @ ("crv1" | "crv2" | "crv3"), len] => {
                    let k: usize = len.parse()?;
                    groups = panel
                        .keys
                        .iter()
                        .map(|v| v.get(..k).map(str::to_owned).ok_or("invalid key prefix"))
                        .collect::<Result<Vec<_>, _>>()?;
                    Errors::Cluster(kind[3..].parse()?, &groups)
                }
                _ => return Err("invalid standard error option".into()),
            };
            let fit = fit(&panel, target, factors, errors)?;
            writeln!(
                out,
                "{}",
                json!({"target":target,"factors":factors,"rows":n,"dropped":panel.dropped,"rank":fit.rank,
                "coefficients":fit.coefficients,"standard_errors":fit.standard_errors,"method":se,"rmse":fit.rmse,"max_leverage":fit.max_leverage})
            )?;
        }
        _ => return Err("usage: allocate FILE BUDGET CAP | track FILE SE TARGET FACTOR...".into()),
    }
    out.flush()?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let method = std::env::args().nth(1).ok_or(
        "usage: optmodel-cli primal|dual|milp|interior|sqp < model, or allocate|track FILE ...",
    )?;
    if matches!(method.as_str(), "allocate" | "track") {
        return empirical(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    let mut p = Model::new();
    let mut vars = vec![];
    let mut start = vec![];
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let words: Vec<_> = line.split('#').next().unwrap().split_whitespace().collect();
        let bad = format!("invalid input at line {}", i + 1);
        let parse = |t: &[&str]| expression(t, &vars).ok_or_else(|| bad.clone());
        match words.as_slice() {
            [] => (),
            ["var", l, u, k] if matches!(*k, "int" | "real") => {
                vars.push(p.var(l.parse()?, u.parse()?, *k == "int"))
            }
            ["min", t @ ..] => p.minimize(parse(t)?),
            ["le", t @ ..] => p.le(parse(t)?, 0.),
            ["eq", t @ ..] => p.eq(parse(t)?, 0.),
            ["soc", t @ ..] => {
                let mut parts = t.split(|s| *s == "|").map(parse);
                p.soc(
                    parts.next().ok_or(bad.clone())??,
                    parts.collect::<Result<Vec<_>, _>>()?,
                )
            }
            ["start", t @ ..] => start = t.iter().map(|v| v.parse()).collect::<Result<_, _>>()?,
            _ => return Err(bad.into()),
        }
    }
    let s = match method.as_str() {
        "primal" => p.solve(Method::Primal),
        "dual" => p.solve(Method::Dual),
        "milp" => p.solve(Method::Milp),
        "interior" => p.solve(Method::Interior),
        "sqp" => p.sqp(start, 1e-7, 300),
        _ => return Err("unknown method".into()),
    }?;
    println!("{}", s.objective);
    for v in s.x {
        println!("{v}")
    }
    Ok(())
}
