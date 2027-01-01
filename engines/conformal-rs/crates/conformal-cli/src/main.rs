mod table;
use conformal_core::*;
use std::io::{self, BufRead};

const HELP: &str = "Usage: conformal METHOD ALPHA [ARGS...] < rows
Whitespace rows or conformal --file FILE col1,col2,... METHOD ALPHA [ARGS...]
File formats: CSV or JSON array of objects, optional gzip. Complete cases only.
ols ALPHA FILE TRAIN CAL SE Y [X...]       split regression, intercept included
loo ALPHA FILE TRAIN 0 SE Y [X...]         Jackknife+ and minmax
SE: hc0..hc3, hac:LAGS, crv1:ID..crv3:ID, bootstrap:DRAWS
split POINT                     y fit
cqr LO HI                       y lo hi
cqr-batch CAL                   y lo hi (first CAL rows calibrate, then holdout)
weighted TEST_WEIGHT            score weight
jackknife|minmax P0 P1 ...      y loo
cv P0 P1 ...                    y held_out fold_id
aci STEP                        initial scores on first line, then lo hi y
aci STEP WINDOW                 lo hi y (initial WINDOW rows calibrate)
enbpi N                         N rows of y predictions... mask..., then y predictions...
cf GAMMA P LO HI                y lo hi p (opposite-arm target)
observed GAMMA P LO HI Y T      y lo hi p (missing arm, factual Y and binary T)
ite GAMMA E L0 U0 L1 U1         treatment y lo hi e (population target)
P is calibration-arm probability, E is treatment probability. Mask 1 means excluded.";
fn num(s: &str) -> Result<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or("expected finite number")
}
fn integer(x: f64) -> Result<usize> {
    if x >= 0. && x.fract() == 0. && x < usize::MAX as f64 {
        Ok(x as usize)
    } else {
        Err("expected nonnegative integer")
    }
}
fn band(lower: f64, upper: f64) -> Band {
    Band { lower, upper }
}
fn print_interval(i: Interval) {
    println!("{} {}", i.lower, i.upper)
}
fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut method = args.next().ok_or(HELP)?;
    let file = if method == "--file" {
        let path = args.next().ok_or(HELP)?;
        let cols = args
            .next()
            .ok_or(HELP)?
            .split(',')
            .map(str::to_owned)
            .collect::<Vec<_>>();
        method = args.next().ok_or(HELP)?;
        Some((path, cols))
    } else {
        None
    };
    if method == "--help" {
        println!("{HELP}");
        return Ok(());
    }
    let alpha = num(&args.next().ok_or(HELP)?)?;
    if !(alpha > 0. && alpha < 1.) {
        return Err("invalid alpha");
    }
    if matches!(method.as_str(), "ols" | "loo") && file.is_none() {
        return table::regression(&method, alpha, &args.collect::<Vec<_>>());
    }
    let params = args.map(|s| num(&s)).collect::<Result<Vec<_>>>()?;
    let mut rows: Box<dyn Iterator<Item = Result<Vec<f64>>>> = if let Some((path, names)) = file {
        if matches!(method.as_str(), "enbpi") || (method == "aci" && params.len() != 2) {
            return Err("file input requires rectangular rows and explicit ACI window");
        }
        Box::new(table::Table::read(&path, &names)?.rows.into_iter().map(Ok))
    } else {
        Box::new(io::stdin().lock().lines().map(|line| {
            line.map_err(|_| "stdin read failure")?
                .split_whitespace()
                .map(num)
                .collect::<Result<Vec<_>>>()
        }))
    };
    match (method.as_str(), params.as_slice()) {
        ("aci", [step]) | ("aci", [step, _]) => {
            let initial = if params.len() == 2 {
                let mut scores = vec![];
                for _ in 0..integer(params[1])? {
                    let [l, u, y] = rows.next().ok_or(HELP)??[..] else {
                        return Err(HELP);
                    };
                    scores.push(band(l, u).score(y)?);
                }
                scores
            } else {
                rows.next().ok_or(HELP)??
            };
            let mut aci = Aci::new(&initial, alpha, *step)?;
            for row in rows {
                let [l, u, y] = row?[..] else {
                    return Err(HELP);
                };
                print_interval(aci.advance(band(l, u), y)?);
            }
            return Ok(());
        }
        ("cqr-batch", [count]) => {
            let mut scores = vec![];
            for _ in 0..integer(*count)? {
                let [y, l, u] = rows.next().ok_or(HELP)??[..] else {
                    return Err(HELP);
                };
                scores.push(band(l, u).score(y)?);
            }
            let q = quantile(&mut scores, alpha)?;
            let mut issued = false;
            for row in rows {
                let [_, l, u] = row?[..] else {
                    return Err(HELP);
                };
                print_interval(band(l, u).calibrated(q)?);
                issued = true;
            }
            return if issued {
                Ok(())
            } else {
                Err("expected holdout rows")
            };
        }
        ("enbpi", [count]) => {
            let mut y = vec![];
            let mut p = vec![];
            let mut mask = vec![];
            let mut b = 0;
            for _ in 0..integer(*count)? {
                let r = rows.next().ok_or(HELP)??;
                if r.len() < 3 || r.len() % 2 == 0 || (b != 0 && r.len() != 2 * b + 1) {
                    return Err(HELP);
                }
                b = r.len() / 2;
                y.push(r[0]);
                p.extend_from_slice(&r[1..=b]);
                for &v in &r[b + 1..] {
                    mask.push(match v {
                        0. => false,
                        1. => true,
                        _ => return Err("invalid mask"),
                    })
                }
            }
            let mut model = Enbpi::fit(&y, &p, &mask)?;
            for row in rows {
                let r = row?;
                let (y, p) = r.split_first().ok_or(HELP)?;
                let (center, i) = model.predict(p, alpha)?;
                model.observe(center, *y)?;
                print_interval(i);
            }
            return Ok(());
        }
        _ => (),
    }
    let rows = rows.collect::<Result<Vec<_>>>()?;
    let width = match method.as_str() {
        "cv" | "cqr" => 3,
        "cf" | "observed" => 4,
        "ite" => 5,
        _ => 2,
    };
    if rows.iter().any(|r| r.len() != width) {
        return Err(HELP);
    }
    let col = |j: usize| rows.iter().map(|r| r[j]).collect::<Vec<_>>();
    let bands = |rs: &[Vec<f64>]| rs.iter().map(|r| band(r[1], r[2])).collect::<Vec<_>>();
    let result =
        match (method.as_str(), params.as_slice()) {
            ("split", [x]) => split(&col(0), &col(1), *x, alpha)?,
            ("cqr", [l, u]) => cqr(&col(0), &bands(&rows), band(*l, *u), alpha)?,
            ("weighted", [w]) => {
                let weights = col(1).into_iter().map(Weight::exact).collect::<Vec<_>>();
                println!(
                    "{}",
                    Weighted::new(&col(0), &weights)?.quantile(Weight::exact(*w), alpha)?
                );
                return Ok(());
            }
            ("jackknife", p) => Plus::jackknife(&col(0), &col(1))?.predict(p, alpha)?,
            ("minmax", p) => Plus::jackknife(&col(0), &col(1))?.minmax(p, alpha)?,
            ("cv", p) => Plus::cv(
                &col(0),
                &col(1),
                &col(2)
                    .into_iter()
                    .map(integer)
                    .collect::<Result<Vec<_>>>()?,
            )?
            .predict(p, alpha)?,
            ("cf", [g, p, l, u]) => {
                Counterfactual::fit(&col(0), &bands(&rows), &col(3), *g, Target::OppositeArm)?
                    .predict(band(*l, *u), *p, alpha)?
            }
            ("observed", [g, p, l, u, y, t]) if *t == 0. || *t == 1. => {
                Counterfactual::fit(&col(0), &bands(&rows), &col(3), *g, Target::OppositeArm)?
                    .observed_ite(*y, *t == 1., band(*l, *u), *p, alpha)?
            }
            ("ite", [g, e, l0, u0, l1, u1]) => {
                if rows.iter().any(|r| r[0] != 0. && r[0] != 1.) {
                    return Err("expected binary treatment");
                }
                let fit = |t: f64| {
                    let mut y = vec![];
                    let mut b = vec![];
                    let mut p = vec![];
                    for r in rows.iter().filter(|r| r[0] == t) {
                        y.push(r[1]);
                        b.push(band(r[2], r[3]));
                        p.push(if t == 1. { r[4] } else { 1. - r[4] })
                    }
                    Counterfactual::fit(&y, &b, &p, *g, Target::Population)
                };
                population_ite(
                    [&fit(0.)?, &fit(1.)?],
                    [band(*l0, *u0), band(*l1, *u1)],
                    *e,
                    alpha,
                )?
            }
            _ => return Err(HELP),
        };
    print_interval(result);
    Ok(())
}
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            std::process::ExitCode::FAILURE
        }
    }
}
