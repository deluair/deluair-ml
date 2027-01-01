use odesde_core::{linear::Linear, solve, Method, Options};
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage="Usage: odesde-cli <bdf|radau|esdirk|ros2> <end-time> [rtol [dense|qr|krylov]]\n       odesde-cli panel <returns.csv|returns.json>\n       odesde-cli uncertainty <returns.csv|returns.json> <lag> <draws> <seed>\nSolves y' = -1000(y - cos t) - sin t, y(0) = 1.";
    if args == ["--help"] {
        println!("{usage}");
        return Ok(());
    }
    if args.len() == 5 && args[0] == "uncertainty" {
        return odesde_cli::Panel::read(args[1].as_ref())?.uncertainty(
            args[2].parse().map_err(|_| usage)?,
            args[3].parse().map_err(|_| usage)?,
            args[4].parse().map_err(|_| usage)?,
        );
    }
    if args.len() == 2 && args[0] == "panel" {
        return odesde_cli::Panel::read(args[1].as_ref())?.report();
    }
    if !(2..=4).contains(&args.len()) {
        return Err(usage.into());
    }
    let method = match args[0].as_str() {
        "bdf" => Method::Bdf,
        "radau" => Method::Radau,
        "esdirk" => Method::Esdirk,
        "ros2" => Method::Ros2,
        _ => return Err(usage.into()),
    };
    let end: f64 = args[1].parse().map_err(|_| usage)?;
    let rtol: f64 = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("1e-6")
        .parse()
        .map_err(|_| usage)?;
    let linear = match args.get(3).map(String::as_str).unwrap_or("dense") {
        "dense" => Linear::Dense,
        "qr" => Linear::PivotedQr,
        "krylov" => Linear::Krylov,
        _ => return Err(usage.into()),
    };
    let s = solve(
        &|t: f64, y: &[f64], f: &mut [f64]| f[0] = -1000. * (y[0] - t.cos()) - t.sin(),
        0.,
        end,
        &[1.],
        Options {
            method,
            linear,
            rtol,
            atol: rtol * 1e-3,
            ..Options::default()
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    println!("time,value,absolute_error,accepted,rejected,max_order,newton_iterations,jacobian_evaluations,linear_solves,dense_factorizations");
    println!(
        "{end},{:.16e},{:.8e},{},{},{},{},{},{},{}",
        s.last()[0],
        (s.last()[0] - end.cos()).abs(),
        s.stats.accepted,
        s.stats.rejected,
        s.stats.max_order,
        s.stats.newton_iterations,
        s.stats.jacobian_evaluations,
        s.stats.linear_solves,
        s.stats.dense_factorizations
    );
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
