//! Time the production kernel on a pre-encoded, one-column numeric CSV.
use causalforest_core::cate::stratified_aipw;
use std::{env, fs, hint::black_box, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let raw = fs::read_to_string(args.next().ok_or("missing input")?)?;
    let cells = raw
        .lines()
        .skip(1)
        .map(str::parse)
        .collect::<Result<Vec<u8>, _>>()?;
    let reps = args.next().ok_or("missing repeats")?.parse::<usize>()?;
    let mut out = Vec::new();
    let start = Instant::now();
    for _ in 0..reps {
        out = black_box(stratified_aipw::<5>(black_box(&cells))?);
    }
    print!("{}", start.elapsed().as_secs_f64() * 1000. / reps as f64);
    for [est, se] in out {
        print!(" {est} {se}");
    }
    println!();
    Ok(())
}
