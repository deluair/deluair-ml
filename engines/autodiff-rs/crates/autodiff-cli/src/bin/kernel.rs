use autodiff_cli::{
    Result, Table,
    variance::{PARAMETERS, evaluate},
};
use autodiff_core::{Dual, Scalar};
use serde_json::json;
use std::{hint::black_box, time::Instant};
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: kernel FILE [COLUMN ...]")?;
    let t = Table::read(&path, &args.collect::<Vec<_>>())?;
    let mut out = vec![Dual::constant(0.); t.columns.len()];
    let mut samples = [0.; 9];
    for i in 0..12 {
        let start = Instant::now();
        evaluate(
            black_box(&t.columns),
            black_box(PARAMETERS),
            black_box(&mut out),
        );
        let ms = start.elapsed().as_secs_f64() * 1e3;
        black_box(&out);
        if i >= 3 {
            samples[i - 3] = ms;
        }
    }
    let values: Vec<_> = out
        .iter()
        .map(|v| {
            let [a, b, c, d] = v.tangent;
            [v.value, a, b, c, d]
        })
        .collect();
    if !values.iter().flatten().all(|x| x.is_finite()) {
        return Err("non-finite loss or gradient".into());
    }
    println!(
        "{}",
        json!({"ms":samples,"values":values,"columns":t.names,"rows":t.columns[0].len(),"dropped":t.dropped,"parameters":PARAMETERS})
    );
    Ok(())
}
