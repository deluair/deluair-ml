use conformal_core::{Interval, aci_panel};
use std::{
    hint::black_box,
    io::{self, Read, Write},
    time::Instant,
};

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|x| x.parse::<usize>().unwrap());
    let dates = args.next().unwrap();
    let workers = args.next().unwrap();
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw).unwrap();
    let y: Vec<_> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&chunk| f64::from_ne_bytes(chunk))
        .collect();
    let mut out = vec![Interval::EMPTY; y.len() / dates * (dates - 252)];
    for r in 0..11 {
        let now = Instant::now();
        aci_panel(
            black_box(&y),
            dates,
            252,
            0.125,
            1. / 256.,
            workers,
            black_box(&mut out),
        )
        .unwrap();
        black_box(&out);
        let duration = now.elapsed().as_nanos();
        if r >= 2 {
            eprintln!("{duration}")
        }
    }
    let mut stream = io::BufWriter::new(io::stdout().lock());
    for v in out {
        for x in [v.lower, v.upper] {
            stream.write_all(&x.to_ne_bytes()).unwrap()
        }
    }
}
