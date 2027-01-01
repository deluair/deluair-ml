//! In-process timer for the same presorted scalar search as Forest::fit.
use grf_core::forest::scalar_split;
use std::{env, fs, hint::black_box, time::Instant};

fn read(name: &str) -> Vec<f64> {
    let bytes = fs::read(name).unwrap();
    assert!(bytes.len().is_multiple_of(8));
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| f64::from_ne_bytes(b))
        .collect()
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let data = read(&args[1]);
    let meta = read(&args[2]);
    let (x, y) = data.split_at(data.len() / 2);
    let mut out = vec![0.; meta.len()];
    for rep in 0..12 {
        let start = Instant::now();
        let mut i = 0;
        for (m, o) in black_box(&meta)
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0.iter_mut())
        {
            let j = i + m[0] as usize;
            let (k, gain) = scalar_split(&x[i..j], &y[i..j], m[1], 10);
            o[0] = k as f64;
            o[1] = gain;
            i = j;
        }
        black_box(&out);
        let ns = start.elapsed().as_nanos();
        assert_eq!(i, x.len());
        if rep >= 3 {
            println!("{ns}");
        }
    }
    fs::write(
        &args[3],
        out.into_iter()
            .flat_map(f64::to_ne_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
}
