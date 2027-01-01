use bartbcf_core::{RootScan, SplitScan};
use std::{
    hint::black_box,
    io::{self, Read},
    time::Instant,
};

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|s| s.parse::<usize>().unwrap());
    let (n, p, b) = (
        args.next().unwrap(),
        args.next().unwrap(),
        args.next().unwrap(),
    );
    let mut buf = vec![];
    io::stdin().read_to_end(&mut buf).unwrap();
    let (targets, bins) = buf.split_at(n * 8 * 8);
    let y = targets
        .as_chunks::<64>()
        .0
        .iter()
        .map(|row| {
            row.as_chunks::<8>()
                .0
                .try_into()
                .map(|v: [[u8; 8]; 8]| v.map(f64::from_ne_bytes))
                .unwrap()
        })
        .collect::<Vec<_>>();
    let cols = bins.iter().map(|&v| v as f64).collect::<Vec<_>>();
    assert_eq!(cols.len(), n * p);
    let mut scan = RootScan::<8>::new(&cols, n, b - 1, 5);
    for run in 0..10 {
        let start = Instant::now();
        black_box(scan.scores(black_box(&y), 16.));
        let ns = start.elapsed().as_nanos();
        if run > 0 {
            println!("{ns}");
        }
    }
    let scores = scan.scores(&y, 16.);
    // Check every response against the general XBART histogram path outside timing.
    for k in 0..8 {
        let v = y.iter().map(|r| r[k]).collect::<Vec<_>>();
        let mut scalar = SplitScan::new(&cols, &v, b - 1, 5);
        let reference = scalar.scores(16.);
        assert_eq!(scores.len(), reference.len());
        for (batch, single) in scores.iter().zip(reference) {
            assert_eq!(batch[k].to_bits(), single.to_bits());
        }
    }
    for s in scores.as_flattened() {
        println!("{s}");
    }
}
