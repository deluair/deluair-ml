use mgcv_core::{accumulate, CubicSums};
use std::{env, fs, hint::black_box, time::Instant};

fn main() {
    let args: Vec<_> = env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let p: usize = args[2].parse().unwrap();
    let runs: usize = args[3].parse().unwrap();
    let block: usize = args[6].parse().unwrap();
    let dense = args.get(7).is_some_and(|s| s == "dense");
    let width = if dense { p } else { 4 };
    let bytes = fs::read(&args[4]).unwrap();
    let (floats, indices) = bytes.split_at(n * (width + 2) * 8);
    let data: Vec<f64> = floats
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    let starts: Vec<_> = indices
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b) as usize)
        .collect();
    let (x, tail) = data.split_at(n * width);
    let (w, score) = tail.split_at(n);
    let mut h = vec![0.; p * p];
    let mut g = vec![0.; p];
    let mut sums = CubicSums::new(p);
    for r in 0..runs + 2 {
        h.fill(0.);
        g.fill(0.);
        let start = Instant::now();
        if dense {
            accumulate(black_box(x), w, score, &mut h, &mut g);
        } else {
            let rows = black_box(x.as_chunks::<4>().0);
            for i in (0..n).step_by(block) {
                let end = (i + block).min(n);
                sums.clear();
                sums.add(&starts[i..end], &rows[i..end], &w[i..end], &score[i..end]);
                sums.accumulate(&mut h, &mut g);
            }
        }
        black_box((&h, &g));
        let elapsed = start.elapsed().as_nanos();
        if r >= 2 {
            println!("{elapsed}");
        }
    }
    h.extend(g);
    fs::write(
        &args[5],
        h.into_iter().flat_map(f64::to_le_bytes).collect::<Vec<_>>(),
    )
    .unwrap();
}
