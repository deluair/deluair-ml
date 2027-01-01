//! In-process benchmark of the production Gaussian group reduction and score.
use nuts_core::gaussian::{GaussianLine, GaussianScale};
use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args()
        .skip(1)
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let [n, g, runs, reps, cached] = args[..] else {
        return Err("expected n g runs reps cached".into());
    };
    let mut data = vec![0u8; (2 * n * g + 3 * g) * 8];
    io::stdin().read_exact(&mut data)?;
    let values = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&v| f64::from_le_bytes(v))
        .collect::<Vec<_>>();
    let (x, rest) = values.split_at(n * g);
    let (y, params) = rest.split_at(n * g);
    if cached == 2 {
        let results = nuts_core::panel::panel_standard_errors(x, y, n, runs, reps, 2026)?;
        for (name, [a, b]) in results {
            println!("{name} {a} {b}");
        }
        let mut rng = nuts_core::math::Rng::from_seed(2026);
        for _ in 0..reps {
            for _ in 0..g {
                print!("{} ", rng.gen_index(g));
            }
            println!();
        }
        return Ok(());
    }
    let vars = params.as_chunks::<3>().0;
    let mut out = vec![[0.0; 4]; g];
    let stats = x
        .chunks_exact(n)
        .zip(y.chunks_exact(n))
        .map(|(a, b)| GaussianLine::new(a, b))
        .collect::<Result<Vec<_>, _>>()?;
    for run in 0..=runs {
        let start = Instant::now();
        for _ in 0..reps {
            let params = black_box(vars);
            let scale = GaussianScale::new(params[0][2]);
            if cached == 1 {
                for ((dest, line), &[a, b, _]) in out.iter_mut().zip(&stats).zip(params) {
                    *dest = line.evaluate(a, b, scale);
                }
            } else {
                for (((dest, xs), ys), &[a, b, _]) in out
                    .iter_mut()
                    .zip(x.chunks_exact(n))
                    .zip(y.chunks_exact(n))
                    .zip(params)
                {
                    *dest = GaussianLine::new(xs, ys)?.evaluate(a, b, scale);
                }
            }
            black_box(&out);
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        if run > 0 {
            println!("{ms}");
        }
    }
    for row in out {
        for v in row {
            println!("{v}");
        }
    }
    Ok(())
}
