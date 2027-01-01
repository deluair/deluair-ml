use nlpopt_core::{CgStop, CgWorkspace};
use std::io::{self, Read, Write};
use std::{hint::black_box, time::Instant};

struct Window {
    gradient: Vec<f64>,
    diagonal: Vec<f64>,
    step: Vec<f64>,
}

fn main() -> io::Result<()> {
    // Same native-endian input for both executables, prepared outside timing.
    let mut input = io::stdin().lock();
    let mut word = [0; 8];
    input.read_exact(&mut word)?;
    let mut windows = Vec::new();
    for _ in 0..u64::from_ne_bytes(word) {
        input.read_exact(&mut word)?;
        let n = u64::from_ne_bytes(word) as usize;
        assert!(n >= 2);
        let mut gradient = vec![0.; n];
        let mut diagonal = vec![0.; n];
        for x in gradient.iter_mut().chain(&mut diagonal) {
            input.read_exact(&mut word)?;
            *x = f64::from_ne_bytes(word);
        }
        windows.push(Window {
            gradient,
            diagonal,
            step: vec![0.; n],
        });
    }
    let mut cg = CgWorkspace::new(windows.iter().map(|w| w.step.len()).max().unwrap());
    let mut out = io::BufWriter::new(io::stdout().lock());
    for run in 0..11 {
        let start = Instant::now();
        for w in black_box(&mut windows) {
            let diag = &w.diagonal;
            let stop = cg.step(&w.gradient, 100., 1e-12, &mut w.step, |v, y| {
                let n = v.len();
                assert_eq!(diag.len(), n);
                assert_eq!(y.len(), n);
                y[0] = diag[0] * v[0] - v[1];
                for i in 1..n - 1 {
                    y[i] = diag[i] * v[i] - v[i - 1] - v[i + 1];
                }
                y[n - 1] = diag[n - 1] * v[n - 1] - v[n - 2];
            });
            assert_eq!(stop, CgStop::Residual);
        }
        black_box(&windows);
        let elapsed = start.elapsed();
        if run >= 2 {
            out.write_all(&(elapsed.as_secs_f64() * 1000.).to_ne_bytes())?;
        }
    }
    for w in windows {
        for x in w.step {
            out.write_all(&x.to_ne_bytes())?;
        }
    }
    out.flush()
}
