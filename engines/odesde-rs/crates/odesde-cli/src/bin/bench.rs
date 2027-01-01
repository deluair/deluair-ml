use odesde_cli::{Panel, HORIZONS};
use odesde_core::{solve, AffineRos2, Options, Relaxation, System};
use std::{hint::black_box, time::Instant};

fn scalar() {
    const H: f64 = 1.0 / 8192.0;
    let op = AffineRos2::new(-1000., H).unwrap();
    let forcing: Vec<_> = (0..=131072)
        .map(|i| {
            let (s, c) = (f64::from(i) * H).sin_cos();
            1000. * c - s
        })
        .collect();
    for _ in 0..10 {
        let start = Instant::now();
        let mut y = black_box(1.);
        let mut checksum = 0.;
        for pair in forcing.windows(2) {
            y = op.step(y, pair[0], pair[1]);
            checksum += y;
        }
        black_box((y, checksum));
        let elapsed = start.elapsed().as_secs_f64();
        println!("{elapsed:e} {y:e} {checksum:e}");
    }
}

fn heat() {
    // Sine coefficients of the Dirichlet heat equation on (0, pi).
    let rates: Vec<_> = (1..=128).map(|k| -f64::from(k * k)).collect();
    let op = odesde_core::ModalRos2::new(&rates, 1. / 32768.).unwrap();
    let mut state = vec![0.; rates.len()];
    for _ in 0..10 {
        for (x, r) in state.iter_mut().zip(&rates) {
            *x = -1. / r;
        }
        let start = Instant::now();
        let mut checksum = 0.;
        for _ in 0..1024 {
            op.step(&mut state);
            checksum += state.iter().sum::<f64>();
        }
        black_box((&state, checksum));
        let elapsed = start.elapsed().as_secs_f64();
        println!("{elapsed:e} {:e} {checksum:e}", state[0]);
    }
}
fn main() {
    scalar();
    heat();
    let data = Panel::read(std::path::Path::new(&std::env::args().nth(1).unwrap())).unwrap();
    assert!(data.signals.iter().all(|x| x.len() == data.dates.len()));
    panel(&data);
    adaptive(&data);
    rank_diagnostic(&data);
}

fn emit(seconds: f64, values: impl IntoIterator<Item = f64>) {
    print!("{seconds:e}");
    for x in values {
        print!(" {x:e}");
    }
    println!();
}

fn panel(data: &Panel) {
    let op = Relaxation::new(HORIZONS, 1.).unwrap();
    let mut output = vec![([0.; 8], [0.; 8]); data.signals.len()];
    for _ in 0..10 {
        let start = Instant::now();
        for (x, out) in black_box(&data.signals).iter().zip(&mut output) {
            *out = op.run(x, [0.; 8]).unwrap();
        }
        black_box(&output);
        let elapsed = start.elapsed().as_secs_f64();
        emit(
            elapsed,
            output.iter().flat_map(|(x, s)| x.iter().chain(s).copied()),
        );
    }
}

struct Decay(f64);
impl System for Decay {
    fn rhs(&self, _: f64, y: &[f64], out: &mut [f64]) {
        for ((v, x), tau) in out.iter_mut().zip(y).zip(HORIZONS) {
            *v = (self.0 - x) / tau;
        }
    }
    fn jacobian(&self, _: f64, _: &[f64], j: &mut [f64], _: &mut [f64]) {
        j.fill(0.);
        for (i, tau) in HORIZONS.iter().enumerate() {
            j[(HORIZONS.len() + 1) * i] = -1. / tau;
        }
    }
}

fn adaptive(data: &Panel) {
    let daily: Vec<_> = (0..data.dates.len())
        .map(|i| data.signals.iter().map(|x| x[i]).sum::<f64>() / data.signals.len() as f64)
        .collect();
    let (i, &peak) = daily
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let model = Decay(daily[..i].iter().sum::<f64>() / i as f64);
    let opts = Options {
        rtol: 1e-9,
        atol: 1e-13,
        ..Default::default()
    };
    for _ in 0..10 {
        let start = Instant::now();
        let trajectory = solve(&model, 0., 32., &[black_box(peak); 8], opts).unwrap();
        black_box(&trajectory);
        let elapsed = start.elapsed().as_secs_f64();
        emit(elapsed, trajectory.last().iter().copied());
    }
}

// Check numerical rank on the short-window and full empirical Gram matrices.
// A nonunique system must never pass as a successful Newton correction.
fn rank_diagnostic(data: &Panel) {
    use odesde_core::linear::{Linear, Solver};
    let n = data.signals.len();
    let mut solver = Solver::new(n, Linear::PivotedQr);
    for days in [HORIZONS.len(), data.dates.len()] {
        let mut a = vec![0.; n * n];
        for (i, x) in data.signals.iter().enumerate() {
            for (j, y) in data.signals.iter().enumerate() {
                a[i * n + j] = x.iter().zip(y).take(days).map(|(a, b)| a * b).sum();
            }
        }
        let mut b: Vec<_> = data.signals.iter().map(|x| x[days - 1]).collect();
        let ok = solver.solve(&mut a, &mut b);
        let rank = solver.rank().unwrap();
        assert_eq!(ok, rank == n);
        print!("{days} {rank}");
        if ok {
            for v in b {
                print!(" {v:e}");
            }
        }
        println!();
    }
}
