//! In-process integration benchmark and shared binary input writer.
use hmcsmc_core::{
    empirical::Design,
    math::Rng,
    regression::{Family, Regression},
};
use std::{
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    let design = Design::read(&a[1], &a[2], &a[3].split(',').collect::<Vec<_>>(), None)?;
    let n = design.rows();
    let model = Regression::new(design, Family::Student, a[4].parse()?)?;
    let chains: usize = a[5].parse()?;
    let steps: usize = a[6].parse()?;
    let threads: usize = a[7].parse()?;
    let mut rng = Rng::new(42);
    let initial: Vec<[f64; 10]> = (0..chains)
        .map(|_| {
            let mut s = [0.; 10];
            rng.fill_normal(&mut s);
            for v in &mut s[..5] {
                *v *= 0.05
            }
            s
        })
        .collect();
    let eps = 0.25 / (n as f64).sqrt();
    let mut file = BufWriter::new(File::create(&a[8])?);
    for x in [eps]
        .iter()
        .chain(model.operator())
        .chain(initial.iter().flatten())
    {
        file.write_all(&x.to_le_bytes())?
    }
    file.flush()?;
    let mut states = initial.clone();
    for _ in 0..10 {
        states.copy_from_slice(&initial);
        let t = Instant::now();
        model.trajectories(black_box(&mut states), eps, steps, threads)?;
        let ms = t.elapsed().as_secs_f64() * 1000.;
        black_box(&states);
        println!("{ms}");
    }
    for v in states.iter().flatten() {
        println!("{v:.17e}")
    }
    Ok(())
}
