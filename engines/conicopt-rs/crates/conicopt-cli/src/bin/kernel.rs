use conicopt_core::{NeutralProjection, Panel};
use std::{
    env,
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 7 {
        return Err("kernel INPUT.csv.gz OUTPUT.bin CAP STEPS THREADS RUNS".into());
    }
    let panel = Panel::read(&args[1])?;
    let mut qp = NeutralProjection::new(&panel.returns, panel.names.len(), args[3].parse()?)?;
    let steps = args[4].parse()?;
    let threads = args[5].parse()?;
    let runs: usize = args[6].parse()?;
    for run in 0..runs + 2 {
        qp.reset();
        let start = Instant::now();
        qp.iterate(steps, threads);
        black_box(&qp);
        let ns = start.elapsed().as_nanos();
        if run >= 2 {
            let (z, y) = qp.solution();
            let hash = z.iter().chain(&y).fold(14695981039346656037u64, |h, v| {
                (h ^ v.to_bits()).wrapping_mul(1099511628211)
            });
            println!("{ns} {hash:016x}");
            if run == runs + 1 {
                let mut f = BufWriter::new(File::create(&args[2])?);
                for v in z.iter().chain(&y) {
                    f.write_all(&v.to_le_bytes())?;
                }
                f.flush()?;
            }
        }
    }
    Ok(())
}
