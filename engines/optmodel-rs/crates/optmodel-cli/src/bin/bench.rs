use optmodel_core::{kernel::Batch, panel::Panel};
use std::{
    hint::black_box,
    io::{self, BufWriter, Write},
    time::Instant,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let panel = Panel::read(args.next().ok_or("missing panel")?)?;
    let workers: usize = args.next().ok_or("missing worker count")?.parse()?;
    let w = vec![1.; panel.columns.len()];
    let cap = vec![0.04; w.len()];
    let problem = Batch::new(&panel.values, &w, &cap)?;
    let mut x = vec![0.; panel.values.len()];
    let mut t = vec![0.; panel.keys.len()];
    let mut stream = BufWriter::new(io::stdout().lock());
    for r in 0..11 {
        let start = Instant::now();
        black_box(&problem).solve(1., workers, black_box(&mut x), black_box(&mut t))?;
        let elapsed = start.elapsed().as_nanos() as u64;
        if r >= 2 {
            stream.write_all(&elapsed.to_le_bytes())?;
            for v in t.iter().chain(&x) {
                stream.write_all(&v.to_le_bytes())?;
            }
        }
    }
    stream.flush()?;
    Ok(())
}
