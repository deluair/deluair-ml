//! File IO, assembly and output are outside the timer.
use sparsesolve_cli::{Panel, Result};
use sparsesolve_core::{ChainLdl, Csc, LuMethod, Ordering};
use std::{
    fs::File,
    hint::black_box,
    io::{BufReader, BufWriter, Read, Write},
    time::Instant,
};

fn measure(mut solve: impl FnMut(), runs: usize, batch: usize) {
    for run in 0..runs + 2 {
        let start = Instant::now();
        for _ in 0..batch {
            solve();
        }
        let ms = start.elapsed().as_secs_f64() * 1000. / batch as f64;
        if run >= 2 {
            println!("{ms}")
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let runs = args[3].parse()?;
    let batch = args[4].parse()?;
    let x = match args[1].as_str() {
        "numeric" => {
            let panel = Panel::read(&args[2], 4., 0.02)?;
            let mut x = vec![0.; panel.rhs.len()];
            let mut work = x.clone();
            measure(
                || {
                    ChainLdl::factor_solve(
                        black_box(&panel.diagonal),
                        black_box(&panel.lower),
                        black_box(&panel.rhs),
                        &mut x,
                        &mut work,
                    )
                    .unwrap();
                    black_box(&x);
                },
                runs,
                batch,
            );
            x
        }
        "chains" => {
            let panel = Panel::read(&args[2], 4., 0.02)?;
            let factor = ChainLdl::factor(panel.diagonal, panel.lower)?;
            let mut x = vec![0.; panel.rhs.len()];
            measure(
                || {
                    factor.solve_into(black_box(&panel.rhs), &mut x).unwrap();
                    black_box(&x);
                },
                runs,
                batch,
            );
            x
        }
        "network" | "parallel" => {
            const WIDTH: usize = 32;
            let mut f = BufReader::new(File::open(&args[2])?);
            let mut index = || -> Result<usize> {
                let mut buf = [0; 4];
                f.read_exact(&mut buf)?;
                Ok(u32::from_le_bytes(buf) as usize)
            };
            let n = index()?;
            let nnz = index()?;
            let p = (0..=n).map(|_| index()).collect::<Result<Vec<_>>>()?;
            let i = (0..nnz).map(|_| index()).collect::<Result<Vec<_>>>()?;
            let mut read = |len| -> Result<Vec<f64>> {
                (0..len)
                    .map(|_| {
                        let mut buf = [0; 8];
                        f.read_exact(&mut buf)?;
                        Ok(f64::from_le_bytes(buf))
                    })
                    .collect()
            };
            let a = Csc::new(n, p, i, read(nnz)?)?;
            let rhs = read(n * WIDTH)?;
            let mut x = vec![0.; rhs.len()];
            if args[1] == "parallel" {
                let blocks = sparsesolve_core::BlockLu::factor(
                    &a,
                    49,
                    Ordering::Natural,
                    LuMethod::GilbertPeierls,
                )?;
                measure(
                    || {
                        blocks
                            .solve_into(
                                black_box(rhs.as_chunks::<WIDTH>().0),
                                x.as_chunks_mut::<WIDTH>().0,
                                4,
                            )
                            .unwrap();
                        black_box(&x);
                    },
                    runs,
                    batch,
                );
            } else {
                let lu = a
                    .analyze(Ordering::Natural)
                    .lu(&a, LuMethod::GilbertPeierls)?;

                measure(
                    || {
                        x.copy_from_slice(black_box(&rhs));
                        lu.solve_interleaved(x.as_chunks_mut::<WIDTH>().0).unwrap();
                        black_box(&x);
                    },
                    runs,
                    batch,
                );
            }
            x
        }
        _ => return Err("unknown benchmark".into()),
    };
    let mut writer = BufWriter::new(File::create(&args[5])?);
    for v in x {
        writer.write_all(&v.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}
