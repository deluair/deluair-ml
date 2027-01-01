use conicopt_core::*;
use serde_json::json;
use std::fs::File;

fn minvar(path: &str) -> Result<()> {
    let panel = Panel::read(path)?;
    let (model, rank) = panel.minimum_variance()?;
    let mut solver = Admm::new(model)?;
    let Outcome::Optimal {
        x, y, iterations, ..
    } = solver.solve()
    else {
        return Err("minimum variance QP did not converge".into());
    };
    let residuals = solver.model().residuals(&x, &y)?;
    let returns: Vec<f64> = panel
        .returns
        .chunks_exact(x.len())
        .map(|r| r.iter().zip(&x).map(|(a, b)| a * b).sum())
        .collect();
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    let variance =
        returns.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (returns.len() - 1) as f64;
    if !variance.is_finite() {
        return Err("variance overflow".into());
    }
    println!(
        "{}",
        json!({
            "dates": returns.len(), "skipped": panel.skipped, "columns": panel.names,
            "rank": rank, "weights": x, "daily_variance": variance,
            "iterations": iterations, "residuals": residuals
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: conicopt ipm|admm|simplex|crossover FILE.lp|mps|json or conicopt minvar RETURNS.csv[.gz]".into());
    }
    let path = &args[1];
    let mode = args[0].as_str();
    if mode == "minvar" {
        return minvar(path);
    }
    let json = path.ends_with(".json");
    let load = || Qp::read_json(File::open(path).map_err(|e| e.to_string())?);
    let (obj, x) = match mode {
        "simplex" | "crossover" => {
            let mut model = if json {
                LinearModel::from_qp(&load()?)?
            } else {
                LinearModel::read(path)?
            };
            let s = if mode == "simplex" {
                model.simplex(None)?
            } else {
                model.crossover()?
            };
            println!("shadow_prices {:?}", s.shadow_price);
            (s.objective, s.x)
        }
        "ipm" | "admm" => {
            let m = if json {
                Imported {
                    qp: load()?,
                    sense: 1,
                    offset: 0.,
                }
            } else {
                LinearModel::read(path)?.export()?
            };
            let (objective, x, residuals) = if mode == "ipm" {
                let s = m.qp.ipm()?;
                if s.status != SolverStatus::Solved {
                    return Err(format!("{:?}", s.status));
                }
                let y = m.qp.row_duals(&s.z)?;
                let residuals = m.qp.residuals(&s.x, &y)?;
                (s.obj_val, s.x, residuals)
            } else {
                let mut solver = Admm::new(m.qp)?;
                match solver.solve() {
                    Outcome::Optimal {
                        x, y, objective, ..
                    } => {
                        let residuals = solver.model().residuals(&x, &y)?;
                        (objective, x, residuals)
                    }
                    other => return Err(format!("{other:?}")),
                }
            };
            println!("residuals {}", json!(residuals));
            (m.offset + f64::from(m.sense) * objective, x)
        }
        _ => return Err("unknown solver".into()),
    };
    println!("objective {obj}\nx {x:?}");
    Ok(())
}
