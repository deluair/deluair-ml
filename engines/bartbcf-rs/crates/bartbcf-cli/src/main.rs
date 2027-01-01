use bartbcf_core::{Config, Data, Family, adjust, fit};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, Read, Write},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn parse_cell(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if s.is_empty()
        || ["NA", "NaN", "null", "N/A", "."]
            .iter()
            .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    let value = s.parse::<f64>()?;
    if !value.is_finite() {
        return Err("infinite number".into());
    }
    Ok(Some(value))
}

fn read_rows(
    input: impl Read,
    format: &str,
    names: &[String],
    drop_missing: bool,
) -> Result<Vec<Vec<f64>>> {
    let mut rows = Vec::new();
    let mut width = None;
    let mut dropped = 0;
    let mut push = |values: Vec<Option<f64>>| -> Result<()> {
        if *width.get_or_insert(values.len()) != values.len() {
            return Err("ragged rows".into());
        }
        if values.contains(&None) {
            if !drop_missing {
                return Err(
                    "missing value in selected fields, use --drop-missing to omit incomplete rows"
                        .into(),
                );
            }
            dropped += 1;
        } else {
            rows.push(values.into_iter().flatten().collect());
        }
        Ok(())
    };
    match format {
        "csv" => {
            let mut csv = csv::ReaderBuilder::new()
                .has_headers(!names.is_empty())
                .trim(csv::Trim::All)
                .from_reader(input);
            let header = csv.headers()?;
            let ids = if names.is_empty() {
                (0..header.len()).collect::<Vec<_>>()
            } else {
                names
                    .iter()
                    .map(|name| {
                        let mut matches = header.iter().enumerate().filter(|(_, h)| h == name);
                        let (i, _) = matches
                            .next()
                            .ok_or_else(|| format!("missing column {name}"))?;
                        if matches.next().is_some() {
                            return Err(format!("ambiguous column {name}"));
                        }
                        Ok(i)
                    })
                    .collect::<std::result::Result<Vec<_>, String>>()?
            };
            for row in csv.records() {
                let row = row?;
                push(
                    ids.iter()
                        .map(|&i| parse_cell(&row[i]))
                        .collect::<Result<_>>()?,
                )?;
            }
        }
        "json" => {
            let records: Vec<Value> = serde_json::from_reader(input)?;
            for row in &records {
                let cells = if names.is_empty() {
                    row.as_array()
                        .ok_or("expected row array or --columns")?
                        .iter()
                        .collect::<Vec<_>>()
                } else {
                    names
                        .iter()
                        .map(|n| row.get(n).ok_or("missing JSON key"))
                        .collect::<std::result::Result<Vec<_>, _>>()?
                };
                push(
                    cells
                        .into_iter()
                        .map(|cell| match cell {
                            Value::Null => Ok(None),
                            Value::String(s) => parse_cell(s),
                            _ => Ok(Some(cell.as_f64().ok_or("expected numeric cell")?)),
                        })
                        .collect::<Result<_>>()?,
                )?;
            }
        }
        _ => return Err("format must be csv or json".into()),
    }
    if dropped > 0 {
        eprintln!("omitted {dropped} incomplete rows");
    }
    if rows.is_empty() {
        return Err("no complete rows".into());
    }
    Ok(rows)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args
        .next()
        .ok_or("expected gaussian, logit, probit, survival, bcf or adjust")?;
    let mut cfg = Config::default();
    let (mut clustered, mut estimate, mut drop_missing, mut standardize, mut summary) =
        (false, false, false, false, false);
    let mut names = vec![];
    let mut file = None;
    let mut format = None;
    let mut lag = None;
    let mut bootstrap = 0;
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or("missing option value");
        match arg.as_str() {
            "--input" => file = Some(value()?),
            "--format" => format = Some(value()?),
            "--columns" => names = value()?.split(',').map(|n| n.trim().to_string()).collect(),
            "--drop-missing" => drop_missing = true,
            "--standardize" => standardize = true,
            "--summary" => summary = true,
            "--estimate-propensity" => estimate = true,
            "--cluster" => clustered = true,
            "--hac" => lag = Some(value()?.parse()?),
            "--bootstrap" => bootstrap = value()?.parse()?,
            "--xbart" => cfg.xbart = true,
            "--draws" => cfg.draws = value()?.parse()?,
            "--burn" => cfg.burn = value()?.parse()?,
            "--chains" => cfg.chains = value()?.parse()?,
            "--seed" => cfg.seed = value()?.parse()?,
            "--trees" => cfg.mean.trees = value()?.parse()?,
            "--effect-trees" => cfg.effect.trees = value()?.parse()?,
            "--variance-trees" => cfg.variance_trees = value()?.parse()?,
            "--min-leaf" => cfg.min_leaf = value()?.parse()?,
            "--depth" => cfg.depth = value()?.parse()?,
            "--cuts" => cfg.cuts = value()?.parse()?,
            "--mtry" => cfg.mtry = value()?.parse()?,
            "--warmup" => cfg.warmup = value()?.parse()?,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    if (estimate || summary) && mode != "bcf"
        || standardize && !matches!(mode.as_str(), "gaussian" | "bcf")
        || (lag.is_some() || bootstrap > 0) && mode != "adjust"
    {
        return Err("option incompatible with mode".into());
    }
    let input: Box<dyn Read> = if let Some(path) = &file {
        Box::new(std::fs::File::open(path)?)
    } else {
        Box::new(io::stdin().lock())
    };
    let fmt = format
        .as_deref()
        .unwrap_or(if file.is_some_and(|s| s.ends_with(".json")) {
            "json"
        } else {
            "csv"
        });
    let rows = read_rows(input, fmt, &names, drop_missing)?;
    let lead = match mode.as_str() {
        "bcf" if !estimate => 3,
        "survival" | "bcf" | "adjust" => 2,
        "gaussian" | "probit" | "logit" => 1,
        _ => return Err("unknown family".into()),
    };
    let start = lead + usize::from(clustered);
    if rows[0].len() <= start {
        return Err("need leading fields and at least one covariate".into());
    }
    let (mut x, mut y, mut z, mut pi, mut event, mut g) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut ids = HashMap::new();
    for row in rows {
        y.push(row[0]);
        if mode == "bcf" || mode == "adjust" {
            z.push(row[1]);
        }
        if lead == 3 {
            pi.push(row[2]);
        }
        if mode == "survival" {
            event.push(match row[1] {
                0. => false,
                1. => true,
                _ => return Err("event must be 0 or 1".into()),
            });
        }
        if clustered {
            let id = row[lead];
            if id.fract() != 0. || id.abs() > 9007199254740991. {
                return Err("cluster IDs must be exactly representable integers".into());
            }
            let next = ids.len();
            g.push(*ids.entry(id as i64).or_insert(next));
        }
        x.extend_from_slice(&row[start..]);
    }
    let cluster = clustered.then_some(g.as_slice());
    if mode == "adjust" {
        let a = adjust::adjust(&x, &y, &z, cluster, lag, bootstrap, cfg.seed)?;
        println!(
            "{}",
            json!({"rows":y.len(),"coefficient":a.coefficient,"rank":a.rank,"hc0_to_hc3":a.hc,"crv1_to_crv3":a.crv,"hac":a.hac,"bootstrap":a.bootstrap})
        );
        return Ok(());
    }
    if estimate {
        pi = adjust::propensity(&x, &z)?;
    }
    let (center, scale) = if standardize {
        let avg = y.iter().sum::<f64>() / y.len() as f64;
        let sd = (y.iter().map(|a| (a - avg).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
        if !sd.is_finite() || sd <= 0. {
            return Err("invalid outcome scale".into());
        }
        for v in &mut y {
            *v = (*v - avg) / sd;
        }
        (avg, sd)
    } else {
        (0., 1.)
    };
    let family = match mode.as_str() {
        "bcf" => Family::Bcf {
            z: &z,
            propensity: &pi,
        },
        "gaussian" => Family::Gaussian,
        "probit" => Family::Probit,
        "logit" => Family::Logit,
        "survival" => Family::Survival { event: &event },
        _ => unreachable!(),
    };
    let post = fit(
        Data {
            x: &x,
            y: &y,
            family,
            cluster,
        },
        cfg,
    )?;
    if mode == "bcf" {
        let ci = post.ate(0.95)?;
        let diag = post
            .diagnostics(&[])
            .map(|d| json!({"split_rhat":d.split_rhat,"ess":d.ess,"mcse":scale*d.mcse}));
        let v = json!({"rows":y.len(),"approximate":post.approximate,"ate":scale*ci.mean,"lower95":scale*ci.lower,"upper95":scale*ci.upper,"diagnostics":diag,"propensity_min":pi.iter().copied().fold(1.,f64::min),"propensity_max":pi.iter().copied().fold(0.,f64::max)});
        if summary {
            println!("{v}");
            return Ok(());
        }
        eprintln!("{v}");
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "chain,draw,row,mu,tau,sigma")?;
    for (j, d) in post.samples.iter().enumerate() {
        for i in 0..y.len() {
            write!(
                out,
                "{},{},{},{},",
                d.chain,
                j % cfg.draws,
                i,
                center + scale * d.mu[i]
            )?;
            if let Some(a) = d.tau.get(i) {
                write!(out, "{}", scale * a)?;
            }
            writeln!(out, ",{}", scale * d.sigma[i])?;
        }
    }
    out.flush()?;
    Ok(())
}
