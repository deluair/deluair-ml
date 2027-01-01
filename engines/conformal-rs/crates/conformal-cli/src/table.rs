use super::*;
use flate2::read::MultiGzDecoder;
use serde_json::{Value, json};
use std::{collections::HashSet, fs::File, io::Read};

pub struct Table {
    pub rows: Vec<Vec<f64>>,
    dropped: usize,
}

fn value(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if s.is_empty()
        || s == "."
        || ["na", "nan", "null", "n/a"]
            .iter()
            .any(|x| s.eq_ignore_ascii_case(x))
    {
        Ok(None)
    } else {
        num(s).map(Some)
    }
}
impl Table {
    pub fn read(path: &str, names: &[String]) -> Result<Self> {
        if names.is_empty() || names.iter().any(String::is_empty) {
            return Err("specify column names");
        }
        let file = File::open(path).map_err(|_| "cannot open data file")?;
        let (path, reader): (&str, Box<dyn Read>) = match path.strip_suffix(".gz") {
            Some(p) => (p, Box::new(MultiGzDecoder::new(file))),
            None => (path, Box::new(file)),
        };
        let mut rows = vec![];
        let mut dropped = 0;
        let mut append =
            |fields: Vec<Option<f64>>| match fields.into_iter().collect::<Option<Vec<_>>>() {
                Some(row) => rows.push(row),
                None => dropped += 1,
            };
        if path.ends_with(".json") {
            let items: Vec<Value> =
                serde_json::from_reader(reader).map_err(|_| "expected JSON array of records")?;
            let mut seen = vec![false; names.len()];
            for record in items {
                let obj = record.as_object().ok_or("expected JSON object")?;
                append(
                    names
                        .iter()
                        .enumerate()
                        .map(|(j, k)| {
                            seen[j] |= obj.contains_key(k);
                            match obj.get(k) {
                                Some(Value::Number(v)) => {
                                    v.as_f64().map(Some).ok_or("invalid JSON number")
                                }
                                Some(Value::String(s)) => value(s),
                                Some(Value::Null) | None => Ok(None),
                                _ => Err("expected numeric field"),
                            }
                        })
                        .collect::<Result<_>>()?,
                );
            }
            if seen.contains(&false) {
                return Err("unknown JSON column");
            }
        } else if path.ends_with(".csv") {
            let mut csv = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(reader);
            let header = csv.headers().map_err(|_| "invalid CSV header")?;
            if header.iter().collect::<HashSet<_>>().len() != header.len() {
                return Err("duplicate CSV headers");
            }
            let ids = names
                .iter()
                .map(|name| {
                    header
                        .iter()
                        .position(|k| k == name)
                        .ok_or("unknown CSV column")
                })
                .collect::<Result<Vec<_>>>()?;
            for record in csv.records() {
                let record = record.map_err(|_| "invalid CSV record")?;
                append(
                    ids.iter()
                        .map(|&i| value(&record[i]))
                        .collect::<Result<_>>()?,
                );
            }
        } else {
            return Err("expected .csv or .json, optionally .gz");
        }
        if rows.is_empty() {
            return Err("no complete observations");
        }
        if dropped > 0 {
            eprintln!("dropped {dropped} incomplete rows");
        }
        Ok(Self { rows, dropped })
    }
}

fn endpoint(x: f64) -> Value {
    if x.is_infinite() {
        json!(x.to_string())
    } else {
        json!(x)
    }
}

pub fn regression(method: &str, alpha: f64, args: &[String]) -> Result<()> {
    let [path, train, cal, se, y, features @ ..] = args else {
        return Err(HELP);
    };
    let n = train
        .parse::<usize>()
        .map_err(|_| "invalid training count")?;
    let m = cal
        .parse::<usize>()
        .map_err(|_| "invalid calibration count")?;
    let split = n.checked_add(m).ok_or("invalid split")?;
    if features.contains(y) {
        return Err("outcome cannot be a predictor");
    }
    let mut names = vec![y.clone()];
    names.extend_from_slice(features);
    let (kind, option) = se.split_once(':').unwrap_or((se, ""));
    let cluster = matches!(kind, "crv1" | "crv2" | "crv3");
    if cluster {
        names.push(option.to_owned());
    }
    let table = Table::read(path, &names)?;
    if n == 0 || split >= table.rows.len() || (method == "ols") != (m > 0) {
        return Err("need train, calibration (zero for loo) and holdout rows");
    }
    let mut rows = table.rows;
    let mut ids = vec![];
    for row in &mut rows {
        if cluster {
            let id = row.pop().unwrap();
            if id.fract() != 0. || id.abs() >= (1u64 << 53) as f64 {
                return Err("expected exact integer cluster labels");
            }
            ids.push(id as i64);
        }
    }
    let outcome: Vec<_> = rows
        .iter_mut()
        .map(|row| std::mem::replace(&mut row[0], 1.))
        .collect();
    let fit = Ols::fit(
        conformal_core::Design::from_fn(n, 1 + features.len(), |i, j| rows[i][j]),
        &outcome[..n],
    )?;
    use StandardErrors::*;
    let param = || {
        option
            .parse::<usize>()
            .map_err(|_| "invalid lag or draw count")
    };
    let uncertainty = match kind {
        "hc0" | "hc1" | "hc2" | "hc3" if se.contains(':') => return Err("unexpected SE argument"),
        "hc0" => Hc0,
        "hc1" => Hc1,
        "hc2" => Hc2,
        "hc3" => Hc3,
        "hac" => Hac(param()?),
        "crv1" => Crv1(&ids[..n]),
        "crv2" => Crv2(&ids[..n]),
        "crv3" => Crv3(&ids[..n]),
        "bootstrap" => Bootstrap {
            draws: param()?,
            seed: 0,
        },
        _ => return Err("unknown SE method"),
    };
    let mut result = json!({
        "train": n, "calibration": m, "holdout": rows.len()-split, "dropped": table.dropped,
        "alpha": alpha, "outcome": y, "features": features, "rank": fit.rank(),
        "max_leverage": fit.leverage().iter().copied().fold(0., f64::max),
        "coefficients": fit.coefficients(), "se_method": se,
        "standard_errors": fit.standard_errors(uncertainty)?
    });
    let mut metrics = [(0usize, 0.); 2];
    let mut first = vec![];
    let mut record = |i: usize, j: usize, b: Interval| {
        metrics[j].0 += usize::from(b.contains(outcome[i]));
        metrics[j].1 += (b.upper - b.lower).max(0.);
        if i == split {
            first.push(json!([endpoint(b.lower), endpoint(b.upper)]));
        }
    };
    let methods: &[&str] = if method == "ols" {
        let mut scores = (n..split)
            .map(|i| Ok((outcome[i] - fit.predict(&rows[i])?).abs()))
            .collect::<Result<Vec<_>>>()?;
        let q = quantile(&mut scores, alpha)?;
        result["radius"] = endpoint(q);
        for (i, row) in rows.iter().enumerate().skip(split) {
            let p = fit.predict(row)?;
            record(i, 0, band(p, p).calibrated(q)?);
        }
        &["split"]
    } else {
        let mut loo = fit.jackknife()?;
        for (i, row) in rows.iter().enumerate().skip(split) {
            let (plus, minmax) = loo.predict(row, alpha)?;
            record(i, 0, plus);
            record(i, 1, minmax);
        }
        &["jackknife_plus", "minmax"]
    };
    let count = (rows.len() - split) as f64;
    for (j, &key) in methods.iter().enumerate() {
        result[key] = json!({
            "covered": metrics[j].0, "coverage": metrics[j].0 as f64/count,
            "mean_width": endpoint(metrics[j].1/count), "first_interval": first[j]
        });
    }
    println!("{result}");
    Ok(())
}
