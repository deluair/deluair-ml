use mgcv_core::{fit_with_inference, Criterion, Family, Inference, Optimizer, Options, Term};
use serde_json::{json, Value};
use std::str::FromStr;
use std::{
    collections::HashMap,
    io::{self, Read},
};
fn parse<T: FromStr>(s: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("invalid value {s}"))
}
fn family(s: &str) -> Result<Family, String> {
    use Family::*;
    Ok(match s.split(':').collect::<Vec<_>>().as_slice() {
        ["gaussian"] => Gaussian,
        ["binomial"] => Binomial,
        ["poisson"] => Poisson,
        ["cox"] => Cox,
        ["nb", t] => NegativeBinomial { theta: parse(t)? },
        ["gamma", k] => Gamma { shape: parse(k)? },
        ["beta", p] => Beta {
            precision: parse(p)?,
        },
        ["tweedie", p, d] => Tweedie {
            power: parse(p)?,
            dispersion: parse(d)?,
        },
        ["quantile", t, s, l] => Quantile {
            tau: parse(t)?,
            scale: parse(s)?,
            smoothing: parse(l)?,
        },
        _ => return Err(format!("invalid family {s}")),
    })
}
fn term(s: &str) -> Result<Term, String> {
    use Term::*;
    if let Some((name, rest)) = s.split_once('=') {
        let margins = rest.split('+').map(term).collect::<Result<_, _>>()?;
        return match name {
            "te" => Ok(Te(margins)),
            "ti" => Ok(Ti(margins)),
            _ => Err("expected te or ti".into()),
        };
    }
    Ok(match s.split(':').collect::<Vec<_>>().as_slice() {
        ["re", i, k] => RandomIntercept(parse(i)?, parse(k)?),
        ["linear", i] => Linear(parse(i)?),
        ["tp", cols, k] => Tp(
            cols.split(',').map(parse).collect::<Result<_, _>>()?,
            parse(k)?,
        ),
        ["cr", i, k] => Cr(parse(i)?, parse(k)?),
        ["cc", i, k] => Cc(parse(i)?, parse(k)?),
        ["bs", i, k] => Bs(parse(i)?, parse(k)?),
        ["mrf", i, k, e] => Mrf {
            column: parse(i)?,
            levels: parse(k)?,
            edges: e
                .split(',')
                .map(|pair| {
                    let (a, b) = pair.split_once('-').ok_or("invalid edge")?;
                    Ok((parse(a)?, parse(b)?))
                })
                .collect::<Result<_, String>>()?,
        },
        _ => return Err(format!("invalid term {s}")),
    })
}
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let f = family(
        &args
            .next()
            .ok_or("usage: mgcv-cli FAMILY reml|ml|gcv TERMS... < numeric.csv")?,
    )?;
    let mut opts = Options {
        criterion: match args.next().as_deref() {
            Some("reml") => Criterion::Reml,
            Some("ml") => Criterion::Ml,
            Some("gcv") => Criterion::Gcv,
            _ => return Err("expected reml, ml or gcv".into()),
        },
        ..Options::default()
    };
    let mut terms = vec![];
    let mut input = None;
    let mut columns = None;
    let mut json_input = false;
    let mut strict = false;
    let mut se = String::from("posterior");
    for s in args {
        if s == "--bfgs" {
            opts.optimizer = Optimizer::Bfgs
        } else if s == "--strict" {
            strict = true;
        } else if s == "--json" {
            json_input = true;
        } else if let Some(path) = s.strip_prefix("--input=") {
            input = Some(path.to_owned());
        } else if let Some(names) = s.strip_prefix("--columns=") {
            let names: Vec<_> = names.split(',').map(|v| v.trim().to_owned()).collect();
            if names
                .iter()
                .enumerate()
                .any(|(i, v)| v.is_empty() || names[..i].contains(v))
            {
                return Err("expected distinct column names".into());
            }
            columns = Some(names);
        } else if let Some(method) = s.strip_prefix("--se=") {
            se = method.to_owned();
        } else if let Some(size) = s.strip_prefix("--chunk=") {
            opts.chunk_size = parse(size)?;
        } else if let Some(l) = s.strip_prefix("--lambda=") {
            opts.fixed_lambda = Some(l.split(',').map(parse).collect::<Result<_, _>>()?)
        } else if let Some(d) = s.strip_prefix("--grid=") {
            let (i, k) = d.split_once(':').ok_or("expected column:bins")?;
            opts.discrete.push((parse(i)?, parse(k)?))
        } else {
            terms.push(term(&s)?)
        }
    }
    let reader: Box<dyn Read> = match input {
        Some(path) => {
            json_input |= path.ends_with(".json");
            Box::new(std::fs::File::open(&path).map_err(|e| format!("{path}: {e}"))?)
        }
        None => Box::new(io::stdin().lock()),
    };
    let cox = matches!(f, Family::Cox);
    let cluster = matches!(se.as_str(), "crv1" | "crv2" | "crv3");
    let mut sample = Sample {
        cox,
        cluster,
        strict,
        ..Default::default()
    };
    if json_input {
        sample.json(reader, columns.as_deref())?;
    } else {
        sample.csv(reader, columns.as_deref())?;
    }
    use Inference::*;
    let method = match se.split(':').collect::<Vec<_>>().as_slice() {
        ["posterior"] => Posterior,
        ["hc0"] => Hc0,
        ["hc1"] => Hc1,
        ["hc2"] => Hc2,
        ["hc3"] => Hc3,
        ["crv1"] => Crv1(&sample.ids),
        ["crv2"] => Crv2(&sample.ids),
        ["crv3"] => Crv3(&sample.ids),
        ["hac", lags] => Hac(parse(lags)?),
        ["bootstrap", draws, seed] => Multiplier {
            draws: parse(draws)?,
            seed: parse(seed)?,
        },
        _ => return Err("unknown standard error method".into()),
    };
    let m = fit_with_inference(
        &sample.x,
        &sample.y,
        cox.then_some(sample.events.as_slice()),
        &terms,
        f,
        &opts,
        method,
    )?;
    println!(
        "{}",
        json!({
            "coefficients":m.coefficients,"lambda":m.lambda,"edf":m.edf,"objective":m.objective,
            "scale":m.scale,"standard_errors":m.standard_errors(),"se_method":se,
            "nobs":sample.y.len(),"omitted":sample.records-sample.y.len(),"groups":m.groups,
            "rank":m.rank,"aliases":m.coefficients.len()-m.rank,"outer_iterations":m.outer_iterations,
            "residual_df":sample.y.len() as f64-m.edf
        })
    );
    Ok(())
}

#[derive(Default)]
struct Sample {
    cox: bool,
    cluster: bool,
    strict: bool,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    events: Vec<bool>,
    ids: Vec<usize>,
    labels: HashMap<String, usize>,
    records: usize,
    values: Vec<f64>,
}

fn missing(v: &str) -> bool {
    matches!(v, "" | ".")
        || ["NA", "N/A", "NaN", "null"]
            .iter()
            .any(|s| s.eq_ignore_ascii_case(v))
}

impl Sample {
    fn push(&mut self, fields: &[&str]) -> Result<(), String> {
        self.records += 1;
        let i = self.records;
        let start = 1 + usize::from(self.cox);
        if fields.len() <= start + usize::from(self.cluster) {
            return Err(format!("record {i}: missing predictor"));
        }
        let end = fields.len() - usize::from(self.cluster);
        if i == 1 {
            self.x = vec![vec![]; end - start];
        }
        if end - start != self.x.len() {
            return Err(format!("record {i}: ragged input"));
        }
        self.values.clear();
        let mut omit = false;
        for (j, v) in fields.iter().enumerate() {
            if missing(v) {
                omit = true;
                continue;
            }
            if j == end {
                continue;
            }
            let value = v
                .parse::<f64>()
                .map_err(|_| format!("record {i}: invalid number in field {}", j + 1))?;
            if !value.is_finite() {
                return Err(format!("record {i}: nonfinite number"));
            }
            if self.cox && j == 1 && !matches!(value, 0.0 | 1.0) {
                return Err(format!("record {i}: expected Cox event 0 or 1"));
            }
            self.values.push(value);
        }
        if omit {
            return if self.strict {
                Err(format!("record {i}: missing value"))
            } else {
                Ok(())
            };
        }
        self.y.push(self.values[0]);
        if self.cox {
            self.events.push(self.values[1] == 1.);
        }
        for (col, &v) in self.x.iter_mut().zip(&self.values[start..]) {
            col.push(v);
        }
        if self.cluster {
            let id = self.labels.len();
            let key = fields[end];
            let id = if let Some(&v) = self.labels.get(key) {
                v
            } else {
                self.labels.insert(key.to_owned(), id);
                id
            };
            self.ids.push(id);
        }
        Ok(())
    }
    fn csv(&mut self, reader: impl Read, names: Option<&[String]>) -> Result<(), String> {
        let mut csv = csv::ReaderBuilder::new()
            .has_headers(names.is_some())
            .trim(csv::Trim::All)
            .from_reader(reader);
        let headers = csv.headers().map_err(|e| e.to_string())?;
        let mut indices: Vec<_> = (0..headers.len()).collect();
        if let Some(names) = names {
            indices.clear();
            for key in names {
                let mut positions = headers.iter().enumerate().filter(|(_, s)| s == key);
                let (j, _) = positions
                    .next()
                    .ok_or_else(|| format!("unknown field {key}"))?;
                if positions.next().is_some() {
                    return Err(format!("duplicate field {key}"));
                }
                indices.push(j);
            }
        }
        let mut record = csv::StringRecord::new();
        while csv.read_record(&mut record).map_err(|e| e.to_string())? {
            let mut values = [""; 64];
            if indices.len() <= values.len() {
                for (v, &i) in values.iter_mut().zip(&indices) {
                    *v = &record[i];
                }
                self.push(&values[..indices.len()])?;
            } else {
                self.push(&indices.iter().map(|&i| &record[i]).collect::<Vec<_>>())?;
            }
        }
        Ok(())
    }
    fn json(&mut self, reader: impl Read, names: Option<&[String]>) -> Result<(), String> {
        let rows: Vec<Value> = serde_json::from_reader(reader).map_err(|e| e.to_string())?;
        if let Some(names) = names {
            for key in names {
                if !rows.iter().any(|r| r.get(key).is_some()) {
                    return Err(format!("unknown field {key}"));
                }
            }
        }
        for row in rows {
            let fields: Vec<_> = match (&row, names) {
                (Value::Array(v), None) => v.iter().collect(),
                (Value::Object(m), Some(keys)) => keys
                    .iter()
                    .map(|k| m.get(k).unwrap_or(&Value::Null))
                    .collect(),
                _ => return Err("expected JSON arrays, or objects with --columns".into()),
            };
            let strings = fields
                .iter()
                .map(|v| match v {
                    Value::Number(n) => Ok(n.to_string()),
                    Value::String(s) => Ok(s.trim().to_owned()),
                    Value::Null => Ok(String::new()),
                    _ => Err("expected JSON number, string or null"),
                })
                .collect::<Result<Vec<_>, _>>()?;
            self.push(&strings.iter().map(String::as_str).collect::<Vec<_>>())?;
        }
        Ok(())
    }
}
