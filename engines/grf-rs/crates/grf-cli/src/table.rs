use flate2::read::MultiGzDecoder;
use grf_core::{
    evaluation::cross_fit,
    forest::Config,
    stats::{self, Variance},
    Matrix,
};
use serde_json::{json, Value};
use std::{fs::File, io::Read};

type Result<T> = std::result::Result<T, String>;
struct Table {
    cols: Vec<Vec<f64>>,
    dropped: usize,
}
impl Table {
    fn add(&mut self, fields: impl Iterator<Item = Result<Option<f64>>>) -> Result<()> {
        let n = self.cols[0].len();
        let mut missing = false;
        for (col, field) in self.cols.iter_mut().zip(fields) {
            if let Some(v) = field? {
                col.push(v);
            } else {
                missing = true;
            }
        }
        if missing {
            for col in &mut self.cols {
                col.truncate(n);
            }
            self.dropped += 1;
        }
        Ok(())
    }
    fn read(path: &str, names: &[&str]) -> Result<Self> {
        if names.is_empty() || names.contains(&"") {
            return Err("expected column names".into());
        }
        let mut table = Table {
            cols: vec![vec![]; names.len()],
            dropped: 0,
        };
        let file = File::open(path).map_err(|e| e.to_string())?;
        let input: Box<dyn Read> = if path.ends_with(".gz") {
            Box::new(MultiGzDecoder::new(file))
        } else {
            Box::new(file)
        };
        if path.trim_end_matches(".gz").ends_with(".json") {
            let rows: Vec<Value> = serde_json::from_reader(input).map_err(|e| e.to_string())?;
            for row in rows {
                let obj = row.as_object().ok_or("expected JSON array of objects")?;
                table.add(names.iter().map(|name| {
                    match obj.get(*name) {
                        None | Some(Value::Null) => Ok(None),
                        Some(Value::String(s)) => number(s),
                        Some(v) => v
                            .as_f64()
                            .map(Some)
                            .ok_or_else(|| format!("expected number in {name}")),
                    }
                }))?;
            }
        } else {
            let mut csv = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(input);
            let headers = csv.headers().map_err(|e| e.to_string())?;
            let idx = names
                .iter()
                .map(|name| {
                    let mut hits = headers.iter().enumerate().filter(|(_, h)| h == name);
                    let (i, _) = hits
                        .next()
                        .ok_or_else(|| format!("missing column {name}"))?;
                    if hits.next().is_some() {
                        return Err(format!("duplicate column {name}"));
                    }
                    Ok(i)
                })
                .collect::<Result<Vec<_>>>()?;
            for row in csv.records() {
                let row = row.map_err(|e| e.to_string())?;
                table.add(idx.iter().map(|&i| number(&row[i])))?;
            }
        }
        if table.cols[0].is_empty() {
            return Err("no complete rows".into());
        }
        Ok(table)
    }
}
fn number(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if ["", "na", "nan", "n/a", "null", "."]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(Some)
        .ok_or_else(|| format!("invalid number {s}"))
}

pub fn run(a: &[String]) -> Result<()> {
    if !(5..=7).contains(&a.len()) {
        return Err("usage: grf analyze FILE Y W X1,X2,... [TREES [CLUSTER]]".into());
    }
    let mut names: Vec<_> = a[4].split(',').collect();
    let p = names.len();
    names.extend([a[2].as_str(), a[3].as_str()]);
    if let Some(id) = a.get(6) {
        names.push(id);
    }
    let table = Table::read(&a[1], &names)?;
    let d = &table.cols;
    let (y, w) = (&d[p], &d[p + 1]);
    let n = y.len();
    let clusters = d
        .get(p + 2)
        .map(|ids| {
            ids.iter()
                .map(|&v| {
                    if !(0. ..=9007199254740991.).contains(&v) || v.fract() != 0. {
                        return Err("expected nonnegative integer cluster");
                    }
                    Ok(v as usize)
                })
                .collect::<grf_core::Result<Vec<_>>>()
        })
        .transpose()?;
    let c = clusters.as_deref();
    let variance = if c.is_some() {
        Variance::CRV1
    } else {
        Variance::HC3
    };
    let trees = a
        .get(5)
        .map_or(Ok(256), |v| v.parse())
        .map_err(|_| "invalid trees")?;
    let x = d[..p].concat();
    let cfg = Config {
        trees,
        min_leaf: 20,
        seed: 2026,
        ..Config::default()
    };
    let pred = cross_fit(Matrix::new(&x, n)?, y, w, c, cfg, 2, 0.02)?;
    let (m, e, t) = (&pred.outcome, &pred.propensity, &pred.cate);
    let mut mu0 = Vec::with_capacity(n);
    let mut mu1 = Vec::with_capacity(n);
    let mut yr = Vec::with_capacity(n);
    let mut wr = Vec::with_capacity(n);
    for i in 0..n {
        mu0.push(m[i] - e[i] * t[i]);
        mu1.push(m[i] + (1. - e[i]) * t[i]);
        yr.push(y[i] - m[i]);
        wr.push(w[i] - e[i]);
    }
    let ate = stats::average_treatment_effect(y, w, e, &mu0, &mu1, c, variance)?;
    let scores = stats::dr_scores(y, w, e, &mu0, &mu1)?;
    let rate = stats::rate(t, &scores, c)?;
    let cal = stats::test_calibration(&yr, &wr, t, c, variance);
    let design = [vec![1.; n], x].concat();
    let blp = stats::best_linear_projection(Matrix::new(&design, n)?, &scores, c, variance)?;
    let means = [0., 1.].map(|arm| {
        y.iter()
            .zip(w)
            .filter(|(_, a)| **a == arm)
            .map(|(v, _)| v)
            .sum::<f64>()
            / w.iter().filter(|&&a| a == arm).count() as f64
    });
    let result = json!({"rows":n,"dropped":table.dropped,"trees":trees,"treated":w.iter().sum::<f64>(), "means":means,
        "ate":ate.estimate,"se":ate.se,"max_ipw":ate.max_ipw,"clipped":pred.clipped,"min_overlap":ate.min_overlap,
        "calibration":match cal{Ok(r)=>json!({"coefficients":r.fit.coefficients,"se":r.fit.se,"p":r.p_value}),Err(msg)=>json!({"unavailable":msg})},
        "autoc":[rate.autoc,rate.autoc_se],"qini":[rate.qini,rate.qini_se],
        "blp":{"rank":blp.rank,"units":blp.units,"max_leverage":blp.max_leverage,"condition":blp.condition,"features":&names[..p],"coefficients":blp.coefficients,"se":blp.se},
        "predictions":{"m":m,"e":e,"tau":t}});
    println!("{result}");
    Ok(())
}
