//! Data adapters and empirical examples. The AD engine itself is dependency-free.
use flate2::read::MultiGzDecoder;
use serde_json::Value;
use std::{
    fs::File,
    io::{BufReader, Read},
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub struct Table {
    pub names: Vec<String>,
    pub columns: Vec<Vec<f64>>,
    pub dropped: usize,
}

fn number(raw: &str) -> Result<f64> {
    let s = raw.trim();
    if s.is_empty()
        || ["NA", "N/A", "null", "nan", "."]
            .iter()
            .any(|m| s.eq_ignore_ascii_case(m))
    {
        return Ok(f64::NAN);
    }
    let value = s.parse::<f64>()?;
    if value.is_infinite() {
        return Err("infinite observation".into());
    }
    Ok(value)
}
impl Table {
    /// Read selected numeric columns. Empty selection means all except date.
    /// Drop incomplete rows jointly, preserving chronological order.
    pub fn read(path: &str, selected: &[String]) -> Result<Self> {
        let file = BufReader::new(File::open(path)?);
        let (path, input): (&str, Box<dyn Read>) = if let Some(base) = path.strip_suffix(".gz") {
            (base, Box::new(MultiGzDecoder::new(file)))
        } else {
            (path, Box::new(file))
        };
        let mut table = Self {
            names: selected.to_vec(),
            columns: vec![],
            dropped: 0,
        };
        let mut row = Vec::new();
        if path.ends_with(".json") {
            let rows: Vec<serde_json::Map<String, Value>> = serde_json::from_reader(input)?;
            if selected.is_empty() {
                for obj in &rows {
                    for key in obj.keys() {
                        if key != "date" && !table.names.contains(key) {
                            table.names.push(key.clone());
                        }
                    }
                }
            }
            table.columns = vec![vec![]; table.names.len()];
            for obj in rows {
                row.clear();
                for name in &table.names {
                    row.push(match obj.get(name) {
                        None | Some(Value::Null) => f64::NAN,
                        Some(Value::String(s)) => number(s)?,
                        Some(v) => v.as_f64().ok_or("expected a numeric field")?,
                    });
                }
                table.push(&row);
            }
        } else {
            let mut reader = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(input);
            let headers = reader.headers()?.clone();
            if selected.is_empty() {
                table.names = headers
                    .iter()
                    .filter(|&s| s != "date")
                    .map(str::to_owned)
                    .collect();
            }
            let mut index = vec![];
            for name in &table.names {
                let mut matches = headers.iter().enumerate().filter(|(_, h)| *h == name);
                index.push(
                    matches
                        .next()
                        .ok_or_else(|| format!("missing column {name}"))?
                        .0,
                );
                if matches.next().is_some() {
                    return Err(format!("duplicate header {name}").into());
                }
            }
            table.columns = vec![vec![]; index.len()];
            let mut record = csv::StringRecord::new();
            while reader.read_record(&mut record)? {
                row.clear();
                for &j in &index {
                    row.push(number(&record[j]).map_err(|e| {
                        format!(
                            "record {:?}, column {}: {e}",
                            record.position(),
                            &headers[j]
                        )
                    })?);
                }
                table.push(&row);
            }
        }
        if table.columns.first().is_none_or(Vec::is_empty) {
            return Err("no complete observations".into());
        }
        Ok(table)
    }
    fn push(&mut self, row: &[f64]) {
        if row.iter().any(|x| x.is_nan()) {
            self.dropped += 1;
            return;
        }
        for (col, &v) in self.columns.iter_mut().zip(row) {
            col.push(v);
        }
    }
}

pub mod regression;
pub mod variance;
