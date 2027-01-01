//! Complete-case numeric panels. CSV or JSON records, optionally gzip compressed.
use crate::{Error, Result};
use flate2::read::MultiGzDecoder;
use serde_json::Value;
use std::{collections::BTreeSet, fs::File, io::Read, path::Path};

pub struct Panel {
    pub columns: Vec<String>,
    pub keys: Vec<String>,
    /// Row-major, excluding the key column.
    pub values: Vec<f64>,
    pub dropped: usize,
}

impl Panel {
    /// The first CSV field or JSON field named "date" identifies the row.
    /// JSON columns are sorted by name. Missing cells drop the entire row.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| Error::Backend(e.to_string()))?;
        let (reader, path): (Box<dyn Read>, _) = if path.extension().is_some_and(|x| x == "gz") {
            (Box::new(MultiGzDecoder::new(file)), path.with_extension(""))
        } else {
            (Box::new(file), path.to_owned())
        };
        let mut panel = Self {
            columns: vec![],
            keys: vec![],
            values: vec![],
            dropped: 0,
        };
        match path.extension().and_then(|e| e.to_str()) {
            Some("csv") => {
                let mut csv = csv::ReaderBuilder::new()
                    .trim(csv::Trim::All)
                    .from_reader(reader);
                let error = |e: csv::Error| Error::Backend(e.to_string());
                let header = csv.headers().map_err(error)?;
                if header.iter().any(str::is_empty)
                    || header.iter().collect::<BTreeSet<_>>().len() != header.len()
                {
                    return Err(Error::Invalid);
                }
                panel.columns = header.iter().skip(1).map(String::from).collect();
                for row in csv.records() {
                    let row = row.map_err(error)?;
                    panel.push(row.get(0).ok_or(Error::Invalid)?, row.iter().skip(1))?;
                }
            }
            Some("json") => {
                let rows: Vec<serde_json::Map<String, Value>> =
                    serde_json::from_reader(reader).map_err(|e| Error::Backend(e.to_string()))?;
                let fields: BTreeSet<_> = rows
                    .iter()
                    .flat_map(|r| r.keys())
                    .filter(|k| *k != "date")
                    .collect();
                panel.columns = fields.iter().map(|k| k.to_string()).collect();
                for row in &rows {
                    let as_text = |v: &Value| match v {
                        Value::Null => String::new(),
                        Value::String(t) => t.clone(),
                        _ => v.to_string(),
                    };
                    let key = row
                        .get("date")
                        .filter(|v| v.is_string() || v.is_number())
                        .ok_or(Error::Invalid)?;
                    let cells: Vec<_> = fields
                        .iter()
                        .map(|k| row.get(*k).map(as_text).unwrap_or_default())
                        .collect();
                    panel.push(&as_text(key), cells.iter().map(String::as_str))?;
                }
            }
            _ => return Err(Error::Invalid),
        }
        if panel.keys.is_empty()
            || panel.columns.is_empty()
            || panel.columns.iter().any(|s| s.trim().is_empty())
            || panel.keys.iter().collect::<BTreeSet<_>>().len() != panel.keys.len()
        {
            return Err(Error::Invalid);
        }
        Ok(panel)
    }

    fn push<'a>(&mut self, key: &str, cells: impl Iterator<Item = &'a str>) -> Result<()> {
        if key.trim().is_empty() {
            return Err(Error::Invalid);
        }
        let start = self.values.len();
        for cell in cells {
            let cell = cell.trim();
            if ["", "NA", "N/A", "NaN", "null", "."]
                .iter()
                .any(|s| cell.eq_ignore_ascii_case(s))
            {
                continue;
            }
            let value: f64 = cell.parse().map_err(|_| Error::Invalid)?;
            if !value.is_finite() {
                return Err(Error::Domain);
            }
            self.values.push(value);
        }
        if self.values.len() - start != self.columns.len() {
            self.dropped += 1;
            self.values.truncate(start);
        } else {
            self.keys.push(key.trim().to_owned());
        }
        Ok(())
    }
}
