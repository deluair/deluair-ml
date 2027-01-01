use flate2::read::MultiGzDecoder;
use serde_json::Value;
use std::{error::Error, fs::File, io::Read};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn number(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if ["", "NA", "NaN", "N/A", "null", "."]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    let v = s.parse::<f64>()?;
    if !v.is_finite() {
        return Err("nonfinite numeric field".into());
    }
    Ok(Some(v))
}

/// Stream selected CSV fields, or read a JSON array of named records.
pub fn read_rows(
    path: &str,
    names: &[String],
    mut visit: impl FnMut(&[Option<f64>]),
) -> Result<()> {
    let file = File::open(path)?;
    let reader: Box<dyn Read> = if path.ends_with(".gz") {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut fields = Vec::with_capacity(names.len());
    if path.trim_end_matches(".gz").ends_with(".json") {
        let records: Vec<serde_json::Map<String, Value>> = serde_json::from_reader(reader)?;
        for name in names {
            if !records.iter().any(|r| r.contains_key(name)) {
                return Err(format!("unknown field {name}").into());
            }
        }
        for record in records {
            fields.clear();
            for name in names {
                fields.push(match record.get(name) {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => number(s)?,
                    Some(Value::Number(v)) => Some(v.as_f64().ok_or("invalid number")?),
                    _ => return Err(format!("invalid field {name}").into()),
                });
            }
            visit(&fields);
        }
    } else {
        let mut csv = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(reader);
        let header = csv.headers()?;
        let mut cols = Vec::new();
        for name in names {
            let mut matches = header.iter().enumerate().filter(|(_, v)| *v == name);
            cols.push(
                matches
                    .next()
                    .ok_or_else(|| format!("unknown field {name}"))?
                    .0,
            );
            if matches.next().is_some() {
                return Err(format!("duplicate field {name}").into());
            }
        }
        let mut record = csv::StringRecord::new();
        while csv.read_record(&mut record)? {
            fields.clear();
            for &i in &cols {
                fields.push(number(&record[i])?);
            }
            visit(&fields);
        }
    }
    Ok(())
}
