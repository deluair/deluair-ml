//! Formula-scoped complete cases for CSV, compressed CSV and inline JSON.

use crate::{parse_formula, DataFrame, GlmmSpec, JsonValue, Likelihood, NutsError, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

fn invalid(e: impl std::fmt::Display) -> NutsError {
    NutsError::InvalidInput(e.to_string())
}

fn missing(v: &str) -> bool {
    v.is_empty()
        || ["NA", "NaN", "null", "N/A", "."]
            .iter()
            .any(|s| v.eq_ignore_ascii_case(s))
}

impl GlmmSpec {
    fn columns(&self) -> Result<BTreeMap<String, bool>> {
        let main = parse_formula(&self.formula)?;
        let mut cols = BTreeMap::new();
        if let Some((time, event)) = &main.surv_cols {
            cols.insert(time.clone(), true);
            cols.insert(event.clone(), true);
        } else {
            cols.insert(main.lhs.clone(), true);
            if matches!(
                self.likelihood,
                Likelihood::ExponentialSurvival | Likelihood::WeibullSurvival | Likelihood::CoxPH
            ) {
                cols.insert("event".into(), true);
            }
        }
        if self.likelihood == Likelihood::BinomialLogit {
            cols.insert(
                main.trials_col.clone().unwrap_or_else(|| "trials".into()),
                true,
            );
        }
        let aux = self.aux_formula.as_deref().map(parse_formula).transpose()?;
        for formula in std::iter::once(main).chain(aux) {
            for term in formula
                .fixed_terms
                .iter()
                .chain(formula.random_terms.iter().flat_map(|r| &r.slopes))
            {
                for part in term.split(':') {
                    cols.insert(part.trim().to_owned(), true);
                }
            }
            for r in formula.random_terms {
                for name in r.group.split(':') {
                    cols.entry(name.trim().to_owned()).or_insert(false);
                }
            }
        }
        Ok(cols)
    }

    /// Read only model columns. Return the complete cases and number of omitted rows.
    /// Relative CSV paths resolve against the directory containing the specification.
    pub fn read_data(&self, data: &JsonValue, base: &Path) -> Result<(DataFrame, usize)> {
        let data = data.as_object()?;
        let cols = self.columns()?;
        let mut df = DataFrame::default();
        for (name, numeric) in &cols {
            if *numeric {
                df.numeric.insert(name.clone(), Vec::new());
            } else {
                df.categorical.insert(name.clone(), Vec::new());
            }
        }
        let mut dropped = 0;
        let mut append = |record: &csv::StringRecord, indices: &[usize]| -> Result<()> {
            if indices.iter().any(|&i| missing(&record[i])) {
                dropped += 1;
                return Ok(());
            }
            for ((name, numeric), &i) in cols.iter().zip(indices) {
                let value = &record[i];
                if *numeric {
                    let x = value
                        .parse::<f64>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| {
                            invalid(format!(
                                "invalid numeric value in '{name}', record {}",
                                df.nrows + dropped + 1
                            ))
                        })?;
                    if let Some(col) = df.numeric.get_mut(name) {
                        col.push(x);
                    }
                } else if let Some(col) = df.categorical.get_mut(name) {
                    col.push(value.to_owned());
                }
            }
            df.nrows += 1;
            Ok(())
        };
        if let Some(path) = data.get("csv") {
            if data.len() != 1 {
                return Err(invalid("specify CSV or inline data exclusively"));
            }
            let path = base.join(path.as_str()?);
            let file = std::fs::File::open(&path)
                .map_err(|e| invalid(format!("{}: {e}", path.display())))?;
            let stream: Box<dyn Read> = if path.extension().is_some_and(|s| s == "gz") {
                Box::new(flate2::read::MultiGzDecoder::new(file))
            } else {
                Box::new(file)
            };
            let mut reader = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(stream);
            let header = reader.headers().map_err(invalid)?;
            if header.iter().collect::<BTreeSet<_>>().len() != header.len() {
                return Err(invalid("duplicate CSV header"));
            }
            let indices = cols
                .keys()
                .map(|name| {
                    header
                        .iter()
                        .position(|s| s == name)
                        .ok_or_else(|| invalid(format!("missing CSV column '{name}'")))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut record = csv::StringRecord::new();
            while reader.read_record(&mut record).map_err(invalid)? {
                append(&record, &indices)?;
            }
        } else {
            let mut arrays = BTreeMap::new();
            for key in ["numeric", "categorical"] {
                if let Some(obj) = data.get(key) {
                    for (name, values) in obj.as_object()? {
                        if arrays.insert(name, values.as_array()?).is_some() {
                            return Err(invalid(format!("duplicate column '{name}'")));
                        }
                    }
                }
            }
            let arrays = cols
                .keys()
                .map(|name| {
                    arrays
                        .get(name)
                        .copied()
                        .ok_or_else(|| invalid(format!("missing column '{name}'")))
                })
                .collect::<Result<Vec<_>>>()?;
            let n = arrays[0].len();
            if arrays.iter().any(|a| a.len() != n) {
                return Err(invalid("unequal JSON column lengths"));
            }
            let indices: Vec<_> = (0..arrays.len()).collect();
            let mut record = csv::StringRecord::new();
            for i in 0..n {
                record.clear();
                for a in &arrays {
                    match &a[i] {
                        JsonValue::Null => record.push_field(""),
                        JsonValue::String(s) => record.push_field(s.trim()),
                        JsonValue::Number(v) => record.push_field(&v.to_string()),
                        _ => return Err(invalid("expected a number, string or null")),
                    }
                }
                append(&record, &indices)?;
            }
        }
        if df.nrows == 0 {
            return Err(invalid("no complete observations"));
        }
        Ok((df, dropped))
    }
}
