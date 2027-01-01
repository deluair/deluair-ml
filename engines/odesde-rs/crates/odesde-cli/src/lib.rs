use serde_json::Value;
use std::{fs::File, io::BufReader, path::Path};

pub const HORIZONS: [f64; 8] = [1., 2., 4., 8., 16., 32., 64., 128.];

/// Independent trading clocks. A missing return does not advance that series.
pub struct Panel {
    pub labels: Vec<String>,
    pub signals: Vec<Vec<f64>>,
    pub dates: Vec<u32>,
    years: Vec<Vec<u32>>,
}

fn valid_date(date: u32) -> bool {
    let y = date / 10000;
    let m = date / 100 % 100;
    let last = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if y.is_multiple_of(400) || (y.is_multiple_of(4) && !y.is_multiple_of(100)) => 29,
        2 => 28,
        _ => 0,
    };
    (1000..=9999).contains(&y) && (1..=last).contains(&(date % 100))
}

impl Panel {
    fn new(header: &[String]) -> Result<Self, String> {
        if header.len() < 2
            || header[0] != "date"
            || header
                .iter()
                .enumerate()
                .any(|(i, v)| v.trim().is_empty() || header[..i].contains(v))
        {
            return Err("expected date and distinct nonempty series labels".into());
        }
        Ok(Self {
            labels: header[1..].to_vec(),
            signals: vec![Vec::new(); header.len() - 1],
            dates: vec![],
            years: vec![vec![]; header.len() - 1],
        })
    }

    fn push(&mut self, row: &csv::StringRecord) -> Result<(), String> {
        let line = self.dates.len() + 2;
        if row.len() != self.labels.len() + 1 {
            return Err(format!("row {line}: wrong column count"));
        }
        let date = row[0]
            .parse::<u32>()
            .map_err(|_| format!("row {line}: expected YYYYMMDD"))?;
        if row[0].len() != 8 || !valid_date(date) || self.dates.last().is_some_and(|&d| d >= date) {
            return Err(format!("row {line}: invalid or unordered date"));
        }
        self.dates.push(date);
        for (i, ((label, series), value)) in self
            .labels
            .iter()
            .zip(&mut self.signals)
            .zip(row.iter().skip(1))
            .enumerate()
        {
            let v = value.trim();
            if v.is_empty()
                || ["NA", "NaN", "null", "N/A"]
                    .iter()
                    .any(|s| s.eq_ignore_ascii_case(v))
            {
                continue;
            }
            let err = || format!("row {line}, {label}: expected a finite decimal return");
            let r = v.parse::<f64>().map_err(|_| err())?;
            let square = r * r;
            if !square.is_finite() {
                return Err(err());
            }
            series.push(square);
            self.years[i].push(date / 10000);
        }
        Ok(())
    }

    pub fn read(file: &Path) -> Result<Self, String> {
        let input = BufReader::new(File::open(file).map_err(|e| e.to_string())?);
        let panel = if file.extension().is_some_and(|s| s == "json") {
            let rows: Vec<Vec<Value>> =
                serde_json::from_reader(input).map_err(|e| e.to_string())?;
            let mut rows = rows.into_iter();
            let names = rows
                .next()
                .ok_or("missing header")?
                .into_iter()
                .map(|v| v.as_str().map(str::to_owned).ok_or("invalid header"))
                .collect::<Result<Vec<_>, _>>()?;
            let mut p = Self::new(&names)?;
            for row in rows {
                let mut record = csv::StringRecord::new();
                for v in row {
                    match v {
                        Value::Null => record.push_field(""),
                        Value::String(s) => record.push_field(&s),
                        Value::Number(n) => record.push_field(&n.to_string()),
                        _ => return Err("invalid JSON cell".into()),
                    }
                }
                p.push(&record)?;
            }
            p
        } else {
            let mut reader = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(input);
            let names = reader
                .headers()
                .map_err(|e| e.to_string())?
                .iter()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let mut p = Self::new(&names)?;
            let mut row = csv::StringRecord::new();
            while reader.read_record(&mut row).map_err(|e| e.to_string())? {
                p.push(&row)?;
            }
            p
        };
        if panel.signals.iter().any(Vec::is_empty) {
            return Err("empty series".into());
        }
        Ok(panel)
    }

    pub fn uncertainty(&self, lag: usize, draws: usize, seed: u64) -> Result<(), String> {
        let estimates=self.signals.iter().zip(&self.years).zip(&self.labels).map(|((x,years),name)|{
            odesde_core::uncertainty::mean_estimate(x,years,lag,draws,seed).map_err(|e|format!("{name}: {e:?} (need at least two years, more observations than lags and at least two draws)"))
        }).collect::<Result<Vec<_>,_>>()?;
        let mut writer = csv::Writer::from_writer(std::io::stdout());
        writer
            .write_record([
                "series",
                "years",
                "mean_square",
                "hc0",
                "hc1",
                "hc2",
                "hc3",
                "crv1",
                "crv2",
                "crv3",
                "hac",
                "bootstrap",
            ])
            .map_err(|e| e.to_string())?;
        for (name, s) in self.labels.iter().zip(estimates) {
            writer
                .serialize((name, s.clusters, s.mean, s.hc, s.crv, s.hac, s.bootstrap))
                .map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| e.to_string())
    }

    pub fn report(&self) -> Result<(), String> {
        let bank = odesde_core::Relaxation::new(HORIZONS, 1.).map_err(|e| format!("{e:?}"))?;
        let mut writer = csv::Writer::from_writer(std::io::stdout());
        writer
            .write_record([
                "series",
                "observed",
                "missing",
                "tau_sessions",
                "terminal_second_moment",
                "sum_second_moments",
            ])
            .map_err(|e| e.to_string())?;
        for (name, signal) in self.labels.iter().zip(&self.signals) {
            let (state, total) = bank.run(signal, [0.; 8]).map_err(|e| format!("{e:?}"))?;
            for (i, tau) in HORIZONS.iter().enumerate() {
                writer
                    .serialize((
                        name,
                        signal.len(),
                        self.dates.len() - signal.len(),
                        *tau,
                        state[i],
                        total[i],
                    ))
                    .map_err(|e| e.to_string())?;
            }
        }
        writer.flush().map_err(|e| e.to_string())
    }
}
