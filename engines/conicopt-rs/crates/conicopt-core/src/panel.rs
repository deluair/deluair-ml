use super::*;
use nalgebra::{linalg::SVD, DMatrix};
use std::{collections::HashSet, fs::File, io::Read, path::Path};

/// Complete observations in date-major order, in decimal units.
pub struct Panel {
    pub names: Vec<String>,
    pub dates: Vec<String>,
    pub skipped: usize,
    pub returns: Vec<f64>,
}

impl Panel {
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| e.to_string())?;
        let input: Box<dyn Read> = if path.extension().is_some_and(|s| s == "gz") {
            Box::new(flate2::read::MultiGzDecoder::new(file))
        } else {
            Box::new(file)
        };
        let mut csv = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(input);
        let header = csv.headers().map_err(|e| e.to_string())?;
        if header.get(0) != Some("date")
            || header.len() < 2
            || header.iter().any(str::is_empty)
            || header.iter().collect::<HashSet<_>>().len() != header.len()
        {
            return Err("expected date followed by distinct, nonempty series names".into());
        }
        let mut panel = Self {
            names: header.iter().skip(1).map(String::from).collect(),
            dates: vec![],
            returns: vec![],
            skipped: 0,
        };
        let mut row = csv::StringRecord::new();
        let mut last = String::new();
        while csv.read_record(&mut row).map_err(|e| e.to_string())? {
            let date = &row[0];
            if date <= last.as_str() {
                return Err(format!(
                    "expected strictly increasing date keys, got {date:?}"
                ));
            }
            last.clear();
            last.push_str(date);
            let start = panel.returns.len();
            for (name, field) in panel.names.iter().zip(row.iter().skip(1)) {
                if field.is_empty()
                    || ["NaN", "NA", "null", "N/A"]
                        .iter()
                        .any(|x| field.eq_ignore_ascii_case(x))
                {
                    continue;
                }
                let x = field
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("invalid return for {name} at {date}"))?;
                panel.returns.push(x);
            }
            if panel.returns.len() - start != panel.names.len() {
                panel.returns.truncate(start);
                panel.skipped += 1;
            } else {
                panel.dates.push(date.to_owned());
            }
        }
        if panel.dates.len() < 2 {
            return Err("need at least two complete observations".into());
        }
        Ok(panel)
    }

    /// Minimize sample variance on the simplex. Truncate only numerical null modes.
    pub fn minimum_variance(&self) -> Result<(Qp, usize)> {
        let (t, n) = (self.dates.len(), self.names.len());
        if t < 2 || n == 0 || t.checked_mul(n) != Some(self.returns.len()) || !finite(&self.returns)
        {
            return Err("invalid return panel".into());
        }
        let mut centered = DMatrix::from_row_slice(t, n, &self.returns);
        for mut col in centered.column_iter_mut() {
            // Center differences to preserve small deviations from a large level.
            let first = col[0];
            let mean = col.iter().map(|x| x - first).sum::<f64>() / t as f64;
            col.apply(|x| *x = (*x - first) - mean);
        }
        let scale = centered.amax();
        if !scale.is_finite() || scale == 0. {
            return Err("nonfinite or constant panel, no estimable variation".into());
        }
        centered /= scale;
        let svd = SVD::try_new(centered, false, true, f64::EPSILON * 5., 10000)
            .ok_or("SVD did not converge")?;
        let rank = svd.rank(svd.singular_values[0] * t.max(n) as f64 * f64::EPSILON);
        let mut factors = svd.v_t.unwrap();
        for (i, mut row) in factors.row_iter_mut().enumerate() {
            row *= if i < rank {
                svd.singular_values[i] / svd.singular_values[0]
            } else {
                0.
            };
        }
        // Normalize by the largest eigenvalue. The optimizer is scale invariant.
        let gram = factors.transpose() * factors;
        let mut p = Csc::zeros((n, n));
        let mut a = Csc::zeros((n + 1, n));
        for j in 0..n {
            for i in 0..=j {
                p.rowval.push(i);
                p.nzval.push(gram[(i, j)]);
            }
            p.colptr[j + 1] = p.nzval.len();
            a.rowval.extend([0, j + 1]);
            a.nzval.extend([1., 1.]);
            a.colptr[j + 1] = a.nzval.len();
        }
        let mut lower = vec![0.; n + 1];
        lower[0] = 1.;
        let mut upper = vec![f64::INFINITY; n + 1];
        upper[0] = 1.;
        let qp = Qp {
            p,
            q: vec![0.; n],
            a,
            lower,
            upper,
        };
        qp.validate()?;
        Ok((qp, rank))
    }
}
