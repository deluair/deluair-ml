use nalgebra::{linalg::SVD, DMatrix as Matrix, DVector as Vector};
use nlpopt_core::{minimize, Method, Options, Problem, Sparse, Status};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde_json::{json, Value};
use std::{collections::BTreeMap, error::Error, fs::File, io::BufReader};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Sample {
    x: Matrix<f64>,
    y: Vector<f64>,
    groups: BTreeMap<String, Vec<usize>>,
    dropped: usize,
}

fn missing(s: &str) -> bool {
    ["", ".", "na", "nan", "n/a", "null"]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
}

fn load(
    path: &str,
    fields: &[&str],
    intercept: bool,
    cluster: Option<(&str, Option<usize>)>,
) -> Result<Sample> {
    let mut names = fields.to_vec();
    if let Some((key, _)) = cluster {
        names.push(key);
    }
    let mut data = Vec::new();
    let mut y = Vec::new();
    let mut groups = BTreeMap::<String, Vec<usize>>::new();
    let mut dropped = 0;
    let mut numbers = vec![0.0_f64; fields.len()];
    let mut accept = |record: &csv::StringRecord, indices: &[usize], index: usize| -> Result<()> {
        if indices.iter().any(|&j| missing(record[j].trim())) {
            dropped += 1;
            return Ok(());
        }
        for (j, v) in numbers.iter_mut().enumerate() {
            *v = record[indices[j]]
                .trim()
                .parse()
                .map_err(|_| format!("invalid number in {} at record {index}", names[j]))?;
            if !v.is_finite() {
                return Err(format!("nonfinite {} at record {index}", names[j]).into());
            }
        }
        if let Some((_, prefix)) = cluster {
            let key = record[indices[fields.len()]].trim();
            let group = match prefix {
                Some(k) => key.get(..k).ok_or("invalid cluster prefix length")?,
                None => key,
            };
            if let Some(rows) = groups.get_mut(group) {
                rows.push(y.len());
            } else {
                groups.insert(group.into(), vec![y.len()]);
            }
        }
        y.push(numbers[0]);
        if intercept {
            data.push(1.);
        }
        data.extend_from_slice(&numbers[1..]);
        Ok(())
    };
    if path.ends_with(".json") {
        let rows: Vec<serde_json::Map<String, Value>> =
            serde_json::from_reader(BufReader::new(File::open(path)?))?;
        for name in &names {
            if !rows.iter().any(|r| r.contains_key(*name)) {
                return Err(format!("unknown column {name}").into());
            }
        }
        let mut values = csv::StringRecord::new();
        let indices: Vec<_> = (0..names.len()).collect();
        for (i, record) in rows.iter().enumerate() {
            values.clear();
            for name in &names {
                match record.get(*name) {
                    None | Some(Value::Null) => values.push_field(""),
                    Some(Value::Number(v)) => values.push_field(&v.to_string()),
                    Some(Value::String(v)) => values.push_field(v),
                    _ => return Err(format!("invalid value in {name} at record {}", i + 1).into()),
                }
            }
            accept(&values, &indices, i + 1)?;
        }
    } else {
        let mut csv = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_path(path)?;
        let header = csv.headers()?;
        let mut indices = Vec::new();
        for name in names.iter() {
            let mut cols = header.iter().enumerate().filter(|(_, v)| v == name);
            let (col, _) = cols
                .next()
                .ok_or_else(|| format!("unknown column {name}"))?;
            if cols.next().is_some() {
                return Err(format!("ambiguous header {name}").into());
            }
            indices.push(col);
        }
        let mut record = csv::StringRecord::new();
        let mut i = 0;
        while csv.read_record(&mut record)? {
            i += 1;
            accept(&record, &indices, i)?;
        }
    }
    let p = fields.len() - 1 + usize::from(intercept);
    if y.len() <= p {
        return Err("need more complete observations than coefficients".into());
    }
    Ok(Sample {
        x: Matrix::from_row_slice(y.len(), p, &data),
        y: Vector::from_vec(y),
        groups,
        dropped,
    })
}

struct LeastSquares {
    a: Matrix<f64>,
    b: Vector<f64>,
    simplex: bool,
}
impl Problem for LeastSquares {
    fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
        g.fill(0.);
        let mut ss = 0.;
        for (row, &b) in self.a.row_iter().zip(self.b.iter()) {
            let r = row.iter().zip(x).fold(-b, |v, (a, w)| v + a * w);
            ss += r * r;
            for (v, a) in g.iter_mut().zip(row.iter()) {
                *v += a * r;
            }
        }
        ss * 0.5
    }
    fn dimensions(&self) -> (usize, usize) {
        (self.simplex as usize, 0)
    }
    fn constraints(&self, x: &[f64], c: &mut [f64], j: &mut Sparse) {
        if self.simplex {
            c[0] = x.iter().sum::<f64>() - 1.;
            j.extend((0..x.len()).map(|i| (0, i, 1.)));
        }
    }
    fn hessian(&self, x: &[f64], _: &[f64], h: &mut Sparse) -> bool {
        for i in 0..x.len() {
            for j in 0..=i {
                let v = self.a.column(i).dot(&self.a.column(j));
                if v != 0. {
                    h.push((i, j, v));
                }
            }
        }
        true
    }
}

fn bootstrap(sample: &Sample, count: usize) -> Result<Vector<f64>> {
    if count < 2 {
        return Err("bootstrap requires at least two draws".into());
    }
    let mut rng = StdRng::seed_from_u64(0);
    let (n, p) = sample.x.shape();
    let mut x = sample.x.clone();
    let mut y = sample.y.clone();
    let mut mean = Vector::<f64>::zeros(p);
    let mut m2 = mean.clone();
    for draw in 1..=count {
        for i in 0..n {
            let j = rng.random_range(0..n);
            x.row_mut(i).copy_from(&sample.x.row(j));
            y[i] = sample.y[j];
        }
        let svd = SVD::try_new(x.clone(), true, true, f64::EPSILON, 1000)
            .ok_or("bootstrap SVD did not converge")?;
        let cutoff = n as f64 * f64::EPSILON * svd.singular_values[0];
        if svd.rank(cutoff) < p {
            return Err(format!("rank loss in bootstrap draw {draw}").into());
        }
        let beta = svd.solve(&y, cutoff)?;
        let delta = &beta - &mean;
        mean += &delta / draw as f64;
        m2 += delta.component_mul(&(beta - &mean));
    }
    Ok(m2 / (count - 1) as f64)
}

fn variances(
    mode: &[&str],
    sample: &Sample,
    u: &Matrix<f64>,
    loadings: &Matrix<f64>,
    residual: &Vector<f64>,
) -> Result<Vector<f64>> {
    let (n, p) = u.shape();
    let mut var = Vector::<f64>::zeros(p);
    if let ["bootstrap", draws] = mode {
        return bootstrap(sample, draws.parse()?);
    }
    if !sample.groups.is_empty() {
        let groups = sample.groups.len();
        if groups < 2 {
            return Err("at least two clusters required".into());
        }
        for rows in sample.groups.values() {
            let ug = u.select_rows(rows);
            let mut score = ug.tr_mul(&residual.select_rows(rows));
            if mode[0] != "crv1" {
                // Move the leverage correction into coefficient space:
                // U_g' f(I-U_g U_g') = f(I-U_g' U_g) U_g'.
                let a = Matrix::identity(p, p) - ug.tr_mul(&ug);
                let eig = a.symmetric_eigen();
                if eig.eigenvalues.min() <= f64::EPSILON * n as f64 {
                    return Err("singular cluster leverage adjustment".into());
                }
                let power = if mode[0] == "crv2" { -0.5 } else { -1. };
                let weights = eig.eigenvalues.map(|t| t.powf(power));
                score = &eig.eigenvectors * weights.component_mul(&eig.eigenvectors.tr_mul(&score));
            }
            var += (loadings * score).map(|t| t * t);
        }
        let factor = match mode[0] {
            "crv1" => groups as f64 / (groups - 1) as f64 * (n - 1) as f64 / (n - p) as f64,
            "crv2" => 1.,
            "crv3" => (groups - 1) as f64 / groups as f64,
            _ => unreachable!(),
        };
        return Ok(var * factor);
    }
    let mut scores = loadings * u.transpose();
    for (i, mut col) in scores.column_iter_mut().enumerate() {
        let mut e = residual[i];
        if matches!(mode, ["hc2"] | ["hc3"]) {
            let d = 1. - u.row(i).norm_squared();
            if d <= f64::EPSILON * n as f64 {
                return Err("unit leverage".into());
            }
            e /= if mode[0] == "hc2" { d.sqrt() } else { d };
        }
        col *= e;
    }
    for (j, row) in scores.row_iter().enumerate() {
        var[j] = row.norm_squared();
    }
    match mode {
        ["hc0" | "hc2" | "hc3"] => {}
        ["hc1"] => var *= n as f64 / (n - p) as f64,
        ["hac", s] => {
            let lag: usize = s.parse()?;
            if lag >= n {
                return Err("HAC lag must be below sample size".into());
            }
            for k in 1..=lag {
                let weight = 2. * (1. - k as f64 / (lag + 1) as f64);
                for (j, row) in scores.row_iter().enumerate() {
                    var[j] += weight * row.columns(k, n - k).dot(&row.columns(0, n - k));
                }
            }
        }
        _ => {
            return Err(
                "expected hc0..hc3, hac:L, crv1..crv3:column[:prefix], or bootstrap:B".into(),
            )
        }
    }
    Ok(var)
}

pub fn run(args: &[String], method: Method) -> Result<Value> {
    let trust = method == Method::TrustRegion;
    let simplex = matches!(method, Method::Slsqp | Method::InteriorPoint);
    let mut fields = vec![args[1].as_str()];
    fields.extend(args[2].split(','));
    for (i, name) in fields.iter().enumerate() {
        if name.is_empty() || fields[..i].contains(name) || (trust && *name == "(intercept)") {
            return Err("empty or repeated column name".into());
        }
    }
    let se = args.get(3).map_or("none", String::as_str);
    if !trust && se != "none" {
        return Err("inference requires an unrestricted trust fit".into());
    }
    let mode: Vec<_> = se.split(':').collect();
    let cluster = match mode.as_slice() {
        ["crv1" | "crv2" | "crv3", name] => Some((*name, None)),
        ["crv1" | "crv2" | "crv3", name, len] => {
            let k = len.parse::<usize>()?;
            if k == 0 {
                return Err("empty cluster prefix".into());
            }
            Some((*name, Some(k)))
        }
        _ => None,
    };
    let sample = load(&args[0], &fields, trust, cluster)?;
    let (n, p) = sample.x.shape();
    let svd = SVD::try_new(sample.x.clone(), true, true, f64::EPSILON, 1000)
        .ok_or("SVD did not converge")?;
    let s = &svd.singular_values;
    let cutoff = f64::EPSILON * n as f64 * s[0];
    let rank = svd.rank(cutoff);
    if rank == 0 || !s[0].is_finite() {
        return Err("zero or nonfinite design scale".into());
    }
    if rank < p && se != "none" {
        return Err("coefficients not identified, omit standard errors".into());
    }
    let u = svd.u.unwrap().columns(0, rank).into_owned();
    let vt = svd.v_t.unwrap().rows(0, rank).into_owned();
    let projection = u.tr_mul(&sample.y);
    // Preserve the original coordinate system for bounds and budget constraints.
    // For unrestricted fits, solve in the orthogonal basis and map back via V/S.
    let (a, b, dim) = if trust {
        (Matrix::identity(rank, rank), projection, rank)
    } else {
        (
            Matrix::from_diagonal(&(s.rows(0, rank) / s[0])) * &vt,
            projection / s[0],
            p,
        )
    };
    let problem = LeastSquares { a, b, simplex };
    let start = if simplex { 1. / p as f64 } else { 0. };
    let lower = if trust { f64::NEG_INFINITY } else { 0. };
    let sol = minimize(
        &problem,
        method,
        vec![start; dim],
        &vec![lower; dim],
        &vec![f64::INFINITY; dim],
        Options {
            tol: 1e-11,
            radius: problem.b.norm().max(1.),
            ..Options::default()
        },
    );
    if sol.status != Status::Converged {
        return Err(format!("{:?}, residual {}", sol.status, sol.residual).into());
    }
    let mut beta = Vector::from_vec(sol.x);
    let mut names = fields[1..].to_vec();
    let mut errors = None;
    if trust {
        names.insert(0, "(intercept)");
        let loadings = vt.transpose() * Matrix::from_diagonal(&s.rows(0, rank).map(f64::recip));
        beta = &loadings * beta;
        if se != "none" {
            let residual = &sample.y - &sample.x * &beta;
            let var = variances(&mode, &sample, &u, &loadings, &residual)?;
            if var.iter().any(|v| !v.is_finite() || *v < 0.) {
                return Err("invalid variance estimate".into());
            }
            errors = Some(var.iter().map(|v| v.sqrt()).collect::<Vec<_>>());
        }
    }
    let rmse = (&sample.x * &beta - &sample.y).norm() / (n as f64).sqrt();
    if !rmse.is_finite() {
        return Err("nonfinite model residuals".into());
    }
    Ok(
        json!({"method":format!("{method:?}"),"response":fields[0],"terms":names,
              "rows":n,"dropped":sample.dropped,"rank":rank,"condition_retained":s[0]/s[rank-1],
              "coefficients":beta.as_slice(),"rmse":rmse,"se_method":se,"standard_errors":errors,
              "clusters":cluster.map(|_|sample.groups.len()),"iterations":sol.iterations,
              "solver_residual":sol.residual,"status":"Converged"}),
    )
}

struct LogVariance(Vec<f64>);

impl Problem for LogVariance {
    fn objective(&self, z: &[f64], g: &mut [f64]) -> f64 {
        let mut f = 0.;
        for (i, &x) in z.iter().enumerate() {
            let w = self.0[i] * (-x).exp();
            g[i] = 1. - w + x;
            f += x + w + 0.5 * x * x;
            if i > 0 {
                let diff = x - z[i - 1];
                f += 0.5 * diff * diff;
                g[i] += diff;
                g[i - 1] -= diff;
            }
        }
        f
    }
    fn hessian(&self, z: &[f64], _: &[f64], h: &mut Sparse) -> bool {
        for (i, &x) in z.iter().enumerate() {
            let degree = usize::from(i > 0) + usize::from(i + 1 < z.len());
            h.push((i, i, self.0[i] * (-x).exp() + 1. + degree as f64));
            if i > 0 {
                h.push((i, i - 1, -1.));
            }
        }
        true
    }
}

pub fn variance(path: &str, name: &str, date: &str) -> Result<Value> {
    let sample = load(path, &[name], false, Some((date, Some(4))))?;
    let mut windows = Vec::new();
    for (year, rows) in sample.groups {
        if !year.bytes().all(|b| b.is_ascii_digit()) {
            return Err("expected a four-digit year prefix".into());
        }
        let n = rows.len();
        let mut y: Vec<_> = rows.iter().map(|&i| sample.y[i].powi(2)).collect();
        let scale = y.iter().sum::<f64>() / n as f64;
        if scale <= 0. || !scale.is_finite() {
            return Err(format!("invalid second moment in {year}").into());
        }
        for v in &mut y {
            *v /= scale;
        }
        let solution = minimize(
            &LogVariance(y),
            Method::TrustRegion,
            vec![0.; n],
            &vec![f64::NEG_INFINITY; n],
            &vec![f64::INFINITY; n],
            Options {
                tol: 1e-11,
                radius: 100.,
                ..Options::default()
            },
        );
        if solution.status != Status::Converged {
            return Err(format!(
                "{year}: {:?}, residual {}",
                solution.status, solution.residual
            )
            .into());
        }
        windows.push(
            json!({"year":year, "iterations":solution.iterations,"residual":solution.residual,
                            "mean_square":scale,"log_variance_ratio":solution.x}),
        );
    }
    Ok(json!({"series":name,"dropped":sample.dropped,"windows":windows}))
}
