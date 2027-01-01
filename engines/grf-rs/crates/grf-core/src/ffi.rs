use crate::{
    forest::Config,
    model::{Method, Model},
    policy, stats, Matrix, Result,
};

fn index(v: f64) -> Result<usize> {
    if !(0.0..=9007199254740991.).contains(&v) || v.fract() != 0. {
        Err("expected nonnegative integer")
    } else {
        Ok(v as usize)
    }
}
fn ids(col: &[f64]) -> Result<Vec<usize>> {
    col.iter().copied().map(index).collect()
}

pub fn run(spec: &[f64], train: &[f64], query: &[f64], out: &mut [f64]) -> Result<()> {
    let &[op, n, p, arg, trees, seed, clustered, se, min_leaf] = spec else {
        return Err("expected nine parameters");
    };
    let (op, n, p) = (index(op)?, index(n)?, index(p)?);
    let a = Matrix::new(train, n)?;
    if clustered != 0. && clustered != 1. || se != 0. && se != 1. || p == 0 || p >= a.p {
        return Err("invalid layout");
    }
    let clusters = if clustered == 1. {
        Some(ids(a.col(a.p - 1))?)
    } else {
        None
    };
    let c = clusters.as_deref();
    let x = Matrix::new(&train[..n * p], n)?;
    let d = Matrix::new(&train[n * p..n * (a.p - clustered as usize)], n)?;
    let q = if query.is_empty() {
        x
    } else {
        Matrix::new(query, query.len() / p)?
    };
    if q.p != p || !query.len().is_multiple_of(p) {
        return Err("query layout");
    }
    let variance = || -> Result<stats::Variance> {
        use stats::Variance::*;
        match index(arg)? {
            0 => Ok(if c.is_some() { CRV1 } else { HC1 }),
            1 => Ok(HC0),
            2 => Ok(HC1),
            3 => Ok(HC2),
            4 => Ok(HC3),
            5 => Ok(CRV1),
            6 => Ok(CRV2),
            7 => Ok(CRV3),
            8 => Ok(Hac(index(min_leaf)?)),
            9 => Ok(Wild {
                draws: index(trees)?,
                seed: index(seed)? as u64,
            }),
            _ => Err("invalid variance option"),
        }
    };
    match op {
        0..=5 => {
            let method = match op {
                0 => Method::Mean,
                1 => Method::Causal,
                2 => Method::Instrumental,
                3 => Method::Quantile(arg),
                4 => Method::MultiArm,
                _ => Method::Survival,
            };
            let cfg = Config {
                trees: index(trees)?,
                seed: index(seed)? as u64,
                min_leaf: index(min_leaf)?,
                ..Config::default()
            };
            let model = Model::fit(x, d, method, c, cfg)?;
            if se == 0. && matches!(op, 0 | 1 | 2 | 5) {
                if out.len() != q.n {
                    return Err("output shape");
                }
                out.copy_from_slice(&model.scalar(q, false)?);
                return Ok(());
            }
            let preds = model.predict(q, se == 1.)?;
            let k = preds[0].estimate.len();
            if q.n.checked_mul(k * (1 + se as usize)) != Some(out.len()) {
                return Err("output shape");
            }
            for (i, pred) in preds.iter().enumerate() {
                for (j, &v) in pred.estimate.iter().chain(&pred.se).enumerate() {
                    out[j * q.n + i] = v
                }
            }
        }
        6 if out.len() == q.n => {
            let policy = policy::optimize(x, d, index(arg)?)?;
            for (o, v) in out.iter_mut().zip(policy.predict(q)?) {
                *o = v as f64
            }
        }
        7 if d.p == 1 && out.len() == 2 * p => {
            let r = stats::best_linear_projection(x, d.col(0), c, variance()?)?;
            out[..p].copy_from_slice(&r.coefficients);
            out[p..].copy_from_slice(&r.se);
        }
        8 if p == 1 && d.p == 1 && out.len() == 4 => {
            let r = stats::rate(x.col(0), d.col(0), c)?;
            out.copy_from_slice(&[r.autoc, r.autoc_se, r.qini, r.qini_se])
        }
        9 if p == 1 && d.p == 4 && out.len() == n => out.copy_from_slice(&stats::dr_scores(
            x.col(0),
            d.col(0),
            d.col(1),
            d.col(2),
            d.col(3),
        )?),
        10 if p == 1 && d.p % 2 == 1 && out.len() == n * (d.p / 2) => {
            let k = d.p / 2;
            out.copy_from_slice(&policy::dr_rewards(
                x.col(0),
                &ids(d.col(0))?,
                Matrix::new(&d.data[n..n * (k + 1)], n)?,
                Matrix::new(&d.data[n * (k + 1)..], n)?,
            )?)
        }
        11 if p == 1 && d.p == 4 && out.len() == 4 => {
            let r = stats::average_treatment_effect(
                x.col(0),
                d.col(0),
                d.col(1),
                d.col(2),
                d.col(3),
                c,
                variance()?,
            )?;
            out.copy_from_slice(&[r.estimate, r.se, r.min_overlap, r.max_ipw]);
        }
        12 if p == 1 && d.p == 2 && out.len() == 6 => {
            let r = stats::test_calibration(x.col(0), d.col(0), d.col(1), c, variance()?)?;
            out[..2].copy_from_slice(&r.fit.coefficients);
            out[2..4].copy_from_slice(&r.fit.se);
            out[4..].copy_from_slice(&r.p_value);
        }
        _ => return Err("invalid operation or buffer size"),
    }
    Ok(())
}

/// # Safety
/// Inputs are aligned contiguous doubles valid throughout this call. spec has
/// nine entries. Output is uniquely writable and disjoint from all inputs.
#[no_mangle]
pub unsafe extern "C" fn grf_run(
    spec: *const f64,
    train: *const f64,
    len: usize,
    query: *const f64,
    qlen: usize,
    out: *mut f64,
    olen: usize,
) -> i32 {
    use std::slice::{from_raw_parts as input, from_raw_parts_mut as output};
    if spec.is_null() || train.is_null() || out.is_null() || qlen != 0 && query.is_null() {
        return 1;
    }
    match std::panic::catch_unwind(|| {
        run(
            input(spec, 9),
            input(train, len),
            if qlen == 0 { &[] } else { input(query, qlen) },
            output(out, olen),
        )
    }) {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => 1,
        Err(_) => 2,
    }
}
