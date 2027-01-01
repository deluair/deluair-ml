//! Cross-fit all three predictions on whole, held-out clusters.
use crate::{
    forest::{Config, Rng},
    model::{Method, Model},
    Matrix, Result,
};

pub struct CrossFit {
    pub outcome: Vec<f64>,
    pub propensity: Vec<f64>,
    pub cate: Vec<f64>,
    pub clipped: usize,
}

fn subset(x: Matrix, rows: &[usize]) -> Vec<f64> {
    x.data
        .chunks_exact(x.n)
        .flat_map(|col| rows.iter().map(|&i| col[i]))
        .collect()
}

pub fn cross_fit(
    x: Matrix,
    y: &[f64],
    w: &[f64],
    clusters: Option<&[usize]>,
    cfg: Config,
    folds: usize,
    clip: f64,
) -> Result<CrossFit> {
    let n = x.n;
    if y.len() != n
        || w.len() != n
        || !y.iter().all(|a| a.is_finite())
        || !w.iter().all(|&a| a == 0. || a == 1.)
        || !(clip > 0. && clip < 0.5)
    {
        return Err("invalid cross-fit inputs");
    }
    let (ids, g) = crate::stats::groups(n, clusters)?;
    if folds < 2 || folds > g || g - g.div_ceil(folds) < 4 {
        return Err("too few independent groups for folds");
    }
    let mut order: Vec<_> = (0..g).collect();
    Rng(cfg.seed).sample(&mut order, g);
    let mut out = CrossFit {
        outcome: vec![0.; n],
        propensity: vec![0.; n],
        cate: vec![0.; n],
        clipped: 0,
    };
    for f in 0..folds {
        let (test, train): (Vec<_>, Vec<_>) = (0..n).partition(|&i| order[ids[i]] % folds == f);
        let a = subset(x, &train);
        let b = subset(x, &test);
        let tx = Matrix::new(&a, train.len())?;
        let q = Matrix::new(&b, test.len())?;
        let cluster: Vec<_> = train.iter().map(|&i| ids[i]).collect();
        let mut data: Vec<_> = [y, w]
            .iter()
            .flat_map(|col| train.iter().map(|&i| col[i]))
            .collect();
        if !data[train.len()..].contains(&1.) || !data[train.len()..].contains(&0.) {
            return Err("training fold lacks treatment variation");
        }
        let mut rng = Rng(cfg.seed.wrapping_add(f as u64));
        for j in 0..2 {
            let model = Model::fit(
                tx,
                Matrix::new(&data[j * tx.n..(j + 1) * tx.n], tx.n)?,
                Method::Mean,
                Some(&cluster),
                Config {
                    seed: rng.next(),
                    ..cfg
                },
            )?;
            for v in model.scalar(tx, true)? {
                data.push(if j == 1 { v.clamp(clip, 1. - clip) } else { v });
            }
            for (&i, v) in test.iter().zip(model.scalar(q, false)?) {
                if j == 0 {
                    out.outcome[i] = v;
                } else {
                    out.propensity[i] = v.clamp(clip, 1. - clip);
                    out.clipped += usize::from(out.propensity[i] != v);
                }
            }
        }
        let model = Model::fit(
            tx,
            Matrix::new(&data, tx.n)?,
            Method::Causal,
            Some(&cluster),
            Config {
                seed: rng.next(),
                ..cfg
            },
        )?;
        for (&i, v) in test.iter().zip(model.scalar(q, false)?) {
            out.cate[i] = v;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn held_out_cluster_cannot_change_its_predictions() {
        let groups: Vec<_> = (0..128).map(|i| 500 + i / 2).collect();
        let col: Vec<_> = (0..128).map(|i| (i / 2) as f64).collect();
        let w: Vec<_> = (0..128).map(|i| (i % 2) as f64).collect();
        let mut y: Vec<_> = w.iter().zip(&col).map(|(a, x)| a * x).collect();
        let fit = |y: &[f64]| {
            cross_fit(
                Matrix::new(&col, 128).unwrap(),
                y,
                &w,
                Some(&groups),
                Config {
                    trees: 64,
                    ..Config::default()
                },
                2,
                0.02,
            )
            .unwrap()
        };
        let a = fit(&y);
        y[0] += 1234.;
        let b = fit(&y);
        assert_eq!(&a.cate[..2], &b.cate[..2]);
        assert_eq!(&a.outcome[..2], &b.outcome[..2]);
        assert_ne!(a.outcome, b.outcome);
    }
}
