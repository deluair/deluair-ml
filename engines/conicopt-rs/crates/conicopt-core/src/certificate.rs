use super::*;
use std::collections::BTreeMap;
type Row = BTreeMap<usize, Rational>;
fn rat(x: f64) -> Rational {
    Rational::from_float(x).unwrap()
}

fn rows(a: &Csc, transpose: bool, symmetric: bool) -> Vec<Row> {
    let mut out = vec![Row::new(); if transpose { a.n } else { a.m }];
    for j in 0..a.n {
        for k in a.colptr[j]..a.colptr[j + 1] {
            let i = a.rowval[k];
            if a.nzval[k] == 0. {
                continue;
            }
            let v = rat(a.nzval[k]);
            if transpose || symmetric {
                out[j].insert(i, v.clone());
            }
            if !transpose {
                out[i].insert(j, v);
            }
        }
    }
    out
}

fn dot(row: &Row, v: &[Rational]) -> Rational {
    row.iter().map(|(&j, a)| a * &v[j]).sum()
}

// Keep the free coordinates of the numerical ray and solve the homogeneous
// equalities exactly. A changed sign or failed strict inequality rejects it.
fn project(equations: &[&Row], v: &mut [Rational]) {
    let mut pivots = BTreeMap::<usize, Row>::new();
    let zero = rat(0.);
    for eq in equations {
        let mut row: Row = eq
            .iter()
            .filter(|(j, _)| v[**j] != zero)
            .map(|(&j, a)| (j, a.clone()))
            .collect();
        while let Some((j, a)) = row.pop_first() {
            if a == zero {
                continue;
            }
            if let Some(prev) = pivots.get(&j) {
                for (&k, b) in prev {
                    *row.entry(k).or_default() -= &a * b;
                }
            } else {
                for b in row.values_mut() {
                    *b /= &a;
                }
                pivots.insert(j, row);
                break;
            }
        }
    }
    for (j, row) in pivots.iter().rev() {
        v[*j] = -dot(row, v);
    }
}

pub(crate) fn recover(m: &Qp, primal: bool, ray: &[f64]) -> Option<Vec<Rational>> {
    if ray.len() != (if primal { m.a.m } else { m.a.n }) || !finite(ray) {
        return None;
    }
    let a = rows(&m.a, primal, false);
    let p;
    let equations: Vec<&Row> = if primal {
        a.iter().collect()
    } else {
        p = rows(&m.p, false, true);
        let mut eq: Vec<_> = p.iter().collect();
        for (i, row) in a.iter().enumerate() {
            if m.lower[i].is_finite() && m.upper[i].is_finite() {
                eq.push(row)
            }
        }
        eq
    };
    let zero = rat(0.);
    for tol in [1e-7, 1e-4, 0.] {
        let mut v: Vec<_> = ray
            .iter()
            .map(|&x| if x.abs() <= tol { zero.clone() } else { rat(x) })
            .collect();
        project(&equations, &mut v);
        if equations.iter().any(|r| dot(r, &v) != zero) {
            continue;
        }
        if primal {
            let mut support = zero.clone();
            let valid = v.iter().enumerate().all(|(i, y)| {
                if y == &zero {
                    return true;
                }
                let b = if y > &zero { m.upper[i] } else { m.lower[i] };
                if !b.is_finite() {
                    return false;
                }
                support += rat(b) * y;
                true
            });
            if valid && support < zero {
                return Some(v);
            }
        } else {
            let cost: Rational = m.q.iter().zip(&v).map(|(&q, x)| rat(q) * x).sum();
            if cost < zero
                && a.iter().enumerate().all(|(i, row)| {
                    let d = dot(row, &v);
                    (!m.lower[i].is_finite() || d >= zero) && (!m.upper[i].is_finite() || d <= zero)
                })
            {
                return Some(v);
            }
        }
    }
    None
}
