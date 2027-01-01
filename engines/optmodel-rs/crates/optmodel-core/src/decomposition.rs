//! Oracle-driven decomposition for minimization.
use crate::*;
/// A supporting plane for recourse or a necessary inequality g(x) <= 0.
pub enum Cut {
    Optimality(Expr),
    Feasibility(Expr),
}
/// The master objective must already include the bounded-below recourse variable.
pub fn benders(
    mut master: Model,
    theta: usize,
    method: Method,
    tol: f64,
    limit: usize,
    mut separate: impl FnMut(&Solution) -> Result<Cut>,
) -> Result<Solution> {
    if theta >= master.bounds.len() || !tol.is_finite() || tol <= 0. {
        return Err(Error::Invalid);
    }
    for _ in 0..limit {
        let s = master.solve(method)?;
        match separate(&s)? {
            Cut::Optimality(g) => {
                if g.degree() > 1 {
                    return Err(Error::Invalid);
                }
                if g.eval(&s.x)?.value <= s.x[theta] + tol {
                    return Ok(s);
                }
                master.le(g, Expr::var(theta))
            }
            Cut::Feasibility(g) => {
                if g.degree() > 1 || g.eval(&s.x)?.value <= tol {
                    return Err(Error::Invalid);
                }
                master.le(g, 0.)
            }
        }
    }
    Err(Error::Limit)
}
#[derive(Debug, Clone)]
pub struct Column {
    pub cost: f64,
    pub entries: Vec<(usize, f64)>,
}
/// Equality restricted master with nonnegative weights. Include convexity rows in rhs.
/// Pricing must return the minimum reduced-cost column or certify exhaustion.
pub fn dantzig_wolfe(
    rhs: &[f64],
    mut columns: Vec<Column>,
    tol: f64,
    limit: usize,
    mut price: impl FnMut(&[f64]) -> Result<Option<Column>>,
) -> Result<(Solution, Vec<Column>)> {
    if rhs.is_empty() || columns.is_empty() || !tol.is_finite() || tol <= 0. {
        return Err(Error::Invalid);
    }
    if rhs.iter().any(|b| !b.is_finite()) {
        return Err(Error::Invalid);
    }
    let mut p = highs::ColProblem::new();
    let rows: Vec<_> = rhs.iter().map(|&b| p.add_row(b..=b)).collect();
    let canonicalize = |col: &mut Column| {
        if !col.cost.is_finite() {
            return Err(Error::Invalid);
        }
        let mut combined = Gradient::new();
        for &(i, a) in &col.entries {
            if i >= rows.len() || !a.is_finite() {
                return Err(Error::Invalid);
            }
            let v = combined.entry(i).or_default();
            *v += a;
            if !v.is_finite() {
                return Err(Error::Invalid);
            }
        }
        col.entries = combined.into_iter().filter(|(_, a)| *a != 0.).collect();
        Ok(())
    };
    for col in &mut columns {
        canonicalize(col)?;
        p.add_column(
            col.cost,
            0.0..,
            col.entries.iter().map(|&(i, a)| (rows[i], a)),
        );
    }
    let mut master = p
        .try_optimise(Sense::Minimise)
        .map_err(|_| Error::Invalid)?;
    master.make_quiet();
    master.set_option("solver", "simplex");
    // A nonbasic column at zero preserves primal feasibility.
    master.set_option("simplex_strategy", 4);
    for _ in 0..limit {
        let solved = master.try_solve().map_err(|_| Error::Numerical)?;
        match solved.status() {
            Status::Optimal => (),
            Status::Infeasible => return Err(Error::Infeasible),
            Status::Unbounded => return Err(Error::Unbounded),
            other => return Err(Error::Backend(format!("{other:?}"))),
        }
        let s = solved.get_solution();
        let mut candidate = price(s.dual_rows())?;
        if let Some(c) = &mut candidate {
            canonicalize(c)?;
            let reduced = c.cost
                - c.entries
                    .iter()
                    .map(|&(i, a)| a * s.dual_rows()[i])
                    .sum::<f64>();
            if !reduced.is_finite() {
                return Err(Error::Numerical);
            }
            if reduced >= -tol {
                candidate = None;
            }
        }
        if let Some(c) = candidate {
            master = solved.into();
            master
                .try_add_column(c.cost, 0.0.., c.entries.iter().map(|&(i, a)| (rows[i], a)))
                .map_err(|_| Error::Invalid)?;
            columns.push(c);
            continue;
        }
        return Ok((
            Solution {
                x: s.columns().to_vec(),
                dual: s.dual_rows().to_vec(),
                objective: solved.objective_value(),
            },
            columns,
        ));
    }
    Err(Error::Limit)
}
