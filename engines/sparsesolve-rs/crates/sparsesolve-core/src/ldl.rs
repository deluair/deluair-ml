//! Right-looking sparse symmetric elimination with 1x1 and 2x2 pivots.
use crate::{Csc, Error};
use std::collections::BTreeMap;

/// Symmetric diagonal pivot search.
#[derive(Clone, Copy, Debug)]
pub enum Pivot {
    BunchKaufman,
    Rook,
}

/// Absolute diagonal perturbations. Both are disabled by default.
///
/// The static shift is applied before elimination. If a candidate block has
/// reciprocal inverse infinity norm below the dynamic floor, use a scalar
/// pivot of at least that magnitude instead. Optional signs (+1 or -1 per
/// original variable) specify the shift direction and the sign of a replaced
/// pivot. Otherwise use the current diagonal sign, taking zero as positive.
#[derive(Clone, Debug, Default)]
pub struct Regularization {
    pub static_shift: f64,
    pub dynamic_floor: f64,
    pub signs: Vec<i8>,
}

impl Regularization {
    fn sign(&self, i: usize, value: f64) -> f64 {
        self.signs
            .get(i)
            .map_or(if value < 0.0 { -1.0 } else { 1.0 }, |&s| f64::from(s))
    }
}

type Row = BTreeMap<usize, f64>;

fn largest(row: &Row) -> Option<(usize, f64)> {
    row.iter()
        .map(|(&i, &v)| (i, v.abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

fn select(rows: &[Row], d: &[f64], k: usize, method: Pivot) -> (usize, Option<usize>) {
    let alpha = (1.0 + 17.0_f64.sqrt()) / 8.0;
    let Some((mut q, mut col)) = largest(&rows[k]) else {
        return (k, None);
    };
    if d[k].abs() >= alpha * col {
        return (k, None);
    }
    let mut p = k;
    loop {
        // Symmetric storage guarantees the row contains at least p.
        let (next, row) = largest(&rows[q]).unwrap();
        match method {
            Pivot::BunchKaufman => {
                if d[k].abs() >= alpha * col * (col / row) {
                    return (k, None);
                }
                if d[q].abs() >= alpha * row {
                    return (q, None);
                }
                return (k, Some(q));
            }
            Pivot::Rook => {
                if d[q].abs() >= alpha * row {
                    return (q, None);
                }
                // Continuing requires strictly increasing off-diagonal magnitude.
                if row <= col {
                    return (p, Some(q));
                }
                p = q;
                q = next;
                col = row;
            }
        }
    }
}

#[derive(Debug)]
enum Diagonal {
    One(f64),
    // Scaled block to avoid overflow in a*c - b*b.
    Two {
        q: usize,
        scale: f64,
        a: f64,
        b: f64,
        c: f64,
        det: f64,
    },
}

impl Diagonal {
    fn pair(q: usize, a: f64, b: f64, c: f64) -> Self {
        let scale = a.abs().max(b.abs()).max(c.abs());
        let (a, b, c) = (a / scale, b / scale, c / scale);
        Self::Two {
            q,
            scale,
            a,
            b,
            c,
            det: a.mul_add(c, -b * b),
        }
    }

    fn strength(&self) -> f64 {
        match *self {
            Self::One(d) => d.abs(),
            Self::Two {
                scale,
                a,
                b,
                c,
                det,
                ..
            } => scale * (det.abs() / (a.abs().max(c.abs()) + b.abs())),
        }
    }

    #[inline]
    fn solve(&self, x: f64, y: f64) -> (f64, f64) {
        match *self {
            Self::One(d) => (x / d, 0.0),
            Self::Two {
                scale,
                a,
                b,
                c,
                det,
                ..
            } => {
                let (x, y) = (x / scale, y / scale);
                (c.mul_add(x, -b * y) / det, a.mul_add(y, -b * x) / det)
            }
        }
    }
}

#[derive(Debug)]
struct Block {
    p: usize,
    diagonal: Diagonal,
    end: usize,
}

#[derive(Debug)]
struct Entry {
    row: usize,
    l: f64,
    r: f64,
}

/// Unit lower factor and block diagonal in elimination order. Row labels
/// remain in original coordinates even when pivoting changes the order.
#[derive(Debug)]
pub struct Ldl {
    blocks: Vec<Block>,
    entries: Vec<Entry>,
    shifts: Vec<f64>,
}

impl Ldl {
    pub(crate) fn factor(
        a: &Csc,
        order: &[usize],
        pivot: Pivot,
        reg: Regularization,
    ) -> Result<Self, Error> {
        let n = a.n;
        if !reg.static_shift.is_finite()
            || !reg.dynamic_floor.is_finite()
            || reg.static_shift < 0.0
            || reg.dynamic_floor < 0.0
            || (!reg.signs.is_empty() && reg.signs.len() != n)
            || reg.signs.iter().any(|s| !matches!(s, -1 | 1))
        {
            return Err(Error::InvalidInput);
        }

        let mut rows = vec![Row::new(); n];
        let mut d = vec![0.0; n];
        let mut shifts = vec![0.0; n];
        for j in 0..n {
            for k in a.p[j]..a.p[j + 1] {
                let i = a.i[k];
                if i == j {
                    d[j] = a.x[k]
                } else if a.x[k] != 0.0 {
                    rows[j].insert(i, a.x[k]);
                }
            }
            shifts[j] = reg.static_shift * reg.sign(j, d[j]);
            d[j] += shifts[j];
            if !d[j].is_finite() {
                return Err(Error::NonFinite);
            }
        }

        let mut blocks = Vec::with_capacity(n);
        let mut entries = Vec::with_capacity(a.x.len() / 2);
        let mut eliminated = vec![false; n];
        let mut panel = Vec::new();
        // A remote pivot can leave the current variable active.
        let mut cursor = 0;
        while cursor < n {
            let k = order[cursor];
            if eliminated[k] {
                cursor += 1;
                continue;
            }
            let (p, mut second) = select(&rows, &d, k, pivot);
            let mut diagonal = match second {
                None => Diagonal::One(d[p]),
                Some(q) => Diagonal::pair(q, d[p], rows[p][&q], d[q]),
            };
            if diagonal.strength() < reg.dynamic_floor {
                second = None;
                let replaced = reg.sign(p, d[p]) * reg.dynamic_floor.max(d[p].abs());
                shifts[p] += replaced - d[p];
                if !shifts[p].is_finite() {
                    return Err(Error::NonFinite);
                }
                diagonal = Diagonal::One(replaced);
            }
            if diagonal.strength() == 0.0 {
                return Err(Error::Singular(p));
            }

            // Gather the union of both sparse columns before retiring either.
            panel.clear();
            let start = entries.len();
            for (&i, &x) in &rows[p] {
                if Some(i) == second {
                    continue;
                }
                let y = second.and_then(|q| rows[q].get(&i)).copied().unwrap_or(0.0);
                panel.push((i, x, y));
            }
            if let Some(q) = second {
                for (&i, &y) in &rows[q] {
                    if i != p && !rows[p].contains_key(&i) {
                        panel.push((i, 0.0, y))
                    }
                }
                eliminated[q] = true;
                rows[q].clear();
            }
            eliminated[p] = true;
            rows[p].clear();
            for &(i, x, y) in &panel {
                rows[i].remove(&p);
                if let Some(q) = second {
                    rows[i].remove(&q);
                }
                let (l, r) = diagonal.solve(x, y);
                if !l.is_finite() || !r.is_finite() {
                    return Err(Error::NonFinite);
                }
                entries.push(Entry { row: i, l, r });
            }

            // Rank-one or rank-two Schur update. Mirror each computed value
            // exactly so the pivot search sees a symmetric active matrix.
            for (t, &(j, x, y)) in panel.iter().enumerate() {
                let col = &entries[start + t..];
                d[j] = (-col[0].l).mul_add(x, (-col[0].r).mul_add(y, d[j]));
                if !d[j].is_finite() {
                    return Err(Error::NonFinite);
                }
                for &Entry { row: i, l, r } in &col[1..] {
                    let old = rows[j].get(&i).copied().unwrap_or(0.0);
                    let value = (-l).mul_add(x, (-r).mul_add(y, old));
                    if !value.is_finite() {
                        return Err(Error::NonFinite);
                    }
                    if value == 0.0 {
                        rows[i].remove(&j);
                        rows[j].remove(&i);
                    } else {
                        rows[i].insert(j, value);
                        rows[j].insert(i, value);
                    }
                }
            }
            blocks.push(Block {
                p,
                diagonal,
                end: entries.len(),
            });
        }
        Ok(Self {
            blocks,
            entries,
            shifts,
        })
    }

    /// Signed changes to the original diagonal, including dynamic replacements.
    pub fn diagonal_shifts(&self) -> &[f64] {
        &self.shifts
    }

    /// Positive, negative and zero eigenvalue counts of the factored system.
    pub fn inertia(&self) -> (usize, usize, usize) {
        let mut positive = 0;
        for block in &self.blocks {
            positive += match block.diagonal {
                Diagonal::One(d) => usize::from(d > 0.0),
                Diagonal::Two { det, a, .. } => {
                    if det < 0.0 {
                        1
                    } else {
                        2 * usize::from(a > 0.0)
                    }
                }
            };
        }
        (positive, self.shifts.len() - positive, 0)
    }

    /// Solve the perturbed system in original coordinates without allocations.
    pub fn solve_in_place(&self, b: &mut [f64]) -> Result<(), Error> {
        if b.len() != self.shifts.len() {
            return Err(Error::Dimension);
        }
        let mut start = 0;
        for block in &self.blocks {
            let p = block.p;
            let x = b[p];
            let y = match block.diagonal {
                Diagonal::One(_) => 0.0,
                Diagonal::Two { q, .. } => b[q],
            };
            for e in &self.entries[start..block.end] {
                b[e.row] -= e.l * x + e.r * y;
            }
            let (u, v) = block.diagonal.solve(x, y);
            b[p] = u;
            if let Diagonal::Two { q, .. } = block.diagonal {
                b[q] = v;
            }
            start = block.end;
        }
        for (index, block) in self.blocks.iter().enumerate().rev() {
            let start = if index == 0 {
                0
            } else {
                self.blocks[index - 1].end
            };
            let mut x = b[block.p];
            let mut y = 0.0;
            for e in &self.entries[start..block.end] {
                x -= e.l * b[e.row];
                y += e.r * b[e.row];
            }
            b[block.p] = x;
            if let Diagonal::Two { q, .. } = block.diagonal {
                b[q] -= y;
            }
        }
        if b.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }
}
