//! Capacitated network simplex with a lexicographic artificial root.
use crate::{Error, Result};
#[derive(Clone, Copy, Debug)]
pub struct Arc {
    pub from: usize,
    pub to: usize,
    pub capacity: i64,
    pub cost: i64,
}
#[derive(Debug)]
pub struct Flow {
    pub flow: Vec<i64>,
    pub cost: i128,
}
/// Positive supply means net outflow. Arc order breaks pivot ties.
pub fn min_cost(supply: &[i64], arcs: &[Arc]) -> Result<Flow> {
    let n = supply.len();
    let m = arcs.len();
    if n == 0
        || arcs
            .iter()
            .any(|e| e.from >= n || e.to >= n || e.capacity < 0)
    {
        return Err(Error::Invalid);
    }
    if supply.iter().map(|&s| s as i128).sum::<i128>() != 0 {
        return Err(Error::Infeasible);
    }
    let mut edges = arcs.to_vec();
    let mut x = vec![0i128; m];
    let mut tree = vec![false; m];
    for (i, &s) in supply.iter().enumerate() {
        let (from, to) = if s >= 0 { (i, n) } else { (n, i) };
        edges.push(Arc {
            from,
            to,
            capacity: i64::MAX,
            cost: 0,
        });
        tree.push(true);
        x.push((s as i128).abs())
    }
    let cap = |i: usize| {
        if i < m {
            edges[i].capacity as i128
        } else {
            i128::MAX
        }
    };
    let mut tree_edges: Vec<_> = (m..m + n).collect();
    let mut slot = vec![0; m];
    slot.extend(0..n);
    let mut degrees = vec![0usize; n + 1];
    for e in &edges {
        degrees[e.from] += 1;
        degrees[e.to] += 1;
    }
    let mut adj: Vec<Vec<(usize, usize, i128)>> =
        degrees.into_iter().map(Vec::with_capacity).collect();
    let mut parent = vec![(0, 0, 0i128); n + 1];
    let mut depth = vec![0; n + 1];
    let mut price = vec![(0i128, 0i128); n + 1];
    let mut stack = Vec::with_capacity(n + 1);
    let mut cycle = Vec::with_capacity(n + 1);
    loop {
        for a in &mut adj {
            a.clear()
        }
        for &i in &tree_edges {
            let e = &edges[i];
            adj[e.from].push((e.to, i, 1i128));
            adj[e.to].push((e.from, i, -1))
        }
        stack.push(n);
        parent[n].0 = n;
        while let Some(u) = stack.pop() {
            for &(v, i, d) in &adj[u] {
                if v != parent[u].0 {
                    parent[v] = (u, i, d);
                    depth[v] = depth[u] + 1;
                    price[v] = (
                        price[u].0 + d * i128::from(i >= m),
                        price[u].1 + d * edges[i].cost as i128,
                    );
                    stack.push(v)
                }
            }
        }
        let entering = edges.iter().enumerate().find_map(|(i, e)| {
            if tree[i] || cap(i) == 0 {
                return None;
            }
            let d = if x[i] == 0 { 1 } else { -1 };
            let reduced = (
                d * (i128::from(i >= m) + price[e.from].0 - price[e.to].0),
                d * (e.cost as i128 + price[e.from].1 - price[e.to].1),
            );
            (reduced < (0, 0)).then_some((i, d))
        });
        let Some((i, d)) = entering else { break };
        let e = edges[i];
        let (mut u, mut v) = if d > 0 {
            (e.to, e.from)
        } else {
            (e.from, e.to)
        };
        cycle.clear();
        cycle.push((i, d));
        while u != v {
            if depth[u] >= depth[v] {
                let (p, j, s) = parent[u];
                cycle.push((j, -s));
                u = p
            } else {
                let (p, j, s) = parent[v];
                cycle.push((j, s));
                v = p
            }
        }
        let (step, leave) = cycle
            .iter()
            .map(|&(j, s)| (if s > 0 { cap(j) - x[j] } else { x[j] }, j))
            .min()
            .unwrap();
        for &(j, s) in &cycle {
            x[j] += s * step
        }
        if leave != i {
            tree_edges[slot[leave]] = i;
            slot[i] = slot[leave];
            tree[i] = true;
            tree[leave] = false;
        }
    }
    if x[m..].iter().any(|&f| f != 0) {
        return Err(Error::Infeasible);
    }
    let cost = arcs.iter().zip(&x).try_fold(0i128, |a, (e, &f)| {
        a.checked_add(f * e.cost as i128).ok_or(Error::Numerical)
    })?;
    Ok(Flow {
        cost,
        flow: x[..m].iter().map(|&v| v as i64).collect(),
    })
}
