use crate::{Dual, Scalar};
use std::{cell::RefCell, ops::*};

#[derive(Clone, Copy)]
enum Op {
    Const(f64),
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Exp,
    Ln,
    Sqrt,
    Sin,
    Cos,
    Log1p,
    Expm1,
    Softplus,
    Sigmoid,
    Tanh,
}
#[derive(Clone, Copy)]
struct Node {
    op: Op,
    a: usize,
    b: usize,
}
struct Builder {
    n: usize,
    nodes: RefCell<Vec<Node>>,
}
#[derive(Clone, Copy)]
pub struct Var<'a> {
    builder: &'a Builder,
    id: usize,
}
impl<'a> Var<'a> {
    fn push(self, op: Op, b: Self) -> Self {
        assert!(std::ptr::eq(self.builder, b.builder));
        let mut nodes = self.builder.nodes.borrow_mut();
        let id = self.builder.n + nodes.len();
        nodes.push(Node {
            op,
            a: self.id,
            b: b.id,
        });
        Self {
            builder: self.builder,
            id,
        }
    }
    pub fn constant(self, x: f64) -> Self {
        self.push(Op::Const(x), self)
    }
    pub fn exp(self) -> Self {
        self.push(Op::Exp, self)
    }
    pub fn ln(self) -> Self {
        self.push(Op::Ln, self)
    }
    pub fn sqrt(self) -> Self {
        self.push(Op::Sqrt, self)
    }
    pub fn sin(self) -> Self {
        self.push(Op::Sin, self)
    }
    pub fn cos(self) -> Self {
        self.push(Op::Cos, self)
    }
    pub fn ln_1p(self) -> Self {
        self.push(Op::Log1p, self)
    }
    pub fn exp_m1(self) -> Self {
        self.push(Op::Expm1, self)
    }
    pub fn softplus(self) -> Self {
        self.push(Op::Softplus, self)
    }
    pub fn sigmoid(self) -> Self {
        self.push(Op::Sigmoid, self)
    }
    pub fn tanh(self) -> Self {
        self.push(Op::Tanh, self)
    }
}
macro_rules! binary {
    ($trait:ident,$method:ident,$op:ident) => {
        impl $trait for Var<'_> {
            type Output = Self;
            fn $method(self, b: Self) -> Self {
                self.push(Op::$op, b)
            }
        }
        impl $trait<f64> for Var<'_> {
            type Output = Self;
            fn $method(self, b: f64) -> Self {
                self.$method(self.constant(b))
            }
        }
        impl<'a> $trait<Var<'a>> for f64 {
            type Output = Var<'a>;
            fn $method(self, b: Var<'a>) -> Var<'a> {
                b.constant(self).$method(b)
            }
        }
    };
}
binary!(Add, add, Add);
binary!(Sub, sub, Sub);
binary!(Mul, mul, Mul);
binary!(Div, div, Div);
impl Neg for Var<'_> {
    type Output = Self;
    fn neg(self) -> Self {
        self.push(Op::Neg, self)
    }
}

pub struct Tape {
    n: usize,
    nodes: Vec<Node>,
    outputs: Vec<usize>,
}
pub struct Work<T> {
    pub(crate) v: Vec<T>,
    pub(crate) bar: Vec<T>,
}
impl Tape {
    pub fn record(n: usize, f: impl for<'a> FnOnce(&[Var<'a>]) -> Vec<Var<'a>>) -> Self {
        assert!(n > 0);
        let builder = Builder {
            n,
            nodes: RefCell::new(vec![]),
        };
        let x: Vec<_> = (0..n)
            .map(|id| Var {
                builder: &builder,
                id,
            })
            .collect();
        let mut outputs: Vec<_> = f(&x)
            .into_iter()
            .map(|v| {
                assert!(std::ptr::eq(v.builder, &builder));
                v.id
            })
            .collect();
        // Compact unreachable instructions once, before allocating any workspaces.
        let mut nodes = builder.nodes.into_inner();
        let mut live = vec![false; n + nodes.len()];
        for &o in &outputs {
            live[o] = true;
        }
        for (i, node) in nodes.iter().enumerate().rev() {
            if live[n + i] && !matches!(node.op, Op::Const(_)) {
                live[node.a] = true;
                live[node.b] = true;
            }
        }
        let mut ids: Vec<_> = (0..live.len()).collect();
        let mut next = 0;
        for i in 0..nodes.len() {
            if live[n + i] {
                let Node { op, a, b } = nodes[i];
                nodes[next] = if matches!(op, Op::Const(_)) {
                    Node { op, a: 0, b: 0 }
                } else {
                    Node {
                        op,
                        a: ids[a],
                        b: ids[b],
                    }
                };
                ids[n + i] = n + next;
                next += 1;
            }
        }
        nodes.truncate(next);
        for o in &mut outputs {
            *o = ids[*o];
        }
        Self { n, nodes, outputs }
    }
    pub fn inputs(&self) -> usize {
        self.n
    }
    pub fn outputs(&self) -> usize {
        self.outputs.len()
    }
    pub fn work<T: Scalar>(&self) -> Work<T> {
        let z = vec![T::constant(0.); self.n + self.nodes.len()];
        Work {
            bar: z.clone(),
            v: z,
        }
    }
    pub(crate) fn run<T: Scalar>(&self, w: &mut Work<T>) {
        use Op::*;
        assert_eq!(w.v.len(), self.n + self.nodes.len());
        let v = &mut w.v;
        for (i, &Node { op, a, b }) in self.nodes.iter().enumerate() {
            let (x, y) = (v[a], v[b]);
            v[self.n + i] = match op {
                Const(c) => T::constant(c),
                Add => x + y,
                Sub => x - y,
                Mul => x * y,
                Div => x / y,
                Neg => -x,
                Exp => x.exp(),
                Ln => x.ln(),
                Sqrt => x.sqrt(),
                Sin => x.sin(),
                Cos => x.cos(),
                Log1p => x.ln_1p(),
                Expm1 => x.exp_m1(),
                Softplus => x.softplus(),
                Sigmoid => x.sigmoid(),
                Tanh => x.tanh(),
            };
        }
    }
    pub(crate) fn reverse<T: Scalar>(&self, w: &mut Work<T>, seed: &[f64]) {
        assert_eq!(seed.len(), self.outputs());
        let d = &mut w.bar;
        d.fill(T::constant(0.));
        for (&i, &s) in self.outputs.iter().zip(seed) {
            d[i] = d[i] + T::constant(s)
        }
        self.propagate(w);
    }
    pub(crate) fn propagate<T: Scalar>(&self, w: &mut Work<T>) {
        use Op::*;
        let v = &w.v;
        let d = &mut w.bar;
        for (i, &Node { op, a, b }) in self.nodes.iter().enumerate().rev() {
            let k = self.n + i;
            let (g, z) = (d[k], v[k]);
            // A zero primal adjoint alone does not imply a zero Hessian contribution.
            if g.is_zero() {
                continue;
            }
            match op {
                Const(_) => (),
                Log1p => d[a] = d[a] + g / (T::constant(1.) + v[a]),
                Expm1 => d[a] = d[a] + g * v[a].exp(),
                Softplus => d[a] = d[a] + g * v[a].sigmoid(),
                Sigmoid => d[a] = d[a] + g * z * (-v[a]).sigmoid(),
                Add => {
                    d[a] = d[a] + g;
                    d[b] = d[b] + g
                }
                Sub => {
                    d[a] = d[a] + g;
                    d[b] = d[b] - g
                }
                Mul => {
                    d[a] = d[a] + g * v[b];
                    d[b] = d[b] + g * v[a]
                }
                Div => {
                    let t = g / v[b];
                    d[a] = d[a] + t;
                    d[b] = d[b] - t * z
                }
                Neg => d[a] = d[a] - g,
                Exp => d[a] = d[a] + g * z,
                Ln => d[a] = d[a] + g / v[a],
                Sqrt => d[a] = d[a] + g * T::constant(0.5) / z,
                Sin => d[a] = d[a] + g * v[a].cos(),
                Cos => d[a] = d[a] - g * v[a].sin(),
                Tanh => d[a] = d[a] + g * (T::constant(1.) - z * z),
            }
        }
    }
    pub fn forward<T: Scalar>(&self, x: &[T], out: &mut [T], w: &mut Work<T>) {
        assert_eq!(out.len(), self.outputs());
        w.v[..self.n].copy_from_slice(x);
        self.run(w);
        for (o, &i) in out.iter_mut().zip(&self.outputs) {
            *o = w.v[i]
        }
    }
    pub fn vjp(&self, x: &[f64], seed: &[f64], out: &mut [f64], w: &mut Work<f64>) {
        w.v[..self.n].copy_from_slice(x);
        self.run(w);
        self.reverse(w, seed);
        out.copy_from_slice(&w.bar[..self.n])
    }
    pub fn gradient(&self, x: &[f64], out: &mut [f64], w: &mut Work<f64>) -> f64 {
        self.vjp(x, &[1.], out, w);
        w.v[self.outputs[0]]
    }
    pub fn hvp(&self, x: &[f64], direction: &[f64], out: &mut [f64], w: &mut Work<Dual<1>>) {
        self.weighted_hvp(x, &[1.], direction, out, w)
    }
    /// Hessian of a fixed linear combination of outputs times a direction.
    pub fn weighted_hvp(
        &self,
        x: &[f64],
        weights: &[f64],
        direction: &[f64],
        out: &mut [f64],
        w: &mut Work<Dual<1>>,
    ) {
        assert_eq!(direction.len(), self.n);
        assert_eq!(x.len(), self.n);
        assert_eq!(out.len(), self.n);
        for i in 0..self.n {
            w.v[i] = Dual {
                value: x[i],
                tangent: [direction[i]],
            }
        }
        self.run(w);
        self.reverse(w, weights);
        for (o, d) in out.iter_mut().zip(&w.bar) {
            *o = d.tangent[0]
        }
    }
    /// Forward Jacobian in row-major order, N columns per sweep.
    pub fn jacfwd<const N: usize>(&self, x: &[f64], out: &mut [f64], w: &mut Work<Dual<N>>) {
        assert_eq!(x.len(), self.n);
        assert_eq!(out.len(), self.n * self.outputs());
        for start in (0..self.n).step_by(N) {
            for (i, &value) in x.iter().enumerate() {
                w.v[i] = Dual {
                    value,
                    tangent: std::array::from_fn(|l| f64::from(i == start + l)),
                };
            }
            self.run(w);
            let len = N.min(self.n - start);
            for (row, &o) in out.chunks_exact_mut(self.n).zip(&self.outputs) {
                row[start..start + len].copy_from_slice(&w.v[o].tangent[..len]);
            }
        }
    }
    pub fn jacobian(&self, x: &[f64], out: &mut [f64], w: &mut Work<f64>) {
        assert_eq!(out.len(), self.n * self.outputs());
        w.v[..self.n].copy_from_slice(x);
        self.run(w);

        for (i, row) in out.chunks_exact_mut(self.n).enumerate() {
            w.bar.fill(0.);
            w.bar[self.outputs[i]] = 1.;
            self.propagate(w);
            row.copy_from_slice(&w.bar[..self.n]);
        }
    }
    pub fn hessian<const N: usize>(&self, x: &[f64], out: &mut [f64], w: &mut Work<Dual<N>>) {
        assert_eq!(x.len(), self.n);
        assert_eq!(out.len(), self.n * self.n);
        for start in (0..self.n).step_by(N) {
            for (i, &value) in x.iter().enumerate() {
                w.v[i] = Dual {
                    value,
                    tangent: std::array::from_fn(|l| f64::from(i == start + l)),
                }
            }
            self.run(w);
            self.reverse(w, &[1.]);
            for (row, d) in out.chunks_exact_mut(self.n).zip(&w.bar) {
                let count = N.min(self.n - start);
                row[start..start + count].copy_from_slice(&d.tangent[..count])
            }
        }
    }
    pub(crate) fn output(&self, i: usize) -> usize {
        self.outputs[i]
    }
}

impl Tape {
    /// Conservative output dependencies. No sample point is needed.
    pub fn jacobian_pattern(&self) -> Vec<(usize, usize)> {
        self.structure(false)
    }
    /// Lower triangle of the union over all output Hessians.
    pub fn hessian_pattern(&self) -> Vec<(usize, usize)> {
        self.structure(true)
    }
    fn structure(&self, curvature: bool) -> Vec<(usize, usize)> {
        use Op::*;
        use std::collections::BTreeSet;
        // Move a dependency set at its last use. This avoids copying a growing
        // support at every addition in a large scalar reduction.
        let mut uses = vec![0usize; self.n + self.nodes.len()];
        for node in &self.nodes {
            if !matches!(node.op, Const(_)) {
                uses[node.a] += 1;
                if node.b != node.a {
                    uses[node.b] += 1;
                }
            }
        }
        for &o in &self.outputs {
            uses[o] += 1;
        }
        let mut sets: Vec<BTreeSet<usize>> = (0..self.n).map(|i| BTreeSet::from([i])).collect();
        let mut edges = BTreeSet::new();
        let mut cross = |left: &BTreeSet<usize>, right: &BTreeSet<usize>| {
            for &i in left {
                for &j in right {
                    edges.insert((i.max(j), i.min(j)));
                }
            }
        };
        for &Node { a, b, op } in &self.nodes {
            if matches!(op, Const(_)) {
                sets.push(BTreeSet::new());
                continue;
            }
            if curvature {
                match op {
                    Add | Sub | Neg => (),
                    Mul => cross(&sets[a], &sets[b]),
                    Div => {
                        cross(&sets[a], &sets[b]);
                        cross(&sets[b], &sets[b]);
                    }
                    _ => cross(&sets[a], &sets[a]),
                }
            }
            let mut take = |k: usize| {
                uses[k] -= 1;
                if uses[k] == 0 {
                    std::mem::take(&mut sets[k])
                } else {
                    sets[k].clone()
                }
            };
            let mut s = take(a);
            if a != b {
                let mut other = take(b);
                if other.len() > s.len() {
                    std::mem::swap(&mut s, &mut other);
                }
                s.extend(other);
            }
            sets.push(s);
        }
        if curvature {
            return edges.into_iter().collect();
        }
        self.outputs
            .iter()
            .enumerate()
            .flat_map(|(i, &o)| sets[o].iter().map(move |&j| (i, j)))
            .collect()
    }
}
