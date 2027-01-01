use crate::{Error, Result};
use std::{collections::BTreeMap, ops::*};
pub type Gradient = BTreeMap<usize, f64>;
/// Upper triangle, with actual second derivatives on the diagonal.
pub type Hessian = BTreeMap<(usize, usize), f64>;
#[derive(Clone, Debug, Default)]
pub struct Jet {
    pub value: f64,
    pub grad: Gradient,
    pub hess: Hessian,
}
#[derive(Clone, Debug)]
enum Op {
    Var(usize),
    Const(f64),
    Add,
    Mul,
    Exp,
    Log,
    Sin,
    Cos,
    Inv,
    Sqrt,
}
#[derive(Clone, Debug)]
pub struct Expr(Vec<Op>, u8);
impl From<f64> for Expr {
    fn from(v: f64) -> Self {
        Self(vec![Op::Const(v)], 0)
    }
}
impl Expr {
    pub fn var(i: usize) -> Self {
        Self(vec![Op::Var(i)], 1)
    }
    pub fn degree(&self) -> u8 {
        self.1
    }
    fn unary(mut self, op: Op) -> Self {
        self.0.push(op);
        if self.1 > 0 {
            self.1 = 3
        }
        self
    }
    pub fn exp(self) -> Self {
        self.unary(Op::Exp)
    }
    pub fn ln(self) -> Self {
        self.unary(Op::Log)
    }
    pub fn sin(self) -> Self {
        self.unary(Op::Sin)
    }
    pub fn cos(self) -> Self {
        self.unary(Op::Cos)
    }
    pub fn sqrt(self) -> Self {
        self.unary(Op::Sqrt)
    }
    pub fn square(self) -> Self {
        self.clone() * self
    }
    /// Evaluate a tape with reusable stack storage. No derivative maps are built.
    pub fn value(&self, x: &[f64], stack: &mut Vec<f64>) -> Result<f64> {
        stack.clear();
        for op in &self.0 {
            let v = match *op {
                Op::Var(i) => *x.get(i).ok_or(Error::Invalid)?,
                Op::Const(v) => v,
                Op::Mul => stack.pop().unwrap() * stack.pop().unwrap(),
                Op::Add => stack.pop().unwrap() + stack.pop().unwrap(),
                Op::Sin => stack.pop().unwrap().sin(),
                Op::Cos => stack.pop().unwrap().cos(),
                Op::Exp => stack.pop().unwrap().exp(),
                Op::Log => stack.pop().unwrap().ln(),
                Op::Inv => stack.pop().unwrap().recip(),
                Op::Sqrt => stack.pop().unwrap().sqrt(),
            };
            if !v.is_finite() {
                return Err(Error::Domain);
            }
            stack.push(v)
        }
        Ok(stack[0])
    }
    pub fn eval(&self, x: &[f64]) -> Result<Jet> {
        let mut stack = Vec::<Jet>::new();
        for op in &self.0 {
            match *op {
                Op::Var(i) => stack.push(Jet {
                    value: *x.get(i).ok_or(Error::Invalid)?,
                    grad: Gradient::from([(i, 1.)]),
                    ..Default::default()
                }),
                Op::Const(v) => stack.push(Jet {
                    value: v,
                    ..Default::default()
                }),
                Op::Add | Op::Mul => {
                    let b = stack.pop().unwrap();
                    let a = stack.last_mut().unwrap();
                    let scale = if matches!(op, Op::Mul) {
                        for v in a.hess.values_mut() {
                            *v *= b.value
                        }
                        for (&i, &u) in &a.grad {
                            for (&j, &v) in &b.grad {
                                *a.hess.entry((i.min(j), i.max(j))).or_default() +=
                                    u * v * if i == j { 2. } else { 1. };
                            }
                        }
                        for v in a.grad.values_mut() {
                            *v *= b.value
                        }
                        let old = a.value;
                        a.value *= b.value;
                        old
                    } else {
                        a.value += b.value;
                        1.
                    };
                    for (i, v) in b.grad {
                        *a.grad.entry(i).or_default() += scale * v
                    }
                    for (ij, v) in b.hess {
                        *a.hess.entry(ij).or_default() += scale * v
                    }
                }
                _ => {
                    let a = stack.last_mut().unwrap();
                    let t = a.value;
                    let (y, d, h) = match op {
                        Op::Exp => (t.exp(), t.exp(), t.exp()),
                        Op::Log => (t.ln(), t.recip(), -t.recip() * t.recip()),
                        Op::Sin => (t.sin(), t.cos(), -t.sin()),
                        Op::Cos => (t.cos(), -t.sin(), -t.cos()),
                        Op::Inv => {
                            let r = t.recip();
                            (r, -r * r, 2. * r * r * r)
                        }
                        Op::Sqrt => (t.sqrt(), 0.5 / t.sqrt(), -0.25 / t.sqrt() / t),
                        _ => unreachable!(),
                    };
                    a.value = y;
                    for v in a.hess.values_mut() {
                        *v *= d
                    }
                    for (&i, &u) in &a.grad {
                        for (&j, &v) in a.grad.range(i..) {
                            *a.hess.entry((i, j)).or_default() += h * u * v
                        }
                    }
                    for v in a.grad.values_mut() {
                        *v *= d
                    }
                }
            }
            if !stack.last().unwrap().value.is_finite() {
                return Err(Error::Domain);
            }
        }
        let mut a = stack.pop().unwrap();
        a.grad.retain(|_, v| *v != 0.);
        a.hess.retain(|_, v| *v != 0.);
        if a.grad
            .values()
            .chain(a.hess.values())
            .any(|v| !v.is_finite())
        {
            return Err(Error::Domain);
        }
        Ok(a)
    }
}
impl<T: Into<Expr>> Add<T> for Expr {
    type Output = Self;
    fn add(mut self, b: T) -> Self {
        let b = b.into();
        self.1 = self.1.max(b.1);
        self.0.extend(b.0);
        self.0.push(Op::Add);
        self
    }
}
impl<T: Into<Expr>> Mul<T> for Expr {
    type Output = Self;
    fn mul(mut self, b: T) -> Self {
        let b = b.into();
        self.1 = self.1.saturating_add(b.1).min(3);
        self.0.extend(b.0);
        self.0.push(Op::Mul);
        self
    }
}
impl Neg for Expr {
    type Output = Self;
    fn neg(self) -> Self {
        self * (-1.)
    }
}
impl<T: Into<Expr>> Sub<T> for Expr {
    type Output = Self;
    fn sub(self, b: T) -> Self {
        self + (-b.into())
    }
}
impl<T: Into<Expr>> Div<T> for Expr {
    type Output = Self;
    fn div(self, b: T) -> Self {
        self.mul(b.into().unary(Op::Inv))
    }
}
impl Mul<Expr> for f64 {
    type Output = Expr;
    fn mul(self, b: Expr) -> Expr {
        b * self
    }
}
impl std::iter::Sum for Expr {
    fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
        it.fold(0.0.into(), Self::add)
    }
}
