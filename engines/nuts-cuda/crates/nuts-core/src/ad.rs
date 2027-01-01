//! Reverse-mode Wengert-tape automatic differentiation engine.

use crate::math::{
    digamma, log1m_exp, log1p_exp, log_normal_cdf, log_normal_pdf, log_sigmoid, sigmoid,
};

/// Handle to a variable node on a [`Tape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var(pub(crate) usize);

#[derive(Debug, Clone, Copy)]
enum Op {
    Input,
    Const,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Neg(usize),
    AddConst(usize),
    MulConst(usize, f64),
    Exp(usize),
    Ln(usize),
    Sqrt(usize),
    PowConst(usize, f64),
    Tanh(usize),
    Sigmoid(usize),
    Softplus(usize),
    LogSigmoid(usize),
    Log1mExpNeg(usize),
    LogNormalCdf(usize),
    Lgamma(usize),
    OrdinalLogitDiff(usize, usize),
    LinearComb {
        offset: usize,
        constants: usize,
        len: usize,
    },
    Sum {
        offset: usize,
        len: usize,
    },
    LogSumExp {
        offset: usize,
        len: usize,
    },
    NormalLpdf {
        y: f64,
        mu: usize,
        sigma: usize,
    },
    BernoulliLogitLpmf {
        y: f64,
        eta: usize,
    },
    BinomialLogitLpmf {
        y: f64,
        trials: f64,
        eta: usize,
    },
    PoissonLogLpmf {
        y: f64,
        eta: usize,
    },
}

/// Reusable reverse-mode Wengert tape for zero-allocation repeated gradient evaluations.
#[derive(Debug, Clone, Default)]
pub struct Tape {
    ops: Vec<Op>,
    vals: Vec<f64>,
    grads: Vec<f64>,
    aux_vars: Vec<usize>,
    aux_consts: Vec<f64>,
}

impl Tape {
    /// Creates an empty Wengert tape.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a Wengert tape with preallocated node capacity.
    pub fn with_capacity(nodes: usize) -> Self {
        Self {
            ops: Vec::with_capacity(nodes),
            vals: Vec::with_capacity(nodes),
            grads: Vec::with_capacity(nodes),
            aux_vars: Vec::with_capacity(nodes / 2),
            aux_consts: Vec::with_capacity(nodes / 2),
        }
    }

    /// Clears all recorded operations while retaining heap allocations.
    pub fn reset(&mut self) {
        self.ops.clear();
        self.vals.clear();
        self.grads.clear();
        self.aux_vars.clear();
        self.aux_consts.clear();
    }

    #[inline]
    fn push(&mut self, op: Op, val: f64) -> Var {
        let idx = self.ops.len();
        self.ops.push(op);
        self.vals.push(val);
        self.grads.push(0.0);
        Var(idx)
    }

    /// Returns the primal value of variable `v`.
    #[inline]
    pub fn value(&self, v: Var) -> f64 {
        self.vals[v.0]
    }

    /// Returns the accumulated adjoint `d(output)/d(v)` after [`Tape::backward`].
    #[inline]
    pub fn grad(&self, v: Var) -> f64 {
        self.grads[v.0]
    }

    /// Pushes an independent input variable.
    #[inline]
    pub fn var(&mut self, val: f64) -> Var {
        self.push(Op::Input, val)
    }

    /// Pushes a slice of independent input variables and returns their handles.
    pub fn vars(&mut self, xs: &[f64]) -> Vec<Var> {
        xs.iter().map(|&x| self.var(x)).collect()
    }

    /// Pushes a constant scalar node.
    #[inline]
    pub fn constant(&mut self, val: f64) -> Var {
        self.push(Op::Const, val)
    }

    /// `a + b`
    #[inline]
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let val = self.vals[a.0] + self.vals[b.0];
        self.push(Op::Add(a.0, b.0), val)
    }

    /// `a - b`
    #[inline]
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        let val = self.vals[a.0] - self.vals[b.0];
        self.push(Op::Sub(a.0, b.0), val)
    }

    /// `a * b`
    #[inline]
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let val = self.vals[a.0] * self.vals[b.0];
        self.push(Op::Mul(a.0, b.0), val)
    }

    /// `a / b`
    #[inline]
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        let val = self.vals[a.0] / self.vals[b.0];
        self.push(Op::Div(a.0, b.0), val)
    }

    /// `-a`
    #[inline]
    pub fn neg(&mut self, a: Var) -> Var {
        let val = -self.vals[a.0];
        self.push(Op::Neg(a.0), val)
    }

    /// `a + c`
    #[inline]
    pub fn add_const(&mut self, a: Var, c: f64) -> Var {
        let val = self.vals[a.0] + c;
        self.push(Op::AddConst(a.0), val)
    }

    /// `a * c`
    #[inline]
    pub fn mul_const(&mut self, a: Var, c: f64) -> Var {
        let val = self.vals[a.0] * c;
        self.push(Op::MulConst(a.0, c), val)
    }

    /// `exp(a)`
    #[inline]
    pub fn exp(&mut self, a: Var) -> Var {
        let val = self.vals[a.0].exp();
        self.push(Op::Exp(a.0), val)
    }

    /// `ln(a)`
    #[inline]
    pub fn ln(&mut self, a: Var) -> Var {
        let val = self.vals[a.0].ln();
        self.push(Op::Ln(a.0), val)
    }

    /// `sqrt(a)`
    #[inline]
    pub fn sqrt(&mut self, a: Var) -> Var {
        let val = self.vals[a.0].sqrt();
        self.push(Op::Sqrt(a.0), val)
    }

    /// `a^p` for constant `p`
    #[inline]
    pub fn pow_const(&mut self, a: Var, p: f64) -> Var {
        let val = self.vals[a.0].powf(p);
        self.push(Op::PowConst(a.0, p), val)
    }

    /// `tanh(a)`
    #[inline]
    pub fn tanh(&mut self, a: Var) -> Var {
        let val = self.vals[a.0].tanh();
        self.push(Op::Tanh(a.0), val)
    }

    /// `1 / (1 + exp(-a))`
    #[inline]
    pub fn sigmoid(&mut self, a: Var) -> Var {
        let val = sigmoid(self.vals[a.0]);
        self.push(Op::Sigmoid(a.0), val)
    }

    /// `ln(1 + exp(a))`
    #[inline]
    pub fn softplus(&mut self, a: Var) -> Var {
        let val = log1p_exp(self.vals[a.0]);
        self.push(Op::Softplus(a.0), val)
    }

    /// `ln(sigmoid(a)) = -ln(1 + exp(-a))`
    #[inline]
    pub fn log_sigmoid(&mut self, a: Var) -> Var {
        let val = log_sigmoid(self.vals[a.0]);
        self.push(Op::LogSigmoid(a.0), val)
    }

    /// `ln(1 - exp(-a))` for `a > 0`
    #[inline]
    pub fn log1m_exp_neg(&mut self, a: Var) -> Var {
        let x = self.vals[a.0];
        let val = log1m_exp(-x);
        self.push(Op::Log1mExpNeg(a.0), val)
    }

    /// `ln(Phi(a))`
    #[inline]
    pub fn log_normal_cdf(&mut self, a: Var) -> Var {
        let val = log_normal_cdf(self.vals[a.0]);
        self.push(Op::LogNormalCdf(a.0), val)
    }

    /// `ln(Gamma(a))`
    #[inline]
    pub fn lgamma(&mut self, a: Var) -> Var {
        let val = lgamma_checked(self.vals[a.0]);
        self.push(Op::Lgamma(a.0), val)
    }

    /// Numerically stable `ln(sigmoid(u) - sigmoid(v))` for `u > v`.
    #[inline]
    pub fn ordinal_logit_diff(&mut self, u: Var, v: Var) -> Var {
        let uv = self.vals[u.0];
        let vv = self.vals[v.0];
        let diff = uv - vv;
        let val = if diff <= 0.0 {
            f64::NEG_INFINITY
        } else {
            log_sigmoid(uv) + log_sigmoid(-vv) + log1m_exp(-diff)
        };
        self.push(Op::OrdinalLogitDiff(u.0, v.0), val)
    }

    /// Fused linear combination `bias + sum_k coeffs[k] * vars[k]`.
    pub fn linear_comb(&mut self, vars: &[Var], coeffs: &[f64], bias: f64) -> Var {
        let offset = self.aux_vars.len();
        let constants = self.aux_consts.len();
        let len = vars.len().min(coeffs.len());
        let mut val = bias;
        for i in 0..len {
            let v = vars[i].0;
            let c = coeffs[i];
            self.aux_vars.push(v);
            self.aux_consts.push(c);
            val += c * self.vals[v];
        }
        self.push(
            Op::LinearComb {
                offset,
                constants,
                len,
            },
            val,
        )
    }

    /// Fused sum `sum_k vars[k]`.
    pub fn sum(&mut self, vars: &[Var]) -> Var {
        let offset = self.aux_vars.len();
        let len = vars.len();
        let mut val = 0.0;
        for &v in vars {
            self.aux_vars.push(v.0);
            val += self.vals[v.0];
        }
        self.push(Op::Sum { offset, len }, val)
    }

    /// Fused `log_sum_exp` over `vars`.
    pub fn log_sum_exp(&mut self, vars: &[Var]) -> Var {
        let offset = self.aux_vars.len();
        let len = vars.len();
        if len == 0 {
            return self.constant(f64::NEG_INFINITY);
        }
        let mut max_v = f64::NEG_INFINITY;
        for &v in vars {
            self.aux_vars.push(v.0);
            let xv = self.vals[v.0];
            if xv > max_v {
                max_v = xv;
            }
        }
        let val = if !max_v.is_finite() {
            max_v
        } else {
            let mut sum_exp = 0.0;
            for &v in vars {
                sum_exp += (self.vals[v.0] - max_v).exp();
            }
            max_v + sum_exp.ln()
        };
        self.push(Op::LogSumExp { offset, len }, val)
    }

    /// Fused `log N(y | mu, sigma)`.
    #[inline]
    pub fn normal_lpdf(&mut self, y: f64, mu: Var, sigma: Var) -> Var {
        let m = self.vals[mu.0];
        let s = self.vals[sigma.0];
        let z = (y - m) / s;
        let val = -0.918_938_533_204_672_7 - s.ln() - 0.5 * z * z;
        self.push(
            Op::NormalLpdf {
                y,
                mu: mu.0,
                sigma: sigma.0,
            },
            val,
        )
    }

    /// Fused `log Bernoulli(y | sigmoid(eta))` where `y` is 0.0 or 1.0.
    #[inline]
    pub fn bernoulli_logit_lpmf(&mut self, y: f64, eta: Var) -> Var {
        let e = self.vals[eta.0];
        let val = y * log_sigmoid(e) + (1.0 - y) * log_sigmoid(-e);
        self.push(Op::BernoulliLogitLpmf { y, eta: eta.0 }, val)
    }

    /// Fused `log Binomial(y | trials, sigmoid(eta))` up to constant `log_binom_coeff`.
    #[inline]
    pub fn binomial_logit_lpmf(
        &mut self,
        y: f64,
        trials: f64,
        log_binom_coeff: f64,
        eta: Var,
    ) -> Var {
        let e = self.vals[eta.0];
        let val = log_binom_coeff + y * log_sigmoid(e) + (trials - y) * log_sigmoid(-e);
        self.push(
            Op::BinomialLogitLpmf {
                y,
                trials,
                eta: eta.0,
            },
            val,
        )
    }

    /// Fused `log Poisson(y | exp(eta))` given precomputed `lgamma_y1 = lgamma(y + 1)`.
    #[inline]
    pub fn poisson_log_lpmf(&mut self, y: f64, lgamma_y1: f64, eta: Var) -> Var {
        let e = self.vals[eta.0];
        let val = y * e - e.exp() - lgamma_y1;
        self.push(Op::PoissonLogLpmf { y, eta: eta.0 }, val)
    }

    /// Number of nodes currently recorded on the tape.
    #[inline]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Returns `true` if the tape is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Runs the reverse-mode pass starting from `d(output)/d(output) = 1.0`.
    pub fn backward(&mut self, output: Var) {
        self.backward_from_seeds(output.0, &[(output, 1.0)]);
    }

    /// Runs the reverse-mode pass over nodes `0..=max_idx` with arbitrary initial adjoint seeds.
    pub fn backward_from_seeds(&mut self, max_idx: usize, seeds: &[(Var, f64)]) {
        self.grads.fill(0.0);
        for &(v, seed) in seeds {
            if v.0 <= max_idx {
                self.grads[v.0] += seed;
            }
        }

        for idx in (0..=max_idx.min(self.ops.len().saturating_sub(1))).rev() {
            let g = self.grads[idx];
            if g == 0.0 {
                continue;
            }
            match self.ops[idx] {
                Op::Input | Op::Const => {}
                Op::Add(a, b) => {
                    self.grads[a] += g;
                    self.grads[b] += g;
                }
                Op::Sub(a, b) => {
                    self.grads[a] += g;
                    self.grads[b] -= g;
                }
                Op::Mul(a, b) => {
                    let va = self.vals[a];
                    let vb = self.vals[b];
                    self.grads[a] += g * vb;
                    self.grads[b] += g * va;
                }
                Op::Div(a, b) => {
                    let va = self.vals[a];
                    let vb = self.vals[b];
                    self.grads[a] += g / vb;
                    self.grads[b] -= g * va / (vb * vb);
                }
                Op::Neg(a) => {
                    self.grads[a] -= g;
                }
                Op::AddConst(a) => {
                    self.grads[a] += g;
                }
                Op::MulConst(a, c) => {
                    self.grads[a] += g * c;
                }
                Op::Exp(a) => {
                    let v = self.vals[idx];
                    self.grads[a] += g * v;
                }
                Op::Ln(a) => {
                    self.grads[a] += g / self.vals[a];
                }
                Op::Sqrt(a) => {
                    let v = self.vals[idx];
                    self.grads[a] += g * (0.5 / v);
                }
                Op::PowConst(a, p) => {
                    let va = self.vals[a];
                    self.grads[a] += g * p * va.powf(p - 1.0);
                }
                Op::Tanh(a) => {
                    let t = self.vals[idx];
                    self.grads[a] += g * (1.0 - t * t);
                }
                Op::Sigmoid(a) => {
                    let s = self.vals[idx];
                    self.grads[a] += g * s * (1.0 - s);
                }
                Op::Softplus(a) => {
                    self.grads[a] += g * sigmoid(self.vals[a]);
                }
                Op::LogSigmoid(a) => {
                    self.grads[a] += g * sigmoid(-self.vals[a]);
                }
                Op::Log1mExpNeg(a) => {
                    let x = self.vals[a];
                    let deriv = if x > 40.0 { 0.0 } else { 1.0 / x.exp_m1() };
                    self.grads[a] += g * deriv;
                }
                Op::LogNormalCdf(a) => {
                    let x = self.vals[a];
                    let lcdf = self.vals[idx];
                    let deriv = (log_normal_pdf(x) - lcdf).exp();
                    self.grads[a] += g * deriv;
                }
                Op::Lgamma(a) => {
                    self.grads[a] += g * digamma(self.vals[a]);
                }
                Op::OrdinalLogitDiff(u, v) => {
                    let uv = self.vals[u];
                    let vv = self.vals[v];
                    let diff = uv - vv;
                    let inv_em1 = if diff > 40.0 {
                        0.0
                    } else {
                        1.0 / diff.exp_m1()
                    };
                    self.grads[u] += g * (sigmoid(-uv) + inv_em1);
                    self.grads[v] -= g * (sigmoid(vv) + inv_em1);
                }
                Op::LinearComb {
                    offset,
                    constants,
                    len,
                } => {
                    for k in 0..len {
                        let v = self.aux_vars[offset + k];
                        let c = self.aux_consts[constants + k];
                        self.grads[v] += g * c;
                    }
                }
                Op::Sum { offset, len } => {
                    for k in 0..len {
                        let v = self.aux_vars[offset + k];
                        self.grads[v] += g;
                    }
                }
                Op::LogSumExp { offset, len } => {
                    let lse = self.vals[idx];
                    if lse.is_finite() {
                        for k in 0..len {
                            let v = self.aux_vars[offset + k];
                            self.grads[v] += g * (self.vals[v] - lse).exp();
                        }
                    }
                }
                Op::NormalLpdf { y, mu, sigma } => {
                    let m = self.vals[mu];
                    let s = self.vals[sigma];
                    let diff = y - m;
                    let inv_s2 = 1.0 / (s * s);
                    self.grads[mu] += g * diff * inv_s2;
                    self.grads[sigma] += g * (diff * diff * inv_s2 - 1.0) / s;
                }
                Op::BernoulliLogitLpmf { y, eta } => {
                    let p = sigmoid(self.vals[eta]);
                    self.grads[eta] += g * (y - p);
                }
                Op::BinomialLogitLpmf { y, trials, eta } => {
                    let p = sigmoid(self.vals[eta]);
                    self.grads[eta] += g * (y - trials * p);
                }
                Op::PoissonLogLpmf { y, eta } => {
                    let lambda = self.vals[eta].exp();
                    self.grads[eta] += g * (y - lambda);
                }
            }
        }
    }
}

#[inline]
fn lgamma_checked(x: f64) -> f64 {
    crate::math::lgamma(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_diff_elementary_ops() {
        let mut tape = Tape::new();
        let x0 = [0.7, -1.2, 2.3, 0.4];
        let mut check_fn = |f: fn(&mut Tape, &[Var]) -> Var| {
            tape.reset();
            let vs = tape.vars(&x0);
            let out = f(&mut tape, &vs);
            let val = tape.value(out);
            tape.backward(out);
            let grads: Vec<f64> = vs.iter().map(|&v| tape.grad(v)).collect();

            let h = 1e-6;
            for i in 0..x0.len() {
                let mut xp = x0;
                xp[i] += h;
                tape.reset();
                let vsp = tape.vars(&xp);
                let outp = f(&mut tape, &vsp);
                let fp = tape.value(outp);

                let mut xm = x0;
                xm[i] -= h;
                tape.reset();
                let vsm = tape.vars(&xm);
                let outm = f(&mut tape, &vsm);
                let fm = tape.value(outm);

                let fd = (fp - fm) / (2.0 * h);
                assert!(
                    (grads[i] - fd).abs() < 1e-8,
                    "val={val}, i={i}: ad={}, fd={fd}",
                    grads[i]
                );
            }
        };

        check_fn(|t, v| {
            let a = t.linear_comb(v, &[1.2, -0.5, 0.8, 0.3], 0.4);
            let b = t.ordinal_logit_diff(v[2], v[1]);
            let c = t.log_normal_cdf(v[0]);
            let exp_v3 = t.exp(v[3]);
            let d = t.lgamma(exp_v3);
            let sp_v0 = t.softplus(v[0]);
            let e = t.log1m_exp_neg(sp_v0);
            let f = t.log_sum_exp(&[v[0], v[1], v[2]]);
            let s1 = t.add(a, b);
            let s2 = t.add(c, d);
            let s3 = t.add(e, f);
            let s12 = t.add(s1, s2);
            t.add(s12, s3)
        });
    }
}
