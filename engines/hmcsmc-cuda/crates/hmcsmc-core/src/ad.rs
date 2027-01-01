//! Reverse-mode Wengert-tape automatic differentiation and differentiable probability primitives.
//!
//! Designed for zero per-step allocations when reusing a [`Tape`] workspace across leapfrog steps,
//! and Structure-of-Arrays (SoA) multi-threaded batched evaluation via `std::thread::scope`.

use crate::error::{HmcSmcError, HmcSmcResult};
use crate::math::{
    digamma, erf, ln_gamma, log1p_exp, resolve_threads, sigmoid, LN_2PI, LN_SQRT_2PI, PI,
};

/// Handle to a scalar node on a [`Tape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var {
    idx: usize,
}

impl Var {
    /// Returns the internal node index.
    #[inline]
    pub fn index(self) -> usize {
        self.idx
    }
}

#[derive(Debug, Clone, Copy)]
enum Op {
    Const,
    Input,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Neg(usize),
    AddConst(usize),
    MulConst(usize, f64),
    Square(usize),
    Exp(usize),
    Ln(usize),
    Sqrt(usize),
    Powf(usize, f64),
    Tanh(usize),
    Atan(usize),
    Sin(usize),
    Cos(usize),
    Erf(usize),
    Lgamma(usize),
    Sigmoid(usize),
    Log1pExp(usize),
    Sum { start: usize, len: usize },
    Dot { start: usize, len: usize },
    LogSumExp { start: usize, len: usize },
}

#[derive(Debug, Clone, Copy)]
struct Node {
    op: Op,
    val: f64,
}

/// Reusable Wengert-tape reverse-mode autodiff workspace.
#[derive(Debug, Clone, Default)]
pub struct Tape {
    nodes: Vec<Node>,
    arg_pool: Vec<usize>,
    adjoints: Vec<f64>,
}

impl Tape {
    /// Creates an empty tape with preallocated node capacity.
    pub fn with_capacity(nodes: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(nodes),
            arg_pool: Vec::with_capacity(nodes / 2),
            adjoints: Vec::with_capacity(nodes),
        }
    }

    /// Clears all nodes while retaining allocated memory for reuse.
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.arg_pool.clear();
    }

    /// Returns number of recorded tape nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if tape is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns forward value of `v`.
    #[inline]
    pub fn val(&self, v: Var) -> f64 {
        self.nodes.get(v.idx).map(|n| n.val).unwrap_or(f64::NAN)
    }

    #[inline]
    fn push(&mut self, op: Op, val: f64) -> Var {
        let idx = self.nodes.len();
        self.nodes.push(Node { op, val });
        Var { idx }
    }

    /// Pushes a constant scalar node.
    #[inline]
    pub fn constant(&mut self, val: f64) -> Var {
        self.push(Op::Const, val)
    }

    /// Pushes an independent input variable node.
    #[inline]
    pub fn var(&mut self, val: f64) -> Var {
        self.push(Op::Input, val)
    }

    /// Pushes a slice of independent input variables.
    pub fn vars(&mut self, vals: &[f64]) -> Vec<Var> {
        let mut out = Vec::with_capacity(vals.len());
        for &v in vals {
            out.push(self.var(v));
        }
        out
    }

    /// `a + b`
    #[inline]
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let v = self.val(a) + self.val(b);
        self.push(Op::Add(a.idx, b.idx), v)
    }

    /// `a - b`
    #[inline]
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        let v = self.val(a) - self.val(b);
        self.push(Op::Sub(a.idx, b.idx), v)
    }

    /// `a * b`
    #[inline]
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let v = self.val(a) * self.val(b);
        self.push(Op::Mul(a.idx, b.idx), v)
    }

    /// `a / b`
    #[inline]
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        let v = self.val(a) / self.val(b);
        self.push(Op::Div(a.idx, b.idx), v)
    }

    /// `-a`
    #[inline]
    pub fn neg(&mut self, a: Var) -> Var {
        let v = -self.val(a);
        self.push(Op::Neg(a.idx), v)
    }

    /// `a + c`
    #[inline]
    pub fn add_const(&mut self, a: Var, c: f64) -> Var {
        let v = self.val(a) + c;
        self.push(Op::AddConst(a.idx), v)
    }

    /// `a * c`
    #[inline]
    pub fn mul_const(&mut self, a: Var, c: f64) -> Var {
        let v = self.val(a) * c;
        self.push(Op::MulConst(a.idx, c), v)
    }

    /// `a^2`
    #[inline]
    pub fn square(&mut self, a: Var) -> Var {
        let x = self.val(a);
        self.push(Op::Square(a.idx), x * x)
    }

    /// `exp(a)`
    #[inline]
    pub fn exp(&mut self, a: Var) -> Var {
        let v = self.val(a).exp();
        self.push(Op::Exp(a.idx), v)
    }

    /// `ln(a)`
    #[inline]
    pub fn ln(&mut self, a: Var) -> Var {
        let v = self.val(a).ln();
        self.push(Op::Ln(a.idx), v)
    }

    /// `sqrt(a)`
    #[inline]
    pub fn sqrt(&mut self, a: Var) -> Var {
        let v = self.val(a).sqrt();
        self.push(Op::Sqrt(a.idx), v)
    }

    /// `a^p` for constant real exponent `p`.
    #[inline]
    pub fn powf(&mut self, a: Var, p: f64) -> Var {
        let v = self.val(a).powf(p);
        self.push(Op::Powf(a.idx, p), v)
    }

    /// `tanh(a)`
    #[inline]
    pub fn tanh(&mut self, a: Var) -> Var {
        let v = self.val(a).tanh();
        self.push(Op::Tanh(a.idx), v)
    }

    /// `atan(a)`
    #[inline]
    pub fn atan(&mut self, a: Var) -> Var {
        let v = self.val(a).atan();
        self.push(Op::Atan(a.idx), v)
    }

    /// `sin(a)`
    #[inline]
    pub fn sin(&mut self, a: Var) -> Var {
        let v = self.val(a).sin();
        self.push(Op::Sin(a.idx), v)
    }

    /// `cos(a)`
    #[inline]
    pub fn cos(&mut self, a: Var) -> Var {
        let v = self.val(a).cos();
        self.push(Op::Cos(a.idx), v)
    }

    /// `erf(a)`
    #[inline]
    pub fn erf(&mut self, a: Var) -> Var {
        let v = erf(self.val(a));
        self.push(Op::Erf(a.idx), v)
    }

    /// `ln Gamma(a)`
    #[inline]
    pub fn lgamma(&mut self, a: Var) -> Var {
        let v = ln_gamma(self.val(a));
        self.push(Op::Lgamma(a.idx), v)
    }

    /// Logistic sigmoid `1 / (1 + exp(-a))`.
    #[inline]
    pub fn sigmoid(&mut self, a: Var) -> Var {
        let v = sigmoid(self.val(a));
        self.push(Op::Sigmoid(a.idx), v)
    }

    /// Logit `ln(p / (1 - p))`.
    #[inline]
    pub fn logit(&mut self, p: Var) -> Var {
        let one = self.constant(1.0);
        let one_minus_p = self.sub(one, p);
        let ratio = self.div(p, one_minus_p);
        self.ln(ratio)
    }

    /// Softplus `ln(1 + exp(a))`.
    #[inline]
    pub fn log1p_exp(&mut self, a: Var) -> Var {
        let v = log1p_exp(self.val(a));
        self.push(Op::Log1pExp(a.idx), v)
    }

    /// Sum of a slice of variables.
    pub fn sum(&mut self, vars: &[Var]) -> Var {
        if vars.is_empty() {
            return self.constant(0.0);
        }
        let start = self.arg_pool.len();
        let mut total = 0.0;
        for &v in vars {
            self.arg_pool.push(v.idx);
            total += self.val(v);
        }
        self.push(
            Op::Sum {
                start,
                len: vars.len(),
            },
            total,
        )
    }

    /// Inner product `<a, b>`.
    pub fn dot(&mut self, a: &[Var], b: &[Var]) -> HmcSmcResult<Var> {
        if a.len() != b.len() {
            return Err(HmcSmcError::DimensionMismatch(format!(
                "Tape::dot dimension mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        if a.is_empty() {
            return Ok(self.constant(0.0));
        }
        let start = self.arg_pool.len();
        for &va in a {
            self.arg_pool.push(va.idx);
        }
        for &vb in b {
            self.arg_pool.push(vb.idx);
        }
        let mut acc = 0.0;
        for i in 0..a.len() {
            acc += self.val(a[i]) * self.val(b[i]);
        }
        Ok(self.push(
            Op::Dot {
                start,
                len: a.len(),
            },
            acc,
        ))
    }

    /// Numerically stable `log(sum(exp(vars)))`.
    pub fn log_sum_exp(&mut self, vars: &[Var]) -> HmcSmcResult<Var> {
        if vars.is_empty() {
            return Err(HmcSmcError::InvalidInput(
                "Tape::log_sum_exp requires at least 1 variable".to_string(),
            ));
        }
        let start = self.arg_pool.len();
        let mut max_v = f64::NEG_INFINITY;
        for &v in vars {
            self.arg_pool.push(v.idx);
            let x = self.val(v);
            if x > max_v {
                max_v = x;
            }
        }
        let out_val = if max_v.is_finite() {
            let mut s = 0.0;
            for &v in vars {
                s += (self.val(v) - max_v).exp();
            }
            max_v + s.ln()
        } else {
            max_v
        };
        Ok(self.push(
            Op::LogSumExp {
                start,
                len: vars.len(),
            },
            out_val,
        ))
    }

    /// Positive bijector: $x = \exp(u)$, returning `(x, u)` where `u` is $\log |\partial x / \partial u|$.
    pub fn constrain_positive(&mut self, u: Var) -> (Var, Var) {
        (self.exp(u), u)
    }

    /// Lower-bounded bijector: $x = a + \exp(u)$, returning `(x, u)`.
    pub fn constrain_lower(&mut self, u: Var, lower: f64) -> (Var, Var) {
        let e = self.exp(u);
        (self.add_const(e, lower), u)
    }

    /// Upper-bounded bijector: $x = b - \exp(u)$, returning `(x, u)`.
    pub fn constrain_upper(&mut self, u: Var, upper: f64) -> (Var, Var) {
        let e = self.exp(u);
        let neg_e = self.neg(e);
        (self.add_const(neg_e, upper), u)
    }

    /// Bounded interval $(a, b)$ bijector via sigmoid, returning `(x, log_abs_det_jacobian)`.
    pub fn constrain_bounded(
        &mut self,
        u: Var,
        lower: f64,
        upper: f64,
    ) -> HmcSmcResult<(Var, Var)> {
        if upper <= lower || !lower.is_finite() || !upper.is_finite() {
            return Err(HmcSmcError::InvalidInput(
                "constrain_bounded requires finite lower < upper".to_string(),
            ));
        }
        let s = self.sigmoid(u);
        let width = upper - lower;
        let scaled = self.mul_const(s, width);
        let x = self.add_const(scaled, lower);
        // ln(s * (1 - s)) = -log1p_exp(u) - log1p_exp(-u), avoiding underflow for |u| > 37
        let sp_pos = self.log1p_exp(u);
        let neg_u = self.neg(u);
        let sp_neg = self.log1p_exp(neg_u);
        let sum_sp = self.add(sp_pos, sp_neg);
        let ln_s = self.neg(sum_sp);
        let ladj = self.add_const(ln_s, width.ln());
        Ok((x, ladj))
    }

    /// Stan stick-breaking simplex bijector mapping `K-1` unconstrained reals to a `K`-simplex.
    pub fn constrain_simplex(&mut self, u: &[Var]) -> (Vec<Var>, Var) {
        let km1 = u.len();
        let k = km1 + 1;
        let mut x = Vec::with_capacity(k);
        let mut rem = self.constant(1.0);
        let mut ladj = self.constant(0.0);
        let one = self.constant(1.0);
        for (i, &u_i) in u.iter().enumerate() {
            let offset = -((km1 - i) as f64).ln();
            let shifted = self.add_const(u_i, offset);
            let z = self.sigmoid(shifted);
            let x_i = self.mul(rem, z);
            x.push(x_i);
            let one_minus_z = self.sub(one, z);
            let term1 = self.ln(rem);
            let sp_pos = self.log1p_exp(shifted);
            let neg_s = self.neg(shifted);
            let sp_neg = self.log1p_exp(neg_s);
            let sum_sp = self.add(sp_pos, sp_neg);
            let term2 = self.neg(sum_sp);
            let inc = self.add(term1, term2);
            ladj = self.add(ladj, inc);
            rem = self.mul(rem, one_minus_z);
        }
        x.push(rem);
        (x, ladj)
    }

    /// Stan hyperspherical Cholesky correlation bijector: maps `K*(K-1)/2` unconstrained reals
    /// into a `K x K` row-major lower-triangular Cholesky factor `L` of a correlation matrix,
    /// returning `(L_flat, log_abs_det_jacobian)`.
    pub fn constrain_corr_chol(&mut self, u: &[Var], k: usize) -> HmcSmcResult<(Vec<Var>, Var)> {
        let expected = k.saturating_mul(k.saturating_sub(1)) / 2;
        if u.len() != expected {
            return Err(HmcSmcError::DimensionMismatch(format!(
                "constrain_corr_chol expected {} unconstrained vars for K={}, got {}",
                expected,
                k,
                u.len()
            )));
        }
        let zero = self.constant(0.0);
        let one = self.constant(1.0);
        let mut l = vec![zero; k * k];
        if k == 0 {
            return Ok((l, zero));
        }
        l[0] = one;
        let mut ladj = zero;
        let mut pos = 0;
        for i in 1..k {
            let mut rem_sq = one;
            for j in 0..i {
                let z = self.tanh(u[pos]);
                pos += 1;
                let z2 = self.square(z);
                let one_minus_z2 = self.sub(one, z2);
                let sqrt_rem = self.sqrt(rem_sq);
                l[i * k + j] = self.mul(z, sqrt_rem);
                rem_sq = self.mul(rem_sq, one_minus_z2);
                // Exponent of (1 - z^2) in Jacobian: 1 + 0.5 * (i - 1 - j)
                let exp_factor = 1.0 + 0.5 * ((i - 1 - j) as f64);
                let ln_omz2 = self.ln(one_minus_z2);
                let term = self.mul_const(ln_omz2, exp_factor);
                ladj = self.add(ladj, term);
            }
            l[i * k + i] = self.sqrt(rem_sq);
        }
        Ok((l, ladj))
    }

    // --- Differentiable Probability Log-Density Primitives ---

    /// Normal log-PDF: $\log \mathcal{N}(x \mid \mu, \sigma)$.
    pub fn normal_lpdf(&mut self, x: Var, mu: Var, sigma: Var) -> Var {
        let diff = self.sub(x, mu);
        let z = self.div(diff, sigma);
        let z2 = self.square(z);
        let half_z2 = self.mul_const(z2, -0.5);
        let ln_s = self.ln(sigma);
        let tmp = self.sub(half_z2, ln_s);
        self.add_const(tmp, -LN_SQRT_2PI)
    }

    /// Standard Normal log-PDF: $\log \mathcal{N}(x \mid 0, 1)$.
    pub fn std_normal_lpdf(&mut self, x: Var) -> Var {
        let x2 = self.square(x);
        let half_x2 = self.mul_const(x2, -0.5);
        self.add_const(half_x2, -LN_SQRT_2PI)
    }

    /// Half-Normal log-PDF for $x > 0$: $\log \mathcal{N}_+(x \mid 0, \sigma)$.
    pub fn half_normal_lpdf(&mut self, x: Var, sigma: Var) -> Var {
        let z = self.div(x, sigma);
        let z2 = self.square(z);
        let half_z2 = self.mul_const(z2, -0.5);
        let ln_s = self.ln(sigma);
        let tmp = self.sub(half_z2, ln_s);
        self.add_const(tmp, 2.0f64.ln() - LN_SQRT_2PI)
    }

    /// Cauchy log-PDF: $\log \text{Cauchy}(x \mid x_0, \gamma)$.
    pub fn cauchy_lpdf(&mut self, x: Var, loc: Var, scale: Var) -> Var {
        let diff = self.sub(x, loc);
        let z = self.div(diff, scale);
        let z2 = self.square(z);
        let one_p_z2 = self.add_const(z2, 1.0);
        let ln_term = self.ln(one_p_z2);
        let ln_s = self.ln(scale);
        let neg_sum = self.add(ln_s, ln_term);
        let neg = self.neg(neg_sum);
        self.add_const(neg, -PI.ln())
    }

    /// Half-Cauchy log-PDF for $x > 0$: $\log \text{HalfCauchy}(x \mid \gamma)$.
    pub fn half_cauchy_lpdf(&mut self, x: Var, scale: Var) -> Var {
        let z = self.div(x, scale);
        let z2 = self.square(z);
        let one_p_z2 = self.add_const(z2, 1.0);
        let ln_term = self.ln(one_p_z2);
        let ln_s = self.ln(scale);
        let neg_sum = self.add(ln_s, ln_term);
        let neg = self.neg(neg_sum);
        self.add_const(neg, (2.0 / PI).ln())
    }

    /// Student-$t$ log-PDF with constant degrees of freedom $\nu > 0$.
    pub fn student_t_lpdf(&mut self, x: Var, nu: f64, mu: Var, sigma: Var) -> HmcSmcResult<Var> {
        if nu <= 0.0 || !nu.is_finite() {
            return Err(HmcSmcError::InvalidInput(
                "student_t_lpdf requires nu > 0".to_string(),
            ));
        }
        let c = ln_gamma(0.5 * (nu + 1.0)) - ln_gamma(0.5 * nu) - 0.5 * (nu * PI).ln();
        let diff = self.sub(x, mu);
        let z = self.div(diff, sigma);
        let z2 = self.square(z);
        let scaled = self.mul_const(z2, 1.0 / nu);
        let one_p = self.add_const(scaled, 1.0);
        let ln_one_p = self.ln(one_p);
        let kernel = self.mul_const(ln_one_p, -0.5 * (nu + 1.0));
        let ln_s = self.ln(sigma);
        let sub_s = self.sub(kernel, ln_s);
        Ok(self.add_const(sub_s, c))
    }

    /// Gamma log-PDF (shape $\alpha$, rate $\beta$) for $x > 0$.
    pub fn gamma_lpdf(&mut self, x: Var, alpha: f64, beta: f64) -> HmcSmcResult<Var> {
        if !(alpha > 0.0 && beta > 0.0) {
            return Err(HmcSmcError::InvalidInput(
                "gamma_lpdf requires alpha > 0 and beta > 0".to_string(),
            ));
        }
        let c = alpha * beta.ln() - ln_gamma(alpha);
        let ln_x = self.ln(x);
        let term1 = self.mul_const(ln_x, alpha - 1.0);
        let term2 = self.mul_const(x, -beta);
        let sum = self.add(term1, term2);
        Ok(self.add_const(sum, c))
    }

    /// Inverse-Gamma log-PDF (shape $\alpha$, scale $\beta$) for $x > 0$.
    pub fn inv_gamma_lpdf(&mut self, x: Var, alpha: f64, beta: f64) -> HmcSmcResult<Var> {
        if !(alpha > 0.0 && beta > 0.0) {
            return Err(HmcSmcError::InvalidInput(
                "inv_gamma_lpdf requires alpha > 0 and beta > 0".to_string(),
            ));
        }
        let c = alpha * beta.ln() - ln_gamma(alpha);
        let ln_x = self.ln(x);
        let term1 = self.mul_const(ln_x, -(alpha + 1.0));
        let inv_x = self.powf(x, -1.0);
        let term2 = self.mul_const(inv_x, -beta);
        let sum = self.add(term1, term2);
        Ok(self.add_const(sum, c))
    }

    /// Beta log-PDF for $x \in (0, 1)$.
    pub fn beta_lpdf(&mut self, x: Var, alpha: f64, beta: f64) -> HmcSmcResult<Var> {
        if !(alpha > 0.0 && beta > 0.0) {
            return Err(HmcSmcError::InvalidInput(
                "beta_lpdf requires alpha > 0 and beta > 0".to_string(),
            ));
        }
        let c = ln_gamma(alpha + beta) - ln_gamma(alpha) - ln_gamma(beta);
        let ln_x = self.ln(x);
        let one = self.constant(1.0);
        let one_minus_x = self.sub(one, x);
        let ln_1mx = self.ln(one_minus_x);
        let t1 = self.mul_const(ln_x, alpha - 1.0);
        let t2 = self.mul_const(ln_1mx, beta - 1.0);
        let sum = self.add(t1, t2);
        Ok(self.add_const(sum, c))
    }

    /// Bernoulli-Logit log-PMF: $y \in \{0, 1\}$, logit $\eta$.
    pub fn bernoulli_logit_lpmf(&mut self, y: f64, eta: Var) -> Var {
        if y == 1. {
            let negative = self.neg(eta);
            let loss = self.log1p_exp(negative);
            self.neg(loss)
        } else {
            let y_eta = self.mul_const(eta, y);
            let softplus = self.log1p_exp(eta);
            self.sub(y_eta, softplus)
        }
    }

    /// Binomial-Logit log-PMF: $k$ successes in $n$ trials, logit $\eta$.
    pub fn binomial_logit_lpmf(&mut self, k: f64, n: f64, eta: Var) -> Var {
        let c = ln_gamma(n + 1.0) - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0);
        let k_eta = self.mul_const(eta, k);
        let softplus = self.log1p_exp(eta);
        let n_softplus = self.mul_const(softplus, n);
        let diff = self.sub(k_eta, n_softplus);
        self.add_const(diff, c)
    }

    /// Poisson-Log log-PMF: count $y$, log-rate $\eta$.
    pub fn poisson_log_lpmf(&mut self, y: f64, eta: Var) -> Var {
        let c = -ln_gamma(y + 1.0);
        let y_eta = self.mul_const(eta, y);
        let exp_eta = self.exp(eta);
        let diff = self.sub(y_eta, exp_eta);
        self.add_const(diff, c)
    }

    /// Multivariate Normal log-PDF parameterized by lower-triangular Cholesky factor $L$ (`d x d` flat):
    /// $\Sigma = L L^T$.
    pub fn mvnormal_chol_lpdf(
        &mut self,
        x: &[Var],
        mu: &[Var],
        l_chol: &[Var],
        d: usize,
    ) -> HmcSmcResult<Var> {
        if x.len() != d || mu.len() != d || l_chol.len() != d * d {
            return Err(HmcSmcError::DimensionMismatch(
                "mvnormal_chol_lpdf dimension mismatch".to_string(),
            ));
        }
        // Solve L z = x - mu using differentiable forward substitution
        let mut z = Vec::with_capacity(d);
        let mut quad_terms = Vec::with_capacity(d);
        let mut log_det_terms = Vec::with_capacity(d);
        for i in 0..d {
            let mut sum = self.sub(x[i], mu[i]);
            for j in 0..i {
                let prod = self.mul(l_chol[i * d + j], z[j]);
                sum = self.sub(sum, prod);
            }
            let diag = l_chol[i * d + i];
            let zi = self.div(sum, diag);
            let zi2 = self.square(zi);
            quad_terms.push(zi2);
            log_det_terms.push(self.ln(diag));
            z.push(zi);
        }
        let quad = self.sum(&quad_terms);
        let half_quad = self.mul_const(quad, -0.5);
        let log_det = self.sum(&log_det_terms);
        let tmp = self.sub(half_quad, log_det);
        Ok(self.add_const(tmp, -0.5 * (d as f64) * LN_2PI))
    }

    /// LKJ Correlation Cholesky log-PDF up to normalization:
    /// $\sum_{k=2}^K (K - k + 2(\eta - 1)) \ln L_{k-1, k-1}$.
    pub fn lkj_corr_chol_lpdf(&mut self, l_chol: &[Var], k: usize, eta: f64) -> HmcSmcResult<Var> {
        if l_chol.len() != k * k {
            return Err(HmcSmcError::DimensionMismatch(
                "lkj_corr_chol_lpdf matrix dimension mismatch".to_string(),
            ));
        }
        if eta <= 0.0 || !eta.is_finite() {
            return Err(HmcSmcError::InvalidInput(
                "lkj_corr_chol_lpdf requires eta > 0".to_string(),
            ));
        }
        // Integrate the individual canonical partial correlations.
        let mut normalizer = 0.;
        for j in 0..k.saturating_sub(1) {
            let a = eta + 0.5 * (k - j - 2) as f64;
            normalizer += (k - 1 - j) as f64 * (ln_gamma(a + 0.5) - ln_gamma(a) - 0.5 * PI.ln());
        }
        let mut acc = self.constant(normalizer);
        for row in 1..k {
            // 1-indexed k_stan = row + 1
            let exp = ((k - (row + 1)) as f64) + 2.0 * (eta - 1.0);
            if exp.abs() > 0.0 {
                let ln_d = self.ln(l_chol[row * k + row]);
                let term = self.mul_const(ln_d, exp);
                acc = self.add(acc, term);
            }
        }
        Ok(acc)
    }

    /// Evaluates reverse-mode backpropagation from `output`, populating `grad_out` for `wrt` inputs.
    pub fn backward(
        &mut self,
        output: Var,
        wrt: &[Var],
        grad_out: &mut [f64],
    ) -> HmcSmcResult<f64> {
        if wrt.len() != grad_out.len() {
            return Err(HmcSmcError::DimensionMismatch(format!(
                "Tape::backward wrt len {} != grad_out len {}",
                wrt.len(),
                grad_out.len()
            )));
        }
        if output.idx >= self.nodes.len() {
            return Err(HmcSmcError::InvalidInput(
                "Tape::backward output Var out of bounds".to_string(),
            ));
        }
        let out_val = self.nodes[output.idx].val;
        if !out_val.is_finite() {
            grad_out.fill(0.0);
            return Err(HmcSmcError::NumericalFailure(format!(
                "non-finite tape output value: {out_val}"
            )));
        }

        self.adjoints.resize(self.nodes.len(), 0.0);
        self.adjoints[..self.nodes.len()].fill(0.0);
        self.adjoints[output.idx] = 1.0;

        for i in (0..=output.idx).rev() {
            let g = self.adjoints[i];
            if g == 0.0 {
                continue;
            }
            let node = self.nodes[i];
            match node.op {
                Op::Const | Op::Input => {}
                Op::Add(a, b) => {
                    self.adjoints[a] += g;
                    self.adjoints[b] += g;
                }
                Op::Sub(a, b) => {
                    self.adjoints[a] += g;
                    self.adjoints[b] -= g;
                }
                Op::Mul(a, b) => {
                    self.adjoints[a] += g * self.nodes[b].val;
                    self.adjoints[b] += g * self.nodes[a].val;
                }
                Op::Div(a, b) => {
                    let inv_b = 1.0 / self.nodes[b].val;
                    self.adjoints[a] += g * inv_b;
                    self.adjoints[b] -= g * node.val * inv_b;
                }
                Op::Neg(a) => {
                    self.adjoints[a] -= g;
                }
                Op::AddConst(a) => {
                    self.adjoints[a] += g;
                }
                Op::MulConst(a, c) => {
                    self.adjoints[a] += g * c;
                }
                Op::Square(a) => {
                    self.adjoints[a] += g * 2.0 * self.nodes[a].val;
                }
                Op::Exp(a) => {
                    self.adjoints[a] += g * node.val;
                }
                Op::Ln(a) => {
                    self.adjoints[a] += g / self.nodes[a].val;
                }
                Op::Sqrt(a) => {
                    self.adjoints[a] += g / (2.0 * node.val);
                }
                Op::Powf(a, p) => {
                    self.adjoints[a] += g * p * self.nodes[a].val.powf(p - 1.0);
                }
                Op::Tanh(a) => {
                    let t = node.val;
                    self.adjoints[a] += g * (1.0 - t * t);
                }
                Op::Atan(a) => {
                    let x = self.nodes[a].val;
                    self.adjoints[a] += g / (1.0 + x * x);
                }
                Op::Sin(a) => {
                    self.adjoints[a] += g * self.nodes[a].val.cos();
                }
                Op::Cos(a) => {
                    self.adjoints[a] -= g * self.nodes[a].val.sin();
                }
                Op::Erf(a) => {
                    let x = self.nodes[a].val;
                    self.adjoints[a] += g * (2.0 / PI.sqrt()) * (-x * x).exp();
                }
                Op::Lgamma(a) => {
                    let x = self.nodes[a].val;
                    self.adjoints[a] += g * digamma(x);
                }
                Op::Sigmoid(a) => {
                    let s = node.val;
                    self.adjoints[a] += g * s * (1.0 - s);
                }
                Op::Log1pExp(a) => {
                    let s = sigmoid(self.nodes[a].val);
                    self.adjoints[a] += g * s;
                }
                Op::Sum { start, len } => {
                    for k in start..(start + len) {
                        let idx = self.arg_pool[k];
                        self.adjoints[idx] += g;
                    }
                }
                Op::Dot { start, len } => {
                    for k in 0..len {
                        let ia = self.arg_pool[start + k];
                        let ib = self.arg_pool[start + len + k];
                        self.adjoints[ia] += g * self.nodes[ib].val;
                        self.adjoints[ib] += g * self.nodes[ia].val;
                    }
                }
                Op::LogSumExp { start, len } => {
                    let lse = node.val;
                    if lse.is_finite() {
                        for k in start..(start + len) {
                            let idx = self.arg_pool[k];
                            self.adjoints[idx] += g * (self.nodes[idx].val - lse).exp();
                        }
                    }
                }
            }
        }

        for (i, &w) in wrt.iter().enumerate() {
            let gi = self.adjoints.get(w.idx).copied().unwrap_or(f64::NAN);
            if !gi.is_finite() {
                grad_out.fill(0.0);
                return Err(HmcSmcError::NumericalFailure(format!(
                    "non-finite gradient at parameter {i}: {gi}"
                )));
            }
            grad_out[i] = gi;
        }
        Ok(out_val)
    }
}

/// Evaluates a closure-based differentiable log-density on a reusable [`Tape`].
pub fn eval_tape_fn<F>(tape: &mut Tape, q: &[f64], grad_out: &mut [f64], f: F) -> HmcSmcResult<f64>
where
    F: FnOnce(&mut Tape, &[Var]) -> HmcSmcResult<Var>,
{
    tape.reset();
    let vars = tape.vars(q);
    let out = f(tape, &vars)?;
    tape.backward(out, &vars, grad_out)
}

type SoaChunkOutput = (usize, Vec<f64>, Vec<f64>);

/// Evaluates a batch of `n_chains` parameter vectors stored in Structure-of-Arrays (SoA) layout
/// (`q_soa[dim * n_chains + chain]`) in parallel using `std::thread::scope`.
pub fn eval_soa_batch<F>(
    q_soa: &[f64],
    dim: usize,
    n_chains: usize,
    threads: usize,
    logp_out: &mut [f64],
    grad_soa_out: &mut [f64],
    eval_single: F,
) -> HmcSmcResult<()>
where
    F: Fn(&mut Tape, &[f64], &mut [f64]) -> HmcSmcResult<f64> + Sync,
{
    if q_soa.len() != dim * n_chains
        || logp_out.len() != n_chains
        || grad_soa_out.len() != dim * n_chains
    {
        return Err(HmcSmcError::DimensionMismatch(
            "eval_soa_batch SoA buffer dimension mismatch".to_string(),
        ));
    }
    if n_chains == 0 {
        return Ok(());
    }
    let n_threads = resolve_threads(threads).min(n_chains);
    if n_threads <= 1 {
        let mut tape = Tape::with_capacity(dim * 16 + 64);
        let mut q = vec![0.0; dim];
        let mut g = vec![0.0; dim];
        for c in 0..n_chains {
            for d in 0..dim {
                q[d] = q_soa[d * n_chains + c];
            }
            let lp = eval_single(&mut tape, &q, &mut g)?;
            logp_out[c] = lp;
            for d in 0..dim {
                grad_soa_out[d * n_chains + c] = g[d];
            }
        }
        return Ok(());
    }

    let chunk = n_chains.div_ceil(n_threads);
    let mut chunk_results: Vec<HmcSmcResult<SoaChunkOutput>> = Vec::with_capacity(n_threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * chunk;
            if start >= n_chains {
                break;
            }
            let end = (start + chunk).min(n_chains);
            let eval_ref = &eval_single;
            handles.push(scope.spawn(move || -> HmcSmcResult<SoaChunkOutput> {
                let len = end - start;
                let mut tape = Tape::with_capacity(dim * 16 + 64);
                let mut q = vec![0.0; dim];
                let mut g = vec![0.0; dim];
                let mut local_lp = vec![0.0; len];
                let mut local_g = vec![0.0; dim * len];
                for local_c in 0..len {
                    let c = start + local_c;
                    for d in 0..dim {
                        q[d] = q_soa[d * n_chains + c];
                    }
                    let lp = eval_ref(&mut tape, &q, &mut g)?;
                    local_lp[local_c] = lp;
                    for d in 0..dim {
                        local_g[d * len + local_c] = g[d];
                    }
                }
                Ok((start, local_lp, local_g))
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => chunk_results.push(res),
                Err(_) => chunk_results.push(Err(HmcSmcError::NumericalFailure(
                    "worker thread panicked during SoA batch evaluation".to_string(),
                ))),
            }
        }
    });

    for res in chunk_results {
        let (start, local_lp, local_g) = res?;
        let len = local_lp.len();
        logp_out[start..(start + len)].copy_from_slice(&local_lp);
        for d in 0..dim {
            let src = &local_g[d * len..(d + 1) * len];
            grad_soa_out[(d * n_chains + start)..(d * n_chains + start + len)].copy_from_slice(src);
        }
    }
    Ok(())
}
