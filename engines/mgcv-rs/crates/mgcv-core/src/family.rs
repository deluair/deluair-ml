use libm::lgamma;

/// All nuisance parameters are fixed. Count and positive-mean distributions
/// use the log link, binomial and beta the logit, location families identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    Gaussian,
    Binomial,
    Poisson,
    NegativeBinomial {
        theta: f64,
    },
    Tweedie {
        power: f64,
        dispersion: f64,
    },
    Gamma {
        shape: f64,
    },
    Beta {
        precision: f64,
    },
    Cox,
    /// Extended log-F loss with smoothing parameter lambda and scale sigma.
    Quantile {
        tau: f64,
        scale: f64,
        smoothing: f64,
    },
}

impl Family {
    pub fn validate(self, y: f64) -> Result<(), String> {
        use Family::*;
        let positive = |x: f64| x > 0.0 && x.is_finite();
        let count = y >= 0.0 && y.fract() == 0.0;
        let valid = match self {
            Gaussian => true,
            Binomial => y == 0.0 || y == 1.0,
            Poisson => count,
            NegativeBinomial { theta } => count && positive(theta),
            Tweedie { power, dispersion } => {
                y >= 0.0 && power > 1.0 && power < 2.0 && positive(dispersion)
            }
            Gamma { shape } => y > 0.0 && positive(shape),
            Beta { precision } => y > 0.0 && y < 1.0 && positive(precision),
            Cox => y >= 0.0,
            Quantile {
                tau,
                scale,
                smoothing,
            } => {
                tau > 0.0
                    && tau < 1.0
                    && positive(scale)
                    && positive(smoothing)
                    && positive(scale * smoothing)
            }
        };
        if valid && y.is_finite() {
            Ok(())
        } else {
            Err(format!("invalid response or parameters for {self:?}"))
        }
    }

    /// Fitted response, relative hazard for Cox, or ELF location for quantiles.
    pub fn mean(self, eta: f64) -> f64 {
        match self {
            Self::Gaussian | Self::Quantile { .. } => eta,
            Self::Binomial | Self::Beta { .. } => logistic(eta).0,
            _ => eta.exp(),
        }
    }

    pub fn initial(self, average: f64) -> f64 {
        match self {
            Self::Gaussian | Self::Quantile { .. } => average,
            Self::Cox => 0.0,
            Self::Binomial | Self::Beta { .. } => {
                let p = average.clamp(1e-10, 1.0 - 1e-10);
                p.ln() - (-p).ln_1p()
            }
            _ => average.max(1e-10).ln(),
        }
    }

    /// Normalized log likelihood and its first four derivatives in eta.
    /// Panics for Cox, whose joint risk sets must be handled by the fitter.
    pub fn obs(self, y: f64, eta: f64) -> [f64; 5] {
        let mut out = self.kernel(y, eta);
        out[0] += self.constant(y);
        out
    }

    /// Eta-independent part of the log likelihood, cacheable before iteration.
    pub fn constant(self, y: f64) -> f64 {
        use Family::*;
        match self {
            Gaussian => -0.5 * std::f64::consts::TAU.ln(),
            Poisson => -lgamma(y + 1.0),
            NegativeBinomial { theta } => lgamma(y + theta) - lgamma(theta) - lgamma(y + 1.0),
            Gamma { shape } => shape * shape.ln() - lgamma(shape) + (shape - 1.0) * y.ln(),
            Tweedie { power, dispersion } => tweedie_constant(y, power, dispersion),
            Quantile {
                tau,
                scale,
                smoothing: l,
            } => lgamma(l) - lgamma(l * tau) - lgamma(l * (1.0 - tau)) - (scale * l).ln(),
            Beta { precision } => lgamma(precision) + 2.0 * precision.ln() - y.ln() - (-y).ln_1p(),
            Binomial | Cox => 0.0,
        }
    }

    /// Eta-dependent part of obs. Panics for Cox because risk sets are not separable.
    pub fn kernel(self, y: f64, eta: f64) -> [f64; 5] {
        use Family::*;
        match self {
            Gaussian => {
                let d = y - eta;
                [-0.5 * d * d, d, -1.0, 0.0, 0.0]
            }
            Poisson => {
                let m = eta.exp();
                [y * eta - m, y - m, -m, -m, -m]
            }
            Binomial => logistic_loss(eta, y, 1.0 - y),
            NegativeBinomial { theta } => logistic_loss(eta - theta.ln(), y, theta),
            Gamma { shape } => {
                let r = shape * y * (-eta).exp();
                [-r - shape * eta, r - shape, -r, r, -r]
            }
            Tweedie { power, dispersion } => {
                let a = 1.0 - power;
                let b = 2.0 - power;
                let u = if y == 0.0 {
                    0.0
                } else {
                    y * (a * eta).exp() / dispersion
                };
                let v = (b * eta).exp() / dispersion;
                [
                    u / a - v / b,
                    u - v,
                    u * a - v * b,
                    u * a * a - v * b * b,
                    u * a * a * a - v * b * b * b,
                ]
            }
            Beta { precision } => beta_logs(y.ln(), (-y).ln_1p(), eta, precision),
            Quantile {
                tau,
                scale,
                smoothing: l,
            } => {
                let t = 1.0 / (scale * l);
                let [f, g, h, j, k] = logistic_loss((eta - y) * t, tau, 1.0 - tau);
                [
                    l * f,
                    g / scale,
                    h * t / scale,
                    j * t * t / scale,
                    k * t * t * t / scale,
                ]
            }
            Cox => panic!("Cox partial likelihood requires risk sets"),
        }
    }
}

fn logistic(x: f64) -> (f64, f64) {
    let e = (-x.abs()).exp();
    let q = 1.0 / (1.0 + e);
    if x >= 0.0 {
        (q, e * q)
    } else {
        (e * q, q)
    }
}

fn logistic_loss(x: f64, s: f64, f: f64) -> [f64; 5] {
    let (p, q) = logistic(x);
    let l = -(s + f) * (-x.abs()).exp().ln_1p() + if x >= 0.0 { -f * x } else { s * x };
    let h = -(s + f) * p * q;
    [l, s * q - f * p, h, h * (q - p), h * (1.0 - 6.0 * p * q)]
}

// Shift both Gamma factors by one to keep polygammas regular near the
// boundaries. The removed factors contribute log(p) + log(1-p).
pub(crate) fn beta_logs(ly: f64, lc: f64, eta: f64, phi: f64) -> [f64; 5] {
    let (p, q) = logistic(eta);
    let a = phi * p;
    let b = phi * q;
    let [da, ta, ua, va] = poly(1.0 + a);
    let [db, tb, ub, vb] = poly(1.0 + b);

    let g = ly - lc - da + db;
    let h = -ta - tb;
    let j = -ua + ub;
    let k = -va - vb;
    let d = phi * p * q;
    let e = d * (q - p);
    let f = d * (1.0 - 6.0 * p * q);
    let r = d * (q - p) * (1.0 - 12.0 * p * q);
    let [l0, l1, l2, l3, l4] = logistic_loss(eta, 1.0, 1.0);
    [
        l0 + a * ly + b * lc - lgamma(1.0 + a) - lgamma(1.0 + b),
        l1 + g * d,
        l2 + h * d * d + g * e,
        l3 + j * d * d * d + 3.0 * h * d * e + g * f,
        l4 + k * d * d * d * d + 6.0 * j * d * d * e + h * (3.0 * e * e + 4.0 * d * f) + g * r,
    ]
}

// Digamma and its first three derivatives by upward recurrence, followed
// by the differentiated Bernoulli series at x >= 12.
fn poly(mut x: f64) -> [f64; 4] {
    let mut z = [0.0; 4];
    while x < 12.0 {
        let r = 1.0 / x;
        z[0] -= r;
        z[1] += r * r;
        z[2] -= 2.0 * r * r * r;
        z[3] += 6.0 * r * r * r * r;
        x += 1.0;
    }
    let r = 1.0 / x;
    let s = r * r;
    z[0] += x.ln() - 0.5 * r;
    z[1] += r + 0.5 * s;
    z[2] -= s * (1.0 + r);
    z[3] += r * s * (2.0 + 3.0 * r);
    let mut t = s;
    for (i, c) in [
        -1.0 / 12.0,
        1.0 / 120.0,
        -1.0 / 252.0,
        1.0 / 240.0,
        -1.0 / 132.0,
        691.0 / 32760.0,
        -1.0 / 12.0,
    ]
    .into_iter()
    .enumerate()
    {
        let m = 2.0 * (i + 1) as f64;
        let v = c * t;
        z[0] += v;
        z[1] -= v * m * r;
        z[2] += v * m * (m + 1.0) * s;
        z[3] -= v * m * (m + 1.0) * (m + 2.0) * s * r;
        t *= s;
    }
    z
}

// Compound Poisson-Gamma series. Start near the mode, sum in both
// directions and bound each remaining tail by a geometric series.
fn tweedie_constant(y: f64, p: f64, phi: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    let a = (2.0 - p) / (p - 1.0);
    let log_z = a * (y.ln() - phi.ln() - (p - 1.0).ln()) - phi.ln() - (2.0 - p).ln();
    let mode = (y.powf(2.0 - p) / (phi * (2.0 - p))).round().max(1.0);
    let term = |j: f64| j * log_z - lgamma(j + 1.0) - lgamma(j * a);
    let peak = term(mode);
    let mut sum = 1.0;
    for step in [-1.0, 1.0] {
        let mut prev = 1.0;
        for n in 1..=1_000_000 {
            let j = mode + step * n as f64;
            if j < 1.0 {
                break;
            }
            let w = (term(j) - peak).exp();
            if !w.is_finite() || n == 1_000_000 {
                return f64::NAN;
            }
            sum += w;
            if w == 0.0 || w < f64::EPSILON * sum * (1.0 - w / prev) {
                break;
            }
            prev = w;
        }
    }
    peak + sum.ln() - y.ln()
}

impl Family {
    /// Supremum of the eta-dependent log likelihood for a single response. Panics for Cox.
    pub fn saturated_kernel(self, y: f64) -> f64 {
        use Family::*;
        let eta = match self {
            Gaussian | Binomial => return 0.0,
            Quantile { tau, smoothing, .. } => {
                return smoothing * (tau * tau.ln() + (1.0 - tau) * (-tau).ln_1p())
            }
            Beta { precision } => {
                let mut eta = self.initial(y);
                let logit = y.ln() - (-y).ln_1p();
                for _ in 0..50 {
                    let (p, q) = logistic(eta);
                    let a = precision * p;
                    let b = precision * q;
                    let [da, ta, ..] = poly(1.0 + a);
                    let [db, tb, ..] = poly(1.0 + b);
                    let d = precision * p * q;
                    // Solve the strictly decreasing score in a = precision*p,
                    // expressing the Newton update in logit coordinates.
                    let step =
                        (q - p + d * (logit - da + db)) / (p * p + q * q + d * d * (ta + tb));
                    eta += step.clamp(-2.0, 2.0);
                    if step.abs() < 1e-12 {
                        break;
                    }
                }
                eta
            }
            Cox => panic!("Cox partial likelihood requires risk sets"),
            _ if y == 0.0 => return 0.0,
            _ => y.ln(),
        };
        self.kernel(y, eta)[0]
    }
}
