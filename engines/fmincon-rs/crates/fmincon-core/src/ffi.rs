use super::*;
use std::ffi::c_void;
type Eval = unsafe extern "C" fn(*mut c_void, *const f64, *mut f64, *mut f64, *mut f64) -> f64;
type Hess = unsafe extern "C" fn(*mut c_void, *const f64, *const f64, *mut f64);
#[repr(C)]
pub struct Input {
    method: i32,
    hessian: i32,
    n: usize,
    m: usize,
    eq: usize,
    r: usize,
    max_iter: usize,
    tol: f64,
    x: *mut f64,
    lower: *const f64,
    upper: *const f64,
    matrix: *const f64,
    vector: *const f64,
    a: *const f64,
    b: *const f64,
    ctx: *mut c_void,
    eval: Option<Eval>,
    hess: Option<Hess>,
}
#[repr(C)]
pub struct Report {
    value: f64,
    optimality: f64,
    violation: f64,
    iterations: usize,
}
impl Problem for Input {
    fn evaluate(&self, x: &[f64], g: &mut [f64], c: &mut [f64], j: &mut [f64]) -> f64 {
        unsafe {
            self.eval.unwrap()(
                self.ctx,
                x.as_ptr(),
                g.as_mut_ptr(),
                c.as_mut_ptr(),
                j.as_mut_ptr(),
            )
        }
    }
    fn hessian(&self, x: &[f64], l: &[f64], h: &mut [f64]) {
        unsafe { self.hess.unwrap()(self.ctx, x.as_ptr(), l.as_ptr(), h.as_mut_ptr()) }
    }
}
unsafe fn read<'a>(p: *const f64, n: usize) -> Option<&'a [f64]> {
    if n == 0 {
        Some(&[])
    } else if p.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(p, n))
    }
}
unsafe fn run(p: &Input) -> Option<Solution> {
    let (n, m, r) = (p.n, p.m, p.r);
    let d = n.checked_mul(3)?.checked_add(m)?.checked_add(r)?;
    if n == 0 || d.checked_mul(d)? > isize::MAX as usize / 8 || p.eq > m {
        return None;
    }
    let x = read(p.x, n)?;
    let bounds = Bounds {
        lower: read(p.lower, n)?,
        upper: read(p.upper, n)?,
    };
    let opts = Options {
        tol: p.tol,
        max_iter: p.max_iter,
    };
    Some(match p.method {
        0..=3 => {
            let linear = Linear {
                a: read(p.a, m * n)?,
                b: read(p.b, m)?,
                eq: p.eq,
            };
            let method = if p.method % 2 == 0 {
                QpMethod::ActiveSet
            } else {
                QpMethod::InteriorPoint
            };
            if p.method <= 1 {
                quadprog(
                    read(p.matrix, n * n)?,
                    read(p.vector, n)?,
                    linear,
                    bounds,
                    x,
                    method,
                    opts,
                )
            } else {
                lsqlin(
                    read(p.matrix, n * r)?,
                    read(p.vector, r)?,
                    linear,
                    bounds,
                    x,
                    method,
                    opts,
                )
            }
        }
        4..=7 => {
            let eval = p.eval?;
            let f = |x: &[f64], v: &mut [f64], j: &mut [f64]| {
                eval(
                    p.ctx,
                    x.as_ptr(),
                    v.as_mut_ptr(),
                    std::ptr::null_mut(),
                    j.as_mut_ptr(),
                );
            };
            let method = if p.method % 2 == 0 {
                LeastMethod::Reflective
            } else {
                LeastMethod::Lm
            };
            if p.method <= 5 {
                lsqnonlin(f, x, r, bounds, method, opts)
            } else {
                fsolve(f, x, r, bounds, method, opts)
            }
        }
        8 | 9 if p.eval.is_some() => {
            let h = match p.hessian {
                0 => Hessian::Bfgs,
                1 if p.hess.is_some() => Hessian::Exact,
                2 => Hessian::Sr1,
                _ => return None,
            };
            fmincon(
                p,
                x,
                m,
                p.eq,
                bounds,
                if p.method == 8 {
                    Method::InteriorPoint
                } else {
                    Method::Sqp
                },
                h,
                opts,
            )
        }
        _ => return None,
    })
}
/// # Safety
/// Buffers must be disjoint, aligned, and valid for the sizes specified in
/// bindings/fmincon.h. Callbacks must not unwind or retain pointers.
#[no_mangle]
pub unsafe extern "C" fn fm_solve(input: *const Input, out: *mut Report) -> i32 {
    if input.is_null() || out.is_null() {
        return Status::InvalidInput as i32;
    }
    let p = &*input;
    match std::panic::catch_unwind(|| run(p)) {
        Ok(Some(s)) => {
            if s.x.len() == p.n {
                std::ptr::copy_nonoverlapping(s.x.as_ptr(), p.x, p.n);
            }
            out.write(Report {
                value: s.value,
                optimality: s.optimality,
                violation: s.violation,
                iterations: s.iterations,
            });
            s.status as i32
        }
        Ok(None) => Status::InvalidInput as i32,
        Err(_) => Status::NumericalFailure as i32,
    }
}
