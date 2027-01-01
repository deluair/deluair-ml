// Minimize x² + y² subject to x + y = 1.
use autodiff_core::{Coloring, Dual, Tape, Work};
use nlpopt_core::{Method, Problem, Sparse, Status, minimize};
use std::cell::RefCell;

struct Projection {
    f: Tape,
    c: Tape,
    fc: Tape,
    jac: Coloring,
    hes: Coloring,
    fw: RefCell<Work<f64>>,
    cw: RefCell<Work<f64>>,
    jw: RefCell<Work<Dual<2>>>,
    hw: RefCell<Work<Dual<2>>>,
}
impl Problem for Projection {
    fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
        self.f.gradient(x, g, &mut self.fw.borrow_mut())
    }
    fn dimensions(&self) -> (usize, usize) {
        (1, 0)
    }
    fn constraints(&self, x: &[f64], v: &mut [f64], j: &mut Sparse) {
        self.c.forward(x, v, &mut self.cw.borrow_mut());
        let mut values = [0.; 2];
        self.jac
            .evaluate(&self.c, x, &[], &mut values, &mut self.jw.borrow_mut());
        self.jac.triplets(&values, j);
    }
    fn hessian(&self, x: &[f64], lambda: &[f64], lower: &mut Sparse) -> bool {
        let mut values = [0.; 2];
        self.hes.evaluate(
            &self.fc,
            x,
            &[1., lambda[0]],
            &mut values,
            &mut self.hw.borrow_mut(),
        );
        self.hes.triplets(&values, lower);
        true
    }
}
fn main() {
    let f = Tape::record(2, |x| vec![x[0] * x[0] + x[1] * x[1]]);
    let c = Tape::record(2, |x| vec![x[0] + x[1] - 1.]);
    let fc = Tape::record(2, |x| vec![x[0] * x[0] + x[1] * x[1], x[0] + x[1] - 1.]);
    let problem = Projection {
        fw: RefCell::new(f.work()),
        cw: RefCell::new(c.work()),
        jw: RefCell::new(c.work()),
        hw: RefCell::new(fc.work()),
        jac: Coloring::for_jacobian(&c),
        hes: Coloring::for_hessian(&fc),
        f,
        c,
        fc,
    };
    let solution = minimize(
        &problem,
        Method::InteriorPoint,
        vec![0.2, 0.7],
        &[f64::NEG_INFINITY; 2],
        &[f64::INFINITY; 2],
        Default::default(),
    );
    assert_eq!(solution.status, Status::Converged);
    assert!(solution.x.iter().all(|v| (v - 0.5).abs() < 1e-7));
    println!("nlpopt solution {:?}", solution.x);
}
