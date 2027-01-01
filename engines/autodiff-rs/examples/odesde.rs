// Sparse time-dependent ODE with an analytic endpoint.
use autodiff_core::{Coloring, Tape};
use odesde_core::{Options, Sparse, solve_sparse};
use std::cell::RefCell;

fn main() {
    let rhs = Tape::record(3, |x| vec![-x[2] * x[0], x[2] * (x[0] - x[1])]);
    let plan = Coloring::for_ode(&rhs);
    let (offsets, columns) = plan.csr();
    let mass: Vec<_> = offsets
        .windows(2)
        .enumerate()
        .flat_map(|(i, r)| columns[r[0]..r[1]].iter().map(move |&j| f64::from(i == j)))
        .collect();
    let jac = RefCell::new(plan.ode_callback::<2>(&rhs));
    let pattern = Sparse {
        offsets,
        columns,
        mass: &mass,
        jacobian: &|time, state, values| jac.borrow_mut()(time, state, values),
    };
    let work = RefCell::new(rhs.work());
    let f = |t: f64, x: &[f64], out: &mut [f64]| {
        rhs.forward(&[x[0], x[1], t], out, &mut work.borrow_mut())
    };
    let solution = solve_sparse(&f, pattern, 0., 1., &[1., 0.], Options::default()).unwrap();
    let decay = (-0.5_f64).exp();
    let y = solution.last();
    assert!((y[0] - decay).abs() < 1e-5 && (y[1] - 0.5 * decay).abs() < 1e-5);
    println!("odesde endpoint {y:?}");
}
