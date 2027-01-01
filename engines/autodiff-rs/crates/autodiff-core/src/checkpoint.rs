use crate::{Tape, Work};

/// Reverse a deterministic repeated step (state, parameters) -> state.
/// Parameters are shared across steps. The output concatenates both adjoints.
pub struct Checkpoints<'a> {
    step: &'a Tape,
    states: Vec<f64>,
    work: Work<f64>,
    seed: Vec<f64>,
    evaluations: usize,
}
impl<'a> Checkpoints<'a> {
    pub fn new(step: &'a Tape, slots: usize) -> Self {
        let n = step.outputs();
        assert!(n > 0 && n <= step.inputs());
        Self {
            step,
            states: vec![0.; slots * n],
            work: step.work(),
            seed: vec![0.; n],
            evaluations: 0,
        }
    }
    /// Forward step evaluations in the most recent backward pass, including replay.
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }
    pub fn backward(&mut self, point: &[f64], steps: usize, terminal: &[f64], out: &mut [f64]) {
        let n = self.step.outputs();
        assert_eq!(point.len(), self.step.inputs());
        assert_eq!(out.len(), point.len());
        self.work.v[n..point.len()].copy_from_slice(&point[n..]);
        self.seed.copy_from_slice(terminal);
        let (initial, params) = out.split_at_mut(n);
        params.fill(0.);
        self.evaluations = segment(
            self.step,
            &mut self.work,
            &point[..n],
            steps,
            &mut self.states,
            &mut self.seed,
            params,
        );
        initial.copy_from_slice(&self.seed)
    }
}
fn advance(t: &Tape, w: &mut Work<f64>, start: &[f64], steps: usize) {
    w.v[..start.len()].copy_from_slice(start);
    for _ in 0..steps {
        t.run(w);
        for i in 0..start.len() {
            w.bar[i] = w.v[t.output(i)]
        }
        w.v[..start.len()].copy_from_slice(&w.bar[..start.len()]);
    }
}
// Capacity with s writable slots plus the start state, at replay depth r.
// Pascal's identity partitions the interval between prefix and suffix.
fn capacity(s: usize, r: usize) -> usize {
    let mut value = 1u128;
    for i in 1..=s.min(r) {
        value = value * (s.max(r) + i) as u128 / i as u128;
        if value >= usize::MAX as u128 {
            return usize::MAX;
        }
    }
    value as usize
}
fn split(steps: usize, s: usize) -> usize {
    let (mut lo, mut hi) = (1, steps - 1);
    while lo < hi {
        let r = lo + (hi - lo) / 2;
        if capacity(s + 1, r) < steps {
            lo = r + 1;
        } else {
            hi = r;
        }
    }
    capacity(s + 1, lo - 1).min(steps - capacity(s, lo - 1))
}
fn segment(
    t: &Tape,
    w: &mut Work<f64>,
    start: &[f64],
    mut steps: usize,
    slots: &mut [f64],
    seed: &mut [f64],
    params: &mut [f64],
) -> usize {
    let n = start.len();
    let mut count = 0;
    while steps > 1 && !slots.is_empty() {
        let s = slots.len() / n;
        if s >= steps - 2 {
            // Save all intermediate states except the last. Advancing the
            // penultimate state again costs the same as saving the last one.
            let saved = steps - 2;
            for k in 0..saved {
                let (before, after) = slots.split_at_mut(k * n);
                advance(
                    t,
                    w,
                    if k == 0 {
                        start
                    } else {
                        &before[(k - 1) * n..]
                    },
                    1,
                );
                after[..n].copy_from_slice(&w.v[..n]);
            }
            count += saved;
            steps = 2;
            for state in slots[..saved * n].chunks_exact(n).rev() {
                count += segment(t, w, state, steps, &mut [], seed, params);
                steps = 1;
            }
            break;
        }
        let mid = split(steps, s);
        let (saved, rest) = slots.split_at_mut(n);
        advance(t, w, start, mid);
        saved.copy_from_slice(&w.v[..n]);
        count += mid + segment(t, w, saved, steps - mid, rest, seed, params);
        steps = mid;
    }
    for k in (0..steps).rev() {
        advance(t, w, start, k);
        t.run(w);
        t.reverse(w, seed);
        seed.copy_from_slice(&w.bar[..n]);
        for (p, d) in params.iter_mut().zip(&w.bar[n..]) {
            *p += d;
        }
        count += k + 1;
    }
    count
}
