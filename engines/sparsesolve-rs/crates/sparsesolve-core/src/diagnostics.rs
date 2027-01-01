use crate::{finite, Csc, Error};

#[derive(Debug, Clone, Copy)]
pub struct Residual {
    pub max_abs: f64,
    pub normwise: f64,
    pub componentwise: f64,
}

impl Csc {
    /// Compute b-Ax plus infinity-norm and componentwise relative backward
    /// errors. Both work buffers have length n. A zero row with zero RHS
    /// contributes zero. Fail on overflow instead of reporting false success.
    pub fn residual(
        &self,
        x: &[f64],
        b: &[f64],
        r: &mut [f64],
        scale: &mut [f64],
    ) -> Result<Residual, Error> {
        if [x.len(), b.len(), r.len(), scale.len()]
            .iter()
            .any(|&n| n != self.n)
        {
            return Err(Error::Dimension);
        }
        finite(x)?;
        finite(b)?;
        r.copy_from_slice(b);
        scale.fill(0.);
        let mut xmax = 0f64;
        for (c, &v) in x.iter().enumerate() {
            xmax = xmax.max(v.abs());
            for k in self.p[c]..self.p[c + 1] {
                let i = self.i[k];
                r[i] = (-self.x[k]).mul_add(v, r[i]);
                scale[i] += self.x[k].abs();
            }
        }
        finite(r)?;
        let anorm = scale.iter().copied().fold(0., f64::max);
        let mut bnorm = 0f64;
        for (v, &rhs) in scale.iter_mut().zip(b) {
            *v = rhs.abs();
            bnorm = bnorm.max(*v);
        }
        let denom = anorm.mul_add(xmax, bnorm);
        if !denom.is_finite() {
            return Err(Error::NonFinite);
        }
        for (c, &v) in x.iter().enumerate() {
            for k in self.p[c]..self.p[c + 1] {
                scale[self.i[k]] += self.x[k].abs() * v.abs();
            }
        }
        finite(scale)?;
        let mut max_abs = 0f64;
        let mut componentwise = 0f64;
        for (&v, &d) in r.iter().zip(scale.iter()) {
            max_abs = max_abs.max(v.abs());
            if d > 0. {
                componentwise = componentwise.max(v.abs() / d);
            }
        }
        Ok(Residual {
            max_abs,
            normwise: if denom > 0. { max_abs / denom } else { 0. },
            componentwise,
        })
    }
}
