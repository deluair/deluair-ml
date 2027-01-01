pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub data: &'a [f64],
    pub n: usize,
    pub p: usize,
}
impl<'a> Matrix<'a> {
    pub fn new(data: &'a [f64], n: usize) -> Result<Self> {
        if n == 0
            || data.is_empty()
            || !data.len().is_multiple_of(n)
            || !data.iter().all(|v| v.is_finite())
        {
            return Err("invalid matrix");
        }
        Ok(Self {
            data,
            n,
            p: data.len() / n,
        })
    }
    pub fn col(self, j: usize) -> &'a [f64] {
        &self.data[j * self.n..(j + 1) * self.n]
    }
    pub fn at(self, i: usize, j: usize) -> f64 {
        self.data[j * self.n + i]
    }
}

pub mod evaluation;
pub mod ffi;
pub mod forest;
pub mod model;
pub mod policy;
pub mod stats;
