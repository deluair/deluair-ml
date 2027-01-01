/// Add X' diag(w) X (lower triangle) and X' score into row-major buffers.
/// Rows may represent individual observations or totals over identical designs.
pub fn accumulate(x: &[f64], w: &[f64], score: &[f64], h: &mut [f64], g: &mut [f64]) {
    let p = g.len();
    assert_eq!(score.len(), w.len());
    assert_eq!(Some(x.len()), w.len().checked_mul(p));
    assert_eq!(Some(h.len()), p.checked_mul(p));
    if p == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    if (8..=64).contains(&p) && w.len() >= 256 {
        return blocked(x, w, score, h, g);
    }
    for ((row, &weight), &s) in x.chunks_exact(p).zip(w).zip(score) {
        for (j, ((hj, gj), &xj)) in h.chunks_exact_mut(p).zip(g.iter_mut()).zip(row).enumerate() {
            *gj += s * xj;
            let wx = weight * xj;
            for (a, &b) in hj[..=j].iter_mut().zip(row) {
                *a += wx * b;
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[inline(never)]
fn blocked(x: &[f64], w: &[f64], score: &[f64], h: &mut [f64], g: &mut [f64]) {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_dsyrk(
            order: i32,
            uplo: i32,
            trans: i32,
            n: i32,
            k: i32,
            alpha: f64,
            a: *const f64,
            lda: i32,
            beta: f64,
            c: *mut f64,
            ldc: i32,
        );
        fn cblas_dgemm(
            order: i32,
            ta: i32,
            tb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f64,
            a: *const f64,
            lda: i32,
            b: *const f64,
            ldb: i32,
            beta: f64,
            c: *mut f64,
            ldc: i32,
        );
    }
    const ROW_MAJOR: i32 = 101;
    const NO_TRANS: i32 = 111;
    const TRANS: i32 = 112;
    let p = g.len();
    let mut rhs = [0.; 16384];
    let mut out = [0.; 65 * 65];
    let rows = rhs.len() / (p + 1);
    for (block, (weights, scores)) in x
        .chunks(rows * p)
        .zip(w.chunks(rows).zip(score.chunks(rows)))
    {
        // A positive-weight block is one symmetric rank-k update on
        // [sqrt(W) X, score/sqrt(W)]. Signed curvature takes the GEMM path.
        if weights
            .iter()
            .all(|&wi| (f64::EPSILON..=1. / f64::EPSILON).contains(&wi))
        {
            for ((row, dst), (&wi, &si)) in block
                .chunks_exact(p)
                .zip(rhs.chunks_exact_mut(p + 1))
                .zip(weights.iter().zip(scores))
            {
                let root = wi.sqrt();
                for (a, b) in dst[..p].iter_mut().zip(row) {
                    *a = *b * root
                }
                dst[p] = si / root;
            }
            let stride = (p + 1) as i32;
            const LOWER: i32 = 122;
            // SAFETY: rhs stores k rows of stride p+1. out holds the entire
            // (p+1)-square result including the last row of score products.
            unsafe {
                cblas_dsyrk(
                    ROW_MAJOR,
                    LOWER,
                    TRANS,
                    stride,
                    weights.len() as i32,
                    1.,
                    rhs.as_ptr(),
                    stride,
                    1.,
                    out.as_mut_ptr(),
                    stride,
                )
            }
            continue;
        }
        for ((row, dst), (&wi, &si)) in block
            .chunks_exact(p)
            .zip(rhs.chunks_exact_mut(p + 1))
            .zip(weights.iter().zip(scores))
        {
            for (a, b) in dst[..p].iter_mut().zip(row) {
                *a = *b * wi;
            }
            dst[p] = si;
        }
        // SAFETY: X and [WX, score] have k rows with strides p and p+1.
        // Their product occupies p*(p+1) distinct doubles (p <= 64).
        let m = p as i32;
        unsafe {
            cblas_dgemm(
                ROW_MAJOR,
                TRANS,
                NO_TRANS,
                m,
                m + 1,
                weights.len() as i32,
                1.,
                block.as_ptr(),
                m,
                rhs.as_ptr(),
                m + 1,
                1.,
                out.as_mut_ptr(),
                m + 1,
            );
        }
    }
    for (j, (hj, row)) in h
        .chunks_exact_mut(p)
        .zip(out.chunks_exact(p + 1))
        .enumerate()
    {
        g[j] += row[p] + out[p * (p + 1) + j];
        for k in 0..=j {
            hj[k] += row[k];
        }
    }
}

/// Sufficient statistics in the four active columns of an open cubic spline.
/// Each span holds four score sums and ten lower-triangular information sums.
pub struct CubicSums(Vec<Span>);

#[repr(align(128))]
#[derive(Clone, Copy)]
struct Span([f64; 14]);
impl CubicSums {
    pub fn new(p: usize) -> Self {
        assert!(p >= 4);
        Self(vec![Span([0.; 14]); p - 3])
    }
    pub fn clear(&mut self) {
        self.0.fill(Span([0.; 14]));
    }
    pub fn add(&mut self, starts: &[usize], values: &[[f64; 4]], w: &[f64], score: &[f64]) {
        assert_eq!(starts.len(), values.len());
        assert_eq!(starts.len(), w.len());
        assert_eq!(starts.len(), score.len());
        let spans = self.0.as_mut_slice();
        for (((&offset, v), &weight), &s) in starts.iter().zip(values).zip(w).zip(score) {
            let a = &mut spans[offset].0;
            for j in 0..4 {
                a[j] = v[j].mul_add(s, a[j]);
            }
            let [x, y, z, t] = *v;
            // Store pairs xx/yx, zx/tx, zy/ty, zz/tz and yy/tt for SIMD.
            let products = [x, x, x, x, y, y, z, z, y, t];
            let weights = [x, y, z, t, z, t, z, t, y, t];
            for j in 0..10 {
                a[4 + j] = (weight * weights[j]).mul_add(products[j], a[4 + j]);
            }
        }
    }
    pub fn accumulate(&self, h: &mut [f64], g: &mut [f64]) {
        let p = self.0.len() + 3;
        assert_eq!(g.len(), p);
        assert_eq!(h.len(), p * p);
        for (i, Span(a)) in self.0.iter().enumerate() {
            let lower = [4, 5, 12, 6, 8, 10, 7, 9, 11, 13];
            let mut idx = 0;
            for j in 0..4 {
                g[i + j] += a[j];
                let start = (i + j) * p + i;
                for out in &mut h[start..=start + j] {
                    *out += a[lower[idx]];
                    idx += 1;
                }
            }
        }
    }
}
