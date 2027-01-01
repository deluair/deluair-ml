use super::*;
use highs_sys::*;
use std::{
    ffi::{c_void, CString},
    ptr::{null, null_mut},
};

/// Owns a single HiGHS instance including its current basis.
pub struct LinearModel(*mut c_void);

#[derive(Debug, Clone)]
pub struct Basis {
    columns: Vec<i32>,
    rows: Vec<i32>,
}
#[derive(Debug)]
pub struct BasicSolution {
    pub x: Vec<f64>,
    pub reduced_cost: Vec<f64>,
    pub shadow_price: Vec<f64>,
    pub activity: Vec<f64>,
    pub objective: f64,
    pub basis: Basis,
}
#[derive(Debug)]
pub struct Ranges {
    pub cost_down: Vec<f64>,
    pub cost_up: Vec<f64>,
    pub row_down: Vec<f64>,
    pub row_up: Vec<f64>,
}
#[derive(Debug)]
pub struct Imported {
    pub qp: Qp,
    pub sense: i32,
    pub offset: f64,
}
impl Imported {
    pub fn original_objective(&self, value: f64) -> f64 {
        self.offset + value * f64::from(self.sense)
    }
}

impl Drop for LinearModel {
    fn drop(&mut self) {
        unsafe { Highs_destroy(self.0) }
    }
}
fn check(status: i32) -> Result<()> {
    if status == STATUS_OK {
        Ok(())
    } else {
        Err(format!("HiGHS returned status {status}"))
    }
}
fn indices(a: &[usize]) -> Result<Vec<i32>> {
    a.iter()
        .map(|&i| i.try_into().map_err(|_| "index exceeds HiGHS range".into()))
        .collect()
}
fn path(s: &str) -> Result<CString> {
    if !matches!(s.rsplit('.').next(), Some("lp" | "mps")) {
        return Err("expected .lp or .mps path".into());
    }
    CString::new(s).map_err(|e| e.to_string())
}

impl LinearModel {
    fn new() -> Result<Self> {
        unsafe {
            let h = Self(Highs_create());
            check(Highs_setBoolOptionValue(h.0, c"output_flag".as_ptr(), 0))?;
            Ok(h)
        }
    }
    pub fn read(file: &str) -> Result<Self> {
        let h = Self::new()?;
        unsafe {
            check(Highs_readModel(h.0, path(file)?.as_ptr()))?;
            for j in 0..Highs_getNumCol(h.0) {
                let mut kind = 0;
                check(Highs_getColIntegrality(h.0, j, &mut kind))?;
                if kind != VAR_TYPE_CONTINUOUS {
                    return Err("integer variables are unsupported".into());
                }
            }
        }
        Ok(h)
    }
    pub fn write(&self, file: &str) -> Result<()> {
        unsafe { check(Highs_writeModel(self.0, path(file)?.as_ptr())) }
    }
    pub fn from_qp(qp: &Qp) -> Result<Self> {
        qp.validate()?;
        if qp
            .q
            .iter()
            .chain(&qp.lower)
            .chain(&qp.upper)
            .any(|v| v.is_finite() && v.abs() >= 1e20)
        {
            return Err("rescale finite costs and bounds below HiGHS infinity threshold".into());
        }
        let h = Self::new()?;
        let a = &qp.a;
        let sizes = indices(&[a.n, a.m, a.nnz(), qp.p.nnz()])?;
        let start = indices(&a.colptr)?;
        let index = indices(&a.rowval)?;
        // HiGHS expects the lower triangle.
        let p = Csc::from(qp.p.t());
        let ps = indices(&p.colptr)?;
        let pi = indices(&p.rowval)?;
        unsafe {
            check(Highs_passModel(
                h.0,
                sizes[0],
                sizes[1],
                sizes[2],
                sizes[3],
                1,
                1,
                1,
                0.,
                qp.q.as_ptr(),
                vec![f64::NEG_INFINITY; a.n].as_ptr(),
                vec![f64::INFINITY; a.n].as_ptr(),
                qp.lower.as_ptr(),
                qp.upper.as_ptr(),
                start.as_ptr(),
                index.as_ptr(),
                a.nzval.as_ptr(),
                ps.as_ptr(),
                pi.as_ptr(),
                p.nzval.as_ptr(),
                null(),
            ))?;
        }
        unsafe {
            for j in 0..sizes[0] {
                check(Highs_passColName(
                    h.0,
                    j,
                    CString::new(format!("x{j}")).unwrap().as_ptr(),
                ))?;
            }
            for i in 0..sizes[1] {
                check(Highs_passRowName(
                    h.0,
                    i,
                    CString::new(format!("r{i}")).unwrap().as_ptr(),
                ))?;
            }
        }
        Ok(h)
    }
    fn size(&self) -> (usize, usize) {
        unsafe {
            (
                Highs_getNumCol(self.0) as usize,
                Highs_getNumRow(self.0) as usize,
            )
        }
    }
    /// Normalize maximization to minimization and append finite column bounds as rows.
    pub fn export(&self) -> Result<Imported> {
        let (n, m) = self.size();
        let (nz, pnz) = unsafe {
            (
                Highs_getNumNz(self.0) as usize,
                Highs_getHessianNumNz(self.0) as usize,
            )
        };
        let (mut q, mut cl, mut cu, mut types) =
            (vec![0.; n], vec![0.; n], vec![0.; n], vec![0; n]);
        let (mut lower, mut upper) = (vec![0.; m], vec![0.; m]);
        let (mut start, mut index, mut val) = (vec![0; n + 1], vec![0; nz], vec![0.; nz]);
        let (mut ps, mut pi, mut pv) = (vec![0; n + 1], vec![0; pnz], vec![0.; pnz]);
        let (mut sense, mut offset) = (0, 0.);
        let (mut nc, mut nr, mut na, mut np) = (0, 0, 0, 0);
        unsafe {
            check(Highs_getModel(
                self.0,
                1,
                1,
                &mut nc,
                &mut nr,
                &mut na,
                &mut np,
                &mut sense,
                &mut offset,
                q.as_mut_ptr(),
                cl.as_mut_ptr(),
                cu.as_mut_ptr(),
                lower.as_mut_ptr(),
                upper.as_mut_ptr(),
                start.as_mut_ptr(),
                index.as_mut_ptr(),
                val.as_mut_ptr(),
                ps.as_mut_ptr(),
                pi.as_mut_ptr(),
                pv.as_mut_ptr(),
                types.as_mut_ptr(),
            ))?;
        }
        if types.iter().any(|&t| t != 0) {
            return Err("integer variables are unsupported".into());
        }
        start[n] = na;
        ps[n] = np;
        let (mut ptr, mut row, mut values, mut pr) = (vec![0], vec![], vec![], vec![]);
        for j in 0..n {
            q[j] *= sense as f64;
            for k in start[j] as usize..start[j + 1] as usize {
                row.push(index[k] as usize);
                values.push(val[k]);
            }
            if cl[j].is_finite() || cu[j].is_finite() {
                row.push(lower.len());
                values.push(1.);
                lower.push(cl[j]);
                upper.push(cu[j]);
            }
            ptr.push(row.len());
            for k in ps[j]..ps[j + 1] {
                pr.push(j);
                pv[k as usize] *= sense as f64;
            }
        }
        let mut a = Csc::new(lower.len(), n, ptr, row, values);
        a.canonicalize().map_err(|e| format!("{e:?}"))?;
        let p = Csc::new_from_triplets(n, n, pr, pi.into_iter().map(|i| i as usize).collect(), pv);
        let qp = Qp {
            p,
            q,
            a,
            lower,
            upper,
        };
        qp.validate()?;
        Ok(Imported { qp, sense, offset })
    }
    /// Retain the basis for subsequent dual simplex reoptimization.
    pub fn update_row(&mut self, row: usize, lower: f64, upper: f64) -> Result<()> {
        if row >= self.size().1
            || [lower, upper]
                .iter()
                .any(|v| v.is_finite() && v.abs() >= 1e20)
            || !(lower <= upper && lower < f64::INFINITY && upper > f64::NEG_INFINITY)
        {
            return Err("invalid row or bounds".into());
        }
        unsafe { check(Highs_changeRowBounds(self.0, row as i32, lower, upper)) }
    }
    pub fn simplex(&mut self, basis: Option<&Basis>) -> Result<BasicSolution> {
        self.optimize(false, basis)
    }
    pub fn crossover(&mut self) -> Result<BasicSolution> {
        self.optimize(true, None)
    }
    fn optimize(&mut self, ipm: bool, basis: Option<&Basis>) -> Result<BasicSolution> {
        let (n, m) = self.size();
        let h = self.0;
        unsafe {
            if Highs_getHessianNumNz(h) != 0 {
                return Err("simplex requires an LP".into());
            }
            if n == 0 {
                return Err("empty LP".into());
            }
            check(Highs_setStringOptionValue(
                h,
                c"solver".as_ptr(),
                if ipm { c"ipm" } else { c"simplex" }.as_ptr(),
            ))?;
            check(Highs_setStringOptionValue(
                h,
                c"presolve".as_ptr(),
                c"on".as_ptr(),
            ))?;
            check(Highs_setStringOptionValue(
                h,
                c"run_crossover".as_ptr(),
                c"on".as_ptr(),
            ))?;
            check(Highs_setIntOptionValue(h, c"simplex_strategy".as_ptr(), 1))?;
            check(Highs_setIntOptionValue(
                h,
                c"simplex_dual_edge_weight_strategy".as_ptr(),
                2,
            ))?;
            if let Some(b) = basis {
                if b.columns.len() != n || b.rows.len() != m {
                    return Err("basis dimensions differ".into());
                }
                check(Highs_setBasis(h, b.columns.as_ptr(), b.rows.as_ptr()))?;
            }
            check(Highs_run(h))?;
            let status = Highs_getModelStatus(h);
            if status != MODEL_STATUS_OPTIMAL {
                return Err(format!("LP model status {status}"));
            }
            let mut s = BasicSolution {
                x: vec![0.; n],
                reduced_cost: vec![0.; n],
                activity: vec![0.; m],
                shadow_price: vec![0.; m],
                objective: Highs_getObjectiveValue(h),
                basis: Basis {
                    columns: vec![0; n],
                    rows: vec![0; m],
                },
            };
            check(Highs_getSolution(
                h,
                s.x.as_mut_ptr(),
                s.reduced_cost.as_mut_ptr(),
                s.activity.as_mut_ptr(),
                s.shadow_price.as_mut_ptr(),
            ))?;
            check(Highs_getBasis(
                h,
                s.basis.columns.as_mut_ptr(),
                s.basis.rows.as_mut_ptr(),
            ))?;
            Ok(s)
        }
    }
    pub fn ranges(&self) -> Result<Ranges> {
        let (n, m) = self.size();
        let mut r = Ranges {
            cost_down: vec![0.; n],
            cost_up: vec![0.; n],
            row_down: vec![0.; m],
            row_up: vec![0.; m],
        };
        unsafe {
            if Highs_getModelStatus(self.0) != MODEL_STATUS_OPTIMAL {
                return Err("solve LP before ranging".into());
            }
            check(Highs_getRanging(
                self.0,
                r.cost_up.as_mut_ptr(),
                null_mut(),
                null_mut(),
                null_mut(),
                r.cost_down.as_mut_ptr(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                r.row_up.as_mut_ptr(),
                null_mut(),
                null_mut(),
                null_mut(),
                r.row_down.as_mut_ptr(),
                null_mut(),
                null_mut(),
                null_mut(),
            ))?;
        }
        Ok(r)
    }
}
