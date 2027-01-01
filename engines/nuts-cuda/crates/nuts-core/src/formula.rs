//! R/brms-style hierarchical GLMM formula parser and design-matrix builder.

use crate::error::{NutsError, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Parameterization strategy for hierarchical random effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parameterization {
    /// Automatically choose non-centered (default for weak/moderate group info) or centered.
    Auto,
    /// Non-centered parameterization `u = diag(tau) * L * z`, `z ~ N(0, I)`.
    NonCentered,
    /// Centered parameterization `u ~ N(0, diag(tau) * L * L^T * diag(tau))`.
    Centered,
}

/// Columnar dataset storing numeric variables, integer group codes, and string categorical labels.
#[derive(Debug, Clone, Default)]
pub struct DataFrame {
    /// Number of observations (rows).
    pub nrows: usize,
    /// Numeric columns by name.
    pub numeric: BTreeMap<String, Vec<f64>>,
    /// Categorical/factor columns by name (stored as string labels per row).
    pub categorical: BTreeMap<String, Vec<String>>,
}

impl DataFrame {
    /// Creates a new dataset with `nrows` rows.
    pub fn new(nrows: usize) -> Self {
        Self {
            nrows,
            numeric: BTreeMap::new(),
            categorical: BTreeMap::new(),
        }
    }

    /// Inserts a numeric column, validating length matches `nrows`.
    pub fn add_numeric(&mut self, name: impl Into<String>, values: Vec<f64>) -> Result<()> {
        let name = name.into();
        if values.len() != self.nrows {
            return Err(NutsError::DimensionMismatch(format!(
                "column '{name}' has {} rows, expected {}",
                values.len(),
                self.nrows
            )));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(NutsError::InvalidInput(format!(
                "column '{name}' contains non-finite values"
            )));
        }
        self.numeric.insert(name, values);
        Ok(())
    }

    /// Inserts a categorical/grouping column, validating length matches `nrows`.
    pub fn add_categorical(&mut self, name: impl Into<String>, values: Vec<String>) -> Result<()> {
        let name = name.into();
        if values.len() != self.nrows {
            return Err(NutsError::DimensionMismatch(format!(
                "column '{name}' has {} rows, expected {}",
                values.len(),
                self.nrows
            )));
        }
        self.categorical.insert(name, values);
        Ok(())
    }

    /// Retrieves a numeric column or converts an integer-coded categorical column if requested.
    pub fn get_numeric(&self, name: &str) -> Result<&[f64]> {
        self.numeric
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| NutsError::FormulaError(format!("missing numeric column '{name}'")))
    }

    /// Retrieves grouping labels for a single column or crossed interaction `a:b`.
    pub fn get_group_labels(&self, group_expr: &str) -> Result<Vec<String>> {
        let parts: Vec<&str> = group_expr.split(':').map(str::trim).collect();
        let mut out = vec![String::new(); self.nrows];
        for (p_idx, part) in parts.iter().enumerate() {
            if let Some(col) = self.categorical.get(*part) {
                for i in 0..self.nrows {
                    if p_idx > 0 {
                        out[i].push(':');
                    }
                    if parts.len() > 1 {
                        out[i].push_str(&col[i].replace('\\', "\\\\").replace(':', "\\:"));
                    } else {
                        out[i].push_str(&col[i]);
                    }
                }
            } else if let Some(col) = self.numeric.get(*part) {
                for i in 0..self.nrows {
                    if p_idx > 0 {
                        out[i].push(':');
                    }
                    out[i].push_str(&format!("{}", col[i]));
                }
            } else {
                return Err(NutsError::FormulaError(format!(
                    "missing grouping column '{part}'"
                )));
            }
        }
        Ok(out)
    }
}

/// Parsed random-effect term, e.g. `(1 + x | group)` or `(1 + x || group)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RandomTermSpec {
    /// Whether an intercept is included in the random effect.
    pub has_intercept: bool,
    /// Slope variable expressions (may include interactions `a:b`).
    pub slopes: Vec<String>,
    /// Grouping factor expression (possibly nested/crossed like `site:subject`).
    pub group: String,
    /// `true` for `|` (correlated LKJ Cholesky), `false` for `||` (uncorrelated).
    pub correlated: bool,
}

/// Parsed linear-predictor formula specification (either main response or distributional sub-formula).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearFormulaSpec {
    /// LHS response expression (e.g. `y`, `Surv(t, e)`, `y | trials(n)`, or `sigma`).
    pub lhs: String,
    /// Optional auxiliary LHS tag, e.g. `trials(n)` column name.
    pub trials_col: Option<String>,
    /// Optional survival `(time_col, event_col)` parsed from `Surv(time, event)`.
    pub surv_cols: Option<(String, String)>,
    /// Whether fixed intercept is included.
    pub has_intercept: bool,
    /// Fixed-effect predictor expressions (single column or `a:b` interaction).
    pub fixed_terms: Vec<String>,
    /// Random-effect terms.
    pub random_terms: Vec<RandomTermSpec>,
}

/// Compiled fixed + sparse random-effect design matrix for one linear predictor.
#[derive(Debug, Clone)]
pub struct CompiledLinearPredictor {
    /// Names of fixed-effect coefficients (including `"Intercept"` if present).
    pub fixed_names: Vec<String>,
    /// Row-major fixed-effect design matrix `N x P`.
    pub x_mat: Vec<f64>,
    /// Number of observations `N`.
    pub nrows: usize,
    /// Number of fixed effects `P`.
    pub p_fixed: usize,
    /// Compiled random-effect blocks.
    pub random_blocks: Vec<CompiledRandomBlock>,
}

/// Compiled sparse random-effect block for a single `(terms | group)` or `(terms || group)` specification.
#[derive(Debug, Clone)]
pub struct CompiledRandomBlock {
    /// Grouping factor name.
    pub group_name: String,
    /// Sorted unique group level labels.
    pub group_levels: Vec<String>,
    /// Effect names (`"Intercept"`, `"x1"`, ...), length `K`.
    pub effect_names: Vec<String>,
    /// Group index `0..G` per observation, length `N`.
    pub obs_group_idx: Vec<usize>,
    /// Covariate design values `Z_row` for each observation, row-major `N x K`.
    pub z_values: Vec<f64>,
    /// Whether effects are correlated (`|` -> LKJ Cholesky) vs independent (`||`).
    pub correlated: bool,
    /// Parameterization resolved for this block.
    pub parameterization: Parameterization,
}

/// Parses an R/brms-style formula string such as
/// `y ~ 1 + x1 + x2 + (1 + x1 | group) + (1 | site/subject)`.
pub fn parse_formula(input: &str) -> Result<LinearFormulaSpec> {
    let tilde_pos = input
        .find('~')
        .ok_or_else(|| NutsError::FormulaError(format!("missing '~' in formula '{input}'")))?;
    let lhs_raw = input[..tilde_pos].trim();
    let rhs_raw = input[tilde_pos + 1..].trim();
    if lhs_raw.is_empty() || rhs_raw.is_empty() {
        return Err(NutsError::FormulaError(format!(
            "empty LHS or RHS in formula '{input}'"
        )));
    }

    let (lhs, trials_col, surv_cols) = parse_lhs(lhs_raw)?;

    let tokens = split_top_level_terms(rhs_raw)?;
    let mut has_intercept = true;
    let mut fixed_terms: Vec<String> = Vec::new();
    let mut random_terms: Vec<RandomTermSpec> = Vec::new();

    for (sign, tok) in tokens {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('(') && t.ends_with(')') {
            if sign < 0 {
                return Err(NutsError::FormulaError(format!(
                    "subtracting random effect '{t}' is not supported"
                )));
            }
            let inner = &t[1..t.len() - 1];
            let expanded = parse_random_term(inner)?;
            random_terms.extend(expanded);
        } else if t == "1" {
            has_intercept = sign > 0;
        } else if t == "0" {
            if sign > 0 {
                has_intercept = false;
            }
        } else if sign < 0 {
            fixed_terms.retain(|f| f != t);
        } else {
            expand_fixed_term(t, &mut fixed_terms)?;
        }
    }

    // Deduplicate fixed terms preserving order
    let mut seen = BTreeSet::new();
    fixed_terms.retain(|t| seen.insert(t.clone()));

    Ok(LinearFormulaSpec {
        lhs,
        trials_col,
        surv_cols,
        has_intercept,
        fixed_terms,
        random_terms,
    })
}

type LhsParsed = (String, Option<String>, Option<(String, String)>);

fn parse_lhs(lhs_raw: &str) -> Result<LhsParsed> {
    if let Some(bar_pos) = lhs_raw.find('|') {
        let resp = lhs_raw[..bar_pos].trim().to_string();
        let meta = lhs_raw[bar_pos + 1..].trim();
        if let Some(inner) = meta
            .strip_prefix("trials(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let col = inner.trim().to_string();
            if col.is_empty() {
                return Err(NutsError::FormulaError(
                    "empty trials(...) column in LHS".to_string(),
                ));
            }
            return Ok((resp, Some(col), None));
        }
        return Err(NutsError::FormulaError(format!(
            "unsupported LHS modifier '{meta}'"
        )));
    }
    if let Some(inner) = lhs_raw
        .strip_prefix("Surv(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
            return Err(NutsError::FormulaError(format!(
                "Surv(...) requires two columns, got '{lhs_raw}'"
            )));
        }
        return Ok((
            parts[0].to_string(),
            None,
            Some((parts[0].to_string(), parts[1].to_string())),
        ));
    }
    Ok((lhs_raw.to_string(), None, None))
}

fn split_top_level_terms(rhs: &str) -> Result<Vec<(i8, String)>> {
    let mut terms = Vec::new();
    let mut depth = 0usize;
    let mut cur = String::new();
    let mut sign: i8 = 1;

    for ch in rhs.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                if depth == 0 {
                    return Err(NutsError::FormulaError(format!(
                        "unmatched ')' in formula '{rhs}'"
                    )));
                }
                depth -= 1;
                cur.push(ch);
            }
            '+' | '-' if depth == 0 => {
                let trimmed = cur.trim();
                if !trimmed.is_empty() {
                    terms.push((sign, trimmed.to_string()));
                }
                cur.clear();
                sign = if ch == '+' { 1 } else { -1 };
            }
            _ => cur.push(ch),
        }
    }
    if depth != 0 {
        return Err(NutsError::FormulaError(format!(
            "unclosed '(' in formula '{rhs}'"
        )));
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        terms.push((sign, trimmed.to_string()));
    }
    Ok(terms)
}

fn expand_fixed_term(term: &str, out: &mut Vec<String>) -> Result<()> {
    if term.contains('*') {
        let factors: Vec<&str> = term.split('*').map(str::trim).collect();
        if factors.len() == 2 && !factors[0].is_empty() && !factors[1].is_empty() {
            out.push(factors[0].to_string());
            out.push(factors[1].to_string());
            out.push(format!("{}:{}", factors[0], factors[1]));
            return Ok(());
        }
        return Err(NutsError::FormulaError(format!(
            "unsupported '*' interaction term '{term}' (only binary a*b supported)"
        )));
    }
    out.push(term.to_string());
    Ok(())
}

fn parse_random_term(inner: &str) -> Result<Vec<RandomTermSpec>> {
    let (lhs_str, group_str, correlated) = if let Some(pos) = inner.find("||") {
        (&inner[..pos], &inner[pos + 2..], false)
    } else if let Some(pos) = inner.find('|') {
        (&inner[..pos], &inner[pos + 1..], true)
    } else {
        return Err(NutsError::FormulaError(format!(
            "random-effect term '({inner})' missing '|'"
        )));
    };

    let lhs_tokens = split_top_level_terms(lhs_str.trim())?;
    let mut has_intercept = true;
    let mut slopes: Vec<String> = Vec::new();
    for (sign, tok) in lhs_tokens {
        let t = tok.trim();
        if t == "1" {
            has_intercept = sign > 0;
        } else if t == "0" {
            if sign > 0 {
                has_intercept = false;
            }
        } else if sign < 0 {
            slopes.retain(|s| s != t);
        } else {
            expand_fixed_term(t, &mut slopes)?;
        }
    }
    let mut seen = BTreeSet::new();
    slopes.retain(|s| seen.insert(s.clone()));
    if !has_intercept && slopes.is_empty() {
        return Err(NutsError::FormulaError(format!(
            "random-effect term '({inner})' has neither intercept nor slopes"
        )));
    }

    let group_raw = group_str.trim();
    if group_raw.is_empty() {
        return Err(NutsError::FormulaError(format!(
            "empty grouping factor in '({inner})'"
        )));
    }

    // Handle nested grouping syntax `site/subject` -> `site` and `site:subject`
    let mut out = Vec::new();
    if group_raw.contains('/') {
        let parts: Vec<&str> = group_raw.split('/').map(str::trim).collect();
        if parts.iter().any(|p| p.is_empty()) {
            return Err(NutsError::FormulaError(format!(
                "invalid nested grouping '{group_raw}'"
            )));
        }
        let mut accum = String::new();
        for (i, part) in parts.iter().enumerate() {
            if i == 0 {
                accum.push_str(part);
            } else {
                accum.push(':');
                accum.push_str(part);
            }
            out.push(RandomTermSpec {
                has_intercept,
                slopes: slopes.clone(),
                group: accum.clone(),
                correlated,
            });
        }
    } else {
        out.push(RandomTermSpec {
            has_intercept,
            slopes,
            group: group_raw.to_string(),
            correlated,
        });
    }

    Ok(out)
}

fn eval_predictor_expr(df: &DataFrame, expr: &str) -> Result<Vec<f64>> {
    let parts: Vec<&str> = expr.split(':').map(str::trim).collect();
    let mut acc = vec![1.0; df.nrows];
    for part in parts {
        let col = df.get_numeric(part)?;
        for i in 0..df.nrows {
            acc[i] *= col[i];
            if !acc[i].is_finite() {
                return Err(NutsError::FormulaError(format!(
                    "non-finite interaction {expr}"
                )));
            }
        }
    }
    Ok(acc)
}

// Reorthogonalized column-pivoted QR on scaled columns. Keep the original
// design and coefficient order intact for priors, output and prediction.
fn check_rank(cols: &[Vec<f64>], names: &[String]) -> Result<()> {
    let mut q = cols.to_vec();
    let mut perm: Vec<_> = (0..q.len()).collect();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for v in &mut q {
        let scale = v.iter().copied().map(f64::abs).fold(0.0, f64::max);
        if scale > 0.0 {
            for x in &mut *v {
                *x /= scale;
            }
            let length = norm(v);
            for x in v {
                *x /= length;
            }
        }
    }
    let mut norms: Vec<_> = q.iter().map(|v| norm(v)).collect();
    for j in 0..q.len() {
        let mut pivot = j;
        for k in j + 1..q.len() {
            if norms[k] > norms[pivot] {
                pivot = k;
            }
        }
        let length = norms[pivot];
        if !length.is_finite() || length <= f64::EPSILON * q.len().max(q[j].len()) as f64 {
            let terms = perm[j..]
                .iter()
                .map(|&k| names[k].as_str())
                .collect::<Vec<_>>();
            return Err(NutsError::FormulaError(format!(
                "rank-deficient fixed design (rank {j}/{}), dependent terms: {}",
                q.len(),
                terms.join(", ")
            )));
        }
        q.swap(j, pivot);
        norms.swap(j, pivot);
        perm.swap(j, pivot);
        let (done, remaining) = q.split_at_mut(j + 1);
        let basis = &mut done[j];
        for x in &mut *basis {
            *x /= length;
        }
        for (v, n) in remaining.iter_mut().zip(&mut norms[j + 1..]) {
            for _ in 0..2 {
                let dot = crate::math::dot(basis, v);
                for (x, &b) in v.iter_mut().zip(basis.iter()) {
                    *x -= dot * b;
                }
            }
            *n = norm(v);
        }
    }
    Ok(())
}

/// Compiles a parsed [`LinearFormulaSpec`] against a [`DataFrame`] into fixed and sparse random design matrices.
pub fn compile_linear_predictor(
    spec: &LinearFormulaSpec,
    df: &DataFrame,
    param_mode: Parameterization,
) -> Result<CompiledLinearPredictor> {
    let n = df.nrows;
    let mut fixed_names = Vec::new();
    let mut fixed_cols: Vec<Vec<f64>> = Vec::new();

    if spec.has_intercept {
        fixed_names.push("Intercept".to_string());
        fixed_cols.push(vec![1.0; n]);
    }
    for term in &spec.fixed_terms {
        fixed_names.push(term.clone());
        fixed_cols.push(eval_predictor_expr(df, term)?);
    }

    check_rank(&fixed_cols, &fixed_names)?;
    let p_fixed = fixed_cols.len();
    let mut x_mat = vec![0.0; n * p_fixed];
    for i in 0..n {
        for j in 0..p_fixed {
            x_mat[i * p_fixed + j] = fixed_cols[j][i];
        }
    }

    let mut random_blocks = Vec::with_capacity(spec.random_terms.len());
    for rterm in &spec.random_terms {
        let labels = df.get_group_labels(&rterm.group)?;
        let mut unique_set = BTreeSet::new();
        for lbl in &labels {
            unique_set.insert(lbl.clone());
        }
        let group_levels: Vec<String> = unique_set.into_iter().collect();
        let mut level_map = BTreeMap::new();
        for (idx, lbl) in group_levels.iter().enumerate() {
            level_map.insert(lbl.as_str(), idx);
        }
        let obs_group_idx: Vec<usize> = labels
            .iter()
            .map(|lbl| level_map.get(lbl.as_str()).copied().unwrap_or(0))
            .collect();

        let mut effect_names = Vec::new();
        let mut z_cols: Vec<Vec<f64>> = Vec::new();
        if rterm.has_intercept {
            effect_names.push("Intercept".to_string());
            z_cols.push(vec![1.0; n]);
        }
        for s in &rterm.slopes {
            effect_names.push(s.clone());
            z_cols.push(eval_predictor_expr(df, s)?);
        }
        let k = z_cols.len();
        let mut z_values = vec![0.0; n * k];
        for i in 0..n {
            for j in 0..k {
                z_values[i * k + j] = z_cols[j][i];
            }
        }

        let resolved_param = match param_mode {
            Parameterization::Auto => Parameterization::NonCentered,
            other => other,
        };

        random_blocks.push(CompiledRandomBlock {
            group_name: rterm.group.clone(),
            group_levels,
            effect_names,
            obs_group_idx,
            z_values,
            correlated: rterm.correlated && k > 1,
            parameterization: resolved_param,
        });
    }

    Ok(CompiledLinearPredictor {
        fixed_names,
        x_mat,
        nrows: n,
        p_fixed,
        random_blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_complex_hierarchical_formulas() {
        let f = parse_formula("y ~ 1 + x1 + x2 + x1:x2 + (1 + x1 | school) + (1 | district/class) + (1 + x2 || cluster)")
            .unwrap_or_else(|e| unreachable!("{e}"));
        assert!(f.has_intercept);
        assert_eq!(f.fixed_terms, vec!["x1", "x2", "x1:x2"]);
        assert_eq!(f.random_terms.len(), 4);
        assert!(f.random_terms[0].correlated);
        assert_eq!(f.random_terms[0].group, "school");
        assert_eq!(f.random_terms[1].group, "district");
        assert_eq!(f.random_terms[2].group, "district:class");
        assert!(!f.random_terms[3].correlated);
        assert_eq!(f.random_terms[3].group, "cluster");
    }

    #[test]
    fn parse_surv_and_trials() {
        let s = parse_formula("Surv(time, status) ~ 1 + trt + (1 | center)")
            .unwrap_or_else(|e| unreachable!("{e}"));
        assert_eq!(
            s.surv_cols,
            Some(("time".to_string(), "status".to_string()))
        );
        let b =
            parse_formula("events | trials(n) ~ 0 + x1").unwrap_or_else(|e| unreachable!("{e}"));
        assert!(!b.has_intercept);
        assert_eq!(b.trials_col, Some("n".to_string()));
    }
}
