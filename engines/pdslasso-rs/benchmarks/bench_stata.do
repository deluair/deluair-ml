* Same-host StataNow 19.5 SE benchmark & parity script on real empirical microdata.
* Args: `1' = stage_dir, `2' = data_dir, `3' = runs, `4' = run_stress (0 or 1)
version 19.5
clear all
set more off
set maxvar 10000

local stage_dir "`1'"
local data_dir  "`2'"
local runs = real("`3'")
if missing(`runs') | `runs' < 1 local runs = 7
local run_stress = real("`4'")
if missing(`run_stress') local run_stress = 1

tempname fh
file open `fh' using "`stage_dir'/stata_results.txt", write replace

* ---------------------------------------------------------------------------
* 1. Canonical SIPP 1991 401(k) (n = 9,915, p = 128)
* ---------------------------------------------------------------------------
import delimited "`stage_dir'/sipp_128.csv", clear varnames(1)

* dsregress (plugin)
quietly dsregress net_tfa e401, controls(x1-x128) selection(plugin)
forvalues r = 1/`runs' {
    timer clear 1
    timer on 1
    quietly dsregress net_tfa e401, controls(x1-x128) selection(plugin)
    timer off 1
    quietly timer list 1
    file write `fh' "STATA_TIME|dsregress|`r'|" %12.6f (r(t1) * 1000.0) _n
}
file write `fh' "STATA_EST|dsregress|" %18.10g (_b[e401]) "|" %18.10g (_se[e401]) "|" (e(k_controls_sel)) _n

* poregress (plugin)
quietly poregress net_tfa e401, controls(x1-x128) selection(plugin)
forvalues r = 1/`runs' {
    timer clear 2
    timer on 2
    quietly poregress net_tfa e401, controls(x1-x128) selection(plugin)
    timer off 2
    quietly timer list 2
    file write `fh' "STATA_TIME|poregress|`r'|" %12.6f (r(t2) * 1000.0) _n
}
file write `fh' "STATA_EST|poregress|" %18.10g (_b[e401]) "|" %18.10g (_se[e401]) "|" (e(k_controls_sel)) _n

* xporegress (5-fold cross-fit plugin, 3 runs)
local xpo_runs = min(`runs', 3)
quietly xporegress net_tfa e401, controls(x1-x128) selection(plugin) xfolds(5) rseed(42)
forvalues r = 1/`xpo_runs' {
    timer clear 3
    timer on 3
    quietly xporegress net_tfa e401, controls(x1-x128) selection(plugin) xfolds(5) rseed(42)
    timer off 3
    quietly timer list 3
    file write `fh' "STATA_TIME|xporegress|`r'|" %12.6f (r(t3) * 1000.0) _n
}
file write `fh' "STATA_EST|xporegress|" %18.10g (_b[e401]) "|" %18.10g (_se[e401]) "|" (e(k_controls_sel)) _n

* poivregress (plugin): net_tfa (p401 = e401)
quietly poivregress net_tfa (p401 = e401), controls(x1-x128) selection(plugin)
forvalues r = 1/`runs' {
    timer clear 4
    timer on 4
    quietly poivregress net_tfa (p401 = e401), controls(x1-x128) selection(plugin)
    timer off 4
    quietly timer list 4
    file write `fh' "STATA_TIME|poivregress|`r'|" %12.6f (r(t4) * 1000.0) _n
}
file write `fh' "STATA_EST|poivregress|" %18.10g (_b[p401]) "|" %18.10g (_se[p401]) "|" (e(k_controls_sel)) _n

* dslogit (plugin): pira on e401 (3 runs)
local glm_runs = min(`runs', 3)
quietly dslogit pira e401, controls(x1-x128) selection(plugin)
forvalues r = 1/`glm_runs' {
    timer clear 5
    timer on 5
    quietly dslogit pira e401, controls(x1-x128) selection(plugin)
    timer off 5
    quietly timer list 5
    file write `fh' "STATA_TIME|dslogit|`r'|" %12.6f (r(t5) * 1000.0) _n
}
file write `fh' "STATA_EST|dslogit|" %18.10g (_b[e401]) "|" %18.10g (_se[e401]) "|" (e(k_controls_sel)) _n

* dspoisson (plugin): fsize on e401 controlling for non-fsize x*
import delimited "`stage_dir'/sipp_pois_48.csv", clear varnames(1)
quietly dspoisson fsize e401, controls(x*) selection(plugin)
forvalues r = 1/`glm_runs' {
    timer clear 6
    timer on 6
    quietly dspoisson fsize e401, controls(x*) selection(plugin)
    timer off 6
    quietly timer list 6
    file write `fh' "STATA_TIME|dspoisson|`r'|" %12.6f (r(t6) * 1000.0) _n
}
file write `fh' "STATA_EST|dspoisson|" %18.10g (_b[e401]) "|" %18.10g (_se[e401]) "|" (e(k_controls_sel)) _n

* ---------------------------------------------------------------------------
* 2. Real NLSW 1988 exact OLS + HC1 & Cluster parity check
* ---------------------------------------------------------------------------
import delimited "`data_dir'/nlsw88.csv", clear varnames(1)
quietly regress wage union age grade ttl_exp tenure south if !missing(industry), vce(robust)
local b_hc1 = _b[union]
local se_hc1 = _se[union]
local n_nlsw = e(N)
quietly regress wage union age grade ttl_exp tenure south, vce(cluster industry)
local se_cr1 = _se[union]
file write `fh' "STATA_NLSW|" (`n_nlsw') "|" %18.12g (`b_hc1') "|" %18.12g (`se_hc1') "|" %18.12g (`se_cr1') _n

* ---------------------------------------------------------------------------
* 3. Large-scale real-data stress workload: 20x SIPP (n = 198,300, p = 128)
* ---------------------------------------------------------------------------
if `run_stress' == 1 {
    import delimited "`stage_dir'/sipp_128.csv", clear varnames(1)
    quietly expand 20
    set seed 20261231
    quietly replace net_tfa = net_tfa + rnormal(0, 25) if _n > 9915
    forvalues r = 1/3 {
        timer clear 7
        timer on 7
        quietly dsregress net_tfa e401, controls(x1-x128) selection(plugin)
        timer off 7
        quietly timer list 7
        file write `fh' "STATA_TIME|stress_dsregress|`r'|" %12.6f (r(t7) * 1000.0) _n
    }
    file write `fh' "STATA_EST|stress_dsregress|" %18.10g (_b[e401]) "|" %18.10g (_se[e401]) "|" (e(N)) _n
}
file write `fh' "STATA_DONE|19.5" _n
file close `fh'
