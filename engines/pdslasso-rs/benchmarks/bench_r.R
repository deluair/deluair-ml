#!/usr/bin/env Rscript
# Same-host R 4.6.2 benchmark & parity suite (`glmnet`, `sandwich`, `clubSandwich`, `data.table`).
# Usage: Rscript benchmarks/bench_r.R <stage_dir> <data_dir> <runs> [run_stress:0|1]

suppressPackageStartupMessages({
  library(data.table)
  library(glmnet)
  library(sandwich)
  library(clubSandwich)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("Usage: bench_r.R <stage_dir> <data_dir> <runs> [run_stress]")
}
stage_dir <- args[1]
data_dir  <- args[2]
runs      <- max(1L, as.integer(args[3]))
run_stress <- if (length(args) >= 4) as.integer(args[4]) == 1L else TRUE

wall_t0 <- proc.time()[3]

# Helper: load binary matrix [u64 n, u64 p, f64 y[n], f64 d[n], f64 X_col_major[p*n]]
load_bin <- function(path) {
  con <- file(path, "rb")
  on.exit(close(con))
  hdr <- readBin(con, what = "integer", n = 4L, size = 4L, endian = "little")
  n <- as.numeric(hdr[1]) + as.numeric(hdr[2]) * 2^32
  p <- as.numeric(hdr[3]) + as.numeric(hdr[4]) * 2^32
  y <- readBin(con, what = "double", n = as.integer(n), size = 8L, endian = "little")
  d <- readBin(con, what = "double", n = as.integer(n), size = 8L, endian = "little")
  x_vec <- readBin(con, what = "double", n = as.integer(n * p), size = 8L, endian = "little")
  X <- matrix(x_vec, nrow = as.integer(n), ncol = as.integer(p))
  list(n = as.integer(n), p = as.integer(p), y = y, d = d, X = X)
}

bench_median_ms <- function(runs, fn) {
  invisible(fn()) # warmup
  ts <- numeric(runs)
  out <- NULL
  for (r in seq_len(runs)) {
    t0 <- proc.time()[3]
    out <- fn()
    ts[r] <- (proc.time()[3] - t0) * 1000.0
  }
  list(median_ms = median(ts), min_ms = min(ts), res = out)
}

# 1. Load SIPP 1991 401(k) p=128 matrix
sipp_bin <- load_bin(file.path(stage_dir, "sipp_128.bin"))
y_10k <- sipp_bin$y / 10000.0
X_sipp <- sipp_bin$X

# Exact glmnet objective alignment with Rust/C/sklearn:
# glmnet divides y by sd_pop(y) internally (affecting L1 vs L2 ratio when alpha < 1).
# Scaling y_u = y_10k / sd_y with lambda_g = (lam*alpha/sd_y) + lam*(1-alpha) and
# alpha_g = (lam*alpha/sd_y) / lambda_g solves the exact same ElasticNet problem to ~1e-14.
sd_y10 <- sqrt(mean((y_10k - mean(y_10k))^2))
y_10k_u <- y_10k / sd_y10
lam_en <- 0.20; alpha_en <- 0.5
lam_en_g <- (lam_en * alpha_en / sd_y10) + lam_en * (1.0 - alpha_en)
alpha_en_g <- (lam_en * alpha_en / sd_y10) / lam_en_g

b_lasso <- bench_median_ms(runs, function() {
  glmnet(X_sipp, y_10k_u, alpha = 1.0, lambda = 0.15 / sd_y10, standardize = FALSE, intercept = TRUE, control = list(thresh = 1e-22, maxit = 1e6))
})
b_enet <- bench_median_ms(runs, function() {
  glmnet(X_sipp, y_10k_u, alpha = alpha_en_g, lambda = lam_en_g, standardize = FALSE, intercept = TRUE, control = list(thresh = 1e-22, maxit = 1e6))
})

# Double-selection benchmark in R via two glmnet cv.glmnet calls + post-OLS + HC1 (standard R workflow)
b_ds_r <- bench_median_ms(min(runs, 5L), function() {
  fy <- glmnet(X_sipp, sipp_bin$y, alpha = 1.0, nlambda = 25L, standardize = TRUE)
  fd <- glmnet(X_sipp, sipp_bin$d, alpha = 1.0, nlambda = 25L, standardize = TRUE)
  sel <- sort(unique(c(which(as.numeric(coef(fy, s = fy$lambda[12])[-1]) != 0),
                       which(as.numeric(coef(fd, s = fd$lambda[12])[-1]) != 0))))
  des <- cbind(d = sipp_bin$d, X_sipp[, sel, drop = FALSE])
  m <- lm(sipp_bin$y ~ des)
  se <- sqrt(diag(vcovHC(m, type = "HC1")))[2]
  list(coef = unname(coef(m)[2]), se = unname(se))
})

# 2. Exact post-selection parity on SIPP 1991 401(k) using Rust's selected indices (passed via CSV)
sel_path <- file.path(stage_dir, "rust_selected.json")
pds_parity <- list(coef = NA_real_, se = NA_real_, logit_coef = NA_real_, logit_se = NA_real_, pois_coef = NA_real_, pois_se = NA_real_)
if (file.exists(sel_path)) {
  sipp_csv <- fread(file.path(stage_dir, "sipp_128.csv"))
  pois_csv <- fread(file.path(stage_dir, "sipp_pois_48.csv"))
  sel_lines <- readLines(sel_path, warn = FALSE)
  parse_idx <- function(line) {
    vals <- trimws(strsplit(sub("^[^=]+=", "", line), ",")[[1]])
    vals <- vals[nzchar(vals)]
    if (length(vals) == 0L) integer(0) else as.integer(vals) + 1L
  }
  idx_ds    <- parse_idx(sel_lines[1])
  idx_logit <- parse_idx(sel_lines[2])
  idx_pois  <- parse_idx(sel_lines[3])

  X_ds <- as.matrix(sipp_csv[, paste0("x", idx_ds), with = FALSE])
  m_ds <- lm(sipp_csv$net_tfa ~ sipp_csv$e401 + X_ds)
  pds_parity$coef <- unname(coef(m_ds)[2])
  pds_parity$se   <- unname(sqrt(diag(vcovHC(m_ds, type = "HC1")))[2])

  X_lg <- as.matrix(sipp_csv[, paste0("x", idx_logit), with = FALSE])
  m_lg <- glm(sipp_csv$pira ~ sipp_csv$e401 + X_lg, family = binomial())
  pds_parity$logit_coef <- unname(coef(m_lg)[2])
  pds_parity$logit_se   <- unname(sqrt(diag(vcovHC(m_lg, type = "HC1")))[2])

  X_ps <- as.matrix(pois_csv[, paste0("x", idx_pois), with = FALSE])
  m_ps <- glm(pois_csv$fsize ~ pois_csv$e401 + X_ps, family = poisson())
  pds_parity$pois_coef <- unname(coef(m_ps)[2])
  pds_parity$pois_se   <- unname(sqrt(diag(vcovHC(m_ps, type = "HC1")))[2])
}

# 3. Real NLSW 1988 missing-value & complete VCE suite parity (HC0-HC3, CRV1, CRV2, CRV3, HAC4)
nlsw <- na.omit(read.csv(file.path(data_dir, "nlsw88.csv"))[, c("wage", "union", "age", "grade", "ttl_exp", "tenure", "south", "industry")])
m_nlsw <- lm(wage ~ union + age + grade + ttl_exp + tenure + south, data = nlsw)
G_ind <- length(unique(nlsw$industry))
nlsw_vce <- list(
  n_kept = nrow(nlsw),
  union_coef = unname(coef(m_nlsw)["union"]),
  se_hc0  = unname(sqrt(diag(vcovHC(m_nlsw, type = "HC0")))["union"]),
  se_hc1  = unname(sqrt(diag(vcovHC(m_nlsw, type = "HC1")))["union"]),
  se_hc2  = unname(sqrt(diag(vcovHC(m_nlsw, type = "HC2")))["union"]),
  se_hc3  = unname(sqrt(diag(vcovHC(m_nlsw, type = "HC3")))["union"]),
  se_crv1 = unname(sqrt(diag(vcovCL(m_nlsw, cluster = nlsw$industry, type = "HC1")))["union"]),
  se_crv2 = unname(sqrt(diag(vcovCR(m_nlsw, cluster = nlsw$industry, type = "CR2")))["union"]),
  se_crv3 = unname(sqrt(((G_ind - 1) / G_ind) * diag(vcovCR(m_nlsw, cluster = nlsw$industry, type = "CR3")))["union"]),
  se_hac4 = unname(sqrt(diag(NeweyWest(m_nlsw, lag = 4, prewhite = FALSE, adjust = TRUE)))["union"])
)

# 4. Large-scale stress workload (n = 198,300 x 128)
stress_lasso_ms <- NA_real_
stress_ds_ms <- NA_real_
stress_bin_path <- file.path(stage_dir, "sipp_stress_198k.bin")
if (run_stress && file.exists(stress_bin_path)) {
  sb <- load_bin(stress_bin_path)
  sy10 <- sb$y / 10000.0
  b_s_lasso <- bench_median_ms(min(runs, 7L), function() {
    glmnet(sb$X, sy10, alpha = 1.0, lambda = 0.15, standardize = FALSE, intercept = TRUE, control = list(thresh = 1e-12))
  })
  stress_lasso_ms <- b_s_lasso$median_ms

  b_s_ds <- bench_median_ms(min(runs, 3L), function() {
    fy <- glmnet(sb$X, sb$y, alpha = 1.0, nlambda = 20L, standardize = TRUE)
    fd <- glmnet(sb$X, sb$d, alpha = 1.0, nlambda = 20L, standardize = TRUE)
    sel <- sort(unique(c(which(as.numeric(coef(fy, s = fy$lambda[10])[-1]) != 0),
                         which(as.numeric(coef(fd, s = fd$lambda[10])[-1]) != 0))))
    des <- cbind(d = sb$d, sb$X[, sel, drop = FALSE])
    m <- lm(sb$y ~ des)
    sqrt(diag(vcovHC(m, type = "HC1")))[2]
  })
  stress_ds_ms <- b_s_ds$median_ms
}

wall_ms <- (proc.time()[3] - wall_t0) * 1000.0

lasso_b <- as.numeric(coef(b_lasso$res)) * sd_y10
enet_b  <- as.numeric(coef(b_enet$res)) * sd_y10

fmt_vec <- function(v) paste0("[", paste(sprintf("%.15g", v), collapse = ","), "]")
fmt_num <- function(v) if (is.na(v)) "null" else sprintf("%.15g", v)

cat("{\n")
cat(sprintf("  \"r_version\": \"%s\",\n", paste(R.version$major, R.version$minor, sep = ".")))
cat(sprintf("  \"glmnet_version\": \"%s\",\n", as.character(packageVersion("glmnet"))))
cat(sprintf("  \"wall_total_ms\": %.4f,\n", wall_ms))
cat(sprintf("  \"lasso_median_ms\": %.4f,\n", b_lasso$median_ms))
cat(sprintf("  \"enet_median_ms\": %.4f,\n", b_enet$median_ms))
cat(sprintf("  \"ds_workflow_median_ms\": %.4f,\n", b_ds_r$median_ms))
cat(sprintf("  \"stress_lasso_median_ms\": %s,\n", fmt_num(stress_lasso_ms)))
cat(sprintf("  \"stress_ds_workflow_median_ms\": %s,\n", fmt_num(stress_ds_ms)))
cat(sprintf("  \"lasso_intercept\": %.15g,\n", lasso_b[1]))
cat(sprintf("  \"lasso_coef\": %s,\n", fmt_vec(lasso_b[-1])))
cat(sprintf("  \"enet_intercept\": %.15g,\n", enet_b[1]))
cat(sprintf("  \"enet_coef\": %s,\n", fmt_vec(enet_b[-1])))
cat(sprintf("  \"pds_coef\": %s, \"pds_se\": %s,\n", fmt_num(pds_parity$coef), fmt_num(pds_parity$se)))
cat(sprintf("  \"logit_coef\": %s, \"logit_se\": %s,\n", fmt_num(pds_parity$logit_coef), fmt_num(pds_parity$logit_se)))
cat(sprintf("  \"pois_coef\": %s, \"pois_se\": %s,\n", fmt_num(pds_parity$pois_coef), fmt_num(pds_parity$pois_se)))
cat(sprintf("  \"nlsw88\": {\"n_kept\": %d, \"union_coef\": %.15g, \"se_hc0\": %.15g, \"se_hc1\": %.15g, \"se_hc2\": %.15g, \"se_hc3\": %.15g, \"se_crv1\": %.15g, \"se_crv2\": %.15g, \"se_crv3\": %.15g, \"se_hac4\": %.15g}\n",
            nlsw_vce$n_kept, nlsw_vce$union_coef, nlsw_vce$se_hc0, nlsw_vce$se_hc1, nlsw_vce$se_hc2,
            nlsw_vce$se_hc3, nlsw_vce$se_crv1, nlsw_vce$se_crv2, nlsw_vce$se_crv3, nlsw_vce$se_hac4))
cat("}\n")
