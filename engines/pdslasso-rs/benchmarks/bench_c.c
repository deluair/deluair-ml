/*
 * Symmetric C reference kernel (`clang -O3 -mcpu=native`) for pdslasso-rs SOTA v2 benchmarks.
 *
 * Implements the exact same algorithms on the exact same binary-staged real SIPP 1991 401(k)
 * matrices (`n = 9,915 x 128` and stress `n = 198,300 x 128`):
 *   1. Elastic Net / Lasso active-set lazy-Gram coordinate descent (alpha=1.0 and alpha=0.5).
 *   2. Belloni-Chernozhukov-Hansen (2012, 2014) heteroskedastic iterative plugin `rlasso`.
 *   3. Post-Double-Selection `dsregress` (union selection + OLS + HC1 sandwich SE).
 *
 * Measures pure in-process kernel execution across `runs` iterations (1 warmup + `runs` timed).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_val(double *arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    if (n % 2 == 1) return arr[n / 2];
    return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
}

static inline double dot_f64(const double *a, const double *b, size_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0, lim = n & ~(size_t)3;
    for (; i < lim; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    double tail = 0.0;
    for (; i < n; ++i) tail += a[i] * b[i];
    return (s0 + s1) + (s2 + s3) + tail;
}

static inline void axpy_f64(double alpha, const double *x, double *y, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

static inline double soft_thresh(double z, double g) {
    if (z > g) return z - g;
    if (z < -g) return z + g;
    return 0.0;
}

/* Acklam normal quantile (matches Rust norm_ppf to ~1e-15) */
static double norm_ppf_approx(double p) {
    static const double a[6] = {
        -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
        1.38357751867269e2, -3.066479806614716e1, 2.506628277459239e0
    };
    static const double b[5] = {
        -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
        6.680131188771972e1, -1.328068155288572e1
    };
    static const double c[6] = {
        -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0,
        -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0
    };
    static const double d[4] = {
        7.784695709041462e-3, 3.224671290700398e-1,
        2.445134137142996e0, 3.754408661907416e0
    };
    double x;
    if (p < 0.02425) {
        double q = sqrt(-2.0 * log(p));
        x = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    } else if (p <= 1.0 - 0.02425) {
        double q = p - 0.5, r = q * q;
        x = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q /
            (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    } else {
        double q = sqrt(-2.0 * log(1.0 - p));
        x = -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    for (int it = 0; it < 2; ++it) {
        double cdf = 0.5 * erfc(-x * 0.7071067811865475244);
        double pdf = 0.3989422804014327 * exp(-0.5 * x * x);
        double u = (cdf - p) / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    return x;
}

/* Dense k x k Gauss-Jordan inversion with partial pivoting */
static int invert_mat(const double *a, double *inv, size_t k) {
    double *mat = (double *)malloc(k * k * sizeof(double));
    if (!mat) return -1;
    memcpy(mat, a, k * k * sizeof(double));
    memset(inv, 0, k * k * sizeof(double));
    for (size_t i = 0; i < k; ++i) inv[i * k + i] = 1.0;

    for (size_t col = 0; col < k; ++col) {
        size_t piv = col;
        double maxv = fabs(mat[col * k + col]);
        for (size_t r = col + 1; r < k; ++r) {
            double v = fabs(mat[r * k + col]);
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (maxv <= 1e-14) { free(mat); return -1; }
        if (piv != col) {
            for (size_t c = 0; c < k; ++c) {
                double t = mat[col * k + c]; mat[col * k + c] = mat[piv * k + c]; mat[piv * k + c] = t;
                double u = inv[col * k + c]; inv[col * k + c] = inv[piv * k + c]; inv[piv * k + c] = u;
            }
        }
        double pv = mat[col * k + col];
        for (size_t c = 0; c < k; ++c) {
            mat[col * k + c] /= pv;
            inv[col * k + c] /= pv;
        }
        for (size_t r = 0; r < k; ++r) {
            if (r == col) continue;
            double f = mat[r * k + col];
            if (f == 0.0) continue;
            for (size_t c = 0; c < k; ++c) {
                mat[r * k + c] -= f * mat[col * k + c];
                inv[r * k + c] -= f * inv[col * k + c];
            }
        }
    }
    free(mat);
    return 0;
}

/* Elastic-net / Lasso lazy-Gram active-set CD on centered/scaled flat column-major X */
typedef struct {
    size_t n, p;
    double *x_flat;
    double *col_gram;
    double *col_norm;
    double *x_means;
    double *x_scales;
    double **gram_cache;
} PrepX;

static void prepx_init(PrepX *px, const double *x_raw, size_t n, size_t p, int standardize) {
    px->n = n;
    px->p = p;
    px->x_flat = (double *)malloc(n * p * sizeof(double));
    px->col_gram = (double *)calloc(p, sizeof(double));
    px->col_norm = (double *)calloc(p, sizeof(double));
    px->x_means = (double *)calloc(p, sizeof(double));
    px->x_scales = (double *)calloc(p, sizeof(double));
    px->gram_cache = (double **)calloc(p, sizeof(double *));

    double inv_n = 1.0 / (double)n;
    for (size_t j = 0; j < p; ++j) {
        const double *src = x_raw + j * n;
        double *dst = px->x_flat + j * n;
        double mean = 0.0;
        for (size_t i = 0; i < n; ++i) mean += src[i];
        mean *= inv_n;
        double var = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double d = src[i] - mean;
            var += d * d;
        }
        double sd = sqrt(var * inv_n);
        double sc = (standardize && sd > 1e-13) ? sd : 1.0;
        double inv_s = 1.0 / sc;
        px->x_means[j] = mean;
        px->x_scales[j] = sc;
        for (size_t i = 0; i < n; ++i) dst[i] = (src[i] - mean) * inv_s;
        double g = dot_f64(dst, dst, n) * inv_n;
        px->col_gram[j] = g;
        px->col_norm[j] = sqrt(g);
    }
}

static void prepx_free(PrepX *px) {
    for (size_t j = 0; j < px->p; ++j) free(px->gram_cache[j]);
    free(px->gram_cache);
    free(px->x_flat);
    free(px->col_gram);
    free(px->col_norm);
    free(px->x_means);
    free(px->x_scales);
}

static const double *prepx_gram_row(PrepX *px, size_t j) {
    if (!px->gram_cache[j]) {
        double *row = (double *)malloc(px->p * sizeof(double));
        double inv_n = 1.0 / (double)px->n;
        const double *xj = px->x_flat + j * px->n;
        for (size_t k = 0; k < px->p; ++k) {
            row[k] = dot_f64(xj, px->x_flat + k * px->n, px->n) * inv_n;
        }
        px->gram_cache[j] = row;
    }
    return px->gram_cache[j];
}

static double solve_enet_cov_cd(
    PrepX *px,
    const double *xty,
    const double *loadings,
    double lambda,
    double alpha,
    double tol,
    double *beta
) {
    size_t p = px->p;
    double l1 = lambda * alpha;
    double l2 = lambda * (1.0 - alpha);
    unsigned char *in_act = (unsigned char *)calloc(p, 1);
    size_t *act = (size_t *)malloc(p * sizeof(size_t));
    size_t s = 0;
    for (size_t j = 0; j < p; ++j) {
        if (beta[j] != 0.0 && px->col_gram[j] > 1e-15) {
            in_act[j] = 1;
            act[s++] = j;
        }
    }
    double *grad = (double *)malloc(p * sizeof(double));
    double *sub_g = (double *)malloc(p * p * sizeof(double));
    double *sub_grad = (double *)malloc(p * sizeof(double));

    double final_kkt = 0.0;
    for (int outer = 0; outer < 80; ++outer) {
        memcpy(grad, xty, p * sizeof(double));
        for (size_t u = 0; u < s; ++u) {
            size_t j = act[u];
            if (beta[j] != 0.0) {
                const double *gr = prepx_gram_row(px, j);
                axpy_f64(-beta[j], gr, grad, p);
            }
        }

        double max_kkt = 0.0;
        size_t added = 0;
        for (size_t j = 0; j < p; ++j) {
            if (px->col_gram[j] <= 1e-15) { beta[j] = 0.0; continue; }
            double th = l1 * loadings[j];
            double bj = beta[j];
            double viol = (bj != 0.0)
                ? fabs(grad[j] - l2 * bj - (bj > 0.0 ? th : -th))
                : fmax(fabs(grad[j]) - th, 0.0);
            if (viol > max_kkt) max_kkt = viol;
            if (!in_act[j] && viol > tol && added < 48) {
                in_act[j] = 1;
                act[s++] = j;
                added++;
            }
        }
        final_kkt = max_kkt;
        if (added == 0 && max_kkt <= tol) break;
        if (s == 0) break;

        for (size_t u = 0; u < s; ++u) {
            size_t ju = act[u];
            sub_grad[u] = grad[ju];
            const double *gr = prepx_gram_row(px, ju);
            for (size_t v = 0; v < s; ++v) sub_g[u * s + v] = gr[act[v]];
        }

        for (int pass = 0; pass < 20000; ++pass) {
            double max_d = 0.0;
            for (size_t u = 0; u < s; ++u) {
                size_t j = act[u];
                double gj = px->col_gram[j];
                double old_b = beta[j];
                double z = sub_grad[u] + gj * old_b;
                double new_b = soft_thresh(z, l1 * loadings[j]) / (gj + l2);
                double delta = new_b - old_b;
                if (delta != 0.0) {
                    beta[j] = new_b;
                    axpy_f64(-delta, sub_g + u * s, sub_grad, s);
                    double ad = fabs(delta) * px->col_norm[j];
                    if (ad > max_d) max_d = ad;
                }
            }
            if (pass % 64 == 63) {
                for (size_t u = 0; u < s; ++u) {
                    double acc = xty[act[u]];
                    for (size_t v = 0; v < s; ++v) {
                        double bv = beta[act[v]];
                        if (bv != 0.0) acc -= sub_g[u * s + v] * bv;
                    }
                    sub_grad[u] = acc;
                }
            }
            if (max_d <= tol * 0.05) break;
        }
    }

    free(in_act);
    free(act);
    free(grad);
    free(sub_g);
    free(sub_grad);
    return final_kkt;
}

/* OLS via normal equations on small selected subset (with intercept), returns residuals */
static void ols_subset_residuals(
    const double *x_raw,
    size_t n,
    const double *y,
    const size_t *sel,
    size_t k_sel,
    double *resid_out
) {
    size_t k = k_sel + 1;
    double *xtx = (double *)calloc(k * k, sizeof(double));
    double *xty = (double *)calloc(k, sizeof(double));
    double *inv = (double *)calloc(k * k, sizeof(double));
    double *beta = (double *)calloc(k, sizeof(double));

    double sy = 0.0;
    for (size_t i = 0; i < n; ++i) sy += y[i];
    xtx[0] = (double)n;
    xty[0] = sy;
    for (size_t a = 0; a < k_sel; ++a) {
        const double *xa = x_raw + sel[a] * n;
        double sa = 0.0;
        for (size_t i = 0; i < n; ++i) sa += xa[i];
        xtx[(a + 1) * k + 0] = sa;
        xtx[0 * k + (a + 1)] = sa;
        xty[a + 1] = dot_f64(xa, y, n);
        for (size_t b = 0; b <= a; ++b) {
            double d = dot_f64(xa, x_raw + sel[b] * n, n);
            xtx[(a + 1) * k + (b + 1)] = d;
            xtx[(b + 1) * k + (a + 1)] = d;
        }
    }
    if (invert_mat(xtx, inv, k) != 0) {
        for (size_t a = 0; a < k; ++a) xtx[a * k + a] += 1e-8;
        invert_mat(xtx, inv, k);
    }
    for (size_t a = 0; a < k; ++a) {
        double s = 0.0;
        for (size_t b = 0; b < k; ++b) s += inv[a * k + b] * xty[b];
        beta[a] = s;
    }
    for (size_t i = 0; i < n; ++i) resid_out[i] = y[i] - beta[0];
    for (size_t a = 0; a < k_sel; ++a) {
        axpy_f64(-beta[a + 1], x_raw + sel[a] * n, resid_out, n);
    }
    free(xtx); free(xty); free(inv); free(beta);
}

/* BCH heteroskedastic plugin rlasso reusing PrepX */
static size_t run_rlasso_c(
    PrepX *px,
    const double *x_raw,
    const double *y,
    size_t *active_out
) {
    size_t n = px->n, p = px->p;
    double inv_n = 1.0 / (double)n;
    double ym = 0.0;
    for (size_t i = 0; i < n; ++i) ym += y[i];
    ym *= inv_n;

    double *yw = (double *)malloc(n * sizeof(double));
    for (size_t i = 0; i < n; ++i) yw[i] = y[i] - ym;

    double *xty = (double *)malloc(p * sizeof(double));
    for (size_t j = 0; j < p; ++j) xty[j] = dot_f64(px->x_flat + j * n, yw, n) * inv_n;

    /* Top-5 pilot correlation screening */
    size_t k_pilot = p < 5 ? p : 5;
    size_t pilot_idx[5];
    unsigned char *used = (unsigned char *)calloc(p, 1);
    for (size_t m = 0; m < k_pilot; ++m) {
        size_t best = 0; double best_c = -1.0;
        for (size_t j = 0; j < p; ++j) {
            if (!used[j] && px->col_norm[j] > 1e-12) {
                double c = fabs(xty[j]) / px->col_norm[j];
                if (c > best_c) { best_c = c; best = j; }
            }
        }
        used[best] = 1;
        pilot_idx[m] = best;
    }
    free(used);

    double *e_cur = (double *)malloc(n * sizeof(double));
    ols_subset_residuals(px->x_flat, n, yw, pilot_idx, k_pilot, e_cur);

    double *loadings = (double *)malloc(p * sizeof(double));
    double *next_load = (double *)malloc(p * sizeof(double));
    for (size_t j = 0; j < p; ++j) {
        const double *xj = px->x_flat + j * n;
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) { double v = xj[i] * e_cur[i]; acc += v * v; }
        loadings[j] = fmax(sqrt(acc * inv_n), 1e-12);
    }

    double gamma = 0.1 / log((double)(n > 4 ? n : 4));
    if (gamma < 1e-4) gamma = 1e-4;
    if (gamma > 0.2) gamma = 0.2;
    size_t p_eff = 0;
    for (size_t j = 0; j < p; ++j) if (px->col_gram[j] * (double)n > 1e-13) p_eff++;
    if (p_eff == 0) p_eff = 1;
    double crit = norm_ppf_approx(1.0 - gamma / (2.0 * (double)p_eff));
    double lam_cd = (1.1 / sqrt((double)n)) * crit;

    double *beta = (double *)calloc(p, sizeof(double));
    size_t *prev_act = (size_t *)malloc(p * sizeof(size_t));
    size_t prev_cnt = (size_t)-1;
    size_t cur_cnt = 0;

    for (int iter = 0; iter < 15; ++iter) {
        solve_enet_cov_cd(px, xty, loadings, lam_cd, 1.0, 1e-10, beta);
        cur_cnt = 0;
        for (size_t j = 0; j < p; ++j) {
            if (beta[j] != 0.0) active_out[cur_cnt++] = j;
        }
        ols_subset_residuals(x_raw, n, y, active_out, cur_cnt, e_cur);
        double max_rel = 0.0;
        for (size_t j = 0; j < p; ++j) {
            const double *xj = px->x_flat + j * n;
            double acc = 0.0;
            for (size_t i = 0; i < n; ++i) { double v = xj[i] * e_cur[i]; acc += v * v; }
            next_load[j] = fmax(sqrt(acc * inv_n), 1e-12);
            double rel = fabs(next_load[j] - loadings[j]) / fmax(loadings[j], 1e-12);
            if (rel > max_rel) max_rel = rel;
        }
        int same = (cur_cnt == prev_cnt);
        if (same) {
            for (size_t u = 0; u < cur_cnt; ++u) {
                if (active_out[u] != prev_act[u]) { same = 0; break; }
            }
        }
        memcpy(loadings, next_load, p * sizeof(double));
        if (same && max_rel <= 1e-6) break;
        prev_cnt = cur_cnt;
        memcpy(prev_act, active_out, cur_cnt * sizeof(size_t));
    }

    free(yw); free(xty); free(e_cur); free(loadings); free(next_load); free(beta); free(prev_act);
    return cur_cnt;
}

/* Post-Double-Selection dsregress (Y ~ D + X_union) + HC1 SE */
static void run_dsregress_c(
    const double *x_raw,
    const double *y,
    const double *d,
    size_t n,
    size_t p,
    double *coef_out,
    double *se_out,
    size_t *sel_cnt_out
) {
    PrepX px;
    prepx_init(&px, x_raw, n, p, 1);
    size_t *act_y = (size_t *)malloc(p * sizeof(size_t));
    size_t *act_d = (size_t *)malloc(p * sizeof(size_t));
    size_t ny = run_rlasso_c(&px, x_raw, y, act_y);
    size_t nd = run_rlasso_c(&px, x_raw, d, act_d);

    unsigned char *mask = (unsigned char *)calloc(p, 1);
    for (size_t u = 0; u < ny; ++u) mask[act_y[u]] = 1;
    for (size_t u = 0; u < nd; ++u) mask[act_d[u]] = 1;
    size_t *uni = (size_t *)malloc(p * sizeof(size_t));
    size_t nu = 0;
    for (size_t j = 0; j < p; ++j) if (mask[j]) uni[nu++] = j;

    /* Final OLS: [1, d, X_union] + HC1 */
    size_t k = 2 + nu;
    const double **cols = (const double **)malloc(k * sizeof(double *));
    double *ones = (double *)malloc(n * sizeof(double));
    for (size_t i = 0; i < n; ++i) ones[i] = 1.0;
    cols[0] = ones;
    cols[1] = d;
    for (size_t u = 0; u < nu; ++u) cols[2 + u] = x_raw + uni[u] * n;

    double *xtx = (double *)calloc(k * k, sizeof(double));
    double *xty = (double *)calloc(k, sizeof(double));
    double *bread = (double *)calloc(k * k, sizeof(double));
    for (size_t a = 0; a < k; ++a) {
        xty[a] = dot_f64(cols[a], y, n);
        for (size_t b = 0; b <= a; ++b) {
            double v = dot_f64(cols[a], cols[b], n);
            xtx[a * k + b] = v;
            xtx[b * k + a] = v;
        }
    }
    if (invert_mat(xtx, bread, k) != 0) {
        for (size_t a = 0; a < k; ++a) xtx[a * k + a] += 1e-8;
        invert_mat(xtx, bread, k);
    }
    double *beta = (double *)calloc(k, sizeof(double));
    for (size_t a = 0; a < k; ++a) {
        double s = 0.0;
        for (size_t b = 0; b < k; ++b) s += bread[a * k + b] * xty[b];
        beta[a] = s;
    }
    double *resid = (double *)malloc(n * sizeof(double));
    memcpy(resid, y, n * sizeof(double));
    for (size_t a = 0; a < k; ++a) axpy_f64(-beta[a], cols[a], resid, n);

    double hc1 = (double)n / (double)(n > k ? n - k : 1);
    double *meat = (double *)calloc(k * k, sizeof(double));
    for (size_t i = 0; i < n; ++i) {
        double f = hc1 * resid[i] * resid[i];
        for (size_t a = 0; a < k; ++a) {
            double xa = f * cols[a][i];
            for (size_t b = 0; b <= a; ++b) meat[a * k + b] += xa * cols[b][i];
        }
    }
    for (size_t a = 0; a < k; ++a) {
        for (size_t b = 0; b < a; ++b) meat[b * k + a] = meat[a * k + b];
    }
    /* Compute only V[1, 1] = sum_{a,b} bread[1,a] * meat[a,b] * bread[1,b] */
    double var1 = 0.0;
    for (size_t a = 0; a < k; ++a) {
        double tmp = 0.0;
        for (size_t b = 0; b < k; ++b) tmp += meat[a * k + b] * bread[1 * k + b];
        var1 += bread[1 * k + a] * tmp;
    }
    *coef_out = beta[1];
    *se_out = sqrt(fmax(var1, 0.0));
    *sel_cnt_out = nu;

    free(cols); free(ones); free(xtx); free(xty); free(bread);
    free(beta); free(resid); free(meat);
    free(act_y); free(act_d); free(mask); free(uni);
    prepx_free(&px);
}

static int load_bin(const char *path, size_t *n_out, size_t *p_out, double **y_out, double **d_out, double **x_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint64_t n64 = 0, p64 = 0;
    if (fread(&n64, sizeof(uint64_t), 1, fp) != 1 || fread(&p64, sizeof(uint64_t), 1, fp) != 1) {
        fclose(fp); return -1;
    }
    size_t n = (size_t)n64, p = (size_t)p64;
    double *y = (double *)malloc(n * sizeof(double));
    double *d = (double *)malloc(n * sizeof(double));
    double *x = (double *)malloc(n * p * sizeof(double));
    if (fread(y, sizeof(double), n, fp) != n ||
        fread(d, sizeof(double), n, fp) != n ||
        fread(x, sizeof(double), n * p, fp) != n * p) {
        free(y); free(d); free(x); fclose(fp); return -1;
    }
    fclose(fp);
    *n_out = n; *p_out = p; *y_out = y; *d_out = d; *x_out = x;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <sipp_128.bin> <runs> [stress_198k.bin]\n", argv[0]);
        return 2;
    }
    const char *bin_path = argv[1];
    int runs = atoi(argv[2]);
    if (runs < 1) runs = 7;

    double wall_t0 = now_ms();
    size_t n = 0, p = 0;
    double *y = NULL, *d = NULL, *x = NULL;
    if (load_bin(bin_path, &n, &p, &y, &d, &x) != 0) {
        fprintf(stderr, "failed to load %s\n", bin_path);
        return 2;
    }

    double *y_10k = (double *)malloc(n * sizeof(double));
    for (size_t i = 0; i < n; ++i) y_10k[i] = y[i] / 10000.0;

    double *times = (double *)malloc((size_t)runs * sizeof(double));
    double *ones_load = (double *)malloc(p * sizeof(double));
    for (size_t j = 0; j < p; ++j) ones_load[j] = 1.0;

    /* 1. Lasso alpha=1.0 lambda=0.15 */
    double *lasso_coef = (double *)calloc(p, sizeof(double));
    double lasso_intercept = 0.0, lasso_kkt = 0.0;
    for (int r = -1; r < runs; ++r) {
        double t0 = now_ms();
        PrepX px;
        prepx_init(&px, x, n, p, 0);
        double inv_n = 1.0 / (double)n;
        double ym = 0.0; for (size_t i = 0; i < n; ++i) ym += y_10k[i]; ym *= inv_n;
        double *yc = (double *)malloc(n * sizeof(double));
        for (size_t i = 0; i < n; ++i) yc[i] = y_10k[i] - ym;
        double *xty = (double *)malloc(p * sizeof(double));
        for (size_t j = 0; j < p; ++j) xty[j] = dot_f64(px.x_flat + j * n, yc, n) * inv_n;
        memset(lasso_coef, 0, p * sizeof(double));
        lasso_kkt = solve_enet_cov_cd(&px, xty, ones_load, 0.15, 1.0, 1e-12, lasso_coef);
        lasso_intercept = ym;
        for (size_t j = 0; j < p; ++j) lasso_intercept -= px.x_means[j] * lasso_coef[j];
        free(yc); free(xty); prepx_free(&px);
        double dt = now_ms() - t0;
        if (r >= 0) times[r] = dt;
    }
    double lasso_med = median_val(times, runs);

    /* 2. ElasticNet alpha=0.5 lambda=0.20 */
    double *enet_coef = (double *)calloc(p, sizeof(double));
    double enet_intercept = 0.0, enet_kkt = 0.0;
    for (int r = -1; r < runs; ++r) {
        double t0 = now_ms();
        PrepX px;
        prepx_init(&px, x, n, p, 0);
        double inv_n = 1.0 / (double)n;
        double ym = 0.0; for (size_t i = 0; i < n; ++i) ym += y_10k[i]; ym *= inv_n;
        double *yc = (double *)malloc(n * sizeof(double));
        for (size_t i = 0; i < n; ++i) yc[i] = y_10k[i] - ym;
        double *xty = (double *)malloc(p * sizeof(double));
        for (size_t j = 0; j < p; ++j) xty[j] = dot_f64(px.x_flat + j * n, yc, n) * inv_n;
        memset(enet_coef, 0, p * sizeof(double));
        enet_kkt = solve_enet_cov_cd(&px, xty, ones_load, 0.20, 0.5, 1e-12, enet_coef);
        enet_intercept = ym;
        for (size_t j = 0; j < p; ++j) enet_intercept -= px.x_means[j] * enet_coef[j];
        free(yc); free(xty); prepx_free(&px);
        double dt = now_ms() - t0;
        if (r >= 0) times[r] = dt;
    }
    double enet_med = median_val(times, runs);

    /* 3. dsregress on SIPP 128 */
    double ds_coef = 0.0, ds_se = 0.0;
    size_t ds_sel = 0;
    for (int r = -1; r < runs; ++r) {
        double t0 = now_ms();
        run_dsregress_c(x, y, d, n, p, &ds_coef, &ds_se, &ds_sel);
        double dt = now_ms() - t0;
        if (r >= 0) times[r] = dt;
    }
    double ds_med = median_val(times, runs);

    /* 4. Optional stress workload */
    double big_lasso_med = 0.0, big_ds_med = 0.0, big_ds_coef = 0.0, big_ds_se = 0.0;
    size_t big_n = 0, big_p = 0, big_sel = 0;
    if (argc >= 4) {
        double *by = NULL, *bd = NULL, *bx = NULL;
        if (load_bin(argv[3], &big_n, &big_p, &by, &bd, &bx) == 0) {
            double *by10 = (double *)malloc(big_n * sizeof(double));
            for (size_t i = 0; i < big_n; ++i) by10[i] = by[i] / 10000.0;
            double *bcoef = (double *)calloc(big_p, sizeof(double));
            for (int r = -1; r < runs; ++r) {
                double t0 = now_ms();
                PrepX px;
                prepx_init(&px, bx, big_n, big_p, 0);
                double inv_n = 1.0 / (double)big_n;
                double ym = 0.0; for (size_t i = 0; i < big_n; ++i) ym += by10[i]; ym *= inv_n;
                double *yc = (double *)malloc(big_n * sizeof(double));
                for (size_t i = 0; i < big_n; ++i) yc[i] = by10[i] - ym;
                double *xty = (double *)malloc(big_p * sizeof(double));
                for (size_t j = 0; j < big_p; ++j) xty[j] = dot_f64(px.x_flat + j * big_n, yc, big_n) * inv_n;
                memset(bcoef, 0, big_p * sizeof(double));
                solve_enet_cov_cd(&px, xty, ones_load, 0.15, 1.0, 1e-12, bcoef);
                free(yc); free(xty); prepx_free(&px);
                double dt = now_ms() - t0;
                if (r >= 0) times[r] = dt;
            }
            big_lasso_med = median_val(times, runs);
            for (int r = -1; r < runs; ++r) {
                double t0 = now_ms();
                run_dsregress_c(bx, by, bd, big_n, big_p, &big_ds_coef, &big_ds_se, &big_sel);
                double dt = now_ms() - t0;
                if (r >= 0) times[r] = dt;
            }
            big_ds_med = median_val(times, runs);
            free(by); free(bd); free(bx); free(by10); free(bcoef);
        }
    }

    double wall_ms = now_ms() - wall_t0;
    printf("{\n");
    printf("  \"n_sipp\": %zu, \"p_sipp\": %zu, \"runs\": %d, \"wall_total_ms\": %.4f,\n", n, p, runs, wall_ms);
    printf("  \"lasso_median_ms\": %.4f, \"lasso_intercept\": %.15g, \"lasso_kkt\": %.6e,\n", lasso_med, lasso_intercept, lasso_kkt);
    printf("  \"enet_median_ms\": %.4f, \"enet_intercept\": %.15g, \"enet_kkt\": %.6e,\n", enet_med, enet_intercept, enet_kkt);
    printf("  \"dsregress_median_ms\": %.4f, \"dsregress_coef\": %.15g, \"dsregress_se\": %.15g, \"dsregress_selected_count\": %zu,\n", ds_med, ds_coef, ds_se, ds_sel);
    printf("  \"stress_n\": %zu, \"stress_lasso_median_ms\": %.4f, \"stress_dsregress_median_ms\": %.4f, \"stress_dsregress_coef\": %.15g, \"stress_dsregress_se\": %.15g,\n",
           big_n, big_lasso_med, big_ds_med, big_ds_coef, big_ds_se);
    printf("  \"lasso_coef\": [");
    for (size_t j = 0; j < p; ++j) printf("%s%.15g", j ? "," : "", lasso_coef[j]);
    printf("],\n  \"enet_coef\": [");
    for (size_t j = 0; j < p; ++j) printf("%s%.15g", j ? "," : "", enet_coef[j]);
    printf("]\n}\n");

    free(y); free(d); free(x); free(y_10k); free(times); free(ones_load);
    free(lasso_coef); free(enet_coef);
    return 0;
}
