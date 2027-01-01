#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    size_t n;
    double *g, *diag, *x;
} Window;

static double sum8(const double *a) {
    double sum = 0;
    for (int k = 0; k < 8; ++k) sum += a[k];
    return sum;
}

// The same eight partial sums and scalar tail as CgWorkspace::step.
static int step(size_t n, const double *restrict g, const double *restrict diag,
                double *restrict x, double *restrict r, double *restrict d,
                double *restrict hd) {
    size_t whole = n / 8 * 8;
    double rr = 0;
    for (size_t i = 0; i < n; ++i) {
        x[i] = 0;
        r[i] = g[i];
        d[i] = -g[i];
        rr += g[i] * g[i];
    }
    if (!isfinite(rr)) return 0;
    if (sqrt(rr) <= 1e-12) return 1;
    for (size_t iter = 0; iter < n; ++iter) {
        hd[0] = diag[0]*d[0] - d[1];
        for (size_t i = 1; i < n-1; ++i) hd[i] = diag[i]*d[i] - d[i-1] - d[i+1];
        hd[n-1] = diag[n-1]*d[n-1] - d[n-2];
        double c[8] = {0}, p[8] = {0}, q[8] = {0}, s[8] = {0};
        for (size_t i = 0; i < whole; i += 8) {
            for (int k = 0; k < 8; ++k) {
                c[k] += d[i+k]*hd[i+k];
                p[k] += d[i+k]*d[i+k];
                q[k] += x[i+k]*d[i+k];
                s[k] += x[i+k]*x[i+k];
            }
        }
        for (size_t i = whole; i < n; ++i) {
            c[0] += d[i]*hd[i];
            p[0] += d[i]*d[i];
            q[0] += x[i]*d[i];
            s[0] += x[i]*x[i];
        }
        double curvature = sum8(c), dd = sum8(p), sd = sum8(q), ss = sum8(s);
        if (!isfinite(curvature) || !isfinite(dd) || !isfinite(sd) || !isfinite(ss) || dd == 0)
            return 0;
        double gap = fmax(10000 - ss, 0), alpha = rr/curvature;
        if (curvature <= 0 || alpha*(2*sd + alpha*dd) >= gap) {
            double root = hypot(sd, sqrt(dd)*sqrt(gap));
            double tau = curvature < 0 && -(curvature/dd)*sd > rr ? -(root+sd)/dd
                       : sd > 0 ? gap/(root + sd) : (root - sd)/dd;
            for (size_t i = 0; i < n; ++i) x[i] += tau*d[i];
            return 0;
        }
        double squares[8] = {0};
        for (size_t i = 0; i < whole; i += 8) {
            for (int k = 0; k < 8; ++k) {
                x[i+k] += alpha*d[i+k];
                r[i+k] += alpha*hd[i+k];
                squares[k] += r[i+k]*r[i+k];
            }
        }
        for (size_t i = whole; i < n; ++i) {
            x[i] += alpha*d[i];
            r[i] += alpha*hd[i];
            squares[0] += r[i]*r[i];
        }
        double next = sum8(squares);
        if (!isfinite(next)) return 0;
        if (sqrt(next) <= 1e-12) return 1;
        double beta = next/rr;
        for (size_t i = 0; i < n; ++i) d[i] = beta*d[i] - r[i];
        rr = next;
    }
    return 0;
}

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec + t.tv_nsec*1e-9;
}

static size_t count(void) {
    uint64_t n;
    if (fread(&n, sizeof n, 1, stdin) != 1 || !n || n > SIZE_MAX / sizeof(Window)) abort();
    return (size_t)n;
}

int main(void) {
    size_t total = count(), max_n = 0;
    Window *ws = calloc(total, sizeof *ws);
    if (!ws) abort();
    for (size_t i = 0; i < total; ++i) {
        size_t n = count();
        if (n < 2) abort();
        if (n > max_n) max_n = n;
        Window *w = ws+i;
        w->n = n;
        w->g = malloc(n*sizeof(double));
        w->diag = malloc(n*sizeof(double));
        w->x = malloc(n*sizeof(double));
        if (!w->g || !w->diag || !w->x || fread(w->g, sizeof(double), n, stdin) != n ||
            fread(w->diag, sizeof(double), n, stdin) != n) abort();
    }
    double *r = malloc(max_n*sizeof(double)), *d = malloc(max_n*sizeof(double));
    double *hd = malloc(max_n*sizeof(double));
    if (!r || !d || !hd) abort();
    for (int run = 0; run < 11; ++run) {
        double start = now();
        for (size_t i = 0; i < total; ++i) {
            Window w = ws[i];
            if (!step(w.n, w.g, w.diag, w.x, r, d, hd)) abort();
        }
        __asm__ volatile("" ::: "memory");
        double ms = (now()-start)*1000;
        if (run >= 2) fwrite(&ms, sizeof ms, 1, stdout);
    }
    for (size_t i = 0; i < total; ++i) {
        fwrite(ws[i].x, sizeof(double), ws[i].n, stdout);
        free(ws[i].x);
        free(ws[i].g);
        free(ws[i].diag);
    }
    free(ws);
    free(r);
    free(d);
    free(hd);
}
