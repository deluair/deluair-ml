#define _POSIX_C_SOURCE 200809L
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    const double *mean, *inv, *cap;
    double lo, hi, *x, *dual;
    size_t width;
} Allocation;

typedef struct {
    Allocation *rows;
    size_t count;
    double budget;
} Block;

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static inline double clip(double v, double u) {
    return v < 0 ? 0 : v > u ? u : v;
}

static double solve(const Allocation *p, double budget) {
    double l = p->lo, h = p->hi, t = l * .5 + h * .5;
    for (int k = 0; k <= 2100; ++k) {
        double sums[4] = {0}, slopes[4] = {0};
        size_t i = 0;
        for (; i + 4 <= p->width; i += 4) {
            for (size_t j = 0; j < 4; ++j) {
                double w = p->inv[i+j], c = p->cap[i+j], v = (p->mean[i+j] - t) * w;
                sums[j] += clip(v, c);
                slopes[j] += ((v > 0) & (v < c)) ? w : 0;
            }
        }
        for (; i < p->width; ++i) {
            double w = p->inv[i], c = p->cap[i], v = (p->mean[i] - t) * w;
            sums[i%4] += clip(v, c);
            slopes[i%4] += ((v > 0) & (v < c)) ? w : 0;
        }
        double r = sums[0]+sums[1]+sums[2]+sums[3]-budget;
        if (fabs(r) <= 16 * DBL_EPSILON * budget) break;
        if (r > 0) l = t; else h = t;
        double slope = slopes[0]+slopes[1]+slopes[2]+slopes[3];
        double next = t + r / slope;
        if (k < 12 && slope > 0 && next > l && next < h) {
            t = next;
        } else {
            double mid = l * .5 + h * .5;
            if (mid == l || mid == h) break;
            t = mid;
        }
    }
    double total = 0;
    for (size_t i = 0; i < p->width; ++i) {
        p->x[i] = clip((p->mean[i] - t) * p->inv[i], p->cap[i]);
        total += p->x[i];
    }
    return fabs(total-budget) <= 1e-10*budget ? t : NAN;
}

static void *run(void *arg) {
    Block *b = arg;
    for (size_t i = 0; i < b->count; ++i)
        *b->rows[i].dual = solve(b->rows+i, b->budget);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    size_t n = strtoul(argv[1], NULL, 10), d = strtoul(argv[2], NULL, 10);
    size_t jobs = strtoul(argv[3], NULL, 10);
    if (!n || !d || !jobs || jobs > n || d > SIZE_MAX/sizeof(double)/n) return 1;
    double *m = calloc(n*d, sizeof(double)), *x = calloc(n*d, sizeof(double));
    double *w = calloc(d, sizeof(double)), *c = calloc(d, sizeof(double));
    double *t = calloc(n, sizeof(double));
    Allocation *p = calloc(n, sizeof(*p));
    Block *blocks = calloc(jobs, sizeof(*blocks));
    pthread_t *threads = calloc(jobs, sizeof(*threads));
    if (!m || !x || !t || !w || !c || !p || !blocks || !threads ||
        fread(m, sizeof(double), n*d, stdin) != n*d) return 1;
    for (size_t j = 0; j < d; ++j) { w[j] = 1; c[j] = .04; }
    for (size_t i = 0; i < n; ++i) {
        double l = INFINITY, h = -INFINITY;
        for (size_t j = 0; j < d; ++j) {
            l = fmin(l, m[i*d+j]-c[j]/w[j]);
            h = fmax(h, m[i*d+j]);
        }
        p[i] = (Allocation){m+i*d, w, c, l, h, x+i*d, t+i, d};
    }
    size_t block = (n+jobs-1)/jobs;
    jobs = (n+block-1)/block;
    for (size_t i = 0; i < jobs; ++i)
        blocks[i] = (Block){p+i*block, n-i*block < block ? n-i*block : block, 1};
    for (int r = 0; r < 11; ++r) {
        uint64_t start = now();
        for (size_t i = 1; i < jobs; ++i)
            if (pthread_create(threads+i, NULL, run, blocks+i)) return 1;
        run(blocks);
        for (size_t i = 1; i < jobs; ++i)
            if (pthread_join(threads[i], NULL)) return 1;
        uint64_t elapsed = now() - start;
        if (r >= 2 && (fwrite(&elapsed, sizeof(elapsed), 1, stdout) != 1 ||
            fwrite(t, sizeof(double), n, stdout) != n ||
            fwrite(x, sizeof(double), n*d, stdout) != n*d)) return 1;
    }
    free(m); free(x); free(t); free(w); free(c); free(p); free(blocks); free(threads);
    return 0;
}
