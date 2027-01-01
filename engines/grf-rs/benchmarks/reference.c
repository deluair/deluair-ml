#include <stdint.h>
#include <stddef.h>
#include <time.h>

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

uint64_t solve(const double *restrict x, const double *restrict y,
               const double *restrict meta, size_t count, double *restrict out) {
    uint64_t start = now();
    for (size_t j = 0; j < count; ++j) {
        size_t n = (size_t)meta[2*j], left = 0;
        double mean = meta[2*j+1], sum = 0, best = 0;
        if (n >= 20 && x[0] != x[n-1]) {
            for (size_t k = 1; k <= n-10; ++k) {
                sum += y[k-1];
                if (k >= 10 && x[k-1] < x[k]) {
                    double diff = sum - k * mean;
                    double score = diff*diff / ((double)k * (n-k));
                    if (score > best) {best = score; left = k;}
                }
            }
        }
        out[2*j] = left;
        out[2*j+1] = best * n;
        x += n;
        y += n;
    }
    return now() - start;
}

// High-resolution monotonic wall clock for R's in-process timer.
void clock_seconds(double *out) { *out = (double)now() / 1e9; }
