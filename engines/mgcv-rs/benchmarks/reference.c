#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

__attribute__((noinline))
static void accumulate(size_t n, size_t p, const double *restrict x,
                       const double *restrict w, const double *restrict score,
                       const uint64_t *restrict offset, double *restrict sums,
                       double *restrict h, double *restrict g) {
    for (size_t i = 0; i < n; ++i, x += 4) {
        double *a = sums + 14 * offset[i];
        for (size_t j = 0; j < 4; ++j)
            a[j] = fma(x[j], score[i], a[j]);
        const double l[] = {x[0],x[1],x[1],x[2],x[2],x[2],x[3],x[3],x[3],x[3]};
        const double r[] = {x[0],x[0],x[1],x[0],x[1],x[2],x[0],x[1],x[2],x[3]};
        for (size_t j = 0; j < 10; ++j)
            a[4+j] = fma(w[i] * l[j], r[j], a[4+j]);
    }
    for (size_t i = 0; i < p-3; ++i) {
        const double *a = sums + 14*i;
        size_t idx = 4;
        for (size_t j = 0; j < 4; ++j) {
            g[i+j] += a[j];
            for (size_t k = 0; k <= j; ++k)
                h[(i+j)*p+i+k] += a[idx++];
        }
    }
}

static uint64_t nanos(void) {
    struct timespec t;
#ifdef __APPLE__
    clock_gettime(CLOCK_UPTIME_RAW, &t);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);
#endif
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 7) return 1;
    size_t n = strtoul(argv[1], NULL, 10), p = strtoul(argv[2], NULL, 10);
    size_t runs = strtoul(argv[3], NULL, 10);
    size_t block = strtoul(argv[6], NULL, 10);
    if (!block || p < 4 || p > 1024 || !n || n > SIZE_MAX / 48) return 1;
    size_t in = n * 6, out = p * (p + 1), scratch = 14*(p-3);
    FILE *f = fopen(argv[4], "rb");
    double *x = malloc(in * sizeof(double)), *h = malloc(out * sizeof(double));
    double *sums = malloc(scratch * sizeof(double));
    uint64_t *offset = malloc(n * sizeof(uint64_t));
    if (!f || !x || !h || !sums || !offset ||
        fread(x, sizeof(double), in, f) != in ||
        fread(offset, sizeof(uint64_t), n, f) != n) return 1;
    fclose(f);
    for (size_t i = 0; i < n; ++i) if (offset[i] >= p-3) return 1;
    for (size_t r = 0; r < runs + 2; ++r) {
        memset(h, 0, out * sizeof(double));
        uint64_t start = nanos();
        for (size_t i = 0; i < n; i += block) {
            memset(sums, 0, scratch * sizeof(double));
            accumulate(n-i < block ? n-i : block, p, x+4*i, x+4*n+i, x+5*n+i,
                       offset+i, sums, h, h+p*p);
        }
        uint64_t elapsed = nanos() - start;
        if (r >= 2) printf("%llu\n", (unsigned long long)elapsed);
    }
    f = fopen(argv[5], "wb");
    if (!f || fwrite(h, sizeof(double), out, f) != out) return 1;
    free(offset);
    free(sums);
    free(x);
    free(h);
    return fclose(f);
}
