#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { K = 8, BLOCK = 512 };
typedef struct { double value[K]; } Row;

static inline double score(double s, double n) {
    return 0.5 * (s * s / (16 + n) - log1p(n / 16));
}

static void scan(size_t n, size_t p, size_t b, const Row *restrict y,
                 const uint16_t *restrict bins, const size_t *restrict count,
                 Row *restrict hist, Row *restrict out) {
    Row total = {0};
    for (size_t j = 0; j < 4*p*b; ++j) hist[j] = (Row){0};
    for (size_t start = 0; start < n; start += BLOCK) {
        size_t end = start + BLOCK < n ? start + BLOCK : n;
        for (size_t i = start; i < end; ++i)
            for (int k = 0; k < K; ++k) total.value[k] += y[i].value[k];
        for (size_t j = 0; j < p; ++j) {
            for (size_t i = start; i < end; ++i) {
                Row *cell = hist + 4*(j*b + bins[j*n+i]) + (i&3);
                for (int k = 0; k < K; ++k) cell->value[k] += y[i].value[k];
            }
        }
    }
    size_t pos = 0;
    for (size_t j = 0; j < p; ++j) {
        Row left = {0};
        for (size_t h = 0; h < b-1; ++h) {
            const size_t l = count[j*b+h];
            for (int k = 0; k < K; ++k) {
                left.value[k] += hist[4*(j*b+h)].value[k] + hist[4*(j*b+h)+1].value[k] +
                                 hist[4*(j*b+h)+2].value[k] + hist[4*(j*b+h)+3].value[k];
                double s = left.value[k];
                out[pos].value[k] = l >= 5 && n-l >= 5 ?
                    score(s, l) + score(total.value[k]-s, n-l) : -INFINITY;
            }
            ++pos;
        }
    }
}

static long long now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1000000000LL*ts.tv_sec+ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    size_t n = strtoul(argv[1], NULL, 10), p = strtoul(argv[2], NULL, 10);
    size_t b = strtoul(argv[3], NULL, 10);
    if (!n || !p || b < 2 || b > 256 || n > SIZE_MAX/sizeof(Row) ||
        p > SIZE_MAX/n/sizeof(uint16_t) || p > SIZE_MAX/b/sizeof(Row)/4) return 1;
    Row *y = calloc(n, sizeof(Row)), *hist = calloc(4*p*b, sizeof(Row));
    Row *out = calloc(p*b, sizeof(Row));
    uint16_t *bins = calloc(p*n, sizeof(uint16_t));
    size_t *count = calloc(p*b, sizeof(size_t));
    if (!y || !hist || !out || !bins || !count || fread(y, sizeof(Row), n, stdin) != n) return 1;
    for (size_t j = 0; j < p; ++j) {
        for (size_t i = 0; i < n; ++i) {
            int v = getchar();
            if (v < 0 || (size_t)v >= b) return 1;
            bins[j*n+i] = v;
            ++count[j*b+v];
        }
        for (size_t h = 1; h < b; ++h) count[j*b+h] += count[j*b+h-1];
    }
    for (int run = 0; run < 10; ++run) {
        long long start = now();
        scan(n,p,b,y,bins,count,hist,out);
        __asm__ volatile("" : : "g"(out) : "memory");
        long long ns = now()-start;
        if (run) printf("%lld\n",ns);
    }
    for (size_t i = 0; i < p*(b-1); ++i)
        for (int k = 0; k < K; ++k) printf("%.17g\n",out[i].value[k]);
    free(y); free(hist); free(out); free(bins); free(count);
    return 0;
}
