#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { LANES = 16 };
typedef double Tile[LANES];
typedef struct {
    size_t start, end, n, steps;
    double cap;
    Tile *cost, *state, *dual;
} Job;

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void *project(void *arg) {
    const Job job = *(Job *)arg;
    const double cap = job.cap, inv = 1.0 / job.n;
    for (size_t base = job.start; base < job.end; base += job.n) {
        const Tile *restrict cost = job.cost + base;
        Tile *restrict w = job.state + base;
        Tile *restrict y = job.dual + base;
        Tile mean = {0};
        for (size_t k = 0; k < job.steps; ++k) {
            Tile sum = {0};
            for (size_t i = 0; i < job.n; ++i) {
                for (size_t j = 0; j < LANES; ++j) {
                    double p, d;
                    if (k == 0) {
                        p = w[i][j];
                        d = y[i][j];
                    } else {
                        double v = w[i][j] - mean[j];
                        p = fmin(fmax(v, -cap), cap);
                        d = v - p;
                    }
                    double b = (p - d + cost[i][j]) * (1.0 / 3.0);
                    sum[j] += b;
                    w[i][j] = b + d;
                }
            }
            for (size_t j = 0; j < LANES; ++j) mean[j] = sum[j] * inv;
        }
        for (size_t i = 0; i < job.n; ++i) {
            for (size_t j = 0; j < LANES; ++j) {
                double v = w[i][j] - mean[j];
                w[i][j] = fmin(fmax(v, -cap), cap);
                y[i][j] = v - w[i][j];
            }
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 9) return 1;
    double cap = atof(argv[3]);
    size_t steps = strtoul(argv[4], NULL, 10), threads = strtoul(argv[5], NULL, 10);
    size_t runs = strtoul(argv[6], NULL, 10), dates = strtoul(argv[7], NULL, 10);
    size_t n = strtoul(argv[8], NULL, 10);
    if (!(cap > 0) || !steps || !threads || !runs || !dates || !n ||
        dates > SIZE_MAX / 2 || n > SIZE_MAX / (dates + LANES) / (2*sizeof(double))) return 1;
    size_t tiles = (dates + LANES - 1) / LANES;
    if (threads > tiles) threads = tiles;
    size_t block = (tiles + threads - 1) / threads * n;
    size_t count = n * tiles;
    Tile *cost = calloc(count, sizeof(Tile)), *w = calloc(count, sizeof(Tile));
    Tile *y = calloc(count, sizeof(Tile));
    Job *jobs = calloc(threads, sizeof(Job));
    pthread_t *workers = calloc(threads, sizeof(pthread_t));
    double *data = calloc(2*n*dates, sizeof(double));
    FILE *f = fopen(argv[1], "rb");
    if (!f || !data || !cost || !w || !y || !jobs || !workers ||
        fread(data, sizeof(double), dates*n, f) != dates*n || fclose(f)) return 1;
    for (size_t t = 0; t < dates; ++t)
        for (size_t i = 0; i < n; ++i)
            cost[t/LANES*n+i][t%LANES] = 2.0*data[t*n+i];
    for (size_t run = 0; run < runs+2; ++run) {
        memset(w, 0, count*sizeof(Tile));
        memset(y, 0, count*sizeof(Tile));
        uint64_t start = now();
        size_t spawned = 0;
        for (size_t pos = 0; pos < count; pos += block) {
            size_t end = pos+block < count ? pos+block : count;
            jobs[spawned] = (Job){pos,end,n,steps,cap,cost,w,y};
            if (pthread_create(&workers[spawned], NULL, project, &jobs[spawned])) return 1;
            ++spawned;
        }
        for (size_t j = 0; j < spawned; ++j)
            if (pthread_join(workers[j], NULL)) return 1;
        uint64_t duration = now() - start;
        if (run < 2) continue;
        for (size_t t = 0; t < dates; ++t)
            for (size_t i = 0; i < n; ++i) {
                data[t*n+i] = w[t/LANES*n+i][t%LANES];
                data[dates*n+t*n+i] = y[t/LANES*n+i][t%LANES];
            }
        uint64_t hash = UINT64_C(14695981039346656037);
        for (size_t i = 0; i < 2*n*dates; ++i) {
            uint64_t bits;
            memcpy(&bits, data+i, sizeof bits);
            hash = (hash ^ bits) * UINT64_C(1099511628211);
        }
        printf("%" PRIu64 " %016" PRIx64 "\n", duration, hash);
    }
    f = fopen(argv[2], "wb");
    if (!f || fwrite(data,sizeof(double),2*n*dates,f) != 2*n*dates || fclose(f)) return 1;
    free(data);
    free(jobs);
    free(workers);
    free(cost);
    free(y);
    free(w);
    return 0;
}
