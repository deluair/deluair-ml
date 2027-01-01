#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WINDOW = 252, SERIES = 49 };

static int search(const double *s, int lo, int hi, double x) {
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (s[mid] < x) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

struct task {
    const double *returns;
    double *out;
    int dates, begin, end;
};

static void *kernel(void *arg) {
    struct task *job = arg;
    double sorted[WINDOW], fifo[WINDOW];
    for (int path = job->begin; path < job->end; ++path) {
        const double *y = job->returns + path * job->dates;
        double *out = job->out + 2 * path * (job->dates - WINDOW);
        for (int i = 0; i < WINDOW; ++i) {
            fifo[i] = fabs(y[i]);
            int j = search(sorted, 0, i, fifo[i]);
            memmove(sorted+j+1, sorted+j, (i-j)*sizeof(double));
            sorted[j] = fifo[i];
        }
        int head = 0;
        double level = 0.125;
        for (int j = WINDOW; j < job->dates; ++j) {
            int rank = WINDOW - (int)floor((WINDOW+1)*level);
            double q = level <= 0 ? INFINITY : level >= 1 ? -INFINITY :
                       rank == WINDOW ? INFINITY : sorted[rank];
            *out++ = -q;
            *out++ = q;
            level += (0.125 - (y[j] < -q || y[j] > q)) / 256.;
            double old = fifo[head], x = fabs(y[j]);
            fifo[head] = x;
            if (++head == WINDOW) head = 0;
            if (old == x) continue;
            int a = search(sorted, 0, WINDOW, old);
            if (x > old) {
                int b = search(sorted, a+1, WINDOW, x) - 1;
                memmove(sorted+a, sorted+a+1, (b-a)*sizeof(double));
                sorted[b] = x;
            } else {
                int b = search(sorted, 0, a, x);
                memmove(sorted+b+1, sorted+b, (a-b)*sizeof(double));
                sorted[b] = x;
            }
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    int dates = atoi(argv[1]), workers = atoi(argv[2]);
    if (dates <= WINDOW || dates > 1000000 || workers < 1 || workers > SERIES) return 1;
    size_t size = 2 * SERIES * (dates - WINDOW);
    double *y = malloc(sizeof(double) * SERIES * dates);
    double *out = malloc(sizeof(double) * size);
    if (!y || !out || fread(y, sizeof(double), SERIES*dates, stdin) != (size_t)SERIES*dates)
        return 1;
    pthread_t threads[SERIES];
    struct task jobs[SERIES];
    int block = (SERIES + workers - 1)/workers;
    for (int r = 0; r < 11; ++r) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        int n = 0;
        for (int i = 0; i < SERIES; i += block) {
            jobs[n] = (struct task){y, out, dates, i, i+block > SERIES ? SERIES : i+block};
            if (workers == 1) kernel(&jobs[n]);
            else if (pthread_create(&threads[n], NULL, kernel, &jobs[n])) return 1;
            n++;
        }
        if (workers > 1)
            for (int i = 0; i < n; ++i) if (pthread_join(threads[i], NULL)) return 1;
        __asm__ volatile("" : : "r"(out) : "memory");
        clock_gettime(CLOCK_MONOTONIC, &b);
        if (r >= 2) fprintf(stderr, "%lld\n",
            (long long)(b.tv_sec-a.tv_sec)*1000000000 + b.tv_nsec-a.tv_nsec);
    }
    int failed = fwrite(out, sizeof(double), size, stdout) != size;
    free(y);
    free(out);
    return failed;
}
