#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 8
static void kernel(const double *src, double *b) {
    double a[N][N];
    memcpy(a, src, sizeof a);
    for (int j=0; j<N; ++j) {
        double d = a[j][j];
        if (!isfinite(d) || (j==N-1 ? d>=0 : d<=0)) abort();
        double inverse = 1/d;
        if (j == N-1) {b[j]=inverse; break;}
        for (int i=N-1; i>j; --i) {
            double l = a[i][j]*inverse;
            for (int k=j+1; k<=i; ++k) a[i][k] -= l*a[k][j];
            a[i][j]=l;
        }
    }
    for (int j=N-2; j>=0; --j) {
        b[j]=0;
        for (int i=j+1; i<N; ++i) b[j] -= a[i][j]*b[i];
    }
    for (int j=0; j<N; ++j) if (!isfinite(b[j])) abort();
}

static void project(const double *y, double *x, size_t n) {
    double means[30];
    size_t sizes[30], pools = 0;
    if (!n || n > 30) abort();
    for (size_t i = 0; i < n; ++i) {
        double mean = y[i];
        if (!isfinite(mean)) abort();
        size_t count = 1;
        while (pools && means[pools-1] > mean) {
            --pools;
            double old = means[pools];
            size_t size = sizes[pools];
            double w = (double)count / (count+size);
            mean = signbit(old) == signbit(mean) ? old+(mean-old)*w : old*(1-w)+mean*w;
            count += size;
        }
        means[pools] = mean;
        sizes[pools++] = count;
    }
    size_t pos = 0;
    for (size_t i = 0; i < pools; ++i)
        for (size_t j = 0; j < sizes[i]; ++j) x[pos++] = means[i];
}

static void *load(const char *path, size_t *count) {
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END)) abort();
    long bytes = ftell(f);
    if (bytes <= 0 || bytes % 8) abort();
    rewind(f);
    void *data = malloc(bytes);
    if (!data || fread(data, 1, bytes, f) != (size_t)bytes) abort();
    fclose(f);
    *count = bytes / 8;
    return data;
}

static void measure(int curves) {
    size_t size, dates = 0;
    const double *src = load(curves ? "target/curves.bin" : "target/kkt.bin", &size);
    const size_t *offsets = curves ? load("target/offsets.bin", &dates) : NULL;
    size_t count = curves ? size : size/N;
    double *out = malloc(count*sizeof(double));
    if (!out || (curves && offsets[dates-1]!=size) || (!curves && size%(N*N))) abort();
    for (int run = 0; run < 10; ++run) {
        struct timespec s,e;
        clock_gettime(CLOCK_MONOTONIC, &s);
        if (curves) {
            for (size_t i = 1; i < dates; ++i) {
                size_t start = offsets[i-1];
                project(src+start, out+start, offsets[i]-start);
            }
        } else {
            for (size_t i = 0; i < count; i+=N) kernel(src+i*N, out+i);
        }
        __asm__ volatile("" ::: "memory");
        clock_gettime(CLOCK_MONOTONIC, &e);
        printf("%s %.17g\n", curves ? "curves" : "kkt",
               (e.tv_sec-s.tv_sec)*1e3+(e.tv_nsec-s.tv_nsec)*1e-6);
    }
    FILE *f = fopen(curves ? "target/clang-curves.bin" : "target/clang-kkt.bin","wb");
    if (!f || fwrite(out,sizeof(double),count,f)!=count || fclose(f)) abort();
    free(out);
    free((void *)src);
    free((void *)offsets);
}

int main(void) {
    _Static_assert(sizeof(size_t)==8 && sizeof(double)==8,"64-bit benchmark");
    measure(1);
    measure(0);
}
