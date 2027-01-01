// Timed double-precision substitutions on the same bands / sparse factors.
// Benchmark data is generated locally by check.py, little endian.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WIDTH = 32 };
typedef struct {
    uint32_t *p, *i;
    double *v;
} Csc;

static void *read_array(FILE *f, size_t n, size_t size) {
    void *a = calloc(n,size);
    if (!a || fread(a,size,n,f)!=n) exit(2);
    return a;
}
static uint32_t index_from(FILE *f) {
    uint32_t n;
    if (fread(&n,sizeof n,1,f)!=1) exit(2);
    return n;
}
static Csc triangle(FILE *f, size_t n) {
    size_t nz = index_from(f);
    Csc a;
    a.p = read_array(f,n+1,sizeof(uint32_t));
    a.i = read_array(f,nz,sizeof(uint32_t));
    a.v = read_array(f,nz,sizeof(double));
    return a;
}
static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (uint64_t)ts.tv_sec*1000000000 + ts.tv_nsec;
}

static void chains(size_t n, size_t s, const double *restrict l,
                   const double *restrict d, const double *restrict b, double *restrict x) {
    memcpy(x,b,s*sizeof(double));
    for (size_t i=s; i<n; ++i) x[i]=fma(l[i-s],x[i-s],b[i]);
    for (size_t i=n-s; i<n; ++i) x[i]*=d[i];
    for (size_t i=n-s; i-->0;) x[i]=fma(l[i],x[i+s],x[i]*d[i]);
}

static void numeric(size_t n, size_t s, const double *restrict e, const double *restrict d,
                    const double *restrict b, double *restrict x, double *restrict inv) {
    for (size_t i=0; i<s; ++i) {
        inv[i]=1./d[i];
        x[i]=b[i]*inv[i];
    }
    for (size_t i=s; i<n; ++i) {
        double v=e[i-s];
        inv[i]=1./fma(-v*inv[i-s],v,d[i]);
        x[i]=fma(-v,x[i-s],b[i])*inv[i];
    }
    for (size_t i=0; i<n; ++i) if (!isfinite(inv[i]) || inv[i]<=0.) exit(3);
    for (size_t i=n-s; i-->0;) x[i]=fma(-e[i]*inv[i],x[i+s],x[i]);
}

static inline void scatter(Csc a, size_t j, double *x) {
    const double *restrict pivot=x+j*WIDTH;
    for (size_t k=a.p[j]; k<a.p[j+1]; ++k) {
        double *restrict dest=x+(size_t)a.i[k]*WIDTH;
        for (size_t r=0; r<WIDTH; ++r)
            dest[r]=fma(-a.v[k],pivot[r],dest[r]);
    }
}

typedef struct {
    size_t start, end;
    Csc l, u;
    const double *d, *b;
    double *x;
} Job;

static void *network(void *data) {
    Job job=*(Job *)data;
    double *x=job.x;
    size_t offset=job.start*WIDTH;
    memcpy(x+offset,job.b+offset,(job.end-job.start)*WIDTH*sizeof(double));
    for (size_t j=job.start; j<job.end; ++j) scatter(job.l,j,x);
    for (size_t j=job.end; j-->job.start;) {
        double inv=1./job.d[j];
        for (size_t r=0; r<WIDTH; ++r) x[j*WIDTH+r]*=inv;
        scatter(job.u,j,x);
    }
    for (size_t i=offset;i<job.end*WIDTH;++i) if (!isfinite(x[i])) exit(3);
    return NULL;
}

int main(int argc,char **argv) {
    if (argc!=6) return 1;
    int refit=!strcmp(argv[1],"numeric");
    int band=refit || !strcmp(argv[1],"chains"), runs=atoi(argv[3]), batch=atoi(argv[4]);
    FILE *input=fopen(argv[2],"rb");
    if (!input || runs<1 || batch<1) return 1;
    size_t n=index_from(input), s=0, count=band?n:n*WIDTH;
    Csc l={0},u={0};
    double *e=NULL;
    if (band) {
        s=index_from(input);
        if (!s || s>n) return 1;
        e=read_array(input,n-s,sizeof(double));
    } else {
        l=triangle(input,n);
        u=triangle(input,n);
    }
    double *d=read_array(input,n,sizeof(double));
    double *b=read_array(input,count,sizeof(double));
    double *x=calloc(count,sizeof(double));
    if (!x) return 2;
    fclose(input);
    double *inv=refit?calloc(n,sizeof(double)):NULL;
    if (refit && !inv) return 2;
    if (band && !refit) {
        for (size_t i=0; i<n; ++i) {
            if (i>=s) {
                double v=-e[i-s]*d[i-s];
                d[i]=fma(v,e[i-s],d[i]);
                e[i-s]=v;
            }
            if (!(d[i]>0)) return 3;
            d[i]=1./d[i];
        }
    }
    int parallel=!strcmp(argv[1],"parallel");
    Job jobs[4];
    if (!band) {
        size_t step=parallel?((n/49+3)/4)*49:n;
        if (parallel && (n%49 || 3*step>=n)) return 2;
        for (size_t j=0; j<n; ++j) {
            for (size_t k=l.p[j]; k<l.p[j+1]; ++k) if (l.i[k]/step!=j/step) return 2;
            for (size_t k=u.p[j]; k<u.p[j+1]; ++k) if (u.i[k]/step!=j/step) return 2;
        }
        for (size_t k=0;k<(parallel?4u:1u);++k)
            jobs[k]=(Job){k*step,(k+1)*step<n?(k+1)*step:n,l,u,d,b,x};
    }
    for (int run=-2; run<runs; ++run) {
        uint64_t start=now();
        for (int rep=0; rep<batch; ++rep) {
            if (refit) numeric(n,s,e,d,b,x,inv);
            else if (band) chains(n,s,e,d,b,x);
            else if (parallel) {
                pthread_t threads[3];
                for (int t=0;t<3;++t)
                    if (pthread_create(&threads[t],NULL,network,&jobs[t+1])) return 5;
                network(&jobs[0]);
                for (int t=0;t<3;++t) if (pthread_join(threads[t],NULL)) return 5;
            } else network(&jobs[0]);
            if (band) for (size_t i=0;i<count;++i) if (!isfinite(x[i])) return 3;
            __asm__ volatile("" : : "r"(x) : "memory");
        }
        uint64_t ns=now()-start;
        if (run>=0) printf("%.17g\n",(double)ns/(batch*1e6));
    }
    FILE *out=fopen(argv[5],"wb");
    if (!out || fwrite(x,sizeof(double),count,out)!=count) return 4;
    free(l.p); free(l.i); free(l.v); free(u.p); free(u.i); free(u.v);
    free(inv); free(d); free(b); free(x); free(e);
    return fclose(out)!=0;
}
