// Same binary input, 8 independent accumulators, centered residual decomposition
// and per-group score as GaussianLine. I/O and allocation precede timing.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { double n, mx, my, xx, slope, rss; } Line;

static double sum8(const double *a) {
    double s = 0;
    for (int i=0; i<8; i++) s += a[i];
    return s;
}

static Line fit(size_t n, const double *x, const double *y) {
    double sx[8]={0}, sy[8]={0}, xx[8]={0}, xy[8]={0}, rss[8]={0};
    size_t m=n/8*8;
    for (size_t i=0; i<m; i+=8)
        for (int j=0; j<8; j++) { sx[j]+=x[i+j]; sy[j]+=y[i+j]; }
    for (size_t i=m; i<n; i++) { sx[i-m]+=x[i]; sy[i-m]+=y[i]; }
    double mx=sum8(sx)/n, my=sum8(sy)/n;
    for (size_t i=0; i<m; i+=8)
        for (int j=0; j<8; j++) {
            double dx=x[i+j]-mx;
            xx[j]+=dx*dx;
            xy[j]+=dx*(y[i+j]-my);
        }
    for (size_t i=m; i<n; i++) {
        double dx=x[i]-mx;
        xx[i-m]+=dx*dx;
        xy[i-m]+=dx*(y[i]-my);
    }
    double ss=sum8(xx), slope=ss>0 ? sum8(xy)/ss : 0;
    for (size_t i=0; i<m; i+=8)
        for (int j=0; j<8; j++) {
            double r=(y[i+j]-my)-slope*(x[i+j]-mx);
            rss[j]+=r*r;
        }
    for (size_t i=m; i<n; i++) {
        double r=(y[i]-my)-slope*(x[i]-mx);
        rss[i-m]+=r*r;
    }
    double residual=sum8(rss);
    if (!isfinite(residual) || !isfinite(ss)) abort();
    return (Line){n,mx,my,ss,slope,residual};
}

static void score(Line l, const double *p, double inv, double constant, double *out) {
    double r=(l.my-p[0])-p[1]*l.mx, delta=l.slope-p[1];
    double dr=l.n*r, db=l.xx*delta, dev=(l.rss+db*delta+dr*r)*inv;
    out[0]=-l.n*constant-0.5*dev;
    out[1]=dr*inv;
    out[2]=(db+l.mx*dr)*inv;
    out[3]=dev-l.n;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec+t.tv_nsec*1e-9;
}

int main(int argc, char **argv) {
    if (argc!=6) return 1;
    size_t n=atol(argv[1]), g=atol(argv[2]), len=(2*n+3)*g;
    int runs=atoi(argv[3]), reps=atoi(argv[4]), cached=atoi(argv[5]);
    double *x=malloc(len*sizeof(double)), *out=malloc(4*g*sizeof(double));
    Line *stats=malloc(g*sizeof(Line));
    if (!x || !out || !stats || fread(x,sizeof(double),len,stdin)!=len) return 2;
    double *y=x+n*g, *params=y+n*g;
    for (size_t i=0; i<g; i++) stats[i]=fit(n,x+i*n,y+i*n);
    for (int run=0; run<=runs; run++) {
        double start=now();
        for (int r=0; r<reps; r++) {
            __asm__ volatile("" ::: "memory");
            double inv=exp(-2*params[2]), constant=0.9189385332046727+params[2];
            for (size_t i=0; i<g; i++) {
                Line l=cached ? stats[i] : fit(n,x+i*n,y+i*n);
                score(l,params+3*i,inv,constant,out+4*i);
            }
            __asm__ volatile("" : : "r"(out) : "memory");
        }
        double ms=(now()-start)*1000/reps;
        if (run) printf("%.17g\n",ms);
    }
    for (size_t i=0; i<4*g; i++) printf("%.17g\n",out[i]);
    free(x); free(out); free(stats);
    return 0;
}
