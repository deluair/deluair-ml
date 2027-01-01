// Same unit-mass t4 leapfrog, column layout, lane width and dynamic chain partition as Rust.
#include <stdatomic.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <pthread.h>
#include <string.h>
#include <time.h>

typedef struct {
    size_t n, steps, chains, chunk;
    atomic_size_t *next;
    const double *a;
    double *state;
    double eps;
} Job;

static inline void force(const double *restrict a, size_t n,
                         const double *restrict q, double *restrict g) {
    const double *x=a+n,*y=x+n,*z=y+n,*w=z+n,*t=w+n;
    double sum[5][8]={{0}};
    size_t base=0;
    for (; base+8<=n; base+=8) {
        for (int l=0;l<8;l++) {
            size_t i=base+l;
            double left=fma(q[2],y[i],fma(q[1],x[i],q[0]));
            double right=fma(-q[4],w[i],fma(-q[3],z[i],t[i]));
            double r=right-left;
            double s=5*r/fma(r,r,4);
            sum[0][l]+=s;
            sum[1][l]=fma(s,x[i],sum[1][l]);
            sum[2][l]=fma(s,y[i],sum[2][l]);
            sum[3][l]=fma(s,z[i],sum[3][l]);
            sum[4][l]=fma(s,w[i],sum[4][l]);
        }
    }
    for (int j=0;j<5;j++) {
        double v=0.;
        for (int l=0;l<8;l++) v+=sum[j][l];
        g[j]=v-q[j];
    }
    for (size_t i=base;i<n;i++) {
        double r=t[i]-(q[0]+q[1]*x[i]+q[2]*y[i]+q[3]*z[i]+q[4]*w[i]);
        double s=5*r/fma(r,r,4);
        for(int j=0;j<5;j++) g[j]+=s*a[j*n+i];
    }
}

static void *run(void *arg) {
    Job *job=arg;
    for(;;){
        size_t start=atomic_fetch_add(job->next,job->chunk);
        if(start>=job->chains) break;
        size_t end=start+job->chunk;
        for(size_t c=start;c<end && c<job->chains;c++) {
            double *q=job->state+c*10,*p=q+5,g[5];
            for(size_t k=0;k<=job->steps;k++){
                force(job->a,job->n,q,g);
                double kick=(k==0||k==job->steps)?0.5*job->eps:job->eps;
                for (int j=0;j<5;j++){
                    p[j]+=kick*g[j];
                    if(k<job->steps) q[j]+=job->eps*p[j];
                }
            }
        }
    }
    return NULL;
}

static double now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1e3*t.tv_sec+1e-6*t.tv_nsec;
}
int main(int argc,char **argv){
    if(argc!=6) return 1;
    size_t n=atoi(argv[2]),chains=atoi(argv[3]),steps=atoi(argv[4]),threads=atoi(argv[5]);
    if(!n||!chains||!steps||!threads||threads>chains) return 2;
    size_t count=1+6*n+10*chains, size=10*chains*sizeof(double);
    double *buf=malloc(count*sizeof(double)),*state=malloc(size);
    FILE *f=fopen(argv[1],"rb");
    if(!buf||!state||!f||fread(buf,sizeof(double),count,f)!=count) return 3;
    fclose(f);
    size_t chunk=threads==1?chains:chains/(threads*32);
    if(!chunk) chunk=1;
    Job jobs[threads];
    pthread_t ids[threads];
    for(int i=0;i<10;i++){
        memcpy(state,buf+1+6*n,size);
        double t=now();
        atomic_size_t next=0;
        for(size_t j=0;j<threads;j++){
            jobs[j]=(Job){n,steps,chains,chunk,&next,buf+1,state,buf[0]};
            if(threads==1) run(jobs);
            else if(pthread_create(ids+j,NULL,run,jobs+j)) return 4;
        }
        if(threads>1) for(size_t j=0;j<threads;j++) if(pthread_join(ids[j],NULL)) return 5;
        printf("%.12g\n",now()-t);
    }
    for(size_t i=0;i<chains*10;i++) printf("%.17g\n",state[i]);
    free(state);
    free(buf);
}
