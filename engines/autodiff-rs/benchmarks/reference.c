// Same parameter lanes, fused product rule, storage and evaluation order as Rust.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef struct { double v, d[4]; } Dual;
static inline double accumulate(double seed, double value, double offset) {
    return seed==0 ? offset : fma(seed,value,offset);
}
static inline Dual scale_add(Dual a, double x, Dual b) {
    Dual z = {fma(a.v,x,b.v),{0}};
    for (int i=0;i<4;i++) z.d[i]=accumulate(a.d[i],x,b.d[i]);
    return z;
}
static inline Dual mul_add(Dual a, Dual b, Dual c) {
    Dual z = {fma(a.v,b.v,c.v),{0}};
    for (int i=0;i<4;i++) z.d[i]=fma(a.d[i],b.v,accumulate(b.d[i],a.v,c.d[i]));
    return z;
}
__attribute__((noinline)) static void evaluate(const double *restrict paths, int m, int n,
                                               const double *p, Dual *restrict out) {
    Dual w={p[0],{1}}, a={p[1],{0,1}}, g={p[2],{0,0,1}}, b={p[3],{0,0,0,1}};
    for(int j=0;j<m;j++){
        Dual h={.01,{0}}, loss={0};
        for(int k=0;k<n;k++){
            double x=10*paths[(size_t)j*n+k], q=x*x;
            Dual shock=scale_add(g,x<0?q:0,scale_add(a,q,w));
            Dual e=h;
            e.v-=q;
            loss.v=fma(e.v,e.v,loss.v);
            for(int i=0;i<4;i++) loss.d[i]=fma(e.d[i],2*e.v,loss.d[i]);
            h=mul_add(h,b,shock);
        }
        out[j]=scale_add(loss,1./n,(Dual){0});
    }
}
int main(int argc, char **argv) {
    if(argc!=4)return 2;
    int m=atoi(argv[2]), n=atoi(argv[3]);
    if(m<=0||n<=0)return 2;
    FILE *file=fopen(argv[1],"rb");
    size_t count=(size_t)m*n;
    double *paths=calloc(count,sizeof(double));
    Dual *out=calloc(m,sizeof(Dual));
    if(!file||!paths||!out||fread(paths,sizeof(double),count,file)!=count)return 2;
    fclose(file);
    double p[]={.0005,.05,.08,.86};
    printf("{\"ms\":[");
    for(int i=-3;i<9;i++){
        struct timespec a,b;
        __asm__ volatile("" : "+m"(p) :: "memory");
        clock_gettime(CLOCK_MONOTONIC,&a);
        evaluate(paths,m,n,p,out);
        __asm__ volatile("" ::: "memory");
        clock_gettime(CLOCK_MONOTONIC,&b);
        if(i>=0)printf("%s%.17g",i?",":"",(b.tv_sec-a.tv_sec)*1e3+(b.tv_nsec-a.tv_nsec)*1e-6);
    }
    printf("],\"values\":[");
    for(int j=0;j<m;j++){
        printf("%s[%.17g",j?",":"",out[j].v);
        for(int i=0;i<4;i++)printf(",%.17g",out[j].d[i]);
        printf("]");
    }
    puts("]}");
    free(paths);
    free(out);
}
