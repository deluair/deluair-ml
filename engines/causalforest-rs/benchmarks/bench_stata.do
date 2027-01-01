clear all
set more off
set linesize 200
args mode path reps
import delimited using "`path'", clear asdouble
if "`mode'" == "forest" {
    timer on 1
    quietly cate aipw (net_tfa age inc educ fsize marr twoearn db pira hown) (e401), xfolds(5) rseed(42) omethod(rforest, ntrees(50)) tmethod(rforest, ntrees(50)) cmethod(rforest, ntrees(50)) nolog
    timer off 1
    quietly timer list 1
    display "RESULT " %24.17g (r(t1)*1000) " " %24.17g el(e(b),1,1) " " %24.17g sqrt(el(e(V),1,1))
    exit
}
mata:
real rowvector estimate_cells(real colvector x) {
    real scalar g,f,j,i,a,b,c,d,e,m0,m1,n,s,ng
    real matrix h,m
    real rowvector t,v,train,output
    ng=floor(max(x)/4)+1
    h=J(5,4*ng,0)
    for(i=1;i<=rows(x);i++) h[mod(i-1,5)+1,x[i]+1]=h[mod(i-1,5)+1,x[i]+1]+1
    t=colsum(h)
    m=J(ng+1,3,0)
    for(g=1;g<=ng;g++) {
        j=4*(g-1)
        for(f=1;f<=5;f++) {
            train=t-h[f,.]
            a=train[j+1]
            b=train[j+2]
            c=train[j+3]
            d=train[j+4]
            e=(c+d)/(a+b+c+d)
            m0=b/(a+b)
            m1=d/(c+d)
            v=(m1-m0):+(m0/(1-e),(m0-1)/(1-e),-m1/e,(1-m1)/e)
            for(i=1;i<=4;i++) {
                n=h[f,j+i]
                s=v[i]
                m[g+1,.]=m[g+1,.]+(n,n*s,n*s*s)
            }
        }
    }
    m[1,.]=colsum(m)
    output=J(1,2*(ng+1),0)
    for(g=1;g<=ng+1;g++) {
        n=m[g,1]
        s=m[g,2]/n
        output[2*g-1]=s
        output[2*g]=sqrt(max((0,m[g,3]/n-s*s))/(n-1))
    }
    return(output)
}
x=st_data(., "cell")
end
timer on 1
mata: for (r=1; r<=`reps'; r++) output=estimate_cells(x)
timer off 1
quietly timer list 1
scalar elapsed=r(t1)*1000/`reps'
mata: f=fopen("estimates.txt","w")
mata: fput(f,invtokens(strofreal((st_numscalar("elapsed"),output),"%24.17g")))
mata: fclose(f)
