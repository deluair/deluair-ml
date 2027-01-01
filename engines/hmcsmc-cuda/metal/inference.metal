#include <metal_stdlib>
using namespace metal;

// The driver rotates the augmented least-squares problem and drops only
// parameter-independent residuals. The per-thread tape retains residuals
// through the squared-norm node, then pulls their adjoints through the affine map.
struct State { float q[8], p[8]; };
inline float density(thread State &s, constant float *a, int d, thread float *grad) {
    float residual[8], lp = 0;
    for (int i=0; i<d; ++i) {
        float r=a[i*9+8];
        for (int j=0; j<d; ++j) r-=a[i*9+j]*s.q[j];
        residual[i]=r;
        lp-=0.5f*r*r;
        grad[i]=0;
    }
    for (int i=d-1; i>=0; --i) {
        float adj=-residual[i];
        for (int j=0; j<d; ++j) grad[j]-=adj*a[i*9+j];
    }
    return lp;
}
inline float joint(thread State &s, constant float *a, int d) {
    float g[8], h=density(s,a,d,g);
    for (int j=0; j<d; ++j) h-=0.5f*s.p[j]*s.p[j];
    return h;
}
inline void leap(thread State &s, constant float *a, int d, float eps) {
    float g[8];
    density(s,a,d,g);
    for (int j=0; j<d; ++j) {
        s.p[j]+=0.5f*eps*g[j];
        s.q[j]+=eps*s.p[j];
    }
    density(s,a,d,g);
    for (int j=0; j<d; ++j) s.p[j]+=0.5f*eps*g[j];
}
inline bool turns(thread State &l, thread State &r, int d, float sign) {
    float u=0, v=0;
    for (int j=0; j<d; ++j) {
        float dq=sign*(r.q[j]-l.q[j]);
        u+=l.p[j]*dq;
        v+=r.p[j]*dq;
    }
    return u<0 || v<0;
}
kernel void transition(device const float *inputs [[buffer(0)]],
                       constant float *a [[buffer(1)]], constant float *cfg [[buffer(2)]],
                       device float *outputs [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    device const float *in=inputs+id*96;
    device float *out=outputs+id*28;
    int d=int(cfg[0]), mode=int(cfg[1]), steps=int(cfg[2]);
    float eps=cfg[3];
    State s={};
    for (int j=0; j<d; ++j) { s.q[j]=in[j]; s.p[j]=in[8+j]; }
    State selected=s;
    float start=joint(s,a,d), accept=0;
    int evals=0;
    bool divergent=false;
    if (mode==1) {
        // Slice NUTS. Binary carries check every completed balanced subtree.
        // A reservoir chooses uniformly among slice-valid leaves of a doubling.
        State left=s, right=s, stack[6];
        float slice=log(in[16]);
        int total=1, draw=29;
        for (int depth=0; depth<6; ++depth) {
            float dir=in[17+depth]<0.5f ? -1.f : 1.f;
            s=dir<0 ? left : right;
            State proposal=s;
            int valid=0;
            bool stop=false;
            for (int k=0; k<(1<<depth); ++k) {
                leap(s,a,d,eps*dir);
                float change=joint(s,a,d)-start;
                ++evals;
                if (!isfinite(change) || change<slice-1000) { divergent=true; stop=true; break; }
                accept+=exp(min(0.f,change));
                if (change>=slice) {
                    ++valid;
                    if (in[draw++] * valid < 1.f) proposal=s;
                }
                int level=0;
                while ((k>>level)&1) {
                    if (turns(stack[level],s,d,dir)) { stop=true; break; }
                    ++level;
                }
                if (stop) break;
                stack[level]=level==0 ? s : stack[level-1];
            }
            if (stop) break;
            if (in[23+depth]*total<valid) selected=proposal;
            total+=valid;
            if (dir<0) left=s; else right=s;
            if (turns(left,right,d,1.f)) break;
        }
        accept/=float(evals);
    } else {
        if (mode==2) {
            for (int j=0; j<d; ++j) s.q[j]+=eps*s.p[j];
        } else {
            for (int k=0; k<steps; ++k) leap(s,a,d,eps);
        }
        evals=steps;
        float change=joint(s,a,d)-start;
        divergent=!isfinite(change) || change < -1000.f;
        accept=divergent ? 0.f : exp(min(0.f,change));
        if (in[16]<accept) selected=s;
    }
    for (int j=0; j<d; ++j) {
        out[j]=selected.q[j]; out[8+j]=s.q[j]; out[16+j]=s.p[j];
    }
    out[24]=accept; out[25]=float(divergent); out[26]=float(evals); out[27]=-start;
}
