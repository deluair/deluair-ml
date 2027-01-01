#ifndef FMINCON_H
#define FMINCON_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
enum fm_method { FM_ACTIVE, FM_IP, FM_LINEAR_ACTIVE, FM_LINEAR_IP,
                 FM_TRF, FM_LM, FM_ROOT_TRF, FM_ROOT_LM, FM_BARRIER, FM_SQP };
enum fm_hessian { FM_BFGS, FM_EXACT, FM_SR1 };
enum fm_status { FM_OK, FM_LIMIT, FM_NUMERICAL, FM_INFEASIBLE, FM_STALLED, FM_INVALID };
/* For nonlinear least squares fill g with r residuals and j with r*n
   derivatives. For NLP fill g[n], c[m], j[m*n] and return f. */
typedef double (*fm_eval)(void *ctx, const double *x, double *g, double *c, double *j);
typedef void (*fm_hess)(void *ctx, const double *x, const double *lambda, double *h);
typedef struct {
    int method, hessian;
    size_t n, m, eq, r, max_iter;
    double tol;
    double *x;
    const double *lower, *upper;
    /* QP uses matrix[n*n], vector[n]. Linear LS uses matrix[r*n], vector[r].
       Linear constraints use a[m*n], b[m], with the first eq rows equalities. */
    const double *matrix, *vector, *a, *b;
    void *ctx;
    fm_eval eval;
    fm_hess hess;
} fm_problem;
typedef struct {
    double value, optimality, violation;
    size_t iterations;
} fm_report;
/* x is updated in place. Return value is fm_status. */
int fm_solve(const fm_problem *problem, fm_report *out);
#ifdef __cplusplus
}
#endif
#endif
