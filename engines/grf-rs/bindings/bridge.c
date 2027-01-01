#include <Rinternals.h>

typedef int (*kernel)(const double *, const double *, size_t,
                      const double *, size_t, double *, size_t);

SEXP grf_call(SEXP symbol, SEXP spec, SEXP train, SEXP query, SEXP dims) {
    if (TYPEOF(symbol) != EXTPTRSXP || !R_ExternalPtrAddrFn(symbol) ||
        !isReal(spec) || XLENGTH(spec) != 9 || !isReal(train) ||
        !isReal(query) || !isInteger(dims) || XLENGTH(dims) != 2)
        error("invalid arguments");
    SEXP out = PROTECT(allocMatrix(REALSXP, INTEGER(dims)[0], INTEGER(dims)[1]));
    kernel fit = (kernel) R_ExternalPtrAddrFn(symbol);
    int rc = fit(REAL(spec), REAL(train), XLENGTH(train), REAL(query),
                 XLENGTH(query), REAL(out), XLENGTH(out));
    if (rc) error("grf_run failed (%d), check layout, overlap and identification", rc);
    UNPROTECT(1);
    return out;
}
