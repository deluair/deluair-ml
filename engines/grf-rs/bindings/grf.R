grf <- local({
    ext <- if (Sys.info()[["sysname"]] == "Darwin") ".dylib" else .Platform$dynlib.ext
    lib <- dyn.load(paste0("target/release/libgrf_core", ext))
    bridge <- dyn.load(paste0("target/bridge", .Platform$dynlib.ext))
    kernel <- getNativeSymbolInfo("grf_run", lib)$address
    call <- getNativeSymbolInfo("grf_call", bridge)$address
    function(op, train, p, query = NULL, arg = 0, trees = 500, seed = 1,
             clustered = FALSE, se = FALSE, min_leaf = 5) {
        stopifnot(is.matrix(train), is.double(train), length(train) > 0)
        n <- nrow(train)
        d <- ncol(train) - p - clustered
        m <- n
        if (!is.null(query)) {
            stopifnot(op < 7, is.matrix(query), is.double(query),
                      ncol(query) == p, nrow(query) > 0)
            m <- nrow(query)
        } else query <- numeric()
        contrasts <- d - 3
        if (op == 4 && d == 2) {
            arms <- train[,p+2]
            stopifnot(all(arms >= 0 & arms < n & arms == floor(arms)))
            contrasts <- max(arms)
        }
        dims <- if (op == 7) c(p, 2) else if (op %in% c(8,11)) c(1, 4) else if (op == 12) c(2,3) else
            if (op == 9) c(n, 1) else if (op == 10) c(n, d %/% 2) else
            c(m, (if (op == 4) contrasts else 1) * (1 + se))
        spec <- c(op, n, p, arg, trees, seed, clustered, se, min_leaf)
        .Call(call, kernel, as.double(spec), train, query, as.integer(dims))
    }
})
