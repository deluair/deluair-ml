"""NumPy saturated, five-fold cross-fitted AIPW."""

import sys
import time

import numpy as np


def fit(x):
    size = (int(x.max()) // 4 + 1) * 4
    h = np.stack([np.bincount(x[f::5], minlength=size) for f in range(5)]).reshape(
        5, -1, 4
    )
    a, b, c, d = (h.sum(axis=0) - h).transpose(2, 0, 1)
    m0, m1 = b / (a + b), d / (c + d)
    e = (c + d) / (a + b + c + d)
    s = (m1 - m0)[..., None] + np.stack(
        [m0 / (1 - e), (m0 - 1) / (1 - e), -m1 / e, (1 - m1) / e], axis=2
    )
    moments = np.array([v.sum(axis=(0, 2)) for v in [h, h * s, h * s * s]])
    n, total, ss = np.column_stack((moments.sum(axis=1), moments))
    avg = total / n
    return np.column_stack(
        (avg, np.sqrt(np.maximum(0, ss / n - avg**2) / (n - 1)))
    ).ravel()


x = np.loadtxt(sys.argv[1], dtype=np.int64, skiprows=1)
reps = int(sys.argv[2])
start = time.perf_counter()
for _ in range(reps):
    out = fit(x)
print((time.perf_counter() - start) * 1000 / reps, *out)
