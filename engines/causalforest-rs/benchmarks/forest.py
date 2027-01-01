"""Five-fold DR learner with scikit-learn regression forests."""

import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

d = pd.read_csv(sys.argv[1])
x = d[
    ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
].to_numpy()
y, w = d.net_tfa.to_numpy(), d.e401.to_numpy()
start = perf_counter()
gamma = np.empty(len(d))
for k, (train, test) in enumerate(KFold(5, shuffle=True, random_state=42).split(x)):

    def predict(rows, target, offset, k=k, test=test):
        model = RandomForestRegressor(
            n_estimators=50,
            min_samples_leaf=5,
            max_features="sqrt",
            max_samples=0.5,
            random_state=42 + k + offset,
            n_jobs=-1,
        )
        return model.fit(x[rows], target[rows]).predict(x[test])

    e = predict(train, w, 1000).clip(0.02, 0.98)
    m0 = predict(train[w[train] == 0], y, 3000)
    m1 = predict(train[w[train] == 1], y, 4000)
    gamma[test] = (
        m1
        - m0
        + w[test] * (y[test] - m1) / e
        - (1 - w[test]) * (y[test] - m0) / (1 - e)
    )

stage = RandomForestRegressor(
    n_estimators=50,
    min_samples_leaf=5,
    max_features="sqrt",
    max_samples=0.5,
    random_state=5042,
    n_jobs=-1,
    oob_score=True,
)
tau = stage.fit(x, gamma).oob_prediction_
if not np.isfinite(tau).all():
    raise ValueError("missing OOB estimates")
ate, se = gamma.mean(), gamma.std(ddof=1) / np.sqrt(len(d))
print((perf_counter() - start) * 1000, ate, se)
