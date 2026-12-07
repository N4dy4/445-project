"""Pure-NumPy predictor for an exported scikit-learn HistGradientBoostingClassifier (binary)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class HGBTrees:
    def __init__(self, path: Path) -> None:
        z = np.load(path)
        self.o, self.f, self.t, self.ml = z["offs"], z["feat"], z["thr"], z["mleft"]
        self.l, self.r, self.v, self.leaf = z["left"], z["right"], z["val"], z["leaf"]
        self.baseline = float(z["baseline"][0])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(class 1) for each row of X (NaN follows each node's missing-value direction)."""
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        rows = np.arange(n)
        raw = np.full(n, self.baseline)
        for k in range(len(self.o) - 1):
            s, e = self.o[k], self.o[k + 1]
            f, t, ml, l, r, lf, v = (a[s:e] for a in (self.f, self.t, self.ml, self.l, self.r, self.leaf, self.v))
            node = np.zeros(n, dtype=np.int64)
            while True:
                at_leaf = lf[node]
                if at_leaf.all():
                    break
                x = X[rows, f[node]]
                go_left = np.where(np.isnan(x), ml[node], x <= t[node])
                node = np.where(at_leaf, node, np.where(go_left, l[node], r[node]))
            raw += v[node]
        return 1.0 / (1.0 + np.exp(-raw))
