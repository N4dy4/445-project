"""One-time export of model/binary_plus_combined_matcher.joblib to a portable format.

Why: the joblib was pickled with scikit-learn 1.6.1, which cannot be installed on
Python 3.14 (and newer scikit-learn cannot unpickle it). This script reads the
pickle once (run it in an env with scikit-learn==1.6.1) and writes plain files to
model/export/ (NumPy arrays for the tree ensembles, CSV/JSON for the rest).
The app then needs only numpy + pandas.

    python scripts/export_model.py
"""
import json, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "model" / "export"
OUT.mkdir(exist_ok=True)
b = joblib.load(ROOT / "model" / "binary_plus_combined_matcher.joblib")


def trees(clf):
    assert clf.is_categorical_ is None or not np.any(clf.is_categorical_), "categorical splits unsupported"
    ns = [p[0].nodes for p in clf._predictors]
    offs = np.cumsum([0] + [len(n) for n in ns]).astype(np.int64)
    c = np.concatenate(ns)
    return {"offs": offs, "feat": c["feature_idx"].astype(np.int64), "thr": c["num_threshold"].astype(np.float64),
            "mleft": c["missing_go_to_left"].astype(bool), "left": c["left"].astype(np.int64),
            "right": c["right"].astype(np.int64), "val": c["value"].astype(np.float64),
            "leaf": c["is_leaf"].astype(bool), "baseline": np.array([float(clf._baseline_prediction.ravel()[0])])}


bin_clf = b["model"].named_steps["clf"]
pre = b["model"].named_steps["pre"]
cat_cols = list(pre.transformers_[0][2]); num_cols = list(pre.transformers_[1][2])
assert cat_cols + num_cols == ["Site", "Sex"] + [f for f in b["feats"] if f not in ("Site", "Sex")]
enc = pre.named_transformers_["cat"]
imp = pre.named_transformers_["num"].named_steps["imputer"]

for name, clf in [("binary", bin_clf), ("pair", b["pair_matcher"])]:
    np.savez_compressed(OUT / f"{name}_trees.npz", **trees(clf))

b["profiles"].to_csv(OUT / "profiles.csv", index=False)
b["hist"].to_csv(OUT / "hist.csv", index=False)
meta = {
    "feats": b["feats"], "pair_features": b["pair_features"],
    "threshold": float(b["threshold"]), "pair_threshold": float(b["pair_threshold"]),
    "verdict_states": list(b["verdict_states"]), "edges": {k: list(map(float, v)) for k, v in b["edges"].items()},
    "ref": {f"{s}|{x}": {c: list(map(float, a)) for c, a in d.items()} for (s, x), d in b["ref"].items()},
    "binary_cat_cols": cat_cols, "binary_categories": [list(c) for c in enc.categories_],
    "binary_num_cols": num_cols, "binary_medians": list(map(float, imp.statistics_)),
    "exported_with": "scikit-learn 1.6.1",
}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))

# ---- parity check against the original sklearn objects
import sys; sys.path.insert(0, str(ROOT / "src"))
from salamander_core import SalamanderModel
M = SalamanderModel()
h = b["hist"]
d1 = d2 = 0.0
for _, r in h.sample(80, random_state=0).iterrows():
    if r[["Weight", "SVL", "Tail Length", "Total Length"]].isna().any(): continue
    X = M.build_query_features(r["Site"], r["Sex"], r["Weight"], r["Tail Length"], r["Total Length"])
    d1 = max(d1, abs(M.binary_proba(X) - b["model"].predict_proba(X)[:, 1]).max())
    PX = M.pair_features_for(X.iloc[0])
    d2 = max(d2, abs(M.pair_proba(PX) - b["pair_matcher"].predict_proba(PX)[:, 1]).max())
print(f"max |numpy - sklearn|  binary={d1:.2e}  pair={d2:.2e}")
assert d1 < 1e-9 and d2 < 1e-9
print("export ok ->", OUT)
