"""Export the notebook's trained bundle (models/binary_plus_combined_matcher.joblib) to a portable format.

Why: the joblib was pickled with scikit-learn 1.6.1, which cannot be installed on Python 3.14 (and newer
scikit-learn cannot unpickle it). Run this once in an env with scikit-learn==1.6.1 (see requirements-train.txt):

    python scripts/export_model.py

It writes
    models/export/{binary,pair}_trees.npz, meta.json   the two tree ensembles + the training-time feature
                                                       context (reference distributions, age cut points,
                                                       thresholds, encoders)
    data/processed/captures.csv, profiles.csv          cleaned capture history and per-animal profiles
                                                       rebuilt from data/raw/ (the candidate pool)
The app then needs only numpy + pandas.

Only the candidate pool is refreshed from the raw CSV. The reference distributions and age cut points stay
the ones stored in the bundle, because the trees were fit on features built from them.
"""
import json, sys, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salamander.config import (BUNDLE_PATH, DATA_PROCESSED, EXPORT_DIR, RAW_CAPTURES,  # noqa: E402
                               TOTAL_LENGTH_MAX)

warnings.filterwarnings("ignore")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
b = joblib.load(BUNDLE_PATH)


def load_captures():
    """Clean the raw CSV exactly like the notebook: blank impossible Total Length, rebuild SVL / Total."""
    hist = pd.read_csv(RAW_CAPTURES)
    hist.loc[hist["Total Length"] > TOTAL_LENGTH_MAX, "Total Length"] = np.nan
    hist["Total Length"] = hist["Total Length"].fillna(hist["SVL"] + hist["Tail Length"])
    hist["SVL"] = hist["SVL"].fillna(hist["Total Length"] - hist["Tail Length"])
    hist["tail_ratio"] = hist["Tail Length"] / hist["Total Length"]
    hist["cond"] = hist["Weight"] / hist["SVL"] ** 3
    hist["w_per_len"] = hist["Weight"] / hist["Total Length"]
    date_text = hist["Date"].astype(str).str.strip()
    hist["Date_dt"] = pd.to_datetime(date_text, format="%d-%b-%y", errors="coerce")
    missing_date = hist["Date_dt"].isna()
    hist.loc[missing_date, "Date_dt"] = pd.to_datetime(
        date_text[missing_date] + "-" + hist.loc[missing_date, "Year"].astype(int).astype(str),
        format="%d-%b-%Y", errors="coerce")
    return hist.replace([np.inf, -np.inf], np.nan).sort_values(["Salamander ID", "Date_dt", "File Name"]).reset_index(drop=True)


def build_profiles(hist):
    profiles = []
    for salamander_id, group in hist.groupby("Salamander ID"):
        group = group.sort_values("Date_dt")
        latest = group.iloc[-1]
        values = lambda c: group[c].dropna().to_numpy(dtype=float)
        weight, svl, tail, total = values("Weight"), values("SVL"), values("Tail Length"), values("Total Length")

        def trend(c):
            x = np.arange(len(group), dtype=float)
            y = group[c].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            return float(np.polyfit(x[valid], y[valid], 1)[0]) if valid.sum() >= 2 else 0.0

        def stats(name, v):
            return {f"{name}_median": float(np.median(v)) if len(v) else np.nan,
                    f"{name}_min": float(v.min()) if len(v) else np.nan,
                    f"{name}_max": float(v.max()) if len(v) else np.nan}

        profiles.append({
            "Salamander ID": salamander_id,
            "Site": latest["Site"], "Sex": latest["Sex"],
            "Weight": latest["Weight"], "SVL": latest["SVL"],
            "Tail Length": latest["Tail Length"], "Total Length": latest["Total Length"],
            "tail_ratio": latest["tail_ratio"], "cond": latest["cond"],
            "Date": latest["Date"], "Year": int(latest["Year"]),
            "capture_count": int(len(group)),
            **stats("Weight", weight), **stats("SVL", svl), **stats("Tail Length", tail), **stats("Total Length", total),
            "Weight_trend": trend("Weight"), "SVL_trend": trend("SVL"),
        })
    return pd.DataFrame(profiles)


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
    np.savez_compressed(EXPORT_DIR / f"{name}_trees.npz", **trees(clf))

captures = load_captures()
profiles = build_profiles(captures)
captures.to_csv(DATA_PROCESSED / "captures.csv", index=False)
profiles.to_csv(DATA_PROCESSED / "profiles.csv", index=False)
meta = {
    "feats": b["feats"], "pair_features": b["pair_features"],
    "threshold": float(b["threshold"]), "pair_threshold": float(b["pair_threshold"]),
    "verdict_states": list(b["verdict_states"]), "edges": {k: list(map(float, v)) for k, v in b["edges"].items()},  # training-time, from the bundle
    "ref": {f"{s}|{x}": {c: list(map(float, a)) for c, a in d.items()} for (s, x), d in b["ref"].items()},
    "binary_cat_cols": cat_cols, "binary_categories": [list(c) for c in enc.categories_],
    "binary_num_cols": num_cols, "binary_medians": list(map(float, imp.statistics_)),
    "exported_with": "scikit-learn 1.6.1",
}
(EXPORT_DIR / "meta.json").write_text(json.dumps(meta, indent=1))

# ---- parity check against the original sklearn objects (binary on bundle rows, pair on bundle profiles)
from salamander.predictor import SalamanderModel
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
print("export ok ->", EXPORT_DIR)
