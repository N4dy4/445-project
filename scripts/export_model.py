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


def refresh_full_dataset(bundle):
    """Refresh captures and profiles from the 2020-2025 source CSV."""
    source = ROOT / "data" / "SalamanderData2020-2025(Updated).csv"
    hist = pd.read_csv(source)
    hist["SVL"] = hist["SVL"].fillna(hist["Total Length"] - hist["Tail Length"])
    hist["tail_ratio"] = hist["Tail Length"] / hist["Total Length"]
    hist["cond"] = hist["Weight"] / hist["SVL"] ** 3
    hist["w_per_len"] = hist["Weight"] / hist["Total Length"]
    date_text = hist["Date"].astype(str).str.strip()
    hist["Date_dt"] = pd.to_datetime(date_text, format="%d-%b-%y", errors="coerce")
    missing_date = hist["Date_dt"].isna()
    hist.loc[missing_date, "Date_dt"] = pd.to_datetime(
        date_text[missing_date] + "-" + hist.loc[missing_date, "Year"].astype(int).astype(str),
        format="%d-%b-%Y",
        errors="coerce",
    )
    hist = hist.sort_values(["Salamander ID", "Date_dt", "File Name"]).reset_index(drop=True)

    hist["Weight_missing"] = hist["Weight"].isna().astype(int)
    hist["SVL_missing"] = hist["SVL"].isna().astype(int)
    hist["Tail_missing"] = hist["Tail Length"].isna().astype(int)
    hist["capture_missing_count"] = hist[["Weight_missing", "SVL_missing", "Tail_missing"]].sum(axis=1)

    edges = {}
    for sex in ("F", "M"):
        svl = hist.loc[(hist["Sex"] == sex) & hist["SVL"].notna(), "SVL"]
        edges[sex] = svl.quantile([1 / 3, 2 / 3]).to_numpy() if len(svl) else np.array([])
    hist["age_class"] = hist.apply(
        lambda r: float(np.digitize(r["SVL"], edges[r["Sex"]]))
        if pd.notna(r["SVL"]) and r["Sex"] in edges and len(edges[r["Sex"]])
        else np.nan,
        axis=1,
    )

    ref = {}
    for (site, sex), group in hist.groupby(["Site", "Sex"], dropna=True):
        ref[(str(site), str(sex))] = {
            c: group[c].dropna().to_numpy(dtype=float)
            for c in ("Weight", "SVL", "Total Length", "Tail Length", "cond")
        }

    ref_cols = ("Weight", "SVL", "Total Length", "Tail Length", "cond")
    for c in ref_cols:
        vals = hist[c].dropna().to_numpy(dtype=float)
        hist[f"{c}_z"] = np.nan
        hist[f"{c}_pct"] = np.nan
        z_col = f"{c}_z"
        pct_col = f"{c}_pct"
        for (site, sex), group in hist.groupby(["Site", "Sex"], dropna=True):
            key = (str(site), str(sex))
            a = np.asarray(ref[key][c], dtype=float)
            if len(a) < 2:
                continue
            idx = group.index
            hist.loc[idx, z_col] = (hist.loc[idx, c] - a.mean()) / a.std(ddof=1)
            hist.loc[idx, pct_col] = [(a <= v + 1e-9).mean() if pd.notna(v) else np.nan
                                       for v in hist.loc[idx, c]]

    hist["Weight_log"] = np.log1p(hist["Weight"])
    hist["SVL_log"] = np.log1p(hist["SVL"])
    hist["Total_log"] = np.log1p(hist["Total Length"])
    hist["Weight_SVL_ratio"] = hist["Weight"] / hist["SVL"]
    hist["Tail_Total_ratio"] = hist["Tail Length"] / hist["Total Length"]

    profiles = []
    for salamander_id, group in hist.groupby("Salamander ID"):
        group = group.sort_values("Date_dt")
        latest = group.iloc[-1]
        values = lambda c: group[c].dropna().to_numpy(dtype=float)
        weight = values("Weight")
        svl = values("SVL")
        tail = values("Tail Length")
        total = values("Total Length")

        def trend(c):
            x = np.arange(len(group), dtype=float)
            y = group[c].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            return float(np.polyfit(x[valid], y[valid], 1)[0]) if valid.sum() >= 2 else 0.0

        profiles.append({
            "Salamander ID": salamander_id,
            "Site": latest["Site"], "Sex": latest["Sex"],
            "Weight": latest["Weight"], "SVL": latest["SVL"],
            "Tail Length": latest["Tail Length"], "Total Length": latest["Total Length"],
            "tail_ratio": latest["tail_ratio"], "cond": latest["cond"],
            "Date": latest["Date"], "Year": int(latest["Year"]),
            "capture_count": int(len(group)),
            "Weight_median": float(np.median(weight)) if len(weight) else np.nan,
            "Weight_min": float(weight.min()) if len(weight) else np.nan,
            "Weight_max": float(weight.max()) if len(weight) else np.nan,
            "SVL_median": float(np.median(svl)) if len(svl) else np.nan,
            "SVL_min": float(svl.min()) if len(svl) else np.nan,
            "SVL_max": float(svl.max()) if len(svl) else np.nan,
            "Tail Length_median": float(np.median(tail)) if len(tail) else np.nan,
            "Tail Length_min": float(tail.min()) if len(tail) else np.nan,
            "Tail Length_max": float(tail.max()) if len(tail) else np.nan,
            "Total Length_median": float(np.median(total)) if len(total) else np.nan,
            "Total Length_min": float(total.min()) if len(total) else np.nan,
            "Total Length_max": float(total.max()) if len(total) else np.nan,
            "Weight_trend": trend("Weight"), "SVL_trend": trend("SVL"),
        })

    bundle["hist"] = hist
    bundle["profiles"] = pd.DataFrame(profiles)
    bundle["edges"] = edges
    bundle["ref"] = ref
    return hist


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

h = refresh_full_dataset(b)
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
