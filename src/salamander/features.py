"""Feature engineering, ported 1:1 from the notebook (notebooks/salamander.ipynb).

``build_binary_features``  == notebook ``make_binary_row``       (binary recapture model input)
``build_pair_features``    == notebook ``create_pair_features``  (pairwise identity model input,
                              vectorised over every candidate profile)

The reference distributions (``ref``) and age-class cut points (``edges``) are the ones the model
was TRAINED with (stored in the joblib bundle and exported to models/export/meta.json).
Do not recompute them from newer data: the trees were fit on features built from these values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import REF_COLS


def age_class(edges: dict[str, np.ndarray], sex: str, svl: float) -> float:
    edge = edges.get(sex)
    if edge is None or pd.isna(svl):
        return np.nan
    return float(np.searchsorted(edge, svl))


def build_binary_features(site: str, sex: str, weight: float, tail: float, total: float, *,
                          ref: dict, edges: dict, feats: list[str]) -> pd.DataFrame:
    """One-row feature frame for the binary model, columns in ``feats`` order."""
    svl = total - tail
    row: dict = {
        "Site": site, "Sex": sex,
        "Weight": weight, "SVL": svl, "Tail Length": tail, "Total Length": total,
        "tail_ratio": tail / total,
        "cond": weight / svl ** 3,
        "w_per_len": weight / total,
        "age_class": age_class(edges, sex, svl),
    }
    reference = ref.get((site, sex), {})
    for c in REF_COLS:
        values = np.asarray(reference.get(c, []), dtype=float)   # sorted ascending (see predictor)
        if len(values) > 1:
            row[f"{c}_z"] = (row[c] - values.mean()) / values.std(ddof=1)
            row[f"{c}_pct"] = float(np.searchsorted(values, row[c], side="right") / len(values))
        else:
            row[f"{c}_z"] = row[f"{c}_pct"] = np.nan
    row["Weight_log"] = np.log1p(max(weight, 0.0))
    row["SVL_log"] = np.log1p(max(svl, 0.0))
    row["Total_log"] = np.log1p(max(total, 0.0))
    row["Weight_SVL_ratio"] = weight / svl if svl else np.nan
    row["Tail_Total_ratio"] = tail / total if total else np.nan
    row["Weight_missing"] = row["SVL_missing"] = row["Tail_missing"] = 0
    row["capture_missing_count"] = 0
    return pd.DataFrame([row])[feats]


def _percent_difference(value: float, reference: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.abs((value - reference) / np.abs(reference))
    return np.where(np.abs(reference) < 1e-9, 0.0, out)


def build_pair_features(query: pd.Series, profiles: pd.DataFrame, pair_features: list[str]) -> pd.DataFrame:
    """Pair features for ``query`` against every row of ``profiles`` (one row per known animal)."""
    p = profiles
    w, s = p["Weight_median"].to_numpy(float), p["SVL_median"].to_numpy(float)
    t, tl = p["Tail Length_median"].to_numpy(float), p["Total Length_median"].to_numpy(float)
    q_w, q_s, q_t, q_tl = (float(query[c]) for c in ("Weight", "SVL", "Tail Length", "Total Length"))

    with np.errstate(divide="ignore", invalid="ignore"):
        cand_ratio = np.where(tl != 0, t / tl, 0.0)
        cand_cond = np.where(s != 0, w / s ** 3, 0.0)
    q_ratio = q_t / q_tl if q_tl else 0.0
    q_cond = q_w / q_s ** 3 if q_s else 0.0

    d = {
        "weight_difference": np.abs(q_w - w),
        "svl_difference": np.abs(q_s - s),
        "tail_difference": np.abs(q_t - t),
        "total_difference": np.abs(q_tl - tl),
        "tail_ratio_difference": np.abs(q_ratio - cand_ratio),
        "condition_difference": np.abs(q_cond - cand_cond),
        "weight_percent_difference": _percent_difference(q_w, w),
        "svl_percent_difference": _percent_difference(q_s, s),
        "same_site": (p["Site"].to_numpy() == query["Site"]).astype(float),
        "same_sex": (p["Sex"].to_numpy() == query["Sex"]).astype(float),
        "capture_count_difference": np.abs(1.0 - p["capture_count"].to_numpy(float)),  # query is capture #1
        "candidate_weight_spread": (p["Weight_max"] - p["Weight_min"]).to_numpy(float),
        "candidate_svl_spread": (p["SVL_max"] - p["SVL_min"]).to_numpy(float),
        "candidate_tail_spread": (p["Tail Length_max"] - p["Tail Length_min"]).to_numpy(float),
        "candidate_weight_trend": p["Weight_trend"].to_numpy(float),
        "candidate_svl_trend": p["SVL_trend"].to_numpy(float),
    }
    return pd.DataFrame(d)[pair_features]
