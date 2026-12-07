"""Run:  python -m pytest tests   (or python tests/test_core.py)"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from salamander_core import SalamanderModel

M = SalamanderModel()

def test_rebuilt_features_match_bundle():
    h = M.hist[(M.hist[["Weight", "SVL", "Tail Length", "Total Length"]].notna().all(axis=1))
               & (M.hist["Weight_missing"] == 0) & (M.hist["SVL_missing"] == 0) & (M.hist["Tail_missing"] == 0)]
    bad = 0
    for _, r in h.sample(120, random_state=1).iterrows():
        f = M.build_query_features(r["Site"], r["Sex"], r["Weight"], r["Tail Length"], r["Total Length"]).iloc[0]
        for c in M.feats:
            if c in ("Site", "Sex"): continue
            if not np.isclose(f[c], r[c], rtol=1e-3, atol=2e-2, equal_nan=True): bad += 1; print("mismatch", c, f[c], r[c])
    assert bad / (120 * len(M.feats)) < 0.01

def test_find_matches_shape():
    out = M.find_matches("FieldPonds", "M", 18.3, 10.3, 18.8, 3)
    assert out["verdict"] in M.verdict_states and len(out["candidates"]) == 3
    ps = [c["pair_probability"] for c in out["candidates"]]
    assert ps == sorted(ps, reverse=True) and 0 <= out["binary_probability"] <= 1

def test_dataset_spans_2020_to_2025():
    summary = M.summary()
    assert summary["year_min"] == 2020
    assert summary["year_max"] == 2025
    assert summary["total_captures"] > 2000

def test_validation():
    for args in [("Nope", "M", 10, 8, 16), ("Golf", "X", 10, 8, 16), ("Golf", "M", 10, 16, 8)]:
        try: M.find_matches(*args); raise SystemExit("should fail")
        except ValueError: pass

def test_optional_fields():
    base = M.find_matches("Golf", "M", 14.8, 9.9, 17.4, 3)
    vie = M.hist.dropna(subset=["VIE"]).iloc[0]["VIE"]
    out = M.find_matches("Golf", "M", 14.8, 9.9, 17.4, 3, vie_tag=vie.lower(), capture_date="2020-03-21")
    # optional fields never change the model outputs
    assert out["verdict"] == base["verdict"] and out["binary_probability"] == base["binary_probability"]
    assert out["field_evidence"]["vie"]["tag"] == vie and out["field_evidence"]["notes"]
    assert all("date_note" in c for c in out["candidates"])
    for bad in [dict(vie_tag="ABC"), dict(vie_tag="AB1C"), dict(capture_date="not a date")]:
        try: M.find_matches("Golf", "M", 14.8, 9.9, 17.4, 3, **bad); raise SystemExit("should fail")
        except ValueError: pass
    assert M.vie_lookup(vie)["exact_total"] >= 1

if __name__ == "__main__":
    test_rebuilt_features_match_bundle(); test_find_matches_shape(); test_dataset_spans_2020_to_2025(); test_validation(); test_optional_fields(); print("core tests passed")
