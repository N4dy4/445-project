"""Run:  python -m pytest tests   (or python tests/test_predictor.py)

No scikit-learn needed. test_matches_notebook_golden checks the NumPy package against numbers produced by the
notebook's own functions (tests/fixtures/notebook_golden.json, regenerate with scripts/check_notebook_parity.py).
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salamander.features import build_pair_features  # noqa: E402
from salamander.predictor import SalamanderModel  # noqa: E402

M = SalamanderModel()
GOLDEN = json.loads((ROOT / "tests" / "fixtures" / "notebook_golden.json").read_text())


def test_matches_notebook_golden():
    for case in GOLDEN:
        site, sex, weight, tail, total = case["input"]
        X = M.build_query_features(site, sex, weight, tail, total)
        for name, expected in case["features"].items():
            got = X.iloc[0][name]
            assert (pd.isna(got) and expected is None) or np.isclose(got, expected, rtol=1e-9, atol=1e-12), (name, got, expected)
        assert abs(M.binary_proba(X)[0] - case["binary_probability"]) < 1e-9
        cands = pd.DataFrame(case["candidates"])
        PX = build_pair_features(X.iloc[0], cands, M.pair_features)
        assert np.allclose(M.pair_proba(PX), case["pair_probabilities"], atol=1e-9)


def test_find_matches_shape():
    out = M.find_matches("FieldPonds", "M", 18.3, 10.3, 18.8, 3)
    assert out["verdict"] in M.verdict_states and out["verdict_detail"] and len(out["candidates"]) == 3
    ps = [c["pair_probability"] for c in out["candidates"]]
    assert ps == sorted(ps, reverse=True) and 0 <= out["binary_probability"] <= 1
    c = out["candidates"][0]
    assert set(c["delta"]) == {"weight", "tail_length", "total_length"} and isinstance(c["site_match"], bool)


def test_decision_rule():
    lo, hi = M.threshold - 0.01, M.threshold + 0.01
    plo, phi = M.pair_threshold - 0.01, M.pair_threshold + 0.01
    assert M.decide(hi, phi) == "likely recapture"
    assert M.decide(lo, plo) == "likely new animal"
    assert M.decide(hi, plo) == M.decide(lo, phi) == "needs review"


def test_dataset_spans_2020_to_2025():
    summary = M.summary()
    assert summary["year_min"] == 2020 and summary["year_max"] == 2025
    assert summary["total_captures"] > 2000


def test_validation():
    for args in [("Nope", "M", 10, 8, 16), ("Golf", "X", 10, 8, 16), ("Golf", "M", 10, 16, 8)]:
        try:
            M.find_matches(*args)
        except ValueError:
            continue
        raise AssertionError(f"should fail: {args}")


def test_optional_fields():
    base = M.find_matches("Golf", "M", 14.8, 9.9, 17.4, 3)
    vie = M.hist.dropna(subset=["VIE"]).iloc[0]["VIE"]
    out = M.find_matches("Golf", "M", 14.8, 9.9, 17.4, 3, vie_tag=vie.lower(), capture_date="2020-03-21")
    # optional fields never change the model outputs
    assert out["verdict"] == base["verdict"] and out["binary_probability"] == base["binary_probability"]
    assert out["field_evidence"]["vie"]["tag"] == vie and out["field_evidence"]["notes"]
    assert all("date_note" in c for c in out["candidates"])
    for bad in [dict(vie_tag="ABC"), dict(vie_tag="AB1C"), dict(capture_date="not a date")]:
        try:
            M.find_matches("Golf", "M", 14.8, 9.9, 17.4, 3, **bad)
        except ValueError:
            continue
        raise AssertionError(f"should fail: {bad}")
    assert M.vie_lookup(vie)["exact_total"] >= 1


def test_pair_score_not_driven_by_capture_count():
    """Regression: an earlier pair model scored candidates by their capture count (label leakage)."""
    from salamander.features import build_pair_features
    q = M.build_query_features("Golf", "M", 14.8, 9.9, 17.4).iloc[0]
    p = M.pair_proba(build_pair_features(q, M.profiles, M.pair_features))
    by_count = pd.Series(p).groupby(M.profiles["capture_count"].clip(upper=6).to_numpy()).mean()
    assert by_count.max() < 3 * by_count.min(), by_count.to_dict()
    assert "capture_count_difference" not in M.pair_features


def test_verdicts_can_be_new():
    """With thresholds tuned for the real roster, 'likely new animal' must be reachable."""
    verdicts = set()
    for _, r in M.hist.dropna(subset=["Weight", "Tail Length", "Total Length"]).sample(150, random_state=3).iterrows():
        if r["Total Length"] > r["Tail Length"]:
            verdicts.add(M.find_matches(r["Site"], r["Sex"], r["Weight"], r["Tail Length"], r["Total Length"], 1)["verdict"])
    assert "likely new animal" in verdicts and "likely recapture" in verdicts


def test_mcp_server_tools():
    """The server (what the frontend actually calls) exposes the model and returns the same numbers."""
    import asyncio
    from salamander import server
    tools = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert {"find_matches", "lookup_vie", "get_capture_history", "get_dataset_summary"} <= tools
    direct = server.find_matches("Golf", "M", 14.8, 9.9, 17.4, 3)
    assert direct["binary_probability"] == M.find_matches("Golf", "M", 14.8, 9.9, 17.4, 3)["binary_probability"]


# --------------------------------------------------------------- photo matcher (torch-free parts)
def test_clean_image_applies_exif_rotation():
    """The 'some images are rotated' fix: EXIF orientation 6 must swap width/height on load."""
    import io
    from PIL import Image
    from salamander.photo import clean_image
    im = Image.new("RGB", (40, 20), "white")          # stored landscape
    exif = im.getexif(); exif[274] = 6                 # tag 274 = Orientation, 6 = rotate for display
    buf = io.BytesIO(); im.save(buf, "JPEG", exif=exif); buf.seek(0)
    assert clean_image(Image.open(buf)).size == (20, 40)


def test_photo_gallery_similarity():
    from salamander.photo import PhotoGallery, _l2
    emb = _l2(np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float))
    g = PhotoGallery(emb, np.array(["A", "A", "B"], dtype=object))
    q = _l2(np.array([[1, 0.05, 0]], dtype=float))     # closest to A's first vector
    sim = g.similarity_by_animal(q)
    assert set(sim) == {"A", "B"} and sim["A"] > sim["B"]
    assert g.has("A") and not g.has("C")


def test_find_matches_photo_fields_without_photo():
    """Candidates carry a reference thumbnail and measurement ranges; no query photo => photo path is off."""
    out = M.find_matches("FieldPonds", "M", 18.3, 10.3, 18.8, 5)
    assert out["photo_used"] is False and out["fusion_weight"] == 0.0
    for c in out["candidates"]:
        assert {"photo_similarity", "thumb", "weight_range", "tail_range", "total_range"} <= set(c)
        assert c["photo_similarity"] is None
    if M.photo_gallery is not None:                     # gallery shipped -> at least one thumbnail
        assert out["photo_available"] and any(c["thumb"] for c in out["candidates"])


def test_candidates_restricted_to_site():
    """Default: candidates are the animal's own survey site (recaptures never change site in this data)."""
    out = M.find_matches("FieldPonds", "M", 18.3, 10.3, 18.8, 5)
    assert out["same_site_only"] and out["n_candidates_at_site"] > 0
    assert all(c["site"] == "FieldPonds" for c in out["candidates"])
    assert out["match_strength"] in {"strong", "moderate", "weak"}
    wide = M.find_matches("FieldPonds", "M", 18.3, 10.3, 18.8, 5, same_site_only=False)
    assert wide["n_candidates_at_site"] >= out["n_candidates_at_site"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all tests passed")
