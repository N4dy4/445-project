"""Model service: the notebook's combined recapture matcher, runnable without scikit-learn.

Loads the portable export in ``models/export/`` (made from the notebook's joblib by
``scripts/export_model.py``) plus the cleaned data in ``data/processed/``:

    new capture -> engineered features -> binary recapture model  -> P(recapture)
                                       -> pairwise identity model -> P(same animal)
                                          for every known salamander profile

    binary >= threshold AND best pair >= pair_threshold -> likely recapture
    neither                                              -> likely new animal
    otherwise                                            -> needs review

This is the single place that turns raw measurements into a verdict. The MCP server exposes it
and the Streamlit app only renders what it returns.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import evidence
from .config import (CAPTURES, EXPORT_DIR, GALLERY_IMAGES, PHOTO_FUSION_WEIGHT, PHOTO_GALLERY,
                     PHOTO_MANIFEST, PHOTO_MATCH_THRESHOLD, PROFILES)
from .features import build_binary_features, build_pair_features
from .photo import PhotoGallery
from .trees import HGBTrees

VERDICT_DETAIL = {
    "likely recapture": "Both models agree this animal has been caught before.",
    "likely new animal": "Both models agree there is no strong match on record.",
    "needs review": "The models disagree. Check the VIE tag or photo before logging this animal.",
}


class SalamanderModel:
    def __init__(self, export_dir: Path = EXPORT_DIR, captures_path: Path = CAPTURES,
                 profiles_path: Path = PROFILES) -> None:
        m = json.loads((export_dir / "meta.json").read_text())
        self._bin_trees = HGBTrees(export_dir / "binary_trees.npz")
        self._pair_trees = HGBTrees(export_dir / "pair_trees.npz")
        self.profiles: pd.DataFrame = pd.read_csv(profiles_path)
        self.hist: pd.DataFrame = pd.read_csv(captures_path, parse_dates=["Date_dt"])
        # Training-time reference distributions and age cut points (sorted, as the notebook stores them).
        self.ref: dict = {tuple(k.split("|")): {c: np.sort(np.asarray(v, dtype=float)) for c, v in d.items()}
                          for k, d in m["ref"].items()}
        self.edges: dict = {k: np.asarray(v, dtype=float) for k, v in m["edges"].items()}
        self.feats: list[str] = m["feats"]
        self.pair_features: list[str] = m["pair_features"]
        self.threshold = float(m["threshold"])
        self.pair_threshold = float(m["pair_threshold"])
        self.verdict_states: list[str] = m["verdict_states"]
        self._cat_cols = m["binary_cat_cols"]
        self._cat_maps = [{c: i for i, c in enumerate(cats)} for cats in m["binary_categories"]]
        self._num_cols = m["binary_num_cols"]
        self._medians = np.array(m["binary_medians"], dtype=float)
        # Optional ResNet18 photo gallery (built by scripts/build_gallery.py). None if photos weren't built.
        self.photo_gallery = PhotoGallery.load(PHOTO_GALLERY)
        self.photo_fusion_weight = PHOTO_FUSION_WEIGHT
        self.photo_match_threshold = PHOTO_MATCH_THRESHOLD
        self.photo_thumbs: dict[str, str] = {}
        if PHOTO_MANIFEST.exists():
            man = pd.read_csv(PHOTO_MANIFEST)
            self.photo_thumbs = dict(zip(man["salamander_id"].astype(str), man["thumb"].astype(str)))

    # ----------------------------------------------- the two exported models
    def binary_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Ordinal-encode Site/Sex (unknown -> -1), median-impute, run the trees."""
        enc = [X[c].map(mp).fillna(-1).to_numpy(dtype=float) for c, mp in zip(self._cat_cols, self._cat_maps)]
        num = X[self._num_cols].to_numpy(dtype=float)
        num = np.where(np.isnan(num), self._medians, num)
        return self._bin_trees.predict_proba(np.column_stack(enc + [num]))

    def pair_proba(self, PX: pd.DataFrame) -> np.ndarray:
        return self._pair_trees.predict_proba(PX[self.pair_features].to_numpy(dtype=float))

    def decide(self, binary_probability: float, pair_probability: float) -> str:
        """AND rule with a needs-review band when the two models disagree."""
        binary_recap = binary_probability >= self.threshold
        strong_pair = pair_probability >= self.pair_threshold
        if binary_recap and strong_pair:
            return "likely recapture"
        if not binary_recap and not strong_pair:
            return "likely new animal"
        return "needs review"

    # ------------------------------------------------------------------ meta
    @property
    def sites(self) -> list[str]:
        return sorted(self.hist["Site"].dropna().unique().tolist())

    @property
    def sexes(self) -> list[str]:
        return ["F", "M"]

    def ranges(self) -> dict[str, list[float]]:
        return {c: [float(self.hist[c].min()), float(self.hist[c].max())]
                for c in ["Weight", "Tail Length", "Total Length"]}

    def summary(self) -> dict:
        dt = pd.to_datetime(self.hist["Date_dt"], errors="coerce")
        return {
            "unique_animals": int(self.hist["Salamander ID"].nunique()),
            "total_captures": int(len(self.hist)),
            "sites": self.sites,
            "sexes": self.sexes,
            "year_min": int(dt.dt.year.min()),
            "year_max": int(dt.dt.year.max()),
            "binary_threshold": self.threshold,
            "pair_threshold": self.pair_threshold,
            "decision_rule": "binary AND pairwise",
            "verdicts": VERDICT_DETAIL,
            "ranges": self.ranges(),
            "photo_available": self.photo_gallery is not None,
            "photo_animals": len(self.photo_gallery.animals) if self.photo_gallery else 0,
            "photo_match_threshold": self.photo_match_threshold,
        }

    # -------------------------------------------------------------- features
    def build_query_features(self, site: str, sex: str, weight: float, tail: float, total: float) -> pd.DataFrame:
        return build_binary_features(site, sex, weight, tail, total,
                                     ref=self.ref, edges=self.edges, feats=self.feats)

    def pair_features_for(self, q: pd.Series) -> pd.DataFrame:
        return build_pair_features(q, self.profiles, self.pair_features)

    # ------------------------------------------------------------ validation
    def validate(self, site, sex, weight, tail, total) -> None:
        if site not in self.sites:
            raise ValueError(f"Unknown site '{site}'. Known sites: {', '.join(self.sites)}")
        if sex not in self.sexes:
            raise ValueError("Sex must be 'M' or 'F'")
        if min(weight, tail, total) <= 0:
            raise ValueError("Weight, tail length and total length must be positive")
        if total <= tail:
            raise ValueError("Total length must be larger than tail length (SVL = total - tail)")

    # ------------------------------------------------- optional field evidence
    clean_vie = staticmethod(evidence.clean_vie)

    def vie_lookup(self, tag: str, site: str | None = None) -> dict:
        return evidence.vie_lookup(self.hist, tag, site)

    # ------------------------------------------------------------- photo signal
    def photo_scores(self, photo_path) -> tuple[dict[str, float] | None, str | None]:
        """Best ResNet18 cosine similarity of the query photo to each animal that has gallery photos.

        Returns (sim_by_animal, note). sim_by_animal is None when no gallery is built or torch is missing
        (the matcher then falls back to measurements only, with the reason in note).
        """
        if self.photo_gallery is None:
            return None, "No photo gallery is built; run scripts/build_gallery.py to enable photo matching."
        from .photo import embed_query, torch_available
        if not torch_available():
            return None, "PyTorch is not installed, so the photo was ignored (measurements only)."
        try:
            vecs = embed_query(photo_path)
        except Exception as e:  # unreadable upload, etc.
            return None, f"Could not read the photo ({e}); used measurements only."
        return self.photo_gallery.similarity_by_animal(vecs), None

    # ------------------------------------------------------------- inference
    def find_matches(self, site: str, sex: str, weight: float, tail: float,
                     total: float, k: int = 3, vie_tag: str | None = None,
                     capture_date: str | None = None, photo_path: str | None = None,
                     same_site_only: bool = True) -> dict:
        self.validate(site, sex, weight, tail, total)
        vie_tag = evidence.clean_vie(vie_tag)
        cdate = evidence.parse_date(capture_date)

        feats = self.build_query_features(site, sex, weight, tail, total)
        q = feats.iloc[0]
        p_binary = float(self.binary_proba(feats)[0])
        pair_p = self.pair_proba(self.pair_features_for(q))

        # Candidate pool. Recaptures are site-faithful: every multi-capture animal in this dataset was only ever
        # seen at one site, so restricting candidates to the same site loses no true match and drops the pool
        # from ~790 to ~150, which makes the shortlist far more relevant. Set same_site_only=False to search all.
        n = len(self.profiles)
        site_pool = np.arange(n)
        if same_site_only:
            same = (self.profiles["Site"].astype(str).to_numpy() == str(site))
            if same.any():
                site_pool = np.where(same)[0]

        # Photo signal (optional, experimental). Not shown in the app: on this dataset raw CNN embeddings do not
        # discriminate individuals (same-vs-different AUC ~0.5; see docs/model_card.md), so fusion_weight is 0.
        photo_sim = np.full(n, np.nan)
        photo_note = None
        photo_used = False
        if photo_path is not None:
            sim_by_animal, photo_note = self.photo_scores(photo_path)
            if sim_by_animal is not None:
                photo_used = True
                ids = self.profiles["Salamander ID"].astype(str).to_numpy()
                photo_sim = np.array([sim_by_animal.get(s, np.nan) for s in ids])

        w = self.photo_fusion_weight
        if photo_used:
            fused = np.where(np.isnan(photo_sim), (1 - w) * pair_p, (1 - w) * pair_p + w * photo_sim)
        else:
            fused = pair_p.astype(float)

        ranked = site_pool[np.argsort(-fused[site_pool], kind="stable")]
        order = ranked[: max(1, int(k))]
        cands = []
        for rank, i in enumerate(order, start=1):
            r = self.profiles.iloc[i]
            sid = str(r["Salamander ID"])
            cw, ct, ctl = float(r["Weight"]), float(r["Tail Length"]), float(r["Total Length"])
            ps = None if np.isnan(photo_sim[i]) else float(photo_sim[i])
            cands.append({
                "rank": rank,
                "salamander_id": r["Salamander ID"],
                "site": r["Site"], "sex": r["Sex"],
                "weight": cw, "tail_length": ct, "total_length": ctl, "svl": float(r["SVL"]),
                "last_seen": f"{r['Date']} {int(r['Year'])}",
                "capture_count": int(r["capture_count"]),
                "weight_range": [float(r["Weight_min"]), float(r["Weight_max"])],
                "tail_range": [float(r["Tail Length_min"]), float(r["Tail Length_max"])],
                "total_range": [float(r["Total Length_min"]), float(r["Total Length_max"])],
                "pair_probability": float(pair_p[i]),
                "photo_similarity": ps,
                "photo_match": bool(ps is not None and ps >= self.photo_match_threshold),
                "fused_score": float(fused[i]),
                "thumb": self.photo_thumbs.get(sid),
                "site_match": bool(r["Site"] == site), "sex_match": bool(r["Sex"] == sex),
                "delta": {"weight": cw - weight, "tail_length": ct - tail, "total_length": ctl - total},
            })

        best_pair = float(pair_p[order[0]]) if len(order) else 0.0
        best_photo = float(np.nanmax(photo_sim[site_pool])) if photo_used and not np.all(np.isnan(photo_sim[site_pool])) else None
        # Verdict stays on the binary + pair models. The photo only re-ranks candidates (when
        # fusion_weight > 0) and is shown for reference: raw ResNet18 cosine on these full-frame
        # photos does not discriminate individuals, so it must not drive the recapture decision.
        verdict = self.decide(p_binary, best_pair)
        # Plain-language strength of the best measurement match, for the biologist-facing UI.
        if best_pair >= self.pair_threshold:
            match_strength = "strong"
        elif best_pair >= self.pair_threshold - 0.10:
            match_strength = "moderate"
        else:
            match_strength = "weak"
        notes: list[dict] = []
        vie = None
        if vie_tag:
            vie = self.vie_lookup(vie_tag, site)
            notes = evidence.vie_notes(vie, vie_tag, cands, verdict)
        if cdate is not None:
            evidence.date_notes(self.hist, cdate, cands)
        return {
            "field_evidence": {"vie": vie, "capture_date": cdate.strftime("%Y-%m-%d") if cdate is not None else None, "notes": notes},
            "verdict": verdict,
            "verdict_detail": VERDICT_DETAIL[verdict],
            "binary_probability": p_binary,
            "binary_threshold": self.threshold,
            "binary_recap": bool(p_binary >= self.threshold),
            "pair_probability": best_pair,
            "pair_threshold": self.pair_threshold,
            "strong_pair_match": bool(best_pair >= self.pair_threshold),
            "match_strength": match_strength,
            "site": site,
            "same_site_only": bool(same_site_only),
            "n_candidates_at_site": int(len(site_pool)),
            "photo_used": photo_used,
            "photo_available": self.photo_gallery is not None,
            "photo_note": photo_note,
            "photo_similarity": best_photo,          # reference only; see photo_note / model card
            "fusion_weight": w if photo_used else 0.0,
            "combined_score": p_binary * best_pair,
            "best_candidate": cands[0]["salamander_id"] if cands else None,
            "derived": {"svl": float(q["SVL"]), "tail_ratio": float(q["tail_ratio"]),
                        "condition": float(q["cond"]), "age_class": float(q["age_class"])},
            "candidates": cands,
        }

    def capture_history(self, salamander_id: str) -> dict:
        h = self.hist[self.hist["Salamander ID"] == salamander_id].sort_values("Date_dt")
        if h.empty:
            raise ValueError(f"No captures on record for '{salamander_id}'")
        num = lambda v: None if pd.isna(v) else float(v)
        rows = [{
            "date": pd.Timestamp(r["Date_dt"]).strftime("%Y-%m-%d") if pd.notna(r["Date_dt"]) else "Unknown",
            "site": r["Site"], "sex": r["Sex"],
            "weight": num(r["Weight"]), "svl": num(r["SVL"]),
            "tail_length": num(r["Tail Length"]), "total_length": num(r["Total Length"]),
        } for _, r in h.iterrows()]
        return {"salamander_id": salamander_id, "captures": rows}
