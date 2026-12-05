"""Model service for the salamander recapture matcher.

Loads the portable export in ``model/export/`` (made once from the joblib by
``scripts/export_model.py``; needs only numpy + pandas, so it runs on Python
3.14) and exposes the same logic
the notebook's ``find_matches_combined`` used:

    new capture -> engineered features -> binary recapture model  -> P(recapture)
                                       -> pairwise identity model -> P(same animal)
                                          for every known salamander profile

    binary >= threshold AND best pair >= pair_threshold -> likely recapture
    neither                                              -> likely new animal
    otherwise                                            -> needs review

Only the MCP server imports this module; the Streamlit app never touches the
model directly (it calls the server's tools instead).

NOTE: the notebook that originally built the features is not in the repo, so
``build_query_features`` / ``pair_features_for`` re-implement it from the saved
bundle (ref distributions, age-class edges, profile columns). tests/test_core.py
checks the rebuilt features against the ones stored in the bundle.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = REPO_ROOT / "model" / "export"

REF_COLS = ["Weight", "SVL", "Total Length", "Tail Length", "cond"]


class HGBTrees:
    """Pure-NumPy predictor for an exported sklearn HistGradientBoostingClassifier (binary)."""

    def __init__(self, path: Path) -> None:
        z = np.load(path)
        self.o, self.f, self.t, self.ml = z["offs"], z["feat"], z["thr"], z["mleft"]
        self.l, self.r, self.v, self.leaf = z["left"], z["right"], z["val"], z["leaf"]
        self.baseline = float(z["baseline"][0])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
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


class SalamanderModel:
    def __init__(self, export_dir: Path = EXPORT_DIR) -> None:
        m = json.loads((export_dir / "meta.json").read_text())
        self._bin_trees = HGBTrees(export_dir / "binary_trees.npz")
        self._pair_trees = HGBTrees(export_dir / "pair_trees.npz")
        self.profiles: pd.DataFrame = pd.read_csv(export_dir / "profiles.csv")
        self.hist: pd.DataFrame = pd.read_csv(export_dir / "hist.csv", parse_dates=["Date_dt"])
        self.ref: dict = {tuple(k.split("|")): v for k, v in m["ref"].items()}
        self.edges: dict = m["edges"]
        self.feats: list[str] = m["feats"]
        self.pair_features: list[str] = m["pair_features"]
        self.threshold = float(m["threshold"])
        self.pair_threshold = float(m["pair_threshold"])
        self.verdict_states: list[str] = m["verdict_states"]
        self._cat_cols = m["binary_cat_cols"]
        self._cat_maps = [{c: i for i, c in enumerate(cats)} for cats in m["binary_categories"]]
        self._num_cols = m["binary_num_cols"]
        self._medians = np.array(m["binary_medians"], dtype=float)
        self._ref_fallback = {c: self.hist[c].dropna().to_numpy() for c in REF_COLS if c in self.hist}

    # ----------------------------------------------- the two exported models
    def binary_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Ordinal-encode Site/Sex (unknown -> -1), median-impute, run the trees."""
        enc = [X[c].map(mp).fillna(-1).to_numpy(dtype=float) for c, mp in zip(self._cat_cols, self._cat_maps)]
        num = X[self._num_cols].to_numpy(dtype=float)
        num = np.where(np.isnan(num), self._medians, num)
        return self._bin_trees.predict_proba(np.column_stack(enc + [num]))

    def pair_proba(self, PX: pd.DataFrame) -> np.ndarray:
        return self._pair_trees.predict_proba(PX[self.pair_features].to_numpy(dtype=float))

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
            "year_min": int(dt.dt.year.min()),
            "year_max": int(dt.dt.year.max()),
            "binary_threshold": self.threshold,
            "pair_threshold": self.pair_threshold,
            "decision_rule": "binary AND pairwise",
            "ranges": self.ranges(),
        }

    # -------------------------------------------------------------- features
    def build_query_features(self, site: str, sex: str, weight: float,
                             tail: float, total: float) -> pd.DataFrame:
        svl = total - tail
        x = {"Weight": weight, "SVL": svl, "Total Length": total, "Tail Length": tail}
        row: dict = {
            "Site": site, "Sex": sex, **x,
            "tail_ratio": tail / total,
            "cond": weight / svl ** 3,
            "w_per_len": weight / total,
        }
        edges = self.edges.get(sex)
        row["age_class"] = float(np.digitize(svl, edges)) if edges is not None else np.nan
        ref = self.ref.get((site, sex), self._ref_fallback)
        for c in REF_COLS:
            a = np.asarray(ref[c], dtype=float)
            v = row[c]
            row[f"{c}_z"] = (v - a.mean()) / a.std(ddof=1)
            row[f"{c}_pct"] = float((a <= v + 1e-9).mean())
        row["Weight_log"] = np.log1p(weight)
        row["SVL_log"] = np.log1p(svl)
        row["Total_log"] = np.log1p(total)
        row["Weight_SVL_ratio"] = weight / svl
        row["Tail_Total_ratio"] = tail / total
        row["Weight_missing"] = row["SVL_missing"] = row["Tail_missing"] = 0
        row["capture_missing_count"] = 0
        return pd.DataFrame([row])[self.feats]

    def pair_features_for(self, q: pd.Series) -> pd.DataFrame:
        p = self.profiles
        W, S = p["Weight_median"].to_numpy(), p["SVL_median"].to_numpy()
        T, TL = p["Tail Length_median"].to_numpy(), p["Total Length_median"].to_numpy()
        d = {
            "weight_difference": np.abs(q["Weight"] - W),
            "svl_difference": np.abs(q["SVL"] - S),
            "tail_difference": np.abs(q["Tail Length"] - T),
            "total_difference": np.abs(q["Total Length"] - TL),
            "tail_ratio_difference": np.abs(q["tail_ratio"] - T / TL),
            "condition_difference": np.abs(q["cond"] - W / S ** 3),
        }
        d["weight_percent_difference"] = d["weight_difference"] / W
        d["svl_percent_difference"] = d["svl_difference"] / S
        d["same_site"] = (p["Site"].to_numpy() == q["Site"]).astype(float)
        d["same_sex"] = (p["Sex"].to_numpy() == q["Sex"]).astype(float)
        d["capture_count_difference"] = p["capture_count"].to_numpy() - 1.0
        d["candidate_weight_spread"] = (p["Weight_max"] - p["Weight_min"]).to_numpy()
        d["candidate_svl_spread"] = (p["SVL_max"] - p["SVL_min"]).to_numpy()
        d["candidate_tail_spread"] = (p["Tail Length_max"] - p["Tail Length_min"]).to_numpy()
        d["candidate_weight_trend"] = p["Weight_trend"].to_numpy()
        d["candidate_svl_trend"] = p["SVL_trend"].to_numpy()
        return pd.DataFrame(d)[self.pair_features]

    # ------------------------------------------------------------- inference
    def validate(self, site, sex, weight, tail, total) -> None:
        if site not in self.sites:
            raise ValueError(f"Unknown site '{site}'. Known sites: {', '.join(self.sites)}")
        if sex not in self.sexes:
            raise ValueError("Sex must be 'M' or 'F'")
        if min(weight, tail, total) <= 0:
            raise ValueError("Weight, tail length and total length must be positive")
        if total <= tail:
            raise ValueError("Total length must be larger than tail length (SVL = total - tail)")

    # ------------------------------------------------------ optional evidence
    @staticmethod
    def clean_vie(tag: str | None) -> str | None:
        if tag is None or not str(tag).strip():
            return None
        t = str(tag).strip().upper()
        if not re.fullmatch(r"[A-Z]{4}", t):
            raise ValueError("VIE tag must be 4 color letters, e.g. PBBP")
        return t

    def vie_lookup(self, tag: str, site: str | None = None) -> dict:
        """Animals on record carrying this exact VIE tag, and ones one letter away (reader errors)."""
        tag = self.clean_vie(tag)
        if tag is None:
            raise ValueError("A VIE tag is required")
        v = self.hist.dropna(subset=["VIE"]).copy()
        v["_v"] = v["VIE"].astype(str).str.strip().str.upper()

        def summarize(sub: pd.DataFrame) -> list[dict]:
            out = []
            for sid, g in sub.sort_values("Date_dt").groupby("Salamander ID"):
                last = g.iloc[-1]
                out.append({"salamander_id": sid, "site": last["Site"], "sex": last["Sex"],
                            "captures_with_tag": int(len(g)), "same_site": bool(site and last["Site"] == site),
                            "last_seen": pd.Timestamp(last["Date_dt"]).strftime("%d-%b-%Y")})
            out.sort(key=lambda d: (not d["same_site"], d["salamander_id"]))
            return out

        exact = v[v["_v"] == tag]
        near = v[v["_v"].map(lambda x: len(x) == len(tag) and sum(a != b for a, b in zip(x, tag)) == 1)]
        near = near[~near["Salamander ID"].isin(exact["Salamander ID"])]
        ex, nr = summarize(exact), summarize(near)
        return {"tag": tag, "exact": ex[:8], "exact_total": len(ex), "near": nr[:8], "near_total": len(nr)}

    def _date_notes(self, capture: pd.Timestamp, cands: list[dict]) -> None:
        for c in cands:
            g = self.hist[self.hist["Salamander ID"] == c["salamander_id"]]["Date_dt"].dropna()
            if g.empty:
                continue
            first, last = g.min(), g.max()
            if capture < first:
                c["date_note"] = f"Captured {(first - capture).days} days before this animal's first record"
            elif capture <= last:
                c["date_note"] = "Falls within this animal's recorded period"
            else:
                c["date_note"] = f"{(capture - last).days} days after this animal's last record"

    def find_matches(self, site: str, sex: str, weight: float, tail: float,
                     total: float, k: int = 3, vie_tag: str | None = None,
                     capture_date: str | None = None) -> dict:
        self.validate(site, sex, weight, tail, total)
        vie_tag = self.clean_vie(vie_tag)
        cdate = None
        if capture_date:
            try:
                cdate = pd.Timestamp(capture_date)
            except Exception:
                raise ValueError("capture_date must look like YYYY-MM-DD") from None
        feats = self.build_query_features(site, sex, weight, tail, total)
        q = feats.iloc[0]

        p_binary = float(self.binary_proba(feats)[0])
        pair_p = self.pair_proba(self.pair_features_for(q))

        order = np.argsort(-pair_p)[: max(1, int(k))]
        cands = []
        for rank, i in enumerate(order, start=1):
            r = self.profiles.iloc[i]
            cands.append({
                "rank": rank,
                "salamander_id": r["Salamander ID"],
                "site": r["Site"], "sex": r["Sex"],
                "weight": float(r["Weight"]), "tail_length": float(r["Tail Length"]),
                "total_length": float(r["Total Length"]), "svl": float(r["SVL"]),
                "last_seen": f"{r['Date']} {int(r['Year'])}",
                "capture_count": int(r["capture_count"]),
                "weight_range": [float(r["Weight_min"]), float(r["Weight_max"])],
                "pair_probability": float(pair_p[i]),
            })

        best = float(pair_p[order[0]])
        binary_recap = p_binary >= self.threshold
        strong = best >= self.pair_threshold
        if binary_recap and strong:
            verdict = "likely recapture"
        elif not binary_recap and not strong:
            verdict = "likely new animal"
        else:
            verdict = "needs review"
        evidence: list[dict] = []
        vie = None
        if vie_tag:
            vie = self.vie_lookup(vie_tag, site)
            ids = {c["salamander_id"] for c in cands}
            hits = {e["salamander_id"] for e in vie["exact"]}
            for c in cands:
                c["vie_match"] = c["salamander_id"] in hits
            if cands[0]["vie_match"]:
                evidence.append({"level": "agree", "text": f"VIE tag {vie_tag} is on record for the best candidate, {cands[0]['salamander_id']}."})
            elif ids & hits:
                evidence.append({"level": "info", "text": f"VIE tag {vie_tag} is on record for {', '.join(sorted(ids & hits))}, which is a candidate but not the top match."})
            elif vie["exact_total"]:
                who = ", ".join(e["salamander_id"] for e in vie["exact"][:4])
                lvl = "conflict" if verdict == "likely new animal" else "info"
                evidence.append({"level": lvl, "text": f"VIE tag {vie_tag} is on record for {vie['exact_total']} other animal(s) ({who}), none of them in the top candidates."})
            else:
                evidence.append({"level": "info", "text": f"No animal on record carries VIE tag {vie_tag}."})
            if vie["near_total"] and not vie["exact_total"]:
                evidence.append({"level": "info", "text": f"{vie['near_total']} animal(s) carry a tag one letter away; check for a misread color."})
            evidence.append({"level": "note", "text": "VIE tags in this dataset are not unique and some animals were logged with more than one, so this is supporting evidence only."})
        if cdate is not None:
            self._date_notes(cdate, cands)
        return {
            "field_evidence": {"vie": vie, "capture_date": cdate.strftime("%Y-%m-%d") if cdate is not None else None, "notes": evidence},
            "verdict": verdict,
            "binary_probability": p_binary,
            "binary_threshold": self.threshold,
            "binary_recap": bool(binary_recap),
            "pair_probability": best,
            "pair_threshold": self.pair_threshold,
            "strong_pair_match": bool(strong),
            "combined_score": p_binary * best,
            "best_candidate": cands[0]["salamander_id"],
            "derived": {"svl": float(q["SVL"]), "tail_ratio": float(q["tail_ratio"]),
                        "condition": float(q["cond"]), "age_class": float(q["age_class"])},
            "candidates": cands,
        }

    def capture_history(self, salamander_id: str) -> dict:
        h = self.hist[self.hist["Salamander ID"] == salamander_id].sort_values("Date_dt")
        if h.empty:
            raise ValueError(f"No captures on record for '{salamander_id}'")
        rows = [{
            "date": pd.Timestamp(r["Date_dt"]).strftime("%Y-%m-%d") if pd.notna(r["Date_dt"]) else "Unknown",
            "site": r["Site"], "sex": r["Sex"],
            "weight": None if pd.isna(r["Weight"]) else float(r["Weight"]),
            "svl": None if pd.isna(r["SVL"]) else float(r["SVL"]),
            "tail_length": None if pd.isna(r["Tail Length"]) else float(r["Tail Length"]),
            "total_length": None if pd.isna(r["Total Length"]) else float(r["Total Length"]),
        } for _, r in h.iterrows()]
        return {"salamander_id": salamander_id, "captures": rows}
