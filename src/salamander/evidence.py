"""Optional field evidence (VIE tag, capture date). Never a model input: both would leak identity."""
from __future__ import annotations

import re

import pandas as pd


def clean_vie(tag: str | None) -> str | None:
    if tag is None or not str(tag).strip():
        return None
    t = str(tag).strip().upper()
    if not re.fullmatch(r"[A-Z]{4}", t):
        raise ValueError("VIE tag must be 4 color letters, e.g. PBBP")
    return t


def parse_date(text: str | None) -> pd.Timestamp | None:
    if not text:
        return None
    try:
        return pd.Timestamp(text)
    except Exception:
        raise ValueError("capture_date must look like YYYY-MM-DD") from None


def vie_lookup(captures: pd.DataFrame, tag: str, site: str | None = None) -> dict:
    """Animals on record carrying this exact VIE tag, and ones one letter away (reader errors)."""
    tag = clean_vie(tag)
    if tag is None:
        raise ValueError("A VIE tag is required")
    v = captures.dropna(subset=["VIE"]).copy()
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


def vie_notes(vie: dict, vie_tag: str, cands: list[dict], verdict: str) -> list[dict]:
    """Human-readable cross-check of a VIE tag against the ranked candidates. Mutates ``cands`` (vie_match)."""
    notes: list[dict] = []
    ids = {c["salamander_id"] for c in cands}
    hits = {e["salamander_id"] for e in vie["exact"]}
    for c in cands:
        c["vie_match"] = c["salamander_id"] in hits
    if cands[0]["vie_match"]:
        notes.append({"level": "agree", "text": f"VIE tag {vie_tag} is on record for the best candidate, {cands[0]['salamander_id']}."})
    elif ids & hits:
        notes.append({"level": "info", "text": f"VIE tag {vie_tag} is on record for {', '.join(sorted(ids & hits))}, which is a candidate but not the top match."})
    elif vie["exact_total"]:
        who = ", ".join(e["salamander_id"] for e in vie["exact"][:4])
        lvl = "conflict" if verdict == "likely new animal" else "info"
        notes.append({"level": lvl, "text": f"VIE tag {vie_tag} is on record for {vie['exact_total']} other animal(s) ({who}), none of them in the top candidates."})
    else:
        notes.append({"level": "info", "text": f"No animal on record carries VIE tag {vie_tag}."})
    if vie["near_total"] and not vie["exact_total"]:
        notes.append({"level": "info", "text": f"{vie['near_total']} animal(s) carry a tag one letter away; check for a misread color."})
    notes.append({"level": "note", "text": "VIE tags in this dataset are not unique and some animals were logged with more than one, so this is supporting evidence only."})
    return notes


def date_notes(captures: pd.DataFrame, capture: pd.Timestamp, cands: list[dict]) -> None:
    """Add ``date_note`` to each candidate: is the capture date before / within / after its recorded period?"""
    for c in cands:
        g = captures[captures["Salamander ID"] == c["salamander_id"]]["Date_dt"].dropna()
        if g.empty:
            continue
        first, last = g.min(), g.max()
        if capture < first:
            c["date_note"] = f"Captured {(first - capture).days} days before this animal's first record"
        elif capture <= last:
            c["date_note"] = "Falls within this animal's recorded period"
        else:
            c["date_note"] = f"{(capture - last).days} days after this animal's last record"
