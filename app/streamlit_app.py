"""Salamander Match Finder: Streamlit frontend (for field / lab staff).

The app never runs the model itself. It sends the new capture to the MCP server
(src/salamander/server.py) and shows the answer in plain language: is this a returning
salamander or a new one, which recorded animals are the closest matches, and their photos
to compare by eye. All the modelling lives behind the server.

Run from the repo root:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
import sys
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from mcp_client import MCPBridge, MCPError  # noqa: E402
from styles import build_css, data_uri, hero_html  # noqa: E402

PROCESSED = APP_DIR.parent / "data" / "processed"

st.set_page_config(page_title="Salamander Match Finder", page_icon=":material/eco:", layout="wide")
st.markdown(build_css(), unsafe_allow_html=True)


def thumb_bytes(rel: str | None) -> bytes | None:
    if not rel:
        return None
    p = PROCESSED / rel
    return p.read_bytes() if p.exists() else None


def thumb_uri(rel: str | None) -> str | None:
    image = thumb_bytes(rel)
    return "data:image/jpeg;base64," + base64.b64encode(image).decode() if image else None


@st.dialog("Compare back patterns", width="large")
def show_photo_comparison(capture_photo: bytes, match_photo: bytes, match_id: str) -> None:
    capture, match = st.columns(2)
    capture.image(capture_photo, caption="This capture", use_container_width=True)
    match.image(match_photo, caption=f"Closest match · {match_id}", use_container_width=True)


# --------------------------------------------------------------------- MCP
@st.cache_resource(show_spinner="Starting the salamander matcher…")
def get_bridge() -> MCPBridge:
    return MCPBridge().connect()


def call_tool(name: str, args: dict | None = None):
    try:
        return get_bridge().call(name, args)
    except MCPError as e:
        if str(e).startswith("MCP call failed"):
            get_bridge.clear()
            return get_bridge().call(name, args)
        raise


try:
    bridge = get_bridge()
    summary = call_tool("get_dataset_summary")
except Exception as e:
    st.error(f"Could not start the matcher: {e}")
    st.stop()

# -------------------------------------------------------------------- hero
st.markdown(hero_html(), unsafe_allow_html=True)
st.write("")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Salamanders on record", f"{summary['unique_animals']:,}")
k2.metric("Captures logged", f"{summary['total_captures']:,}")
k3.metric("Survey sites", len(summary["sites"]))
k4.metric("Animals with a photo", f"{summary.get('photo_animals', 0):,}")

# -------------------------------------------------------------------- form
st.markdown("### :material/edit_note: Log a new capture")
st.caption("Fill in the measurements, then press **Find matches**. A photo is optional but makes the final "
           "check much easier.")
R = summary["ranges"]
with st.form("capture_form"):
    c1, c2, c3 = st.columns([2, 1.5, 1.5])
    site = c1.selectbox("Survey site", summary["sites"], index=None, placeholder="Where was it caught?")
    sex = c2.selectbox("Sex", ["M", "F"], index=None, placeholder="Male or female",
                       format_func=lambda s: {"M": "Male", "F": "Female"}[s])
    top_k = c3.selectbox("Matches to show", [3, 5], format_func=lambda n: f"Top {n}")
    c4, c5, c6 = st.columns(3)
    weight = c4.number_input("Weight (g)", value=None, min_value=0.0, step=0.1, format="%.1f", placeholder="e.g. 18.3",
                             help=f"Typical range on record: {R['Weight'][0]:.1f} – {R['Weight'][1]:.1f}")
    tail = c5.number_input("Tail length (cm)", value=None, min_value=0.0, step=0.1, format="%.2f", placeholder="e.g. 10.40",
                           help=f"Typical range on record: {R['Tail Length'][0]:.1f} – {R['Tail Length'][1]:.1f}")
    total = c6.number_input("Total length (cm)", value=None, min_value=0.0, step=0.1, format="%.2f", placeholder="e.g. 18.20",
                            help=f"Typical range on record: {R['Total Length'][0]:.1f} – {R['Total Length'][1]:.1f}")
    photo_up = st.file_uploader("Photo of the salamander's back (optional)", type=["jpg", "jpeg", "png"],
                                help="Used so you can compare the back pattern against the closest matches. "
                                     "Sideways phone photos are fine.")
    with st.expander("More details (optional): VIE tag, date, notes"):
        o1, o2 = st.columns(2)
        vie_in = o1.text_input("VIE tag", max_chars=4, placeholder="e.g. PBBP",
                               help="4 colour letters. Checked against the records to help confirm identity.")
        date_in = o2.date_input("Capture date", value=None, format="YYYY-MM-DD")
        notes_in = st.text_area("Notes", placeholder="e.g. broken tail", height=70)
    submitted = st.form_submit_button(":material/search: Find matches", type="primary")

if submitted:
    missing = [n for n, v in [("site", site), ("sex", sex), ("weight", weight),
                              ("tail length", tail), ("total length", total)] if v is None]
    if missing:
        st.warning("Please fill in: " + ", ".join(missing))
    else:
        q = {"site": site, "sex": sex, "weight": float(weight), "tail_length": float(tail),
             "total_length": float(total), "top_k": int(top_k)}
        if vie_in.strip():
            q["vie_tag"] = vie_in.strip().upper()
        if date_in:
            q["capture_date"] = date_in.isoformat()
        extras = {"notes": notes_in.strip(), "photo_bytes": photo_up.getvalue() if photo_up else None}
        try:
            with st.spinner("Checking the records…"):
                st.session_state["result"] = call_tool("find_matches", q)
                st.session_state["query"] = q
                st.session_state["extras"] = extras
        except MCPError as e:
            st.session_state.pop("result", None)
            st.error(str(e))

# ----------------------------------------------------------------- results
st.markdown("### :material/travel_explore: Result")
res, q = st.session_state.get("result"), st.session_state.get("query")
ex = st.session_state.get("extras", {})

if not res:
    st.markdown(
        f'<div class="empty"><img src="{data_uri("salamander_log.jpg")}" alt="Fire salamander on a log"/>'
        "<div><b>Nothing checked yet.</b><br>Enter a capture above and press <b>Find matches</b>. "
        "You&rsquo;ll get a plain answer &mdash; returning salamander, new one, or worth a closer look &mdash; "
        "with the closest animals on record and their photos to compare.</div></div>",
        unsafe_allow_html=True)
    st.stop()

cands = res["candidates"]
best = cands[0] if cands else None
site_name = res.get("site", q["site"])
n_site = res.get("n_candidates_at_site", 0)

# ---- plain-language verdict ------------------------------------------------
VERDICT = {
    "likely recapture": ("recap", "✓", "Likely a returning salamander"),
    "likely new animal": ("new", "+", "Likely a new salamander"),
    "needs review": ("review", "!", "Worth a closer look"),
}
cls, icon, title = VERDICT[res["verdict"]]
bc = res.get("best_candidate")
if res["verdict"] == "likely recapture":
    why = (f"Its measurements closely match <b>{escape(str(bc))}</b>, already recorded at {escape(site_name)}. "
           "Compare the back-pattern photos below to confirm.")
elif res["verdict"] == "likely new animal":
    why = (f"No close measurement match among the {n_site} salamanders recorded at {escape(site_name)}. "
           "It may be a new individual — check the photo and any VIE tag.")
else:
    why = (f"There is a possible match (<b>{escape(str(bc))}</b>) but the measurements aren&rsquo;t conclusive. "
           "Compare the photos and the VIE tag before deciding.")
st.markdown(f'<div class="verdict {cls}"><div class="v-dot">{icon}</div><div><div class="v-title">{title}</div>'
            f'<div class="v-sub">{why}</div></div></div>', unsafe_allow_html=True)

# ---- side-by-side photo comparison ----------------------------------------
if best:
    st.markdown("#### Compare the back patterns")
    cc = st.columns([1, 1, 2])
    capture_photo = ex.get("photo_bytes")
    if capture_photo:
        cc[0].image(capture_photo, caption="This capture", use_container_width=True)
    else:
        cc[0].markdown('<div class="photo-ph">No photo uploaded</div>', unsafe_allow_html=True)
    bphoto = thumb_bytes(best.get("thumb"))
    if bphoto:
        cc[1].image(bphoto, caption=f"Closest match · {best['salamander_id']}", use_container_width=True)
    else:
        cc[1].markdown('<div class="photo-ph">No photo on file<br>for the closest match</div>', unsafe_allow_html=True)
    tip = ("Look at the yellow spot pattern on the back — it stays the same for life. If the two patterns match, "
           "it&rsquo;s the same animal; if not, log it as new.")
    cc[2].markdown(f'<div class="card"><div class="k">How to decide</div>'
                   f'<div class="meta" style="font-size:15px">{tip}</div></div>', unsafe_allow_html=True)
    cc[2].markdown('<div style="height:0.5rem"></div>', unsafe_allow_html=True)
    if capture_photo and bphoto:
        if cc[2].button("Compare photos side by side", key="compare_photos", use_container_width=True):
            show_photo_comparison(capture_photo, bphoto, best["salamander_id"])
    else:
        cc[2].button("Compare photos side by side", key="compare_photos",
                     disabled=True, use_container_width=True)
        cc[2].caption("A capture photo and a closest-match photo are both needed to compare.")
    st.caption("The matcher ranks animals by body measurements only. The back-pattern photo is the reliable way to "
               "confirm identity, so the final call is yours.")
    st.write("")

# ---- closeness helpers -----------------------------------------------------
def closeness(value, lo, hi):
    if lo <= value <= hi:
        return "within range", "ok"
    span = max(hi - lo, 1e-6)
    off = (lo - value) / span if value < lo else (value - hi) / span
    return ("just outside", "warn") if off <= 0.5 else ("different", "bad")


def range_bar(label, value, lo, hi, unit):
    pad = max((hi - lo) * 0.4, abs(value) * 0.05, 0.5)
    left, right = min(lo, value) - pad, max(hi, value) + pad
    span = right - left
    bl, bw = (lo - left) / span * 100, max((hi - lo) / span * 100, 1.5)
    mk = (value - left) / span * 100
    word, tone = closeness(value, lo, hi)
    return (f'<div class="rb"><div class="rb-top"><span>{label}</span>'
            f'<span class="rb-val {tone}">{value:.1f} {unit} · {word}</span></div>'
            f'<div class="rb-track"><div class="rb-band" style="left:{bl:.1f}%;width:{bw:.1f}%"></div>'
            f'<div class="rb-mark" style="left:{mk:.1f}%"></div></div>'
            f'<div class="rb-scale">recorded range {lo:.1f}–{hi:.1f}</div></div>')


def within_count(c):
    return sum([closeness(q["weight"], *c["weight_range"])[1] == "ok",
                closeness(q["tail_length"], *c["tail_range"])[1] == "ok",
                closeness(q["total_length"], *c["total_range"])[1] == "ok"])

# ---- best match detail -----------------------------------------------------
if best:
    st.markdown(f"#### Closest match: {best['salamander_id']}")
    sex_l = "Male" if best["sex"] == "M" else "Female"
    seen = f'{best["capture_count"]} time{"s" if best["capture_count"] != 1 else ""}'
    chips = ' <span class="chip o">VIE tag matches</span>' if best.get("vie_match") else ""
    st.markdown(
        f'<div class="card"><div class="meta" style="font-size:15px">'
        f'Recorded at <b>{escape(best["site"])}</b> · {sex_l} · seen {seen} · last seen {escape(best["last_seen"])}{chips}</div>'
        f'{range_bar("Weight", q["weight"], *best["weight_range"], "g")}'
        f'{range_bar("Tail length", q["tail_length"], *best["tail_range"], "cm")}'
        f'{range_bar("Total length", q["total_length"], *best["total_range"], "cm")}'
        f'<div class="meta">{within_count(best)} of 3 measurements fall within this animal&rsquo;s recorded range.</div>'
        f'</div>', unsafe_allow_html=True)
    if best.get("date_note"):
        st.caption("Date check: " + best["date_note"])
    st.write("")

# ---- field evidence (VIE / notes) -----------------------------------------
fe = res.get("field_evidence") or {}
if fe.get("notes") or fe.get("capture_date") or ex.get("notes"):
    ICON = {"agree": "✓", "conflict": "!", "info": "•", "note": "–"}
    lis = "".join(f'<li class="e-{n["level"]}"><span>{ICON[n["level"]]}</span>{escape(n["text"])}</li>'
                  for n in fe.get("notes", []))
    facts = " · ".join(x for x in [
        f"Captured <b>{escape(fe['capture_date'])}</b>" if fe.get("capture_date") else "",
        f"Notes: {escape(ex['notes'])}" if ex.get("notes") else ""] if x)
    st.markdown(f'<div class="card evi"><div class="k">Tag &amp; date check</div>'
                f'{f"<div class=meta-line>{facts}</div>" if facts else ""}<ul>{lis}</ul></div>', unsafe_allow_html=True)
    st.write("")

# ---- other candidates + history -------------------------------------------
label = "Other close matches" if len(cands) > 1 else "Matches"
t_more, t_hist = st.tabs([label, "Sighting history"])
with t_more:
    if len(cands) <= 1:
        st.caption("No other close matches at this site.")
    for c in cands[1:]:
        sex_l = "Male" if c["sex"] == "M" else "Female"
        uri = thumb_uri(c.get("thumb"))
        img = (f'<img src="{uri}" style="width:72px;height:72px;object-fit:cover;border-radius:10px;margin:0 10px 0 2px"/>'
               if uri else '<div class="photo-mini">no photo</div>')
        chips = ' <span class="chip o">VIE matches</span>' if c.get("vie_match") else ""
        date_line = f'<div class="meta">{escape(c["date_note"])}</div>' if c.get("date_note") else ""
        st.markdown(
            f'<div class="cand"><div class="rank">{c["rank"]}</div>{img}<div>'
            f'<div class="cid">{escape(c["salamander_id"])}{chips}</div>'
            f'<div class="meta"><b>{escape(c["site"])}</b> · {sex_l} · seen {c["capture_count"]}x · last {escape(c["last_seen"])}</div>'
            f'<div class="meta">{within_count(c)} of 3 measurements within range · '
            f'Weight {c["weight"]:.1f} · Tail {c["tail_length"]:.2f} · Total {c["total_length"]:.2f}</div>'
            f'{date_line}</div></div>', unsafe_allow_html=True)

with t_hist:
    if best:
        pick = st.selectbox("Show capture history for", [c["salamander_id"] for c in cands], key="hist_pick")
        try:
            hist = pd.DataFrame(call_tool("get_capture_history", {"salamander_id": pick})["captures"])
            show = hist.rename(columns={"date": "Date", "site": "Site", "sex": "Sex", "weight": "Weight",
                                        "svl": "Body length", "tail_length": "Tail", "total_length": "Total"})
            st.dataframe(show, hide_index=True, width="stretch")
            if len(hist) > 1 and hist["weight"].notna().sum() > 1:
                chart = hist.assign(date=pd.to_datetime(hist["date"], errors="coerce")).set_index("date")[["weight"]]
                st.caption("Weight over time")
                st.line_chart(chart, color="#BF4E14", height=200)
        except MCPError as e:
            st.error(str(e))

# ---- record + analyst details ---------------------------------------------
rec = pd.DataFrame([{
    "Date": q.get("capture_date", ""), "Site": q["site"], "Sex": q["sex"], "Weight": q["weight"],
    "VIE": q.get("vie_tag", ""), "Tail Length": q["tail_length"], "Total Length": q["total_length"],
    "Notes": ex.get("notes", ""), "Result": res["verdict"], "Closest match": res.get("best_candidate", "")}])
st.download_button(":material/download: Save this capture as a spreadsheet row (CSV)",
                   rec.to_csv(index=False), file_name="capture_record.csv", mime="text/csv")

with st.expander("Details for analysts (model scores)"):
    st.markdown(
        f"- **Decision rule:** a returning animal needs both a measurement match and agreement from the recapture model.\n"
        f"- **Recapture model** P(recapture) = **{res['binary_probability']*100:.0f}%** "
        f"(threshold {res['binary_threshold']*100:.0f}%).\n"
        f"- **Closest measurement match** score = **{res['pair_probability']*100:.0f}%** "
        f"(threshold {res['pair_threshold']*100:.0f}%) → {res['match_strength']} match.\n"
        f"- Candidates were limited to the **{n_site}** salamanders recorded at **{escape(site_name)}** "
        f"(recaptures in this dataset never change site).\n"
        f"- Measurement-based identification is weak on its own (see `docs/model_card.md`); the photo comparison "
        f"is the reliable confirmation step.")
    if res.get("photo_note"):
        st.caption(res["photo_note"])

st.markdown('<div class="footer">CMPSC 445 · Salamander Match Finder · measurements triage, photos confirm</div>',
            unsafe_allow_html=True)
