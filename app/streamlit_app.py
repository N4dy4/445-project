"""Salamander Match Finder: Streamlit frontend.

The UI never loads or re-implements the model. It sends the raw capture to the MCP server
(src/salamander/server.py, spawned over stdio by app/mcp_client.py) and renders what comes back:
verdict, probabilities, ranked candidates, per-candidate deltas and field evidence.

Run from the repo root:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
import sys
import tempfile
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


def thumb_uri(rel: str | None) -> str | None:
    """Data URI for a candidate's reference photo (data/processed/gallery_images/...), or None."""
    if not rel:
        return None
    p = PROCESSED / rel
    if not p.exists():
        return None
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()

st.set_page_config(page_title="Salamander Match Finder", page_icon=":material/eco:", layout="wide")
st.markdown(build_css(), unsafe_allow_html=True)


# --------------------------------------------------------------------- MCP
@st.cache_resource(show_spinner="Starting the salamander MCP server…")
def get_bridge() -> MCPBridge:
    return MCPBridge().connect()


def call_tool(name: str, args: dict | None = None):
    """Call an MCP tool; reconnect once if the server process died."""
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
except Exception as e:  # server failed to start
    st.error(f"Could not start the MCP model server: {e}")
    st.stop()

# -------------------------------------------------------------------- hero
st.markdown(hero_html(), unsafe_allow_html=True)
st.write("")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Known salamanders", f"{summary['unique_animals']:,}")
k2.metric("Captures on record", f"{summary['total_captures']:,}")
k3.metric("Survey sites", len(summary["sites"]))
k4.metric("Candidate pool", str(summary["year_min"]) if summary["year_min"] == summary["year_max"] else f"{summary['year_min']}–{summary['year_max']}")

# -------------------------------------------------------------------- form
st.markdown("### :material/edit_note: New capture")
R = summary["ranges"]
with st.form("capture_form"):
    c1, c2, c3 = st.columns([2, 1.5, 1.5])
    site = c1.selectbox("Site", summary["sites"], index=None, placeholder="Choose a survey site")
    sex = c2.selectbox("Sex", ["M", "F"], index=None, placeholder="Choose sex",
                       format_func=lambda s: {"M": "Male", "F": "Female"}[s])
    top_k = c3.selectbox("Candidates shown", [3, 5], format_func=lambda n: f"Top {n}")
    c4, c5, c6 = st.columns(3)
    weight = c4.number_input("Weight", value=None, min_value=0.0, step=0.1, format="%.1f", placeholder="e.g. 18.3",
                             help=f"Range on record: {R['Weight'][0]:.1f} – {R['Weight'][1]:.1f}")
    tail = c5.number_input("Tail length", value=None, min_value=0.0, step=0.1, format="%.2f", placeholder="e.g. 10.40",
                           help=f"Range on record: {R['Tail Length'][0]:.1f} – {R['Tail Length'][1]:.1f}")
    total = c6.number_input("Total length", value=None, min_value=0.0, step=0.1, format="%.2f", placeholder="e.g. 18.20",
                            help=f"Range on record: {R['Total Length'][0]:.1f} – {R['Total Length'][1]:.1f}")
    with st.expander("Optional details: VIE tag, date, photo, notes"):
        o1, o2, o3 = st.columns(3)
        vie_in = o1.text_input("VIE tag", max_chars=4, placeholder="e.g. PBBP",
                               help="4 color letters. Not used by the model; cross-checked against the record.")
        date_in = o2.date_input("Capture date", value=None, format="YYYY-MM-DD",
                                help="Not used by the model; checked against each candidate's recorded dates.")
        file_in = o3.text_input("Photo / file name", placeholder="e.g. IMG-0342")
        notes_in = st.text_area("Notes", placeholder="e.g. broken tail", height=80)
        photo_up = None
        if summary.get("photo_available"):
            photo_up = st.file_uploader(
                "Photo of this capture (ResNet18 match)", type=["jpg", "jpeg", "png"],
                help=("Matched against reference photos of candidate animals. Rotated phone photos are "
                      "handled automatically. On full-frame photos the similarity is shown for reference "
                      "only and does not change the verdict."))
    st.caption("Use the same units as the dataset. The optional fields never change the model's verdict.")
    submitted = st.form_submit_button(":material/search: Find matches")

if submitted:
    missing = [n for n, v in [("Site", site), ("Sex", sex), ("Weight", weight), ("Tail length", tail), ("Total length", total)] if v is None]
    if missing:
        st.warning("Please fill in: " + ", ".join(missing))
    else:  # value rules (total > tail, VIE format, known site/sex) are enforced by the model server
        q = {"site": site, "sex": sex, "weight": float(weight), "tail_length": float(tail),
             "total_length": float(total), "top_k": int(top_k)}
        if vie_in.strip():
            q["vie_tag"] = vie_in.strip().upper()
        if date_in:
            q["capture_date"] = date_in.isoformat()
        extras = {"file_name": file_in.strip(), "notes": notes_in.strip(), "photo_bytes": None}
        if photo_up is not None:
            extras["photo_bytes"] = photo_up.getvalue()
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(photo_up.name).suffix or ".jpg")
            tmp.write(photo_up.getvalue()); tmp.close()
            q["photo_path"] = tmp.name
        try:
            with st.spinner("Asking the model…"):
                st.session_state["result"] = call_tool("find_matches", q)
                st.session_state["query"] = q
                st.session_state["extras"] = extras
        except MCPError as e:
            st.session_state.pop("result", None)
            st.error(str(e))

# ----------------------------------------------------------------- results
st.markdown("### :material/travel_explore: Results")
res, q = st.session_state.get("result"), st.session_state.get("query")

if not res:
    st.markdown(
        f'<div class="empty"><img src="{data_uri("salamander_log.jpg")}" alt="Fire salamander on a log"/>'
        "<div><b>Nothing searched yet.</b><br>Fill in the capture above and press <b>Find matches</b>. "
        "You&rsquo;ll get a verdict (likely recapture, likely new, or needs review), the model&rsquo;s "
        "confidence, and the closest animals on record with their sighting history.</div></div>",
        unsafe_allow_html=True)
else:
    VERDICT = {  # presentation only; the wording of the explanation comes from the model server
        "likely recapture": ("recap", "✓", "Likely recapture"),
        "likely new animal": ("new", "+", "Likely a new animal"),
        "needs review": ("review", "!", "Needs review"),
    }
    cls, icon, title = VERDICT[res["verdict"]]
    sub = res["verdict_detail"]
    st.markdown(f'<div class="verdict {cls}"><div class="v-dot">{icon}</div><div><div class="v-title">{title}</div>'
                f'<div class="v-sub">{sub}</div></div></div>', unsafe_allow_html=True)

    ex = st.session_state.get("extras", {})
    if q.get("photo_path"):
        pc1, pc2 = st.columns([1, 5])
        if ex.get("photo_bytes"):
            pc1.image(ex["photo_bytes"], caption="Your photo", width=110)
        if res.get("photo_used"):
            pc2.caption("Photo matched with ResNet18 and shown per candidate below. On full-frame photos this "
                        "similarity does not reliably identify individuals, so it does not change the verdict or "
                        "ranking — treat it as a visual cross-check. See the model card.")
        elif res.get("photo_note"):
            pc2.info(res["photo_note"])

    def gauge(value: float, thr: float, hot: bool) -> str:
        return (f'<div class="gauge"><div class="fill {"hot" if hot else ""}" style="width:{value*100:.1f}%"></div>'
                f'<div class="tick" style="left:calc({thr*100:.1f}% - 1px)"></div></div>')

    g1, g2 = st.columns(2)
    g1.markdown(
        f'<div class="card"><div class="k">Binary model · P(recapture)</div><div class="big">{res["binary_probability"]*100:.0f}%</div>'
        f'{gauge(res["binary_probability"], res["binary_threshold"], res["binary_recap"])}'
        f'<div class="note">Orange mark = decision threshold ({res["binary_threshold"]*100:.0f}%). '
        f'{"Above" if res["binary_recap"] else "Below"} the line.</div></div>', unsafe_allow_html=True)
    g2.markdown(
        f'<div class="card"><div class="k">Pairwise model · best P(same animal)</div><div class="big">{res["pair_probability"]*100:.0f}%</div>'
        f'{gauge(res["pair_probability"], res["pair_threshold"], res["strong_pair_match"])}'
        f'<div class="note">Orange mark = decision threshold ({res["pair_threshold"]*100:.0f}%). '
        f'Best candidate: <b>{escape(res["best_candidate"])}</b>.</div></div>', unsafe_allow_html=True)
    st.write("")

    fe = res.get("field_evidence") or {}
    ex = st.session_state.get("extras", {})
    if fe.get("notes") or fe.get("capture_date") or ex.get("file_name") or ex.get("notes"):
        ICON = {"agree": "✓", "conflict": "!", "info": "•", "note": "–"}
        lis = "".join(f'<li class="e-{n["level"]}"><span>{ICON[n["level"]]}</span>{escape(n["text"])}</li>' for n in fe.get("notes", []))
        facts = " · ".join(x for x in [
            f"Captured <b>{escape(fe['capture_date'])}</b>" if fe.get("capture_date") else "",
            f"Photo <b>{escape(ex['file_name'])}</b>" if ex.get("file_name") else "",
            f"Notes: {escape(ex['notes'])}" if ex.get("notes") else ""] if x)
        st.markdown(f'<div class="card evi"><div class="k">Field evidence · not used by the model</div>'
                    f'{f"<div class=meta-line>{facts}</div>" if facts else ""}<ul>{lis}</ul></div>', unsafe_allow_html=True)
        st.write("")

    t_cand, t_cmp, t_hist = st.tabs(["Ranked candidates", "Measurement comparison", "Sighting history"])
    cands = res["candidates"]

    with t_cand:
        for c in cands:
            best = c["rank"] == 1
            strong = c["pair_probability"] >= res["pair_threshold"]
            ps = c.get("photo_similarity")
            chips = (' <span class="chip o">Best match</span>' if best else "") + \
                    (' <span class="chip g">Strong</span>' if strong else "") + \
                    (' <span class="chip o">VIE match</span>' if c.get("vie_match") else "")
            sex_l = "Male" if c["sex"] == "M" else "Female"
            date_line = f'<div class="meta">{escape(c["date_note"])}</div>' if c.get("date_note") else ""
            uri = thumb_uri(c.get("thumb"))
            img = (f'<img src="{uri}" style="width:72px;height:72px;object-fit:cover;border-radius:10px;'
                   f'margin:0 10px 0 2px" alt="reference photo"/>') if uri else ""
            photo_line = (f'<div class="meta">Photo similarity <b>{ps*100:.0f}%</b> '
                          "<span style=\"opacity:.65\">(reference only)</span></div>") if ps is not None else ""
            st.markdown(
                f'<div class="cand {"best" if best else ""}"><div class="rank">{c["rank"]}</div>{img}<div>'
                f'<div class="cid">{escape(c["salamander_id"])}{chips}</div>'
                f'<div class="meta"><b>{escape(c["site"])}</b> · {sex_l} · {c["capture_count"]} capture{"s" if c["capture_count"] != 1 else ""} · last seen {escape(c["last_seen"])}</div>'
                f'<div class="meta">Weight <b>{c["weight"]:.1f}</b> · Tail <b>{c["tail_length"]:.2f}</b> · Total <b>{c["total_length"]:.2f}</b></div>'
                f'{photo_line}{date_line}'
                f'{gauge(c["pair_probability"], res["pair_threshold"], strong)}</div>'
                f'<div class="score"><div class="n">{c["pair_probability"]*100:.0f}%</div><div class="l">same animal</div></div></div>',
                unsafe_allow_html=True)
        cap = "Pairwise scores are uncalibrated model outputs and are evidence, not proof of identity."
        if any(c.get("thumb") for c in cands):
            cap += " Photos are each animal's most recent reference image."
        st.caption(cap)

    with t_cmp:
        rows = [{
            "Salamander": c["salamander_id"], "P(same animal)": round(c["pair_probability"] * 100, 1),
            "Site match": "Yes" if c["site_match"] else "No", "Sex match": "Yes" if c["sex_match"] else "No",
            "Weight (Δ)": f'{c["weight"]:.1f} ({c["delta"]["weight"]:+.1f})',
            "Tail (Δ)": f'{c["tail_length"]:.2f} ({c["delta"]["tail_length"]:+.2f})',
            "Total (Δ)": f'{c["total_length"]:.2f} ({c["delta"]["total_length"]:+.2f})',
        } for c in cands]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        d = res["derived"]
        st.caption(f"Derived from your entry: body length {d['svl']:.2f}, tail ratio {d['tail_ratio']:.2f}. "
                   "Candidate values are each animal's most recent capture.")

    with t_hist:
        pick = st.selectbox("Capture history for", [c["salamander_id"] for c in cands], key="hist_pick")
        try:
            hist = pd.DataFrame(call_tool("get_capture_history", {"salamander_id": pick})["captures"])
            st.dataframe(hist.rename(columns=str.title), hide_index=True, width="stretch")
            if len(hist) > 1 and hist["weight"].notna().sum() > 1:
                chart = hist.assign(date=pd.to_datetime(hist["date"], errors="coerce")).set_index("date")[["weight"]]
                st.line_chart(chart, color="#BF4E14", height=220)
        except MCPError as e:
            st.error(str(e))

if res:
    rec = pd.DataFrame([{
        "File Name": st.session_state.get("extras", {}).get("file_name", ""), "Date": q.get("capture_date", ""),
        "Site": q["site"], "Sex": q["sex"], "Weight": q["weight"], "VIE": q.get("vie_tag", ""),
        "Tail Length": q["tail_length"], "Total Length": q["total_length"],
        "Notes": st.session_state.get("extras", {}).get("notes", ""), "Model Verdict": res["verdict"],
        "Best Candidate": res["best_candidate"], "P(recapture)": round(res["binary_probability"], 4),
        "P(same animal)": round(res["pair_probability"], 4)}])
    st.download_button(":material/download: Download this capture as CSV", rec.to_csv(index=False),
                       file_name="capture_record.csv", mime="text/csv")

# -------------------------------------------------------------- MCP details
with st.expander(":material/hub: How this talks to the model (MCP)"):
    st.markdown(f"The app is an **MCP client**. It starts the **`{bridge.server_name}`** server over stdio and "
                "calls its tools; only the server loads the model.")
    st.dataframe(pd.DataFrame(bridge.tools).rename(columns=str.title), hide_index=True, width="stretch")
    if bridge.trace:
        st.caption("Recent tool calls")
        st.dataframe(pd.DataFrame(bridge.trace).assign(arguments=lambda d: d["arguments"].map(str)),
                     hide_index=True, width="stretch")

st.markdown('<div class="footer">CMPSC 445 · Salamander Match Finder · Streamlit + MCP</div>', unsafe_allow_html=True)
