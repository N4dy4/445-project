"""Theme for the salamander frontend.

Palette is sampled from the project photos: leaf and canopy greens from the
forest stream, near-black moss and bark from the salamander-on-trunk shots,
and the orange/amber from the salamander's own markings.
"""
from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"

FOREST = "#0F3D1A"   # deepest canopy shadow
GREEN = "#196B24"    # primary
MOSS = "#4F7F2E"
LEAF = "#8CC63F"     # sunlit leaves
MIST = "#E8F0DD"     # pale green wash
OFFWHITE = "#FBF8F1"
CREAM = "#F3EEE0"
BARK = "#5B4A36"
INK = "#25261F"
ORANGE = "#BF4E14"   # accent
AMBER = "#E58A2B"


@lru_cache(maxsize=None)
def data_uri(name: str) -> str:
    p = ASSETS / name
    if not p.exists():
        return ""
    return f"data:image/jpeg;base64,{base64.b64encode(p.read_bytes()).decode()}"


def hero_html() -> str:
    return f"""
<div class="hero" style="--bg:url('{data_uri('forest_stream.jpg')}')">
  <div class="hero-text">
    <div class="hero-badge">Mark&ndash;recapture field console</div>
    <h1>Salamander Match Finder</h1>
    <p>Enter a new capture&rsquo;s measurements. Two models weigh in on whether this
    animal has been caught before, and which salamander on record it most likely is.</p>
  </div>
  <img class="hero-photo" src="{data_uri('salamander_moss.jpg')}" alt="Fire salamander on mossy bark"/>
</div>"""


def build_css() -> str:
    return f"""
<style>
:root {{
  --forest:{FOREST}; --green:{GREEN}; --moss:{MOSS}; --leaf:{LEAF}; --mist:{MIST};
  --off:{OFFWHITE}; --cream:{CREAM}; --bark:{BARK}; --ink:{INK}; --orange:{ORANGE}; --amber:{AMBER};
  --radius:22px; --shadow:0 6px 24px rgba(15,61,26,.08);
}}
.stApp {{ background: radial-gradient(1200px 500px at 10% -10%, #fff 0%, var(--off) 55%), var(--off); color:var(--ink); }}
.block-container {{ max-width: 1120px; padding-top: 1.6rem; padding-bottom: 3rem; }}
header[data-testid="stHeader"] {{ background: transparent; }}
h1,h2,h3,h4 {{ color: var(--forest); letter-spacing:-.01em; }}
h3 {{ margin-top:1.4rem; }}

/* hero */
.hero {{ position:relative; display:flex; align-items:center; justify-content:space-between; gap:2rem;
  padding:2.4rem 2.6rem; border-radius:32px; overflow:hidden; color:#fff; box-shadow:var(--shadow);
  background: linear-gradient(100deg, rgba(15,61,26,.93) 0%, rgba(25,107,36,.78) 55%, rgba(25,107,36,.35) 100%), var(--bg) center/cover; }}
.hero h1 {{ color:#fff; font-size:2.5rem; margin:.5rem 0 .4rem; padding:0; line-height:1.1; }}
.hero p {{ color:rgba(255,255,255,.9); max-width:34rem; font-size:1.02rem; line-height:1.55; margin:0; }}
.hero-badge {{ display:inline-block; padding:.28rem .85rem; border-radius:999px; font-size:.78rem; font-weight:600;
  letter-spacing:.06em; text-transform:uppercase; background:var(--orange); color:#fff; }}
.hero-photo {{ width:170px; height:170px; object-fit:cover; border-radius:50%; flex:none;
  border:5px solid rgba(251,248,241,.95); box-shadow:0 10px 30px rgba(0,0,0,.35); }}
@media (max-width:760px) {{ .hero {{ flex-direction:column-reverse; align-items:flex-start; padding:1.6rem; }}
  .hero h1 {{ font-size:1.9rem; }} .hero-photo {{ width:110px; height:110px; }} }}

/* stat strip */
[data-testid="stMetric"] {{ background:#fff; border:1px solid #E6E0CF; border-radius:var(--radius); padding:.9rem 1.1rem; box-shadow:var(--shadow); }}
[data-testid="stMetricLabel"] p {{ color:var(--bark); font-size:.82rem; text-transform:uppercase; letter-spacing:.05em; }}
[data-testid="stMetricValue"] {{ color:var(--green); font-weight:700; }}

/* form */
[data-testid="stForm"] {{ background:#fff; border:1px solid #E6E0CF; border-radius:28px; padding:1.5rem 1.6rem; box-shadow:var(--shadow); }}
[data-testid="stForm"] label p {{ color:var(--forest); font-weight:600; }}
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"] {{
  border-radius:16px !important; background:var(--off) !important; border-color:#DAD3BE !important; }}
div[data-baseweb="select"] > div:focus-within, div[data-baseweb="input"]:focus-within {{ border-color:var(--green) !important; box-shadow:0 0 0 3px rgba(25,107,36,.15) !important; }}
.stFormSubmitButton button, .stButton button {{ background:var(--orange); color:#fff; border:0; border-radius:999px;
  padding:.65rem 1.7rem; font-weight:600; box-shadow:0 4px 14px rgba(191,78,20,.3); transition:transform .12s, background .12s; }}
.stFormSubmitButton button:hover, .stButton button:hover {{ background:#a9430f; color:#fff; transform:translateY(-1px); }}
.stFormSubmitButton button:active {{ transform:none; }}

/* tabs */
button[data-baseweb="tab"] {{ border-radius:999px; padding:.4rem 1rem; color:var(--bark); }}
button[data-baseweb="tab"][aria-selected="true"] {{ background:var(--mist); color:var(--forest); font-weight:700; }}
div[data-baseweb="tab-highlight"] {{ background:var(--orange) !important; height:3px; border-radius:3px; }}

/* verdict */
.verdict {{ border-radius:var(--radius); padding:1.2rem 1.5rem; margin:.6rem 0 1rem; display:flex; gap:1rem; align-items:center; box-shadow:var(--shadow); }}
.verdict .v-title {{ font-size:1.35rem; font-weight:800; line-height:1.15; }}
.verdict .v-sub {{ font-size:.93rem; opacity:.9; margin-top:.15rem; }}
.verdict .v-dot {{ width:46px; height:46px; border-radius:50%; flex:none; display:grid; place-items:center; font-size:1.4rem; font-weight:800; }}
.verdict.recap {{ background:var(--green); color:#fff; }} .verdict.recap .v-dot {{ background:rgba(255,255,255,.2); }}
.verdict.new {{ background:var(--mist); color:var(--forest); border:1.5px solid var(--leaf); }} .verdict.new .v-dot {{ background:var(--leaf); color:var(--forest); }}
.verdict.review {{ background:#FFF1E4; color:#7A3008; border:1.5px solid var(--orange); }} .verdict.review .v-dot {{ background:var(--orange); color:#fff; }}

/* gauges */
.card {{ background:#fff; border:1px solid #E6E0CF; border-radius:var(--radius); padding:1.1rem 1.3rem; box-shadow:var(--shadow); height:100%; }}
.card .k {{ font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color:var(--bark); font-weight:600; }}
.card .big {{ font-size:2rem; font-weight:800; color:var(--green); line-height:1.1; margin:.2rem 0 .6rem; }}
.card .note {{ font-size:.82rem; color:var(--bark); margin-top:.5rem; }}
.gauge {{ position:relative; height:14px; border-radius:999px; background:var(--cream); overflow:visible; }}
.gauge .fill {{ height:100%; border-radius:999px; background:linear-gradient(90deg,var(--moss),var(--leaf)); }}
.gauge .fill.hot {{ background:linear-gradient(90deg,var(--green),var(--moss)); }}
.gauge .tick {{ position:absolute; top:-5px; width:3px; height:24px; background:var(--orange); border-radius:2px; }}

/* candidates */
.cand {{ background:#fff; border:1px solid #E6E0CF; border-radius:26px; padding:1.1rem 1.3rem; margin-bottom:.9rem; box-shadow:var(--shadow);
  display:grid; grid-template-columns:54px auto 1fr; gap:1rem; align-items:center; }}
.cand.best {{ border:2px solid var(--green); background:linear-gradient(180deg,#fff 0%,var(--mist) 220%); }}
.cand .rank {{ width:46px; height:46px; border-radius:50%; background:var(--mist); color:var(--forest); font-weight:800; font-size:1.2rem; display:grid; place-items:center; }}
.cand.best .rank {{ background:var(--green); color:#fff; }}
.cand .cid {{ font-size:1.15rem; font-weight:800; color:var(--forest); }}
.chip {{ display:inline-block; padding:.12rem .65rem; border-radius:999px; font-size:.75rem; font-weight:600; margin-left:.4rem; background:var(--cream); color:var(--bark); vertical-align:middle; }}
.chip.o {{ background:var(--orange); color:#fff; }} .chip.g {{ background:var(--green); color:#fff; }}
.cand .meta {{ color:var(--bark); font-size:.88rem; margin-top:.25rem; }}
.cand .meta b {{ color:var(--ink); }}
.cand .score {{ text-align:right; }} .cand .score .n {{ font-size:1.7rem; font-weight:800; color:var(--green); line-height:1; }}
.cand .score .l {{ font-size:.72rem; color:var(--bark); text-transform:uppercase; letter-spacing:.05em; }}
.cand .gauge {{ margin-top:.7rem; height:10px; }} .cand .gauge .tick {{ height:20px; top:-5px; }}
@media (max-width:760px) {{ .cand {{ grid-template-columns:44px 1fr; }} .cand .score {{ grid-column:1 / -1; text-align:left; }} }}

/* photo comparison + measurement range bars */
.photo-ph {{ background:var(--mist); border:1.5px dashed var(--moss); border-radius:16px; color:var(--bark);
  display:grid; place-items:center; text-align:center; min-height:160px; padding:1rem; font-size:.9rem; }}
.photo-mini {{ width:72px; height:72px; border-radius:10px; background:var(--mist); color:var(--bark);
  display:grid; place-items:center; font-size:.7rem; text-align:center; margin:0 10px 0 2px; }}
.rb {{ margin-top:.85rem; }}
.rb-top {{ display:flex; justify-content:space-between; font-size:.9rem; color:var(--ink); font-weight:600; }}
.rb-val {{ font-weight:700; }} .rb-val.ok {{ color:var(--green); }} .rb-val.warn {{ color:#B5720A; }} .rb-val.bad {{ color:#B23B12; }}
.rb-track {{ position:relative; height:14px; margin:.35rem 0 .2rem; background:var(--cream); border-radius:999px; }}
.rb-band {{ position:absolute; top:0; height:14px; background:var(--mist); border:1px solid var(--moss); border-radius:999px; }}
.rb-mark {{ position:absolute; top:-3px; width:4px; height:20px; background:var(--orange); border-radius:2px; transform:translateX(-2px); }}
.rb-scale {{ font-size:.75rem; color:var(--bark); }}

.evi ul {{ list-style:none; margin:.5rem 0 0; padding:0; }}
.evi li {{ display:flex; gap:.6rem; padding:.35rem .7rem; border-radius:12px; margin-bottom:.3rem; font-size:.92rem; }}
.evi li span {{ font-weight:800; width:1rem; flex:none; text-align:center; }}
.evi .e-agree {{ background:var(--mist); color:var(--forest); }} .evi .e-conflict {{ background:#FFF1E4; color:#7A3008; border:1px solid var(--orange); }}
.evi .e-info {{ background:var(--off); }} .evi .e-note {{ color:var(--bark); font-size:.82rem; }}
.evi .meta-line {{ font-size:.9rem; color:var(--bark); margin-top:.3rem; }}
/* empty state */
.empty {{ display:flex; gap:1.4rem; align-items:center; background:var(--mist); border:1.5px dashed var(--moss); border-radius:28px; padding:1.4rem 1.6rem; margin-bottom:1rem; color:var(--forest); }}
.empty img {{ width:120px; height:150px; object-fit:cover; border-radius:22px; flex:none; }}
.empty b {{ color:var(--green); }}

[data-testid="stExpander"] {{ border-radius:20px; border-color:#E6E0CF; background:#fff; }}
.footer {{ text-align:center; color:var(--bark); font-size:.82rem; margin-top:2.5rem; opacity:.8; }}
</style>
"""
