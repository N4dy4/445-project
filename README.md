# Salamander Match Finder (CMPSC 445, Fall 2026)

A Streamlit frontend for the salamander recapture project. Enter a new capture's
**Site, Sex, Weight, Tail Length and Total Length**; the app returns a verdict
(**likely recapture / likely new animal / needs review**), both model
probabilities, and the **top 3 (or 5) closest salamanders** on record.

The UI is an **MCP client**. The trained model lives behind an **MCP server**,
so the same model can also be used from Claude Desktop, Claude Code, or any MCP host.

```
Streamlit UI  ──(MCP / stdio)──▶  mcp_server/salamander_server.py  ──▶  src/salamander_core.py  ──▶  model/export/
app/streamlit_app.py              tools · resource · prompt              features + NumPy tree inference
app/mcp_client.py
```

## Quick start

Works on **Python 3.10 – 3.14**. No scikit-learn is needed at runtime.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Opens at <http://localhost:8501>. The app starts the MCP server itself; you do not run it separately.

## MCP server

| Kind | Name | What it does |
|---|---|---|
| Tool | `find_matches(site, sex, weight, tail_length, total_length, top_k=3, vie_tag?, capture_date?)` | Binary + pairwise models, AND rule, ranked candidates, optional field evidence |
| Tool | `lookup_vie(vie_tag, site?)` | Animals on record with this exact VIE tag, plus tags one letter away |
| Tool | `get_capture_history(salamander_id)` | All captures of one animal |
| Tool | `get_dataset_summary()` | Sites, counts, ranges, thresholds |
| Resource | `salamander://model/card` | `model/README.md` |
| Prompt | `review_capture` | Template asking a host LLM to run and explain a match |

Try it standalone: `npx @modelcontextprotocol/inspector python mcp_server/salamander_server.py`

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "salamander-matcher": {
    "command": "/absolute/path/to/.venv/bin/python",
    "args": ["/absolute/path/to/445-project/mcp_server/salamander_server.py"] } } }
```

## How a result is produced

1. `find_matches` builds the model's engineered features (SVL, tail ratio, body condition, z-scores and percentiles against the site/sex reference, age class, logs).
2. The **binary** model gives P(recapture); the **pairwise** model gives P(same animal) against every known profile.
3. Verdict: binary ≥ 0.58 **and** best pair ≥ 0.75 → likely recapture; both below → likely new; otherwise needs review.

## Optional fields

Under **Optional details** you can enter a **VIE tag**, **capture date**, **photo/file name** and **notes**.
VIE and date are deliberately **not model inputs** (they would leak identity), so they never change the verdict or
probabilities. They are cross-checked against the record instead: the **Field evidence** card reports which animals
carry that tag (and ones one letter away, for misread colors), flags candidates with a **VIE match**, and says whether
the date falls before, within, or after each candidate's recorded period. VIE tags in this data are not unique, so treat
them as supporting evidence. **Download this capture as CSV** exports the entry in the dataset's column layout.

See `model/README.md` for metrics and limitations.

## Tests

```bash
python tests/test_core.py
```

Checks that the rebuilt features match the ones stored in the model bundle, output shape, and input validation.

## Model export (why there is no scikit-learn)

`model/binary_plus_combined_matcher.joblib` was pickled with scikit-learn 1.6.1, which cannot be installed on
Python 3.14 and cannot be unpickled by newer versions. `scripts/export_model.py` converted it once into
`model/export/` (tree ensembles as `.npz`, profiles/history as CSV, thresholds and reference data as JSON).
`src/salamander_core.py` runs the trees in plain NumPy; predictions match scikit-learn to 1e-16.
If the model is retrained, re-export in an env with `scikit-learn==1.6.1` (or whichever version made the new joblib;
it must be a HistGradientBoosting model): `pip install scikit-learn==1.6.1 joblib && python scripts/export_model.py`.

## Known limitations (for the model owner)

- The notebook with `find_matches_combined` is not in the repo, so `src/salamander_core.py` **re-implements** feature building and pair features from the saved bundle. Features match the stored ones; pair-feature definitions (`capture_count_difference`, abs differences vs profile medians) are inferred. Dropping the original function into `src/` would let us swap it in.
- The bundle's `profiles` / `hist` / `ref` cover **2020 only** (270 animals, 642 captures, 4 sites, no Burke) although the CSV spans 2020–2025. Candidates therefore come only from 2020.
- Some animals have inconsistent Sex across captures, which lowers their pair scores.
- Pair probabilities are uncalibrated; the AND rule has not been evaluated end to end.

## Layout

```
app/            streamlit_app.py, mcp_client.py, styles.py, assets/ (photos)
mcp_server/     salamander_server.py
src/            salamander_core.py
model/          original joblib, export/ (what the app loads), model README
scripts/        export_model.py
data/           raw and processed CSVs
tests/          test_core.py
.streamlit/     theme (green / off-white / orange)
```
