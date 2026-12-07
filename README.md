# Salamander Match Finder (CMPSC 445, Fall 2026)

A Streamlit frontend for the salamander recapture project. Enter a new capture's
**Site, Sex, Weight, Tail Length and Total Length**; the app returns a verdict
(**likely recapture / likely new animal / needs review**), both model
probabilities, and the **top 3 (or 5) closest salamanders** on record.

The model does the work. The frontend sends the raw capture to an **MCP server** that runs the notebook's
trained binary and pairwise models, and only renders what comes back (verdict and its explanation, probabilities,
ranked candidates, per-candidate differences, field evidence, and each candidate's reference photo). The same
server can be used from Claude Desktop, Claude Code, or any MCP host.

An **optional ResNet18 photo matcher** can be built from a photo archive (see "Photos" below). It is shipped
**off by default for identification** because raw ResNet18 on these full-frame photos does not tell individuals
apart; it is used to show each candidate's reference image and a reference-only similarity. See `docs/model_card.md`.

```
notebooks/salamander.ipynb ──trains──▶ models/binary_plus_combined_matcher.joblib
                                          │  scripts/export_model.py (once, scikit-learn 1.6.1)
                                          ▼
Streamlit UI ──(MCP / stdio)──▶ src/salamander/server.py ──▶ predictor.py + features.py ──▶ models/export/ + data/processed/
app/streamlit_app.py            tools · resource · prompt     notebook features, NumPy tree inference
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
`pip install -e ".[app,dev]"` also works (installs the `salamander` package and a `salamander-server` command).

## MCP server

| Kind | Name | What it does |
|---|---|---|
| Tool | `find_matches(site, sex, weight, tail_length, total_length, top_k=3, vie_tag?, capture_date?)` | Binary + pairwise models, AND rule, ranked candidates, optional field evidence |
| Tool | `lookup_vie(vie_tag, site?)` | Animals on record with this exact VIE tag, plus tags one letter away |
| Tool | `get_capture_history(salamander_id)` | All captures of one animal |
| Tool | `get_dataset_summary()` | Sites, counts, ranges, thresholds |
| Resource | `salamander://model/card` | `docs/model_card.md` |
| Prompt | `review_capture` | Template asking a host LLM to run and explain a match |

Try it standalone: `npx @modelcontextprotocol/inspector python -m salamander.server`

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "salamander-matcher": {
    "command": "/absolute/path/to/.venv/bin/python",
    "args": ["-m", "salamander.server"],
    "env": { "PYTHONPATH": "/absolute/path/to/445-project/src" } } } }
```

## How a result is produced

1. `find_matches` builds the model's engineered features (SVL, tail ratio, body condition, z-scores and percentiles against the site/sex reference, age class, logs).
2. The **binary** model gives P(recapture); the **pairwise** model gives P(same animal) against every known profile.
3. Verdict: binary ≥ 0.58 **and** best pair ≥ 0.89 → likely recapture; both below → likely new; otherwise needs review.

## Optional fields

Under **Optional details** you can enter a **VIE tag**, **capture date**, **photo/file name** and **notes**.
VIE and date are deliberately **not model inputs** (they would leak identity), so they never change the verdict or
probabilities. They are cross-checked against the record instead: the **Field evidence** card reports which animals
carry that tag (and ones one letter away, for misread colors), flags candidates with a **VIE match**, and says whether
the date falls before, within, or after each candidate's recorded period. VIE tags in this data are not unique, so treat
them as supporting evidence. **Download this capture as CSV** exports the entry in the dataset's column layout.

See `docs/model_card.md` for metrics and limitations.

## Tests

```bash
python -m pytest tests          # or: python tests/test_predictor.py
```

`test_matches_notebook_golden` compares the package with numbers produced by the notebook's own functions
(`tests/fixtures/notebook_golden.json`): features, binary probability and pair probabilities agree to 1e-9.
The tests also exercise the MCP server's tools. To re-check against the notebook with the real scikit-learn
objects, in a training env (`pip install -r requirements-train.txt`): `python scripts/check_notebook_parity.py`.

## Retraining and re-exporting

1. Run `notebooks/salamander.ipynb` (the final-model cell and the threshold cell after it write `models/binary_plus_combined_matcher.joblib` and
   `reports/metrics/*.csv`; about 3 minutes).
2. `python scripts/export_model.py` in an env with `scikit-learn==1.6.1` (or whichever version made the joblib).
   It writes `models/export/` (trees, thresholds, training-time reference distributions) and rebuilds
   `data/processed/` (cleaned captures and per-animal profiles) from `data/raw/`.
3. `python scripts/check_notebook_parity.py --write-golden`, then `python -m pytest tests`.

The exported trees run in plain NumPy and match scikit-learn to 1e-16 (the joblib was pickled with scikit-learn
1.6.1, which cannot be installed on Python 3.14).

## Photos (optional ResNet18 matcher)

Drop the photo archive (`*Salamander Photos*.zip`, images named `IMG_xxxx.JPG` under year folders) into `data/raw/`,
then:

```bash
pip install -r requirements-photo.txt          # torch + torchvision + pillow (CPU is fine)
python scripts/build_gallery.py --eval         # clean rotations, embed with ResNet18, write the gallery, report
```

This writes `models/export/photo_gallery.npz` (per-image 512-d embeddings) and one cleaned reference thumbnail per
animal in `data/processed/gallery_images/`. Images are matched to captures by File Name and EXIF-rotated to upright
before embedding ("some images are rotated" fix). With the gallery present, the app shows each candidate's reference
photo and accepts an optional photo of the new capture; a sideways phone shot is matched at four rotations.

On the current full-frame photos the raw ResNet18 embedding does **not** identify individuals (held-out photo-only
top-1 ≈ 0; wrong animals are more similar than the right one), so `PHOTO_FUSION_WEIGHT` defaults to **0** and the
photo never changes the verdict or ranking — it is a visual cross-check only. `docs/model_card.md` explains why and
what (cropping / a fine-tuned or DINOv2 embedder) would make it work; `--eval` re-measures the right weight.

## Known limitations (for the model owner)

- Identity retrieval from measurements alone is weak: on held-out animals the true animal is ranked first 3% of the time
  and in the top 10 for 17% (median rank 36 of ~530). The candidate list is a set of leads, not an identification.
- The pair threshold (0.89) was chosen in the retrieval setting on the same held-out captures it is scored on, so the
  reported verdict rates are optimistic. About 40% of searches land in "needs review".
- The notebook previously used a capture-count feature that leaked the answer and a date parser that dropped every
  capture after 2020; both are fixed (see `docs/model_card.md`).
- The notebook's "Faster complete cell" saves a different schema, so it writes `*_fast.joblib` to avoid overwriting the app model.
- Some animals have inconsistent Sex across captures, which lowers their pair scores.
- VIE tags and capture dates are never model inputs (they would leak identity); they are cross-checked as evidence only.

See `docs/model_card.md` for metrics and limitations.

## Layout

```
app/                   Streamlit frontend: streamlit_app.py, mcp_client.py, styles.py, assets/
src/salamander/        the model package
    features.py        notebook feature engineering (binary row, pair features)
    trees.py           NumPy predictor for the exported gradient-boosting trees
    predictor.py       SalamanderModel: features -> both models -> verdict, candidates, summary
    evidence.py        optional VIE / date cross-checks (not model inputs)
    photo.py           optional ResNet18 photo embedding + nearest-neighbour gallery
    server.py          MCP server (tools, resource, prompt)
    config.py          paths and constants
notebooks/             salamander.ipynb: EDA, experiments and the final model training
models/                trained artifacts: binary_plus_combined_matcher.joblib, export/ (what the app loads)
    export/            binary_trees.npz, pair_trees.npz, meta.json, photo_gallery.npz
data/raw/              source CSVs (never edited) + the *Salamander Photos*.zip archive (git-ignored)
data/processed/        captures.csv, profiles.csv, gallery_images/ (reference thumbnails), photo_manifest.csv
reports/metrics/       evaluation CSVs written by the notebook
docs/                  model_card.md
scripts/               export_model.py, check_notebook_parity.py, build_gallery.py
tests/                 test_predictor.py, fixtures/notebook_golden.json
.streamlit/            theme (green / off-white / orange)
```
