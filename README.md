# Salamander Match Finder (CMPSC 445, Fall 2026)

A Streamlit frontend for the salamander recapture project, written for field/lab staff. Enter a new capture's
**site, sex, weight, tail length and total length**; the app says in plain language whether it's a **returning**
salamander, a **new** one, or **worth a closer look**, and shows the closest animals recorded **at that site**
with their photos to compare by eye.

The model does the work. The frontend sends the capture to an **MCP server** that runs the notebook's trained
models and returns the result; the app only renders it (plain verdict, closest matches at the site, a simple
measurement comparison, and each animal's reference photo). The same server works from Claude Desktop, Claude
Code, or any MCP host.

**Identification is measurement-triage + human photo confirmation.** Candidates are restricted to the capture's
own survey site (recaptures never change site in this data), which is the change that most improves the shortlist.
Photos are shown side by side so a biologist confirms the dorsal spot pattern — the reliable ID step. An optional
ResNet18 photo matcher can be built (see "Photos"), but automatic photo ID does **not** work on this dataset and
is off by default; `docs/model_card.md` documents what we tried (ResNet/ConvNeXt, background removal, DINOv2) and why.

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

This writes `models/export/photo_gallery.npz` (per-image embeddings) and one cleaned reference thumbnail per animal
in `data/processed/gallery_images/`. Images are matched to captures by File Name and EXIF-rotated to upright
("some images are rotated" fix). With the thumbnails present, the app shows each candidate's reference photo and,
when you upload a photo of the new capture, puts the two side by side for a visual spot-pattern check.

Automatic photo identification does **not** work on this dataset: same-animal photos are no more similar than
random pairs with ResNet18/ResNet50/ConvNeXt, with or without background removal (rembg) and at high resolution,
and DINOv2's weights could not be fetched in this build environment. So `PHOTO_FUSION_WEIGHT` defaults to **0** and
the photo never changes the verdict or ranking — it is a human confirmation aid only. `docs/model_card.md` has the
numbers and the path forward; `scripts/build_gallery.py --eval` re-measures if a better embedder is added.

## Known limitations (for the model owner)

- Identity retrieval from measurements alone is weak: candidates are shortlisted, not identified. Restricting to the
  same site (default) and preferring the same sex roughly doubles top-3/top-5, but the biologist confirms by photo.
- Automatic photo ID is not viable here (see `docs/model_card.md`); photos are a human confirmation step.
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
