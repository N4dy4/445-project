# Salamander Recapture and Identity Matcher

This model separates two decisions:

1. **Binary recapture:** Is the capture likely new or previously seen?
2. **Pairwise identity:** Which past salamander profile is most likely the same individual?

The final decision requires agreement from both models:

- Both models agree recapture: **likely recapture**
- Both models agree new: **likely new animal**
- The models disagree: **needs review**

VIE is not used as a feature. Capture dates are not model inputs; dates are used only to sort captures and create temporally valid training pairs.

## Architecture

```
new capture
    |
    +--> Binary HistGradientBoostingClassifier
    |      └--> P(binary recapture)
    |
    +--> Pairwise identity classifier
           └--> P(same animal) for each candidate

binary recapture AND strong pairwise match --> likely recapture
binary new AND no strong pairwise match --> likely new animal
models disagree --> needs review

Pairwise probabilities --> ranked top-k candidate animals
```

The pairwise and binary components have separate thresholds. Neither probability is a globally calibrated combined probability.

## Workflow

1. Read `data/raw/salamander_captures_2020-2025.csv` (dates are `10-Mar` in 2020 and `12-Mar-21` afterwards; both are parsed).
2. Blank impossible Total Length values (for example 5562) and rebuild SVL / Total Length from each other.
3. Derive morphometric features, including tail ratio and body condition.
4. Split animals into group-held-out training and test sets.
5. Tune the binary classifier across three random rounds.
6. Build positive and negative capture pairs for the pairwise matcher.
7. Select the pairwise model by out-of-fold AUC, PR-AUC, and macro F1.
8. Replay held-out captures against the roster as it stood on each date (only earlier captures) to measure retrieval
   and to choose the pair threshold for the AND rule.
9. Refit the selected models on all training data and save the combined bundle plus CSV reports.
10. Present records as recapture, new, or needs-review according to the AND rule.

## Inputs

| Field | Used by | Notes |
|---|---|---|
| `Site` | both | categorical, ordinal-encoded in the classifier |
| `Sex` | both | categorical |
| `Weight` | both | |
| `Tail Length` | both | |
| `Total Length` | both | |
| `SVL` | both | computed as `Total Length - Tail Length` |
| `Tail ratio` | both | `Tail Length / Total Length` |
| `Body condition` | both | `Weight / SVL^3` |

**Excluded on purpose:**
- `VIE`, `Salamander ID`, and `File Name` are not model inputs.
- `Notes` is excluded because it may leak identification information.
- `Year`, `Month`, capture date, and day of year are not model inputs.
- Capture date is used only for sorting, profile construction, and temporal pair validation.

## Training

- Data: `data/raw/salamander_captures_2020-2025.csv` (2,870 captures; 2,842 usable for pairs, 788 animals)
- Binary target: `Recap`
- Split: three 80/20 salamander-group-held-out rounds
- Binary candidate models: HistGradientBoosting, logistic regression, and Extra Trees
- Pairwise target: `same animal = 1`, `different animal = 0`
- Pairwise rows: 18,486 (2,054 same-animal, 16,432 different-animal; 8 sampled negatives per positive; 538 query animals)
- Pairwise candidate models: logistic regression and HistGradientBoosting
- Pair profile: median measurements, observed ranges, and growth trend of the candidate's earlier captures
- Evaluation: five-fold grouped out-of-fold predictions for model selection, then a held-out retrieval replay (below)

**No capture-count feature.** An earlier version included `capture_count_difference`. In training, a query's capture
number came from the true animal's own history, so a difference of exactly 1 marked every same-animal pair (label
leakage), and at prediction time the count is unknown. The model ended up scoring candidates mostly by how many times
they had been captured, reported an inflated pair AUC of 0.92, and rated a "strong match" for nearly every search.
The feature is removed and the notebook checks that pair scores are roughly flat across candidate capture counts.

## Outputs

`find_matches_combined(site, sex, weight, tail, total, k=3)` returns a ranked DataFrame with `Rank`, `Salamander ID`, `Site`, `Sex`, measurements, `Date`, `Year`, `Pair Probability`, and `P(this animal)`.

The result also sets:

- `attrs["binary_probability"]`: binary recapture probability
- `attrs["pair_probability"]`: strongest same-animal pair probability
- `attrs["combined_score"]`: binary probability multiplied by pair probability for reporting only
- `attrs["verdict"]`: combined recapture verdict
- `attrs["best_candidate"]`: candidate with the strongest pair probability
- `attrs["binary_recap"]`: whether the binary model exceeded its threshold
- `attrs["strong_pair_match"]`: whether the strongest pair score exceeded its threshold

## Combined decision rule

```python
binary_recap = binary_probability >= binary_threshold
strong_match = pair_probability >= pair_threshold

if binary_recap and strong_match:
    verdict = "likely recapture"
elif not binary_recap and not strong_match:
    verdict = "likely new animal"
else:
    verdict = "needs review"
```

The AND rule is intentionally conservative. It is less likely to label an animal as recaptured without agreement from both models, but it can increase false negatives and the number of records requiring manual review.

## Metrics

### Binary recapture model

Best round: Round 1 (`HistGradientBoostingClassifier`, `learning_rate=0.03`, `max_iter=500`, `max_depth=3`,
`min_samples_leaf=20`, `l2_regularization=10`).

| Metric | Value |
|---|---|
| Test rows | 699 |
| Test unique animals | 158 |
| AUC | 0.7607 |
| PR-AUC | 0.6745 |
| Macro F1 | 0.6851 |
| Accuracy | 0.7082 |
| Recapture recall | 0.5464 |
| Recapture precision | 0.6652 |
| Threshold | 0.58 |
| True new / TN | 342 |
| False recapture / FP | 77 |
| False new / FN | 127 |
| True recapture / TP | 153 |

### Pairwise identity model

Selected model: HistGradientBoosting, depth 3. Five-fold grouped out-of-fold, on 1 same-animal : 8 different-animal pairs:

| Metric | Value |
|---|---|
| Pair AUC | 0.7672 |
| Pair PR-AUC | 0.3064 |
| Pair macro F1 | 0.6141 |
| Threshold tuned at 1:8 | 0.65 (not used; see below) |

### Retrieval, the way the app uses it

20% of animals (158) are held out and both models are retrained without them. Each of their 679 captures is then
searched against every animal on record **at that date** (median roster about 530 animals). 523 of those captures have an
earlier record of the same animal.

| Metric | Value |
|---|---|
| True animal ranked 1st | 3.4% |
| ... in the top 3 | 6.9% |
| ... in the top 10 | 17.0% |
| Median rank of the true animal | 36 |
| AUC of binary probability vs `Recap` | 0.756 |
| AUC of best pair probability vs `Recap` | 0.675 |

Body measurements alone only weakly identify an individual: the pair model finds the right animal far more often than
chance (top 10 is about 9x chance) but not often enough to name it. Treat the candidate list as leads to check against the
VIE tag or photo.

### Combined AND rule

A threshold tuned at 1:8 says "strong match" for about 95% of searches against a roster of hundreds, which made
"likely new animal" nearly impossible. The pair threshold is therefore chosen in the retrieval setting above, with the
binary threshold fixed at 0.58, by macro F1 against the `Recap` flag (`reports/metrics/and_rule_threshold_grid.csv`).

| Pair threshold | Likely recapture | Likely new | Needs review | Recapture precision | New precision | Macro F1 |
|---|---|---|---|---|---|---|
| 0.65 (old) | 33.6% | 4.7% | 61.7% | 0.70 | 1.00 | 0.699 |
| 0.75 | 33.3% | 7.5% | 59.2% | 0.70 | 0.92 | 0.699 |
| **0.89 (used)** | 29.9% | 28.7% | 41.4% | 0.74 | 0.85 | 0.704 |

Macro F1 is nearly flat between 0.75 and 0.90, so 0.89 is chosen mainly because it is the first threshold where
"likely new animal" is a usable verdict. The threshold was selected and scored on the same held-out captures, so treat
these rates as optimistic.

### Interpretation

The binary model is a moderate baseline (70.8% test accuracy, 0.6745 PR-AUC) and misses 127 recaptures. The pair model is
a weak retrieval signal. The AND rule treats agreement as stronger evidence and disagreement as uncertainty, and about
40% of searches land in "needs review".

## Files

- `models/binary_plus_combined_matcher.joblib`: binary model, pairwise model, profiles, feature lists, thresholds, and references (written by `notebooks/salamander.ipynb`)
- `models/export/`: the same models as NumPy/JSON for the app (made by `scripts/export_model.py`)
- `reports/metrics/binary_evaluation.csv`: three-round binary evaluation
- `reports/metrics/and_rule_threshold_grid.csv`: AND-rule threshold grid

```python
import joblib
bundle = joblib.load("models/binary_plus_combined_matcher.joblib")

binary_model = bundle["model"]
pair_matcher = bundle["pair_matcher"]
profiles = bundle["profiles"]
binary_threshold = bundle["threshold"]
pair_threshold = bundle["pair_threshold"]
```

## Photo matcher (ResNet18, optional)

A frozen ImageNet-pretrained ResNet18 (classification head removed) embeds each photo into a 512-d vector;
identity is scored by cosine similarity (nearest-neighbour). `scripts/build_gallery.py` builds
`models/export/photo_gallery.npz` plus one reference thumbnail per animal in `data/processed/gallery_images/`.
Photos are matched to captures by File Name (`IMG-0342` in the CSV == `IMG_0342.JPG` in the archive).

**Cleaning.** Phone photos are stored landscape with an EXIF "Orientation" tag; 139 of 317 matched images are
tagged 6/8 ("rotate to view"). `clean_image` applies the tag (the "some images are rotated" fix) before
embedding, and query photos are additionally matched at four rotations (0/90/180/270), keeping the best.

**Coverage.** Of 2,870 captures, 317 have a photo (252 animals; only 47 have >=2 photos). Archive photos from
2026 have no capture row and are unused.

**Does it help identification? No.** We tried, and measured, several embedders and preprocessing steps.
Leave-one-image-out among the 47 animals with >=2 photos, ranking the true animal among photographed animals,
plus the same-vs-different-animal cosine AUC (0.5 = no signal):

| Embedder (preprocessing) | same/diff AUC | top-1 |
|---|---|---|
| ResNet18 (full frame) | 0.50 | 0.00 |
| ResNet18 / ResNet50 / ConvNeXt-Tiny (background removed + cropped, 224) | ~0.52 | 0.00–0.02 |
| ConvNeXt-Tiny (background removed, high-res 384) | 0.53 | 0.01 |

Same-animal photo pairs are **no more similar than random pairs**. A frozen ImageNet backbone encodes the scene
(hand, tray, leaf litter) and coarse body shape, not the fine dorsal spot pattern, and cropping/background-removal
(rembg) and higher resolution did not change this. DINOv2 — the self-supervised model most likely to help — could
not be fetched in the build environment (its weights host is blocked), and there are too few photos per animal
(median 1; only 47 animals with >=2) to fine-tune a metric model. So automatic photo identification is not viable
on this dataset with available tools.

**What we do instead.** Photos are used for **human confirmation**, which is how wildlife photo-ID normally works:
the app shows the uploaded photo beside each candidate's reference photo so the biologist compares the spot pattern
by eye. `PHOTO_FUSION_WEIGHT` stays **0** — the photo never changes the ranking or the verdict. The embedding code
(`photo.py`, `build_gallery.py --eval`) remains for future experiments.

**Candidate restriction gives the real accuracy gain.** Every one of the 538 multi-capture animals was recorded at
a single site, so recaptures never change site. Limiting candidates to the capture's own site (default) loses no
true match, cuts the pool from ~790 to ~150, and, combined with preferring the same sex, roughly doubles top-3/top-5
on held-out recaptures. This is the model-side change that actually improves the shortlist.

**To make photos identify individuals** (future work): detect and crop the dorsal region, embed with DINOv2 (needs
its weights host allow-listed) or a model fine-tuned with a metric-learning loss on verified IDs, then re-run
`scripts/build_gallery.py --eval` to choose `PHOTO_FUSION_WEIGHT` once photo-only top-1 is competitive.

## Limitations

- Morphometric identity retrieval is weak (see Retrieval). A strong pair score is evidence from the candidate history, not an identification.
- The ResNet18 photo matcher does not identify individuals on full-frame photos (see Photo matcher); it ships off by default and only displays reference images.
- Pairwise scores are uncalibrated; they are not probabilities of identity.
- Candidate ranking changes as more salamanders are added.
- `Recap` is a field flag; 45% of held-out captures disagree with "has an earlier record in this dataset", so the flag
  and the roster do not describe exactly the same thing.
- VIE is excluded on purpose, so morphometric similarity cannot fully replace a unique tag or photograph.
- One raw row (FP4-17) has Total Length equal to Tail Length, which is a data-entry error; it is kept in the data.
