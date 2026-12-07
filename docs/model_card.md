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

1. Read `data/raw/salamander_captures_2020-2025.csv`.
2. Rebuild missing SVL values as `Total Length - Tail Length`.
3. Derive morphometric features, including tail ratio and body condition.
4. Split animals into group-held-out training and test sets.
5. Tune the binary classifier across three random rounds.
6. Build positive and negative capture pairs for the pairwise matcher.
7. Select the pairwise model by out-of-fold AUC, PR-AUC, and macro F1.
8. Validate identity ranking with earlier captures only.
9. Refit the selected models on the available training data.
10. Save the combined artifact and CSV evaluation report.
11. Present records as recapture, new, or needs-review according to the AND rule.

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

- Data: `data/raw/salamander_captures_2020-2025.csv`
- Binary target: `Recap`
- Split: three 80/20 salamander-group-held-out rounds
- Binary candidate models: HistGradientBoosting, logistic regression, and Extra Trees
- Pairwise target: `same animal = 1`, `different animal = 0`
- Pairwise candidate models: logistic regression and HistGradientBoosting
- Pair profile: median measurements, observed ranges, capture count, and growth trend
- Evaluation: five-fold grouped out-of-fold predictions for model selection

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

Best round: Round 1.

| Metric | Value |
|---|---|
| Test rows | 699 |
| Test unique animals | 158 |
| AUC | 0.761976 |
| PR-AUC | 0.669487 |
| Macro F1 | 0.682791 |
| Accuracy | 0.706724 |
| Recapture recall | 0.539286 |
| Recapture precision | 0.665198 |
| Threshold | 0.58 |
| True new / TN | 343 |
| False recapture / FP | 76 |
| False new / FN | 129 |
| True recapture / TP | 151 |

Best binary model: `HistGradientBoostingClassifier` with `learning_rate=0.03`, `max_iter=500`, `max_depth=3`, `min_samples_leaf=20`, and `l2_regularization=10`.

### Pairwise identity model

The pairwise training set contains 3,348 rows: 372 same-animal pairs and 2,976 different-animal pairs. It contains 173 unique query animals.

| Metric | Value |
|---|---|
| Selected model | HistGradientBoosting, depth 3 |
| Pair AUC | 0.9219 |
| Pair PR-AUC | 0.5791 |
| Pair macro F1 | 0.7327 |
| Pair threshold | 0.75 |

These pairwise metrics indicate strong ranking information, but PR-AUC and macro F1 are more meaningful here than pair accuracy alone.

### Interpretation

The binary model is a moderate baseline. It has 70.67% test accuracy and 0.6695 test PR-AUC, but misses 129 recaptures.

The pairwise model provides strong same-versus-different pair discrimination with 0.9219 AUC, while its 0.5791 PR-AUC is lower than the previous estimate and should be reported accurately. It should be reported as a paired candidate-evidence model, not as a replacement for the binary recapture model.

The combined AND rule treats agreement as stronger evidence and disagreement as uncertainty. This rule has not yet been evaluated end-to-end on held-out recapture labels, so its own precision, recall, and needs-review rate should not be inferred from the individual model metrics.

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

## Limitations

- Pairwise scores require calibration before being reported as true probabilities.
- A strong pairwise match should be interpreted as evidence from the existing candidate history.
- Candidate ranking can change as more salamanders are added.
- VIE is excluded on purpose, so morphometric similarity cannot fully replace a unique tag or photograph.