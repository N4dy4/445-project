"""Check that src/salamander reproduces the NOTEBOOK's own functions on the trained bundle.

Pulls ``make_binary_row`` / ``create_pair_features`` / ``find_match_probabilities`` straight out of
notebooks/salamander.ipynb, runs them against models/binary_plus_combined_matcher.joblib (scikit-learn
objects), and compares with the portable NumPy implementation on the SAME candidate profiles.

Needs the training environment (requirements-train.txt, scikit-learn==1.6.1):

    python scripts/check_notebook_parity.py                 # compare package vs notebook
    python scripts/check_notebook_parity.py --write-golden  # refresh tests/fixtures/notebook_golden.json

The golden file lets tests/test_predictor.py check the notebook's numbers without scikit-learn.
"""
import ast, json, sys, warnings, zlib
from pathlib import Path
import joblib, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salamander.config import BUNDLE_PATH, EXPORT_DIR  # noqa: E402
from salamander.predictor import SalamanderModel  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "salamander.ipynb"
NEEDED = ["add_base", "age_class", "make_binary_row", "create_pair_features", "find_match_probabilities"]


def notebook_functions() -> str:
    """Source of NEEDED functions from the final-model cell (the one that defines make_binary_row)."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "def make_binary_row" in "".join(c["source"]))
    tree, lines = ast.parse(src), src.split("\n")
    funcs = {n.name: "\n".join(lines[n.lineno - 1:n.end_lineno]) for n in tree.body if isinstance(n, ast.FunctionDef)}
    return "\n\n".join(funcs[n] for n in NEEDED)


def _usable(hist: pd.DataFrame) -> pd.DataFrame:
    """Captures a user could enter (the app rejects total <= tail; one raw row has Total == Tail)."""
    h = hist.dropna(subset=["Weight", "Tail Length", "Total Length"])
    return h[(h["Total Length"] > h["Tail Length"]) & (h["Weight"] > 0)]


def write_golden(g: dict, b: dict, n: int = 25) -> None:
    """Notebook outputs for fixed inputs: binary features + probability, and pair probabilities for 8 candidates."""
    out = []   # candidates are stored with exact floats: tree splits can sit on a rounding boundary
    rows = _usable(b["hist"]).sample(n, random_state=7)
    for _, r in rows.iterrows():
        a = (r["Site"], r["Sex"], float(r["Weight"]), float(r["Tail Length"]), float(r["Total Length"]))
        X = g["make_binary_row"](*a)
        cands = b["profiles"].sample(8, random_state=zlib.crc32(str(r["Salamander ID"]).encode()) % 1000).reset_index(drop=True)
        query = dict(Site=a[0], Sex=a[1], Weight=a[2], SVL=a[4] - a[3], capture_count=1, **{"Tail Length": a[3], "Total Length": a[4]})
        pp = g["find_match_probabilities"](query, cands)
        out.append({"input": list(a), "features": {k: (None if pd.isna(v) else float(v)) for k, v in X.iloc[0].items() if k not in ("Site", "Sex")},
                    "binary_probability": float(g["final_binary_model"].predict_proba(X)[0, 1]),
                    "candidates": [{k: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v)) for k, v in rec.items()} for rec in cands.to_dict(orient="records")], "pair_probabilities": [float(x) for x in pp.to_numpy()]})
    path = ROOT / "tests" / "fixtures" / "notebook_golden.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out))
    print("wrote", path, len(out), "cases")


def main(n_cases: int = 100) -> None:
    b = joblib.load(BUNDLE_PATH)
    g = dict(np=np, pd=pd, edges=b["edges"], ref=b["ref"], REL=["Weight", "SVL", "Total Length", "Tail Length", "cond"],
             TUNING_FEATS=b["feats"], PAIR_FEATURES=b["pair_features"], profiles=b["profiles"],
             final_binary_model=b["model"], final_pair_model=b["pair_matcher"])
    exec(notebook_functions(), g)

    if "--write-golden" in sys.argv:
        return write_golden(g, b)

    M = SalamanderModel()
    M.profiles = b["profiles"].reset_index(drop=True)     # same candidate pool as the notebook
    cases = _usable(b["hist"]).sample(n_cases, random_state=1)
    d_bin = d_pair = 0.0
    same_best = 0
    for _, r in cases.iterrows():
        a = (r["Site"], r["Sex"], float(r["Weight"]), float(r["Tail Length"]), float(r["Total Length"]))
        nb_bin = g["final_binary_model"].predict_proba(g["make_binary_row"](*a))[0, 1]
        query = dict(Site=a[0], Sex=a[1], Weight=a[2], SVL=a[4] - a[3], capture_count=1, **{"Tail Length": a[3], "Total Length": a[4]})
        nb_pair = g["find_match_probabilities"](query)
        out = M.find_matches(*a, 3)
        d_bin = max(d_bin, abs(nb_bin - out["binary_probability"]))
        d_pair = max(d_pair, abs(nb_pair.max() - out["pair_probability"]))
        same_best += nb_pair.idxmax() == out["best_candidate"]
    print(f"{n_cases} cases | max |binary diff| = {d_bin:.2e} | max |best pair diff| = {d_pair:.2e} | same best candidate {same_best}/{n_cases}")
    assert d_bin < 1e-9 and d_pair < 1e-9 and same_best == n_cases
    print("package matches the notebook")


if __name__ == "__main__":
    main()
