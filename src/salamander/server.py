"""MCP server for the salamander recapture model.

Run standalone (stdio transport):   python -m salamander.server      (with src/ on PYTHONPATH, or pip install -e .)
The Streamlit app spawns it automatically through app/mcp_client.py, and any
other MCP host (Claude Desktop, Claude Code, MCP Inspector) can use it too.

Tools      find_matches, lookup_vie, get_capture_history, get_dataset_summary
Resources  salamander://model/card   (model README)
Prompts    review_capture           (how an LLM host should interpret a result)
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")  # stdout is the protocol channel; keep it clean

from mcp.server.fastmcp import FastMCP  # noqa: E402

from .config import MODEL_CARD  # noqa: E402
from .predictor import SalamanderModel  # noqa: E402

mcp = FastMCP("salamander-matcher")
_model: SalamanderModel | None = None


def model() -> SalamanderModel:
    global _model
    if _model is None:
        _model = SalamanderModel()
    return _model


@mcp.tool()
def find_matches(site: str, sex: str, weight: float, tail_length: float,
                 total_length: float, top_k: int = 3, vie_tag: str | None = None,
                 capture_date: str | None = None, photo_path: str | None = None,
                 same_site_only: bool = True) -> dict:
    """Score a new salamander capture against the history.

    Runs the binary recapture model and the pairwise identity model, applies the AND decision rule, and
    returns the verdict plus the top-k candidate animals. Candidates are limited to the same survey site by
    default (recaptures in this dataset never change site). Each candidate carries a `thumb` (relative path
    to its reference photo) and the min/max recorded range for each measurement, for display and comparison.
    VIE tag and capture date are NOT model inputs (leakage); if given they are cross-checked and returned
    under `field_evidence`.

    `photo_path` is an optional, experimental hook: a photo can be embedded with ResNet18 and compared to the
    gallery, but on this dataset those embeddings do not discriminate individuals (see docs/model_card.md), so
    it never changes the verdict or ranking. The app uses photos for side-by-side human confirmation instead.

    Args:
        site: Survey site (AMIC, Bayfront, Burke, FieldPonds, Golf).
        sex: "M" or "F".
        weight: Body weight in the dataset's units.
        tail_length: Tail length in the dataset's units.
        total_length: Total length (SVL + tail) in the dataset's units.
        top_k: Number of ranked candidates to return (1-10).
        vie_tag: Optional 4-letter VIE color tag, e.g. "PBBP".
        capture_date: Optional capture date, YYYY-MM-DD.
        photo_path: Optional path to a photo of the new capture (experimental; see above).
        same_site_only: Limit candidates to animals recorded at the same site (default True).
    """
    return model().find_matches(site, sex, weight, tail_length, total_length,
                                max(1, min(10, top_k)), vie_tag, capture_date, photo_path, same_site_only)


@mcp.tool()
def lookup_vie(vie_tag: str, site: str | None = None) -> dict:
    """Find animals on record with this exact VIE tag, plus tags one letter away."""
    return model().vie_lookup(vie_tag, site)


@mcp.tool()
def get_capture_history(salamander_id: str) -> dict:
    """Return every recorded capture of one salamander, oldest first."""
    return model().capture_history(salamander_id)


@mcp.tool()
def get_dataset_summary() -> dict:
    """Sites, record counts, year span, measurement ranges and model thresholds."""
    return model().summary()


@mcp.resource("salamander://model/card")
def model_card() -> str:
    """The model README (architecture, inputs, metrics, limitations)."""
    return MODEL_CARD.read_text(encoding="utf-8")


@mcp.prompt()
def review_capture(site: str, sex: str, weight: float, tail_length: float, total_length: float) -> str:
    """Prompt template: ask a host LLM to run and explain a match."""
    return (
        f"Call find_matches for a {sex} salamander at {site} with weight {weight}, tail length "
        f"{tail_length} and total length {total_length}. Report the verdict, both model "
        "probabilities against their thresholds, and the top candidates. If the verdict is "
        "'needs review', explain which model disagreed and what a field worker should check "
        "(VIE tag, photo) before logging the animal as new or recaptured."
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
