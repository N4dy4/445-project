"""Build the ResNet18 photo gallery from the raw photo archive in data/raw/.

    python scripts/build_gallery.py            # build gallery + per-animal thumbnails
    python scripts/build_gallery.py --eval     # also run held-out retrieval + fusion-weight sweep

Needs torch (see requirements-photo.txt) and the "*Salamander Photos*.zip" archive in data/raw/.
Writes:
    models/export/photo_gallery.npz         per-image ResNet18 embeddings + Salamander IDs
    data/processed/gallery_images/<slug>.jpg one cleaned reference photo per animal (for the UI)
    data/processed/photo_manifest.csv        salamander_id, file_name, year, thumb, n_images

Images are matched to captures by File Name (IMG-0342 in the CSV == IMG_0342.JPG in the zip) and cleaned
with the EXIF orientation tag before embedding. Only captures whose animal is in the dataset are used.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salamander import photo  # noqa: E402
from salamander.config import (DATA_RAW, GALLERY_IMAGES, PHOTO_ARCHIVE_GLOB,  # noqa: E402
                               PHOTO_GALLERY, PHOTO_MANIFEST, RAW_CAPTURES)

THUMB_MAX = 512


def _norm(name: str) -> str:
    name = re.sub(r"\.(jpg|jpeg|png)$", "", str(name), flags=re.I)
    return re.sub(r"[^0-9A-Za-z]", "", name).upper()


def _slug(salamander_id: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(salamander_id)).strip("_")


def find_archive() -> Path:
    hits = sorted(DATA_RAW.glob(PHOTO_ARCHIVE_GLOB))
    if not hits:
        raise FileNotFoundError(f"No photo archive matching {PHOTO_ARCHIVE_GLOB!r} in {DATA_RAW}")
    return hits[-1]


def match_captures() -> tuple[zipfile.ZipFile, pd.DataFrame]:
    """Join the capture CSV to the archive's image members by normalised File Name."""
    df = pd.read_csv(RAW_CAPTURES)
    zf = zipfile.ZipFile(find_archive())
    members = {_norm(Path(m).name): m for m in zf.namelist() if not m.endswith("/")}
    df["member"] = df["File Name"].map(lambda x: members.get(_norm(x)))
    matched = df[df["member"].notna()].copy()
    print(f"{len(matched)} captures have a photo, across {matched['Salamander ID'].nunique()} animals "
          f"(archive holds {len(members)} images).")
    return zf, matched


def build(eval_mode: bool = False) -> None:
    zf, matched = match_captures()
    GALLERY_IMAGES.mkdir(parents=True, exist_ok=True)
    PHOTO_GALLERY.parent.mkdir(parents=True, exist_ok=True)

    embeddings, ids, file_names, years = [], [], [], []
    manifest: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Embed in capture order, newest reference image per animal wins the thumbnail slot.
        matched = matched.sort_values(["Salamander ID", "Year"])
        imgs, rows = [], []
        for _, r in matched.iterrows():
            dest = tmp / f"{_norm(r['File Name'])}.jpg"
            with zf.open(r["member"]) as src, open(dest, "wb") as g:
                g.write(src.read())
            imgs.append(photo.load_image(dest))      # EXIF-cleaned, RGB
            rows.append(r)
        print(f"Embedding {len(imgs)} images with ResNet18 ...")
        vecs = photo.embed_images(imgs)
        for r, v, im in zip(rows, vecs, imgs):
            sid = str(r["Salamander ID"])
            embeddings.append(v); ids.append(sid); file_names.append(str(r["File Name"])); years.append(int(r["Year"]))
            slug = _slug(sid)
            thumb = GALLERY_IMAGES / f"{slug}.jpg"
            thumb_im = im.copy(); thumb_im.thumbnail((THUMB_MAX, THUMB_MAX))
            thumb_im.save(thumb, "JPEG", quality=85)   # latest capture overwrites -> most recent wins
            m = manifest.setdefault(sid, {"salamander_id": sid, "file_name": str(r["File Name"]),
                                          "year": int(r["Year"]), "thumb": f"gallery_images/{slug}.jpg", "n_images": 0})
            m["n_images"] += 1
            m["file_name"] = str(r["File Name"]); m["year"] = int(r["Year"])

    np.savez_compressed(PHOTO_GALLERY, embeddings=np.asarray(embeddings, dtype=np.float32),
                        salamander_ids=np.asarray(ids, dtype=object),
                        file_names=np.asarray(file_names, dtype=object),
                        years=np.asarray(years, dtype=np.int32))
    pd.DataFrame(manifest.values()).sort_values("salamander_id").to_csv(PHOTO_MANIFEST, index=False)
    print(f"Saved {PHOTO_GALLERY} ({len(embeddings)} embeddings), "
          f"{len(manifest)} thumbnails in {GALLERY_IMAGES}, manifest {PHOTO_MANIFEST}")

    if eval_mode:
        evaluate(np.asarray(embeddings, dtype=np.float32), np.asarray(ids, dtype=object),
                 np.asarray(file_names, dtype=object))


def _rank_of(sid: str, scores: dict[str, float]) -> int:
    order = sorted(scores, key=scores.get, reverse=True)
    return order.index(sid) + 1 if sid in order else len(order) + 1


def evaluate(embeddings: np.ndarray, ids: np.ndarray, file_names: np.ndarray) -> None:
    """Leave-one-image-out retrieval and a pair/photo/fusion comparison (prints what the model card reports)."""
    from salamander.photo import _l2
    from salamander.predictor import SalamanderModel

    E = _l2(embeddings)
    uniq, counts = np.unique(ids, return_counts=True)
    multi = set(uniq[counts >= 2])
    idx = [i for i, s in enumerate(ids) if s in multi]

    # 1. Photo-only nearest-neighbour retrieval among animals that have >=2 photos.
    ranks = []
    for i in idx:
        sim = E[i] @ E.T
        sim[i] = -np.inf
        best: dict[str, float] = {}
        for j, s in enumerate(sim):
            if np.isfinite(s) and s > best.get(ids[j], -np.inf):
                best[ids[j]] = s
        ranks.append(_rank_of(ids[i], best))
    ranks = np.array(ranks)
    print(f"\nPhoto-only retrieval (leave-one-image-out, {len(multi)} animals with >=2 photos, {len(idx)} queries):")
    print(f"  top1 {np.mean(ranks <= 1):.3f}  top3 {np.mean(ranks <= 3):.3f}  "
          f"top5 {np.mean(ranks <= 5):.3f}  median rank {np.median(ranks):.0f}")

    # 2. Pair vs photo vs fusion, ranking the true animal against the full profile pool.
    model = SalamanderModel()
    if model.photo_gallery is None:
        return
    prof_ids = model.profiles["Salamander ID"].astype(str).to_numpy()
    raw = pd.read_csv(RAW_CAPTURES)
    raw["k"] = raw["File Name"].map(_norm)
    rawk = raw.set_index("k")
    weights = [0.0, 0.3, 0.5, 0.7, 1.0]
    pair_rank, photo_rank, fused = [], [], {w: [] for w in weights}
    for i in idx:
        sid = ids[i]
        if sid not in set(prof_ids):
            continue
        row = rawk.loc[_norm(file_names[i])]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        feats = model.build_query_features(row["Site"], row["Sex"], row["Weight"], row["Tail Length"], row["Total Length"])
        pair = model.pair_proba(model.pair_features_for(feats.iloc[0]))
        pair_by = {prof_ids[j]: float(pair[j]) for j in range(len(prof_ids))}
        sim = E[i] @ E.T; sim[i] = -np.inf
        photo_by: dict[str, float] = {}
        for j, s in enumerate(sim):
            if np.isfinite(s) and s > photo_by.get(ids[j], -np.inf):
                photo_by[ids[j]] = float(s)
        pair_rank.append(_rank_of(sid, pair_by)); photo_rank.append(_rank_of(sid, photo_by))
        for w in weights:
            fused_by = {a: (1 - w) * pair_by.get(a, 0.0) + (w * photo_by[a] if a in photo_by else 0.0) for a in prof_ids}
            fused[w].append(_rank_of(sid, fused_by))

    def line(r):
        r = np.array(r); return f"top1 {np.mean(r <= 1):.3f}  top3 {np.mean(r <= 3):.3f}  median {np.median(r):.0f}"
    print("\nRanking the true animal in the full pool (lower rank = better):")
    print("  pair-only :", line(pair_rank))
    print("  photo-only:", line(photo_rank))
    for w in weights:
        print(f"  fused w={w}:", line(fused[w]))
    print("\nNOTE: raw ResNet18 on full-frame photos does not discriminate individuals (photo-only top1 ~ 0); "
          "set PHOTO_FUSION_WEIGHT only if a crop/fine-tuned embedder makes photo-only competitive.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true", help="also run held-out retrieval + fusion sweep")
    build(eval_mode=ap.parse_args().eval)
