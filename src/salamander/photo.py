"""ResNet18 photo matcher: clean an image, embed it, and compare to the gallery.

A frozen ImageNet-pretrained ResNet18 (final classification layer removed) turns each photo into a
512-d embedding; identity is judged by cosine similarity between embeddings (nearest-neighbour
matching), exactly as the reference notebook's image experiments did. This is the only part of the
project that needs torch, and it is imported lazily so the measurement-only path keeps running on a
plain numpy + pandas install.

Cleaning: phone cameras store a landscape frame plus an EXIF "Orientation" tag; ~45% of this dataset's
photos are tagged 6/8 ("rotate 90 degrees to view"). ``clean_image`` applies that tag so the pixels
match reality. For robustness we also compare each query against four rotations and keep the best match.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import EMBED_DIM, IMAGE_SIZE

TORCH_HINT = (
    "The photo matcher needs PyTorch. Install it with:  pip install -r requirements-photo.txt  "
    "(or  pip install torch torchvision pillow)."
)
# ImageNet normalisation (what ResNet18 was trained with).
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except Exception:
        return False


def clean_image(img):
    """Apply the EXIF orientation tag (the 'some images are rotated' fix) and return an RGB PIL image."""
    from PIL import ImageOps
    return ImageOps.exif_transpose(img).convert("RGB")


def load_image(path):
    from PIL import Image
    with Image.open(path) as im:
        return clean_image(im)


@lru_cache(maxsize=1)
def _model():
    """Frozen ResNet18 with the classifier head replaced by identity; returns (model, preprocess)."""
    try:
        import torch
        from torchvision import transforms
        from torchvision.models import ResNet18_Weights, resnet18
    except Exception as e:  # pragma: no cover - environment without torch
        raise ImportError(TORCH_HINT) from e

    weights = ResNet18_Weights.IMAGENET1K_V1
    net = resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])
    return net, preprocess


def _l2(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.clip(n, 1e-12, None)


def embed_images(imgs, batch_size: int = 32) -> np.ndarray:
    """Embed a list of PIL images into L2-normalised 512-d vectors [N, EMBED_DIM]."""
    import torch
    net, preprocess = _model()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            batch = torch.stack([preprocess(im) for im in imgs[i:i + batch_size]])
            out.append(net(batch).cpu().numpy().astype(np.float32))
    if not out:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    return _l2(np.concatenate(out, 0))


def embed_paths(paths, batch_size: int = 32) -> np.ndarray:
    return embed_images([load_image(p) for p in paths], batch_size=batch_size)


def embed_query(path_or_img, rotations=(0, 90, 180, 270)) -> np.ndarray:
    """Embed one query photo at several rotations (rotation-robust matching).

    Returns [R, EMBED_DIM]; callers take the max cosine similarity over the R rotations so a sideways
    phone shot still matches an upright gallery image.
    """
    img = path_or_img if hasattr(path_or_img, "size") else load_image(path_or_img)
    variants = [img.rotate(-r, expand=True) if r else img for r in rotations]
    return embed_images(variants)


def cosine_to_gallery(query_vecs: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Best cosine similarity of any query rotation to each gallery embedding -> [n_gallery]."""
    if gallery.shape[0] == 0 or query_vecs.shape[0] == 0:
        return np.zeros(gallery.shape[0], dtype=np.float32)
    sims = _l2(query_vecs) @ gallery.T          # [R, n_gallery]
    return sims.max(axis=0)


class PhotoGallery:
    """Loaded ResNet18 gallery: per-image embeddings tagged with Salamander IDs."""

    def __init__(self, embeddings: np.ndarray, salamander_ids: np.ndarray):
        self.embeddings = embeddings.astype(np.float32)
        self.salamander_ids = np.asarray(salamander_ids, dtype=object)
        self.animals = sorted(set(self.salamander_ids.tolist()))

    @classmethod
    def load(cls, path: Path):
        if not Path(path).exists():
            return None
        z = np.load(path, allow_pickle=True)
        return cls(z["embeddings"], z["salamander_ids"])

    def has(self, salamander_id: str) -> bool:
        return salamander_id in set(self.animals)

    def similarity_by_animal(self, query_vecs: np.ndarray) -> dict[str, float]:
        """Map each animal that has photos to its best query-to-gallery cosine similarity."""
        sims = cosine_to_gallery(query_vecs, self.embeddings)
        best: dict[str, float] = {}
        for sid, s in zip(self.salamander_ids, sims):
            if s > best.get(sid, -1.0):
                best[sid] = float(s)
        return best
