"""Instance encoding from isolated renders and text-query retrieval."""

from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .pipeline import PIPE, extract_subset, padded_box, render_rgb


def _to_uint8(t: torch.Tensor) -> np.ndarray:
    return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _isolated_crop(mapper, subset, cam, iid: int, padding: float, kernel_size: float = 0.1):
    """Crop of one instance rendered alone in one view, or None if it is not visible."""
    bg = torch.zeros(3, device="cuda")
    mask = mapper.labels(cam, PIPE, bg).label_map.cpu().numpy() == iid
    if mask.sum() == 0:
        return None
    y1, y2, x1, x2 = padded_box(mask, padding, *mask.shape)
    return render_rgb(cam, subset, kernel_size)[:, y1:y2, x1:x2]


def clip_instance_embeddings(mapper, gaussians, clip, ranked, views, num_views: int = 5,
                             padding: float = 0.1):
    """Mean CLIP embedding over the ``num_views`` largest views of each instance.

    The Gaussians of the instance are rendered alone and cropped to its padded
    bounding box. Views in which the instance is not visible are skipped and
    the next candidate is used instead.

    Returns:
        dict with ``instance_ids`` [N], ``embeddings`` [N, D] and ``valid`` [N].
    """
    ids, embs, valid = [], [], []
    for iid, _, _ in tqdm(ranked, desc="CLIP encoding"):
        subset = extract_subset(gaussians, mapper.instance_ids == iid)
        crops = []
        for _, cam in views[iid]:
            if len(crops) >= num_views:
                break
            crop = _isolated_crop(mapper, subset, cam, iid, padding)
            if crop is not None:
                crops.append(crop)
        if crops:
            e = clip.embed_images([Image.fromarray(_to_uint8(c)) for c in crops]).mean(dim=0)
            embs.append((e / (e.norm() + 1e-8)).cpu())
            valid.append(True)
        else:
            embs.append(torch.zeros(clip.embed_dim))
            valid.append(False)
        ids.append(iid)
    return {"instance_ids": np.array(ids, dtype=np.int64),
            "embeddings": torch.stack(embs).numpy() if embs else np.zeros((0, clip.embed_dim)),
            "valid": np.array(valid, dtype=bool)}


def match_relative(inst: Dict, text_emb: torch.Tensor, queries: List[str], clip,
                   threshold: float = 0.85, sim_abs_min: float = 0.5) -> Dict[str, List[int]]:
    """CLIP retrieval with a relative threshold.

    Scores are logit-scaled cosine similarities shifted by their per-query
    minimum. An instance is selected when its score is at least ``threshold``
    times the best score; queries whose best scaled similarity is below
    ``sim_abs_min`` select nothing.
    """
    valid = inst["valid"]
    emb = torch.from_numpy(inst["embeddings"]).cuda()[torch.from_numpy(valid).bool()]
    ids = inst["instance_ids"][valid]
    if emb.shape[0] == 0:
        return {q: [] for q in queries}

    emb = (emb / emb.norm(p=2, dim=-1, keepdim=True)).float()
    sim = clip.rescale(emb @ text_emb.float().T)
    score = sim - sim.min(dim=0, keepdim=True).values
    thr = torch.full((len(queries),), threshold, dtype=torch.float32, device=sim.device)
    sel = score >= score.max(dim=0, keepdim=True).values * thr[None, :]
    sel[:, sim.max(dim=0).values < sim_abs_min] = False

    sel = sel.T
    return {q: [int(ids[j]) for j in sel[i].nonzero(as_tuple=True)[0].cpu().tolist()]
            for i, q in enumerate(queries)}
