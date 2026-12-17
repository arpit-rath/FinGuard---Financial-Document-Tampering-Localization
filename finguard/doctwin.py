"""DocTwin support (UCSB and Amazon, 2026): generative document forgeries, each paired with
its genuine twin. https://github.com/UCSB-AI/DocTwin , https://huggingface.co/datasets/rippleripple/DocTwin

Masks are the edited lines' rectangles (from `tampered_bboxes`), not pixel-tight outlines.
Only F2 (one field spliced) and F3 (2 to 4 consistent fields spliced) forgeries are used:
F1 regenerates the whole page, so its "mask" is the entire page and teaches no localization.

Expected layout after downloading the train split into a clone of the DocTwin repo:
  <repo>/train/v2*/train.json, val.json            manifests (paths relative to the data root)
  <repo>/doctwin_data/train_v1/...                 page images and forgeries
"""
from __future__ import annotations

import glob
import json
import random
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from finguard.data import augment, read_rgb, tamper_aware_crop, to_tensors

SETTINGS = ("F2", "F3")


def box_mask(shape_hw, boxes_xywh):
    m = np.zeros(shape_hw, np.uint8)
    h, w = shape_hw
    for x, y, bw, bh in boxes_xywh:
        x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
        x1, y1 = min(w, int(np.ceil(x + bw))), min(h, int(np.ceil(y + bh)))
        m[y0:y1, x0:x1] = 1
    return m


def find_manifest(repo, split):
    """Full-resolution manifest (train/v2/<split>.json) if present, else any train/v2*/ one."""
    cands = sorted(glob.glob(str(Path(repo) / "train" / "v2*" / f"{split}.json")))
    full = [c for c in cands if Path(c).parent.name == "v2"]
    return (full or cands or [None])[0]


def load_items(repo, split="train", data_root=None, settings=SETTINGS, max_pages=None, seed=0):
    """Returns (items, data_root, manifest_path, stats). Item = (rel_path, boxes_xywh, corpus, label)."""
    man = find_manifest(repo, split)
    if man is None:
        raise FileNotFoundError(f"no train/v2*/{split}.json under {repo}: download train/meta.tar.gz first")
    root = Path(data_root) if data_root else Path(repo) / "doctwin_data" / "train_v1"
    rows = json.load(open(man))
    rng = random.Random(seed)
    rng.shuffle(rows)
    items, seen, stats = [], set(), {"entries": len(rows), "missing_images": 0, "no_usable_fake": 0}
    pages = 0
    for e in rows:
        fakes = [e[k] for k in ("fake_single", "fake_multi") if e.get(k)]
        fakes = [f for f in fakes if f.get("setting") in settings and f.get("tampered_bboxes")]
        if not fakes:
            stats["no_usable_fake"] += 1
            continue
        paths = [e["real"]] + [f["path"] for f in fakes]
        if not all((root / p).is_file() for p in paths):
            stats["missing_images"] += 1  # e.g. corpora not downloaded, or DocILE
            continue
        corpus = e.get("source_dataset", "?")
        if e["real"] not in seen:
            items.append((e["real"], [], corpus, 0))
            seen.add(e["real"])
        for f in fakes:
            items.append((f["path"], f["tampered_bboxes"], corpus, 1))
        pages += 1
        if max_pages and pages >= max_pages:
            break
    stats.update({"pages": pages, "images": len(items), "forgeries": sum(i[3] for i in items),
                  "genuine": sum(1 - i[3] for i in items)})
    by = {}
    for it in items:
        by[it[2]] = by.get(it[2], 0) + 1
    stats["by_corpus"] = by
    return items, root, man, stats


class DocTwinDataset(Dataset):
    def __init__(self, items, root, crop=512, train=True, repeat=1):
        self.items, self.root, self.crop, self.train = items * repeat, Path(root), crop, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel, boxes, _, _ = self.items[i]
        img = read_rgb(self.root / rel)
        mask = box_mask(img.shape[:2], boxes)
        img, mask = tamper_aware_crop(img, mask, self.crop, p_pos=0.7 if self.train else 0.0)
        if self.train:
            img = augment(img)
        return to_tensors(img, mask)


def val_pages(repo, n=40, seed=1):
    """(image, mask) loaders for full-page validation/calibration on the DocTwin val split."""
    items, root, _, _ = load_items(repo, "val", seed=seed)
    rng = random.Random(seed)
    fakes = [i for i in items if i[3] == 1]
    reals = [i for i in items if i[3] == 0]
    pick = rng.sample(fakes, min(len(fakes), (2 * n) // 3)) + rng.sample(reals, min(len(reals), n // 3))

    def loader(it):
        def f():
            img = read_rgb(root / it[0])
            return img, box_mask(img.shape[:2], it[1])
        return f
    return [loader(it) for it in pick]
