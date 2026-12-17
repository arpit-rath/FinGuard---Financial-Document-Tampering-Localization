"""Datasets: FinGuard-IN folders and (optionally) DocTamper LMDB files."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (m > 127).astype(np.uint8)


def jpeg_roundtrip(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def tamper_aware_crop(img, mask, size, p_pos=0.7, rng=random):
    """Random crop; with prob p_pos centred near tampered pixels (they are only ~1% of a page)."""
    h, w = mask.shape
    if h < size or w < size:
        ph, pw = max(h, size), max(w, size)
        img2 = np.full((ph, pw, 3), 255, np.uint8)
        img2[:h, :w] = img
        m2 = np.zeros((ph, pw), np.uint8)
        m2[:h, :w] = mask
        img, mask, h, w = img2, m2, ph, pw
    ys, xs = np.nonzero(mask)
    if len(ys) and rng.random() < p_pos:
        k = rng.randrange(len(ys))
        cy, cx = ys[k], xs[k]
        y0 = int(np.clip(cy - rng.randrange(size), 0, h - size))
        x0 = int(np.clip(cx - rng.randrange(size), 0, w - size))
    else:
        y0, x0 = rng.randrange(h - size + 1), rng.randrange(w - size + 1)
    return img[y0:y0 + size, x0:x0 + size], mask[y0:y0 + size, x0:x0 + size]


def augment(img, rng=random):
    """Degradations applied on the fly (cheap ones only; heavy scan simulation is offline)."""
    if rng.random() < 0.5:
        img = jpeg_roundtrip(img, rng.randint(60, 95))
    if rng.random() < 0.15:
        s = rng.uniform(0.75, 0.95)
        h, w = img.shape[:2]
        img = cv2.resize(cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (w, h),
                         interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.2:
        img = np.clip(img.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
    return img


def to_tensors(img, mask):
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)
    y = torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0)
    return x, y


class FolderDataset(Dataset):
    """FinGuard-IN layout: images/<id>.jpg, masks/<id>.png, splits/<split>.txt"""

    def __init__(self, root, split="train", crop=512, train=True, repeat=1):
        self.root = Path(root)
        ids = (self.root / "splits" / f"{split}.txt").read_text().split()
        self.ids = ids * repeat
        self.crop, self.train = crop, train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        did = self.ids[i]
        img = read_rgb(self.root / "images" / f"{did}.jpg")
        mask = read_mask(self.root / "masks" / f"{did}.png")
        img, mask = tamper_aware_crop(img, mask, self.crop, p_pos=0.7 if self.train else 0.0)
        if self.train:
            img = augment(img)
        return to_tensors(img, mask)


class DocTamperLMDB(Dataset):
    """DocTamper is distributed as LMDB files holding encoded images and masks.

    Keys are expected as b'image-%09d' and b'label-%09d' (1-based). Run
    `python train.py --inspect_lmdb <path>` first to confirm the key format of your copy.
    """

    def __init__(self, path, crop=512, max_items=None, train=True):
        self.path, self.crop, self.train = str(path), crop, train
        import lmdb
        env = lmdb.open(self.path, readonly=True, lock=False, readahead=False, meminit=False)
        with env.begin() as txn:
            n = txn.get(b"num-samples")
            self.n = int(n) if n is not None else txn.stat()["entries"] // 2
        env.close()
        if max_items:
            self.n = min(self.n, max_items)
        self.env = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.env is None:
            import lmdb
            self.env = lmdb.open(self.path, readonly=True, lock=False, readahead=False, meminit=False)
        with self.env.begin() as txn:
            ib = txn.get(b"image-%09d" % (i + 1))
            lb = txn.get(b"label-%09d" % (i + 1))
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(ib, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = (cv2.imdecode(np.frombuffer(lb, np.uint8), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        img, mask = tamper_aware_crop(img, mask, self.crop, p_pos=0.5 if self.train else 0.0)
        if self.train:
            img = augment(img)
        return to_tensors(img, mask)


def inspect_lmdb(path, n=6):
    import lmdb
    env = lmdb.open(str(path), readonly=True, lock=False)
    with env.begin() as txn:
        print("entries:", txn.stat()["entries"])
        for k, (key, val) in enumerate(txn.cursor()):
            print(key[:40], len(val))
            if k >= n:
                break
