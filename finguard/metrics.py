"""Pixel-level tampering metrics."""
from __future__ import annotations

import numpy as np


class PixelMeter:
    """Accumulates global and per-image pixel scores at a fixed threshold."""

    def __init__(self, thr=0.5):
        self.thr = thr
        self.tp = self.fp = self.fn = 0
        self.per_image_f1 = []
        self.per_image_iou = []
        self.img_scores, self.img_labels = [], []

    def update(self, prob: np.ndarray, gt: np.ndarray):
        pred = prob >= self.thr
        gt = gt > 0
        tp = int((pred & gt).sum())
        fp = int((pred & ~gt).sum())
        fn = int((~pred & gt).sum())
        self.tp += tp
        self.fp += fp
        self.fn += fn
        if gt.any():
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            self.per_image_f1.append(f1)
            self.per_image_iou.append(tp / max(1, tp + fp + fn))
        # image-level score: mean of the top 0.1% pixel probabilities (robust to single hot pixels)
        flat = np.sort(prob.ravel())
        k = max(1, flat.size // 1000)
        self.img_scores.append(float(flat[-k:].mean()))
        self.img_labels.append(int(gt.any()))

    def result(self):
        p = self.tp / max(1, self.tp + self.fp)
        r = self.tp / max(1, self.tp + self.fn)
        return {
            "precision": p, "recall": r, "f1": 2 * p * r / max(1e-9, p + r),
            "iou": self.tp / max(1, self.tp + self.fp + self.fn),
            "mean_f1_tampered": float(np.mean(self.per_image_f1)) if self.per_image_f1 else 0.0,
            "mean_iou_tampered": float(np.mean(self.per_image_iou)) if self.per_image_iou else 0.0,
            "image_auc": auc(self.img_scores, self.img_labels),
            "n_images": len(self.img_labels),
        }


def auc(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U formulation
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
