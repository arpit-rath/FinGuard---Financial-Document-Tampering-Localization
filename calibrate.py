"""Pick the pixel decision threshold on the VALIDATION split (never on test).

  python calibrate.py --data data/finguard_in --ckpt checkpoints/best.pt

Writes checkpoints/threshold.json, which evaluate.py and the demo then use.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from finguard.data import read_mask, read_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/finguard_in")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--max", type=int, default=0)
    args = ap.parse_args()

    import torch
    from finguard.model import load_model, predict_full
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(args.ckpt, dev)
    root = Path(args.data)
    ids = (root / "splits" / "val.txt").read_text().split()
    if args.max:
        ids = ids[:args.max]
    bins = np.linspace(0, 1, 101)
    pos = np.zeros(100, np.int64)
    neg = np.zeros(100, np.int64)
    for i, did in enumerate(ids, 1):
        prob = predict_full(model, read_rgb(root / "images" / f"{did}.jpg"), device=dev)
        gt = read_mask(root / "masks" / f"{did}.png") > 0
        pos += np.histogram(prob[gt], bins)[0]
        neg += np.histogram(prob[~gt], bins)[0]
        if i % 20 == 0:
            print(f"  {i}/{len(ids)} validation pages")
    # pixels with prob >= bins[k] are predicted tampered
    tp = pos[::-1].cumsum()[::-1]
    fp = neg[::-1].cumsum()[::-1]
    fn = pos.sum() - tp
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    cand = np.arange(30, 96)  # search 0.30 .. 0.95
    k = int(cand[np.argmax(f1[cand])])
    thr = float(bins[k])
    print("threshold  F1 (validation)")
    for t in [30, 40, 50, 60, 70, 80, 90, 95]:
        print(f"  {bins[t]:.2f}     {f1[t]:.3f}")
    print(f"best threshold {thr:.2f}: val F1 {f1[k]:.3f} (at 0.50: {f1[50]:.3f})")
    out = Path(args.ckpt).with_name("threshold.json")
    out.write_text(json.dumps({"threshold": thr, "val_f1": float(f1[k]), "val_f1_at_0.5": float(f1[50]),
                               "n_val_pages": len(ids)}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
