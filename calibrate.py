"""Pick the pixel decision threshold on VALIDATION data (never on test).

  python calibrate.py --data data/finguard_in --ckpt checkpoints/best.pt
  python calibrate.py --data data/finguard_in --ckpt checkpoints/best.pt --doctwin_repo /tmp/DocTwin

With DocTwin, the threshold maximises the mean of the FinGuard-IN and DocTwin validation F1.
Writes <ckpt folder>/threshold.json, which evaluate.py, evaluate_doctwin.py and the demo use.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from finguard.data import read_mask, read_rgb

BINS = np.linspace(0, 1, 101)


def f1_curve(pos, neg):
    tp = pos[::-1].cumsum()[::-1]
    fp = neg[::-1].cumsum()[::-1]
    fn = pos.sum() - tp
    return 2 * tp / np.maximum(1, 2 * tp + fp + fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/finguard_in")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--max", type=int, default=0, help="limit FinGuard-IN validation pages")
    ap.add_argument("--doctwin_repo", default=None)
    ap.add_argument("--doctwin_val", type=int, default=120, help="DocTwin validation pages")
    args = ap.parse_args()

    import torch
    from finguard.model import load_model, predict_full
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(args.ckpt, dev)

    root = Path(args.data)
    ids = (root / "splits" / "val.txt").read_text().split()
    if args.max:
        ids = ids[:args.max]
    sources = {"FinGuard-IN": [(lambda d=d: (read_rgb(root / "images" / f"{d}.jpg"),
                                             read_mask(root / "masks" / f"{d}.png"))) for d in ids]}
    if args.doctwin_repo:
        from finguard.doctwin import val_pages
        sources["DocTwin"] = val_pages(args.doctwin_repo, args.doctwin_val, seed=7)

    curves = {}
    for name, pages in sources.items():
        pos = np.zeros(100, np.int64)
        neg = np.zeros(100, np.int64)
        for i, load in enumerate(pages, 1):
            img, gt = load()
            prob = predict_full(model, img, device=dev)
            g = gt > 0
            pos += np.histogram(prob[g], BINS)[0]
            neg += np.histogram(prob[~g], BINS)[0]
            if i % 20 == 0:
                print(f"  {name}: {i}/{len(pages)} validation pages")
        curves[name] = f1_curve(pos, neg)
    mean = np.mean(list(curves.values()), axis=0)
    cand = np.arange(30, 100)  # search 0.30 .. 0.99
    k = int(cand[np.argmax(mean[cand])])
    thr = float(BINS[k])
    print("threshold  " + "  ".join(f"{n:>12s}" for n in curves) + ("         mean" if len(curves) > 1 else ""))
    for t in [30, 40, 50, 60, 70, 80, 90, 95, 97, 99]:
        row = "  ".join(f"{curves[n][t]:12.3f}" for n in curves)
        print(f"  {BINS[t]:.2f}     {row}" + (f"  {mean[t]:11.3f}" if len(curves) > 1 else ""))
    print(f"best threshold {thr:.2f}: " + ", ".join(f"{n} F1 {curves[n][k]:.3f}" for n in curves))
    out = Path(args.ckpt).with_name("threshold.json")
    out.write_text(json.dumps({"threshold": thr, "val_f1": {n: float(c[k]) for n, c in curves.items()},
                               "val_f1_at_0.5": {n: float(c[50]) for n, c in curves.items()},
                               "n_val_pages": {n: len(p) for n, p in sources.items()}}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
