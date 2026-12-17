"""Evaluate on the DocTwin-Bench test set (Hugging Face: rippleripple/DocTwin, config "bench").

Each row has a forgery, its genuine twin and a mask (edited-line rectangles). We score:
  * pixel precision / recall / F1 / IoU on forgeries (F2 and F3 scopes; F1 = whole-page regeneration is
    reported separately at image level only, because its mask is the whole page)
  * image-level AUC: forgery vs its genuine twin

  python evaluate_doctwin.py --ckpt checkpoints/best.pt --max 500 --out results
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from finguard.metrics import PixelMeter


def as_rgb(im):
    return np.asarray(im.convert("RGB"))


def as_mask(im):
    return (np.asarray(im.convert("L")) > 127).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--max", type=int, default=500, help="rows to score (random, fixed seed); 0 = all")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from finguard.fusion import load_threshold
    from finguard.model import load_model, predict_full
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(args.ckpt, dev)
    thr = args.thr if args.thr is not None else load_threshold(args.ckpt)
    print(f"threshold {thr:.2f}")

    ds = load_dataset("rippleripple/DocTwin", "bench", split="test")
    print("columns:", ds.column_names, "rows:", len(ds))
    need = {"forgery", "genuine_twin", "mask", "scope"}
    if not need <= set(ds.column_names):
        raise SystemExit(f"expected columns {need}; got {ds.column_names}")
    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)
    if args.max:
        idx = idx[:args.max]

    groups = {}  # (kind, key) -> PixelMeter

    def meter(*key):
        return groups.setdefault(key, PixelMeter(thr))

    t0 = time.time()
    for n, i in enumerate(idx, 1):
        r = ds[i]
        scope = str(r["scope"]).split()[0]  # "F2 splice one field" -> "F2"
        corpus = str(r.get("source_corpus", "?"))
        gen = str(r.get("generator", "?"))
        fake = as_rgb(r["forgery"])
        pf = predict_full(model, fake, device=dev)
        if r.get("genuine_twin") is not None:
            pr = predict_full(model, as_rgb(r["genuine_twin"]), device=dev)
        else:
            pr = None
        if scope in ("F2", "F3"):
            gt = as_mask(r["mask"])
            if gt.shape != pf.shape:
                import cv2
                gt = cv2.resize(gt, (pf.shape[1], pf.shape[0]), interpolation=cv2.INTER_NEAREST)
            for key in [("all",), ("scope", scope), ("corpus", corpus), ("generator", gen)]:
                m = meter(*key)
                m.update(pf, gt)
                if pr is not None:
                    m.update(pr, np.zeros(pr.shape, np.uint8))
        else:  # whole-page regeneration: image level only
            m = meter("scope", f"{scope} whole page (image level only)")
            m.img_scores.append(float(np.sort(pf.ravel())[-max(1, pf.size // 1000):].mean()))
            m.img_labels.append(1)
            if pr is not None:
                m.img_scores.append(float(np.sort(pr.ravel())[-max(1, pr.size // 1000):].mean()))
                m.img_labels.append(0)
        if n % 50 == 0:
            print(f"  {n}/{len(idx)} rows, {(time.time() - t0) / 60:.1f} min")

    res = {"ckpt": args.ckpt, "threshold": thr, "rows": len(idx),
           "groups": {" / ".join(k): g.result() for k, g in groups.items()}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_doctwin.json").write_text(json.dumps(res, indent=1))
    lines = [f"# DocTwin-Bench results ({len(idx)} random rows, threshold {thr:.2f})", "",
             "Pixel scores on F2/F3 forgeries (masks are edited-line rectangles); AUC = forgery vs genuine twin.", "",
             "| Group | Pixel F1 | Precision | Recall | IoU | Image AUC | Images |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, g in sorted(res["groups"].items(), key=lambda kv: (kv[0] != "all", kv[0])):
        if g["n_images"] == 0:
            continue
        if "image level only" in k:
            lines.append(f"| {k} | - | - | - | - | {g['image_auc']:.3f} | {g['n_images']} |")
            continue
        lines.append(f"| {k} | {g['f1']:.3f} | {g['precision']:.3f} | {g['recall']:.3f} | {g['iou']:.3f} | "
                     f"{g['image_auc']:.3f} | {g['n_images']} |")
    (out / "results_doctwin.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
