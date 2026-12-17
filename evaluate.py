"""Evaluate pixel-only vs pixel + rules (late fusion) on every FinGuard-IN test variant.

  python evaluate.py --data data/finguard_in --ckpt checkpoints/best.pt --ocr easyocr
  python evaluate.py --data data/finguard_in --ckpt checkpoints/best.pt --ocr gt   # oracle OCR, fast

Writes results/eval_<ocr>.json and results/results_<ocr>.md
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from finguard.data import read_mask, read_rgb
from finguard.fusion import fuse
from finguard.metrics import PixelMeter
from finguard.rules import check_rules, ocr_fields

VARIANT_NAMES = {"light": "Light JPEG (q88-96)", "q75": "JPEG q75", "q60_double": "Double JPEG q60",
                 "whatsapp": "WhatsApp resize + JPEG", "scan": "Simulated scan (rotate, blur, noise)"}


def transform_fields(fields, variant_params, size=(1240, 1754)):
    """Map ground-truth field boxes into a degraded variant's coordinates."""
    W, H = size
    name = variant_params["name"]
    out = {}
    for k, f in fields.items():
        x0, y0, x1, y1 = f["bbox"]
        if name == "whatsapp":
            s = 1600 / max(W, H)
            b = [x0 * s, y0 * s, x1 * s, y1 * s]
        elif name == "scan":
            t = math.radians(variant_params["angle"])
            cx, cy = W / 2, H / 2
            pts = [(cx + (x - cx) * math.cos(t) + (y - cy) * math.sin(t),
                    cy - (x - cx) * math.sin(t) + (y - cy) * math.cos(t))
                   for x, y in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]]
            b = [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]
        else:
            b = [x0, y0, x1, y1]
        out[k] = {"text": f["text"], "bbox": b}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/finguard_in")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--ocr", choices=["gt", "easyocr"], default="gt")
    ap.add_argument("--variants", default="light,q75,q60_double,whatsapp,scan")
    ap.add_argument("--max", type=int, default=0, help="limit test documents (0 = all)")
    ap.add_argument("--thr", type=float, default=None,
                    help="pixel threshold; default: checkpoints/threshold.json from calibrate.py, else 0.5")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    import torch
    from finguard.model import load_model, predict_full
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    from finguard.fusion import load_threshold
    if args.thr is None:
        args.thr = load_threshold(args.ckpt)
    print(f"threshold {args.thr:.2f}")
    root = Path(args.data)
    ids = (root / "splits" / "test.txt").read_text().split()
    if args.max:
        ids = ids[:args.max]
    metas = {i: json.loads((root / "meta" / f"{i}.json").read_text()) for i in ids}
    results = {"ckpt": args.ckpt, "ocr": args.ocr, "threshold": args.thr, "n_test_docs": len(ids), "variants": {}}
    for v in args.variants.split(","):
        t0 = time.time()
        pix, fus = PixelMeter(args.thr), PixelMeter(args.thr)
        by_kind = {}
        rule_hits = {"genuine_flagged": 0, "genuine": 0, "tampered_flagged": 0, "tampered": 0}
        for did in ids:
            m = metas[did]
            img = read_rgb(root / "test" / v / "images" / f"{did}.jpg")
            gt = read_mask(root / "test" / v / "masks" / f"{did}.png")
            prob = predict_full(model, img, device=device)
            if args.ocr == "gt":
                doc_type = m["doc_type"]
                fields = transform_fields(m["fields"], m["variants"][v])
            else:
                doc_type, fields, _ = ocr_fields(img)
            viol, _ = check_rules(fields, doc_type)
            fused, _ = fuse(prob, fields, viol, thr=args.thr)
            pix.update(prob, gt)
            fus.update(fused, gt)
            k = m["edit_kind"]
            by_kind.setdefault(k, [PixelMeter(args.thr), PixelMeter(args.thr)])
            by_kind[k][0].update(prob, gt)
            by_kind[k][1].update(fused, gt)
            key = "tampered" if m["tampered"] else "genuine"
            rule_hits[key] += 1
            rule_hits[key + "_flagged"] += int(bool(viol))
        results["variants"][v] = {
            "pixel_only": pix.result(), "pixel_plus_rules": fus.result(),
            "by_edit_kind": {k: {"pixel_only": a.result(), "pixel_plus_rules": b.result()}
                             for k, (a, b) in by_kind.items()},
            "rules_doc_level": rule_hits, "seconds": round(time.time() - t0, 1),
        }
        r = results["variants"][v]
        print(f"{v:12s} pixel F1 {r['pixel_only']['f1']:.3f} -> fused F1 {r['pixel_plus_rules']['f1']:.3f} | "
              f"AUC {r['pixel_only']['image_auc']:.3f} -> {r['pixel_plus_rules']['image_auc']:.3f} | "
              f"rules flag {rule_hits['tampered_flagged']}/{rule_hits['tampered']} tampered, "
              f"{rule_hits['genuine_flagged']}/{rule_hits['genuine']} genuine")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_{args.ocr}.json").write_text(json.dumps(results, indent=1))
    lines = [f"# FinGuard-IN test results ({len(ids)} documents, OCR: {args.ocr}, threshold {args.thr:.2f})", "",
             "| Test condition | Pixel-only F1 | Pixel + rules F1 | Pixel-only IoU | Pixel + rules IoU | Image AUC (pixel / fused) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for v, r in results["variants"].items():
        a, b = r["pixel_only"], r["pixel_plus_rules"]
        lines.append(f"| {VARIANT_NAMES.get(v, v)} | {a['f1']:.3f} | {b['f1']:.3f} | {a['iou']:.3f} | "
                     f"{b['iou']:.3f} | {a['image_auc']:.3f} / {b['image_auc']:.3f} |")
    lines += ["", "Pixel F1 by edit type (pixel-only -> pixel + rules):", "",
              "| Test condition | Inconsistent edits | Consistent edits | Identity edits |", "| --- | --- | --- | --- |"]
    for v, r in results["variants"].items():
        cells = []
        for k in ["inconsistent", "consistent", "identity"]:
            e = r["by_edit_kind"].get(k)
            cells.append(f"{e['pixel_only']['f1']:.3f} -> {e['pixel_plus_rules']['f1']:.3f}" if e else "-")
        lines.append(f"| {VARIANT_NAMES.get(v, v)} | " + " | ".join(cells) + " |")
    (out / f"results_{args.ocr}.md").write_text("\n".join(lines) + "\n")
    print(f"saved {out / f'results_{args.ocr}.md'}")


if __name__ == "__main__":
    main()
