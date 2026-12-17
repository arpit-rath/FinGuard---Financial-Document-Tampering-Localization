"""End-to-end analysis of one document image: pixel model + OCR rules + fusion + drawing."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from finguard.fusion import fuse, load_threshold, regions
from finguard.rules import check_rules, field_label, ocr_fields

_MODEL = None


def get_model(ckpt="checkpoints/best.pt"):
    global _MODEL
    if _MODEL is None and Path(ckpt).exists():
        import torch
        from finguard.model import load_model
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL = (*load_model(ckpt, dev), dev)
    return _MODEL


def row_label(box, tokens):
    """Nearest non-numeric text to the left of box on the same row, e.g. 'Total Deductions'."""
    import re
    y0, y1 = box[1], box[3]
    cands = []
    for t in tokens:
        b = t["bbox"]
        overlap = min(y1, b[3]) - max(y0, b[1])
        if overlap > 0.4 * min(y1 - y0, b[3] - b[1]) and b[2] <= box[0] + 5 and re.search(r"[A-Za-z]{3}", t["text"]):
            cands.append((box[0] - b[2], t["text"]))
    if not cands:
        return None
    return re.sub(r"[\s:\-]+$", "", min(cands)[1]).strip()


def analyze(img_rgb: np.ndarray, use_pixels=True, use_rules=True, ckpt="checkpoints/best.pt"):
    t0 = time.time()
    h, w = img_rgb.shape[:2]
    prob = None
    m = get_model(ckpt) if use_pixels else None
    if m is not None:
        from finguard.model import predict_full
        model, _, dev = m
        prob = predict_full(model, img_rgb, device=dev)
    doc_type, fields, viol, tokens = "unknown", {}, [], []
    if use_rules:
        doc_type, fields, tokens = ocr_fields(img_rgb)
        viol, _ = check_rules(fields, doc_type)
    thr = load_threshold(ckpt)
    fused, report = fuse(prob, fields, viol, shape=(h, w), thr=thr)
    regs = regions(fused, fields, viol, report, thr=thr)
    for r in regs:  # name a region that matched no known field after the label on its row
        if not r["fields"] and tokens:
            lab = row_label(r["box"], tokens)
            if lab:
                r["reason"] = r["reason"].replace("Unlabelled region", f"{lab} value", 1)
    n_t = sum(r["status"] == "tampered" for r in regs)
    n_i = sum(r["status"] == "inconsistent" for r in regs)
    peak = float(np.percentile(fused, 99.9)) if fused.size else 0.0
    risk = "HIGH" if n_t else ("MEDIUM" if n_i or peak > 0.6 * thr else "LOW")
    return {"doc_type": doc_type, "fields": fields, "violations": viol, "prob": prob, "fused": fused,
            "regions": regs, "risk": risk, "pixel_model": m is not None, "seconds": time.time() - t0}


def draw(img_rgb: np.ndarray, res: dict) -> np.ndarray:
    out = img_rgb.copy()
    f = res["fused"]
    if f is not None and f.max() > 0:
        heat = np.clip((f - 0.15) / 0.85, 0, 1)
        overlay = out.astype(np.float32)
        red = np.array([230, 30, 30], np.float32)
        a = (heat * 0.55)[..., None]
        out = (overlay * (1 - a) + red * a).astype(np.uint8)
    for i, r in enumerate(res["regions"], 1):
        x0, y0, x1, y1 = r["box"]
        col = (220, 0, 0) if r["status"] == "tampered" else (235, 150, 0)
        cv2.rectangle(out, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), col, 3)
        label = str(i)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        lx, ly = max(0, x0 - 6 - tw - 8), max(th + 6, y0)
        cv2.rectangle(out, (lx, ly - th - 6), (lx + tw + 8, ly + 4), col, -1)
        cv2.putText(out, label, (lx + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def report_markdown(res: dict) -> str:
    icon = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟢"}[res["risk"]]
    lines = [f"## {icon} Risk: {res['risk']}",
             f"Document type: **{res['doc_type']}** · pixel model: **{'on' if res['pixel_model'] else 'off'}** · "
             f"{res['seconds']:.1f} s", ""]
    if not res["regions"]:
        lines.append("No edited or inconsistent regions found.")
    for i, r in enumerate(res["regions"], 1):
        tag = "**Tampered**" if r["status"] == "tampered" else "**Inconsistent**"
        conf = f" ({r['confidence']:.2f})" if r["status"] == "tampered" else ""
        lines.append(f"{i}. {tag}{conf}: {r['reason']}")
    return "\n".join(lines)


def fields_table(res: dict):
    bad = {k for v in res["violations"] for k in v["fields"]}
    return [[field_label(k), f["text"], "✗" if k in bad else "✓"]
            for k, f in res["fields"].items() if not k.endswith("_label")]
