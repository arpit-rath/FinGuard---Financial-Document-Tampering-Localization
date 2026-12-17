"""Late fusion of the pixel map with rule violations, and plain-language explanations.

A broken rule says "one of these fields is wrong" but not which one. Pixel evidence picks
the culprit: rule suspicion goes to the involved field(s) with the strongest pixel score.
The boost is gated by the pixel map itself, so it only strengthens pixels the model already
finds suspicious (it never paints a whole field box), and a rule with no pixel evidence
never makes a region "tampered": it is reported as "inconsistent" (possibly an honest error).
The decision threshold is calibrated on the validation split (calibrate.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from finguard.rules import field_label

RULE_WEIGHT = 0.5
THRESHOLD = 0.5  # default; replaced by checkpoints/threshold.json when present


def load_threshold(ckpt_path) -> float:
    p = Path(ckpt_path).with_name("threshold.json")
    if p.exists():
        return float(json.loads(p.read_text())["threshold"])
    return THRESHOLD


def _box(b, shape, pad=2):
    h, w = shape
    x0, y0, x1, y1 = b
    return max(0, int(x0) - pad), max(0, int(y0) - pad), min(w, int(np.ceil(x1)) + pad), min(h, int(np.ceil(y1)) + pad)


def field_pixel_score(prob, bbox):
    x0, y0, x1, y1 = _box(bbox, prob.shape)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.percentile(prob[y0:y1, x0:x1], 95))


def fuse(prob: np.ndarray | None, fields: dict, violations: list, shape=None, thr=THRESHOLD):
    """Returns (fused_prob, field_report). prob may be None (rules only)."""
    if prob is None:
        prob = np.zeros(shape, np.float32)
    fused = prob.copy()
    pix = {k: field_pixel_score(prob, f["bbox"]) for k, f in fields.items() if "bbox" in f}
    suspicion, inconsistent = {}, set()
    for v in violations:
        ks = [k for k in v["fields"] if k in pix]
        if not ks:
            continue
        top = max(pix[k] for k in ks)
        if top >= 0.4 * thr:  # pixels point at a culprit: blame the strongest field(s)
            for k in [k for k in ks if pix[k] >= 0.7 * top]:
                suspicion[k] = 1.0
        else:           # no pixel evidence: report as inconsistent, leave the mask alone
            for k in ks:
                inconsistent.add(k)
    for k, s in suspicion.items():
        x0, y0, x1, y1 = _box(fields[k]["bbox"], prob.shape)
        reg = fused[y0:y1, x0:x1]
        gate = np.clip(reg / (0.5 * thr), 0, 1)  # boost only where pixels already look edited
        fused[y0:y1, x0:x1] = 1 - (1 - reg) * (1 - RULE_WEIGHT * s * gate)
    report = {k: {"pixel": pix.get(k, 0.0), "rule": suspicion.get(k, 0.0), "inconsistent": k in inconsistent,
                  "fused": field_pixel_score(fused, fields[k]["bbox"])} for k in fields if k in pix}
    return fused, report


def regions(fused: np.ndarray, fields: dict, violations: list, report: dict, min_area=30, thr=THRESHOLD):
    """Connected tampered regions + 'inconsistent' fields, each with a reason."""
    out = []
    binm = (fused >= thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, 8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        box = [int(x), int(y), int(x + w), int(y + h)]
        conf = float(fused[lab == i].mean())
        hit = [k for k, f in fields.items() if "bbox" in f and _iou_like(box, f["bbox"]) > 0.3]
        out.append({"box": box, "status": "tampered", "confidence": conf, "fields": hit,
                    "reason": explain(hit, violations, report, tampered=True, thr=thr)})
    flagged = {k for r in out for k in r["fields"]}
    for v in violations:  # broken rules not explained by any tampered region
        ks = [k for k in v["fields"] if k in fields and "bbox" in fields[k]]
        if not ks or set(ks) & flagged:
            continue
        bs = [fields[k]["bbox"] for k in ks]
        box = [int(min(b[0] for b in bs)), int(min(b[1] for b in bs)),
               int(max(b[2] for b in bs)), int(max(b[3] for b in bs))]
        out.append({"box": box, "status": "inconsistent", "confidence": 0.0, "fields": ks,
                    "reason": f"{', '.join(field_label(k) for k in ks)}: inconsistent, possibly an error "
                              f"or an edit without visible traces - {v['message']}"})
    return sorted(out, key=lambda r: (r["status"] != "tampered", -r["confidence"]))


def _iou_like(a, b):
    """Intersection over the smaller box (a field inside a region counts as a hit)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1, small)


def explain(keys, violations, report, tampered, thr=THRESHOLD):
    names = ", ".join(field_label(k) for k in keys) if keys else "Unlabelled region"
    rules = list(dict.fromkeys(v["message"] for v in violations if set(v["fields"]) & set(keys)))[:2]
    parts = []
    if tampered:
        px = max([report[k]["pixel"] for k in keys if k in report] or [0])
        if px >= thr:
            parts.append(f"pixel traces of editing (score {px:.2f})")
        elif rules:
            parts.append(f"weak pixel traces (score {px:.2f}) confirmed by a broken rule")
        else:
            parts.append("pixel traces of editing")
    if rules:
        parts.append("; ".join(rules))
    head = f"{names}: " + ("edited" if tampered else "inconsistent, possibly an error or an edit")
    return head + (" - " + "; ".join(parts) if parts else "")
