"""Semantic stream: read fields from a document and check Indian financial rules.

Two ways to get fields:
  * ocr_fields(img)       - EasyOCR tokens -> label/value matching (real use, demo)
  * fields from meta JSON - ground-truth field boxes (oracle OCR; for testing the rules)

check_rules(fields, doc_type) returns violations; each names the fields it involves, so
fusion can raise suspicion over exactly those regions.
"""
from __future__ import annotations

import difflib
import re
from datetime import date, datetime

import numpy as np

from finguard.textutils import (GST_REFORM_DATE, IFSC_RE, PAN_RE, amount_in_words, fmt_inr,
                                gstin_is_valid, parse_amount, valid_gst_rates)


def R(x):
    return "Rs." + fmt_inr(x)

TOL = 0.5  # rupees; rounding slack

FIELD_NAMES = {
    "basic": "Basic salary", "hra": "HRA", "conveyance": "Conveyance allowance",
    "medical": "Medical allowance", "special": "Special allowance", "pf": "Provident fund",
    "ptax": "Professional tax", "tds": "Income tax (TDS)", "gross": "Gross earnings",
    "total_ded": "Total deductions", "net": "Net pay", "net_words": "Net pay in words",
    "month": "Pay month", "pay_date": "Pay date", "pan": "PAN", "ifsc": "IFSC",
    "account": "Bank account number", "emp_name": "Employee name",
    "taxable": "Taxable value", "cgst": "CGST", "sgst": "SGST", "igst": "IGST", "total": "Invoice total",
    "total_words": "Amount in words", "inv_date": "Invoice date", "due_date": "Due date",
    "seller_gstin": "Seller GSTIN", "buyer_gstin": "Buyer GSTIN", "buyer": "Buyer name",
}


def field_label(k):
    m = re.match(r"(earn|ded)_item(\d+)", k)
    if m:
        return f"{'Earning' if m.group(1) == 'earn' else 'Deduction'} line {int(m.group(2)) + 1}"
    m = re.match(r"item(\d+)_(qty|rate|amount)", k)
    if m:
        return f"Line {int(m.group(1)) + 1} {m.group(2)}"
    return FIELD_NAMES.get(k, k)


# ----------------------------------------------------------------------------
# Date parsing
# ----------------------------------------------------------------------------
def parse_date(s):
    if not s:
        return None
    s1 = re.sub(r"\s*([/\-.])\s*", r"\1", s.strip())
    for cand in (s1.replace(" ", ""), re.sub(r"\s+", "-", s1)):
        for fmt in ("%d/%m/%Y", "%d-%b-%Y", "%d-%m-%Y", "%d.%m.%Y", "%d%b-%Y"):
            try:
                return datetime.strptime(cand, fmt).date()
            except ValueError:
                pass
    return None


def looks_like_date(s):
    return bool(re.match(r"^\d{1,2}[/\-.]([A-Za-z]{3}|\d{1,2})[/\-.]\d{4}$", (s or "").strip().replace(" ", "")))


# ----------------------------------------------------------------------------
# Rules
# ----------------------------------------------------------------------------
def _num(fields, k):
    f = fields.get(k)
    if not f:
        return None
    t = re.sub(r"(\d)\s(\d{2})$", r"\1.\2", f["text"].strip())
    return parse_amount(t)


def _words_match(words_text, amount):
    if not words_text or amount is None:
        return True
    def norm(t):
        t = re.sub(r"\b(rupees?|rs|only|and|inr)\b", " ", t.lower())
        return re.sub(r"[^a-z]", "", t)
    a, b = norm(words_text), norm(amount_in_words(amount))
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.9


_CONFUSE = {"O": "QD0", "Q": "O0", "D": "O0", "0": "OQD", "8": "B", "B": "8", "5": "S", "S": "5",
            "1": "I", "I": "1", "2": "Z", "Z": "2"}


def _gstin_ok_ocr(g):
    """Valid GSTIN, allowing one OCR look-alike swap (O/Q/0, 8/B, 5/S, 1/I) so misreads are not flagged."""
    g = re.sub(r"[^0-9A-Z]", "", g.upper())
    if gstin_is_valid(g):
        return True
    for i, ch in enumerate(g):
        for alt in _CONFUSE.get(ch, ""):
            if gstin_is_valid(g[:i] + alt + g[i + 1:]):
                return True
    return False


def _fix_pan(s):
    s = re.sub(r"[^0-9A-Z]", "", s.upper())
    if len(s) != 10:
        return s
    to_d, to_a = str.maketrans("OIZSBQD", "0125800"), str.maketrans("0125", "OIZS")
    return s[:5].translate(to_a) + s[5:9].translate(to_d) + s[9].translate(to_a)


def check_rules(fields: dict, doc_type: str):
    """fields: {key: {"text": str, "bbox": [x0,y0,x1,y1]}} -> (violations, checked_rules)"""
    V, checked = [], []

    def need(*ks):
        return all(_num(fields, k) is not None for k in ks)

    def add(rule, keys, msg):
        V.append({"rule": rule, "fields": [k for k in keys if k in fields], "message": msg})

    if doc_type == "salary":
        earn = sorted(k for k in fields if k.startswith("earn_item")) or \
            [k for k in ["basic", "hra", "conveyance", "medical", "special"] if k in fields]
        if need("gross", *earn) and earn:
            checked.append("gross_sum")
            s = sum(_num(fields, k) for k in earn)
            if abs(s - _num(fields, "gross")) > TOL:
                add("gross_sum", earn + ["gross"],
                    f"Gross earnings {R(_num(fields, 'gross'))} do not equal the sum of earnings {R(s)}")
        ded = sorted(k for k in fields if k.startswith("ded_item")) or \
            [k for k in ["pf", "ptax", "tds"] if k in fields]
        if need("total_ded", *ded) and ded:
            checked.append("deduction_sum")
            s = sum(_num(fields, k) for k in ded)
            if abs(s - _num(fields, "total_ded")) > TOL:
                add("deduction_sum", ded + ["total_ded"],
                    f"Total deductions {R(_num(fields, 'total_ded'))} do not equal the sum of deductions {R(s)}")
        if need("net", "gross", "total_ded"):
            checked.append("net_pay")
            exp = _num(fields, "gross") - _num(fields, "total_ded")
            if abs(exp - _num(fields, "net")) > TOL:
                add("net_pay", ["net", "gross", "total_ded"],
                    f"Net pay {R(_num(fields, 'net'))} is not gross minus deductions ({R(exp)})")
        if need("pf", "basic"):
            checked.append("pf_rate")
            b, pf = _num(fields, "basic"), _num(fields, "pf")
            if abs(pf - round(0.12 * b)) > TOL and abs(pf - round(0.12 * min(b, 15000))) > TOL:
                add("pf_rate", ["pf", "basic"],
                    f"Provident fund {R(pf)} is not 12% of basic salary ({R(0.12 * b)})")
        if "net_words" in fields and need("net"):
            checked.append("net_words")
            if not _words_match(fields["net_words"]["text"], _num(fields, "net")):
                add("net_words", ["net", "net_words"], "Net pay in words does not match net pay in figures")
        if "pay_date" in fields:
            checked.append("pay_date_valid")
            if parse_date(fields["pay_date"]["text"]) is None:
                add("pay_date_valid", ["pay_date"], f"Pay date '{fields['pay_date']['text']}' is not a valid date")
        if "pan" in fields:
            checked.append("pan_format")
            if not PAN_RE.match(fields["pan"]["text"].strip().upper()):
                add("pan_format", ["pan"], f"PAN '{fields['pan']['text']}' does not match the PAN format")

    elif doc_type == "invoice":
        rows = sorted({int(m.group(1)) for k in fields for m in [re.match(r"item(\d+)_amount", k)] if m})
        for i in rows:
            q, r, a = f"item{i}_qty", f"item{i}_rate", f"item{i}_amount"
            if need(q, r, a):
                checked.append(f"line{i}")
                exp = _num(fields, q) * _num(fields, r)
                if abs(exp - _num(fields, a)) > TOL:
                    add("line_amount", [q, r, a],
                        f"Line {i + 1}: quantity x rate = {R(exp)}, but the amount shows {R(_num(fields, a))}")
        amts = [f"item{i}_amount" for i in rows if _num(fields, f"item{i}_amount") is not None]
        if amts and need("taxable"):
            checked.append("taxable_sum")
            s = sum(_num(fields, k) for k in amts)
            if abs(s - _num(fields, "taxable")) > TOL:
                add("taxable_sum", amts + ["taxable"],
                    f"Taxable value {R(_num(fields, 'taxable'))} does not equal the sum of line amounts {R(s)}")
        rate = None
        for lab in ["cgst_label", "igst_label"]:
            if lab in fields:
                m = re.search(r"([\d.]+)\s*%", fields[lab]["text"])
                if m:
                    rate = float(m.group(1)) * (2 if lab == "cgst_label" else 1)
        taxes = [k for k in ["cgst", "sgst", "igst"] if _num(fields, k) is not None]
        if need("cgst", "sgst"):
            checked.append("cgst_eq_sgst")
            if abs(_num(fields, "cgst") - _num(fields, "sgst")) > TOL:
                add("cgst_eq_sgst", ["cgst", "sgst"], "CGST and SGST differ; for an intra-state sale they must be equal")
        if rate is not None and need("taxable") and taxes:
            checked.append("tax_rate")
            per = rate / 2 if "cgst" in taxes else rate
            for k in taxes:
                exp = round(_num(fields, "taxable") * per / 100, 2)
                if abs(exp - _num(fields, k)) > TOL:
                    add("tax_amount", [k, "taxable"],
                        f"{k.upper()} {R(_num(fields, k))} is not {per:g}% of the taxable value ({R(exp)})")
        if need("total", "taxable") and taxes:
            checked.append("total_sum")
            exp = _num(fields, "taxable") + sum(_num(fields, k) for k in taxes)
            if abs(exp - _num(fields, "total")) > TOL:
                add("total_sum", ["total", "taxable"] + taxes,
                    f"Invoice total {R(_num(fields, 'total'))} is not taxable value plus tax ({R(exp)})")
        if "total_words" in fields and need("total"):
            checked.append("total_words")
            if not _words_match(fields["total_words"]["text"], _num(fields, "total")):
                add("total_words", ["total", "total_words"], "Amount in words does not match the total in figures")
        d = parse_date(fields["inv_date"]["text"]) if "inv_date" in fields else None
        if "inv_date" in fields:
            checked.append("inv_date_valid")
            if d is None:
                add("inv_date_valid", ["inv_date"], f"Invoice date '{fields['inv_date']['text']}' is not a valid date")
        if d is not None and rate is not None:
            checked.append("gst_slab")
            if round(rate) not in valid_gst_rates(d):
                era = "after" if d >= GST_REFORM_DATE else "before"
                add("gst_slab", ["inv_date"] + taxes,
                    f"GST rate {rate:g}% was not a valid slab {era} 22 Sep 2025 (invoice dated {d:%d %b %Y})")
        if d is not None and "due_date" in fields:
            dd = parse_date(fields["due_date"]["text"])
            checked.append("due_after_invoice")
            if dd is not None and dd < d:
                add("due_after_invoice", ["inv_date", "due_date"], "Due date is earlier than the invoice date")
        for k in ["seller_gstin", "buyer_gstin"]:
            if k in fields:
                checked.append(k)
                if not _gstin_ok_ocr(fields[k]["text"]):
                    add("gstin_checksum", [k], f"{field_label(k)} '{fields[k]['text']}' fails the GSTIN check digit")
    return V, checked


# ----------------------------------------------------------------------------
# OCR-based field extraction (EasyOCR)
# ----------------------------------------------------------------------------
_READER = None


def get_reader():
    global _READER
    if _READER is None:
        import easyocr
        import torch
        _READER = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    return _READER


def estimate_skew(img_rgb: np.ndarray, max_deg=3.0, step=0.1) -> float:
    """Angle (degrees, counter-clockwise) the page is rotated by; projection-profile search."""
    import cv2
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    s = 800 / max(g.shape)
    g = cv2.resize(g, (int(g.shape[1] * s), int(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    b = (g < 160).astype(np.float32)
    c = (b.shape[1] / 2, b.shape[0] / 2)
    best, best_a = -1.0, 0.0
    for a in np.arange(-max_deg, max_deg + 1e-6, step):
        M = cv2.getRotationMatrix2D(c, -a, 1.0)  # undo a candidate rotation of a degrees
        r = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_NEAREST)
        prof = r.sum(1)
        score = float(np.square(np.diff(prof)).sum())
        if score > best:
            best, best_a = score, float(a)
    return best_a


def _rotate_point(x, y, ang, w, h):
    """Where point (x, y) lands when the image is rotated ang degrees counter-clockwise (PIL/cv2 convention)."""
    t = np.radians(ang)
    cx, cy = w / 2, h / 2
    return (cx + (x - cx) * np.cos(t) + (y - cy) * np.sin(t),
            cy - (x - cx) * np.sin(t) + (y - cy) * np.cos(t))


def ocr_tokens(img_rgb: np.ndarray, deskew=True):
    """OCR tokens with boxes in the ORIGINAL image's coordinates (page is straightened first)."""
    import cv2
    h, w = img_rgb.shape[:2]
    ang = estimate_skew(img_rgb) if deskew else 0.0
    work = img_rgb
    if abs(ang) >= 0.15:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -ang, 1.0)
        work = cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    res = get_reader().readtext(work, detail=1, paragraph=False)
    toks = []
    for quad, text, conf in res:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        box = [min(xs), min(ys), max(xs), max(ys)]
        toks.append({"text": text.strip(), "bbox": box, "conf": float(conf)})
    return toks, ang


def unrotate_box(b, ang, w, h):
    if abs(ang) < 0.15:
        return b
    pts = [_rotate_point(x, y, ang, w, h) for x, y in [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])]]
    return [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]


def merge_phrases(tokens, gap_factor=1.3):
    """Join OCR tokens that sit on one line with a small gap (e.g. 'Net' 'Pay' '(Rs.)')."""
    toks = sorted(tokens, key=lambda t: (t["bbox"][1], t["bbox"][0]))
    rows = []
    for t in toks:
        for r in rows:
            if _same_row(r[0]["bbox"], t["bbox"]):
                r.append(t)
                break
        else:
            rows.append([t])
    out = []
    for r in rows:
        r.sort(key=lambda t: t["bbox"][0])
        cur = dict(r[0])
        for t in r[1:]:
            h = min(cur["bbox"][3] - cur["bbox"][1], t["bbox"][3] - t["bbox"][1])
            gap = t["bbox"][0] - cur["bbox"][2]
            any_num = _is_amount(cur["text"]) or _is_amount(t["text"])
            if gap < gap_factor * h and not any_num:
                cur = {"text": cur["text"] + " " + t["text"],
                       "bbox": [min(cur["bbox"][0], t["bbox"][0]), min(cur["bbox"][1], t["bbox"][1]),
                                max(cur["bbox"][2], t["bbox"][2]), max(cur["bbox"][3], t["bbox"][3])],
                       "conf": min(cur.get("conf", 1), t.get("conf", 1))}
            else:
                out.append(cur)
                cur = dict(t)
        out.append(cur)
    return out


def _same_row(a, b, frac=0.5):
    top, bot = max(a[1], b[1]), min(a[3], b[3])
    return (bot - top) > frac * min(a[3] - a[1], b[3] - b[1])


_NUM_RE = re.compile(r"^[\d,.\sOo]+$")


def _is_amount(t):
    s = t.replace("Rs.", "").replace("Rs", "").strip()
    return bool(_NUM_RE.match(s)) and re.search(r"\d", s) is not None


_MONEY_RE = re.compile(r"\d[\d,]*\.\d{2}$")


def _norm_money(t):
    s = t.replace("Rs.", "").replace("Rs", "").strip()
    s = re.sub(r"(\d)\s(\d{2})$", r"\1.\2", s)  # '386 00' -> '386.00'
    return s.replace(" ", "").replace("O", "0").replace("o", "0")


def _is_money(t):
    return bool(_MONEY_RE.search(_norm_money(t)))


def _right_value(tokens, lab, pred=_is_money):
    cands = [t for t in tokens if t is not lab and _same_row(t["bbox"], lab["bbox"])
             and t["bbox"][0] > lab["bbox"][2] - 2 and pred(t["text"])]
    return min(cands, key=lambda t: t["bbox"][0]) if cands else None


def _find(tokens, pattern, exclude=None):
    rx = re.compile(pattern, re.I)
    for t in tokens:
        if rx.search(t["text"]) and not (exclude and re.search(exclude, t["text"], re.I)):
            yield t


def detect_doc_type(tokens):
    txt = " ".join(t["text"] for t in tokens).lower()
    if "invoice" in txt or "gstin" in txt or "hsn" in txt:
        return "invoice"
    if any(w in txt for w in ("payslip", "pay slip", "salary slip", "net pay", "net salary", "take home",
                              "earning", "gross salary")):
        return "salary"
    return "unknown"


def _fix_gstin(s):
    s = re.sub(r"[^0-9A-Z]", "", s.upper())
    if len(s) != 15:
        return s
    to_d = str.maketrans("OIZSB", "01258")
    to_a = str.maketrans("01258", "OIZSB")
    parts = [s[0:2].translate(to_d), s[2:7].translate(to_a), s[7:11].translate(to_d), s[11].translate(to_a),
             s[12], "Z", s[14]]
    return "".join(parts)


def ocr_fields(img_rgb: np.ndarray, tokens=None):
    """Returns (doc_type, fields, tokens). Field boxes are in the original image's coordinates."""
    ang = 0.0
    if tokens is None:
        tokens, ang = ocr_tokens(img_rgb)
    tokens = merge_phrases(tokens)
    dt = detect_doc_type(tokens)
    F = {}

    def put(k, tok, text=None):
        if tok is not None and k not in F:
            F[k] = {"text": text if text is not None else tok["text"], "bbox": [float(v) for v in tok["bbox"]],
                    "conf": tok.get("conf", 1.0)}

    def by_label(k, pat, exclude=None, pred=_is_money):
        for lab in _find(tokens, pat, exclude):
            v = _right_value(tokens, lab, pred)
            if v is not None:
                put(k, v)
                return

    for t in tokens:  # amount in words
        txt = re.sub(r"^.*?\b(in\s+figures?|in\s+words|amount\s+in\s+words)\b\s*[:\-]?\s*", "", t["text"], flags=re.I)
        txt = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z ]", " ", txt)).strip()  # drop stray OCR marks
        if re.match(r"^rupees\b", t["text"], re.I) or (
                re.search(r"\b(thousand|hundred|lakh|crore)\b", t["text"], re.I) and re.search(r"\bonly\b", t["text"], re.I)):
            put("net_words" if dt == "salary" else "total_words", t, txt)

    if dt == "salary":
        for k, pat, ex in [("basic", r"basic", None), ("hra", r"house rent|\bh\.?\s?r\.?\s?a\b", None),
                           ("conveyance", r"conveyance", None), ("medical", r"medical allow", None),
                           ("special", r"special", None), ("pf", r"provident", None),
                           ("ptax", r"professional", None), ("tds", r"income tax|tds", None),
                           ("gross", r"gross|total earning", None), ("total_ded", r"total ded", None),
                           ("net", r"net pay|net salary|take home|net amount", r"word|figure")]:
            by_label(k, pat, ex)
        # whole columns: every amount right-aligned with the total, between the column header and it
        for total, head, pre in [("gross", r"earning", "earn_item"), ("total_ded", r"deduction", "ded_item")]:
            if total not in F:
                continue
            tb = F[total]["bbox"]
            heads = [t for t in tokens if re.search(head, t["text"], re.I) and not re.search(r"total", t["text"], re.I)
                     and t["bbox"][3] <= tb[1]]
            if not heads:
                continue
            top = max(h["bbox"][3] for h in heads)
            tol = max(25.0, 0.02 * img_rgb.shape[1]) if img_rgb is not None else 25.0
            col = [t for t in tokens if _is_money(t["text"]) and top < t["bbox"][1] and t["bbox"][3] <= tb[1] + 2
                   and abs(t["bbox"][2] - tb[2]) < tol]
            if len(col) >= 2:
                for i, t in enumerate(sorted(col, key=lambda t: t["bbox"][1])):
                    put(f"{pre}{i:02d}", t)
        by_label("pay_date", r"pay date", pred=looks_like_date)
        for t in tokens:
            for w in t["text"].upper().split():
                if len(w) == 10 and PAN_RE.match(_fix_pan(w)) and re.search(r"\d", w) and re.search(r"[A-Z]{3}", w):
                    put("pan", t, _fix_pan(w))
    elif dt == "invoice":
        by_label("taxable", r"taxable")
        by_label("cgst", r"cgst")
        by_label("sgst", r"sgst")
        by_label("igst", r"igst")
        by_label("total", r"^total", r"taxable")
        for lab_k, pat in [("cgst_label", r"cgst"), ("igst_label", r"igst")]:
            for t in _find(tokens, pat):
                if "%" in t["text"]:
                    put(lab_k, t)
                    break
        by_label("inv_date", r"invoice date", pred=lambda s: bool(re.search(r"\d", s)))
        by_label("due_date", r"due date", pred=lambda s: bool(re.search(r"\d", s)))
        gst = []
        for t in tokens:
            for mm in re.finditer(r"\b[0-9OIl]{2}[A-Z0-9]{10}[A-Z0-9][Z2][A-Z0-9]\b", t["text"].upper().replace(" ", "")):
                gst.append((t, mm.group(0)))
        gst.sort(key=lambda p: p[0]["bbox"][1])
        for k, (t, g) in zip(["seller_gstin", "buyer_gstin"], gst):
            put(k, t, _fix_gstin(g))
        # line items: columns from the header row
        heads = {h: next(iter(_find(tokens, pat)), None)
                 for h, pat in [("qty", r"^[qo0]ty\.?$"), ("rate", r"^rate$"), ("amount", r"^amount$")]}
        tax_lab = next(iter(_find(tokens, r"taxable")), None)
        if all(heads.values()):
            hy = heads["amount"]["bbox"][3]
            ylim = tax_lab["bbox"][1] if tax_lab else 1e9
            body = [t for t in tokens if hy < t["bbox"][1] < ylim and (_is_amount(t["text"]) or _is_money(t["text"]))]
            rows = []
            for t in sorted(body, key=lambda t: t["bbox"][1]):
                for r in rows:
                    if _same_row(r[0]["bbox"], t["bbox"]):
                        r.append(t)
                        break
                else:
                    rows.append([t])
            cx = {h: heads[h]["bbox"][2] for h in heads}  # right-aligned columns
            for i, r in enumerate(rows):
                for t in r:
                    h = min(cx, key=lambda c: abs(cx[c] - t["bbox"][2]))
                    if abs(cx[h] - t["bbox"][2]) < 60:
                        put(f"item{i}_{h}", t)
    h, w = img_rgb.shape[:2]
    for f in F.values():  # straightened-page coords -> original coords
        f["bbox"] = [float(v) for v in unrotate_box(f["bbox"], ang, w, h)]
    for t in tokens:
        t["bbox"] = [float(v) for v in unrotate_box(t["bbox"], ang, w, h)]
    return dt, F, tokens
