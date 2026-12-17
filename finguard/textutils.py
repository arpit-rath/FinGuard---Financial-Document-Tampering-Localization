"""Text helpers for Indian financial documents: number formats, amounts in words,
GSTIN / PAN / IFSC generation and validation.

All identifiers generated here are synthetic. They follow the official formats
but do not belong to real people or businesses.
"""
from __future__ import annotations

import random
import re
from datetime import date

GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

STATES = {
    "27": "Maharashtra", "29": "Karnataka", "33": "Tamil Nadu", "07": "Delhi",
    "24": "Gujarat", "36": "Telangana", "19": "West Bengal", "09": "Uttar Pradesh",
    "32": "Kerala", "06": "Haryana",
}

# GST rate slabs (total rate, %) by period. GST 2.0 took effect on 22 Sep 2025.
GST_REFORM_DATE = date(2025, 9, 22)
GST_SLABS_OLD = (0, 5, 12, 18, 28)
GST_SLABS_NEW = (0, 5, 18, 40)


def valid_gst_rates(d: date) -> tuple:
    return GST_SLABS_NEW if d >= GST_REFORM_DATE else GST_SLABS_OLD


# ----------------------------------------------------------------------------
# Indian number formatting
# ----------------------------------------------------------------------------
def fmt_inr(x: float, decimals: int = 2) -> str:
    """1234567.5 -> '12,34,567.50' (Indian digit grouping)."""
    neg = x < 0
    x = abs(x)
    s = f"{x:.{decimals}f}"
    if decimals:
        whole, frac = s.split(".")
    else:
        whole, frac = s, ""
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    out = whole + ("." + frac if decimals else "")
    return "-" + out if neg else out


def parse_amount(s: str) -> float | None:
    """'Rs. 12,34,567.50' -> 1234567.5 ; returns None if no number found."""
    if s is None:
        return None
    s = s.replace("O", "0").replace("o", "0") if re.search(r"\d", s) else s
    s = s.replace(" ", "")
    # OCR often reads a comma as a dot: '80.112.00' -> '80,112.00'
    if s.count(".") > 1:
        head, _, tail = s.rpartition(".")
        s = head.replace(".", ",") + "." + tail
    m = re.search(r"-?\d[\d,]*\.?\d*", s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", "").rstrip("."))
    except ValueError:
        return None


_ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
         "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen",
         "Seventeen", "Eighteen", "Nineteen"]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _two(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return (_TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")).strip()


def _three(n: int) -> str:
    h, r = divmod(n, 100)
    parts = []
    if h:
        parts.append(_ONES[h] + " Hundred")
    if r:
        parts.append(_two(r))
    return " ".join(parts)


def int_to_words_indian(n: int) -> str:
    if n == 0:
        return "Zero"
    parts = []
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thousand, n = divmod(n, 1000)
    if crore:
        parts.append(int_to_words_indian(crore) + " Crore")
    if lakh:
        parts.append(_two(lakh) + " Lakh")
    if thousand:
        parts.append(_two(thousand) + " Thousand")
    if n:
        parts.append(_three(n))
    return " ".join(parts)


def amount_in_words(x: float) -> str:
    rupees = int(round(x * 100)) // 100
    paise = int(round(x * 100)) % 100
    s = "Rupees " + int_to_words_indian(rupees)
    if paise:
        s += " and " + _two(paise) + " Paise"
    return s + " Only"


# ----------------------------------------------------------------------------
# PAN / GSTIN / IFSC
# ----------------------------------------------------------------------------
PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")


def make_pan(rng: random.Random, holder: str = "P") -> str:
    """holder: 'P' person, 'C' company, 'F' firm."""
    L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(L) for _ in range(3)) + holder + rng.choice(L)
            + "".join(rng.choice("0123456789") for _ in range(4)) + rng.choice(L))


def gstin_check_char(first14: str) -> str:
    total = 0
    for i, c in enumerate(first14):
        v = GSTIN_CHARSET.index(c)
        p = v * (1 if i % 2 == 0 else 2)
        total += p // 36 + p % 36
    return GSTIN_CHARSET[(36 - total % 36) % 36]


def make_gstin(rng: random.Random, state_code: str, holder: str = "C") -> str:
    body = state_code + make_pan(rng, holder) + rng.choice("123456789") + "Z"
    return body + gstin_check_char(body)


def gstin_is_valid(g: str) -> bool:
    g = g.strip().upper()
    if not GSTIN_RE.match(g):
        return False
    if g[:2] not in STATES and not (1 <= int(g[:2]) <= 38):
        return False
    return gstin_check_char(g[:14]) == g[14]


def make_ifsc(rng: random.Random, bank_code: str) -> str:
    return bank_code + "0" + "".join(rng.choice("0123456789") for _ in range(6))
