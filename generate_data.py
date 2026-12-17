"""FinGuard-IN mini: synthetic Indian salary slips and GST invoices with tampering masks.

Every document is rendered with Pillow, saved once as JPEG (the "original file"),
then optionally tampered and saved again, so genuine and tampered images share the
same double-JPEG history and the model cannot cheat on compression alone.

Tampering methods (pixel mask recorded for each):
  retype    - erase a field and retype a new value in a near-matching font
  copymove  - copy a digit glyph from elsewhere in the same document over a digit
  splice    - paste a separately rendered, separately JPEG-compressed value patch

Edit types:
  inconsistent - one field changed, so a financial rule breaks (e.g. net pay != gross - deductions)
  consistent   - every dependent field changed too (rules still pass; pixels must catch it)
  identity     - a non-numeric field changed (name, date, account number, GSTIN)

Usage:
  python generate_data.py --out data/finguard_in --n_genuine 200 --n_tampered 600
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from finguard.textutils import (STATES, amount_in_words, fmt_inr, make_gstin, make_ifsc,
                                make_pan, valid_gst_rates)

W, H = 1240, 1754  # A4 at 150 DPI

# ----------------------------------------------------------------------------
# Fonts
# ----------------------------------------------------------------------------
_FONT_CANDIDATES = [
    # (family, regular, bold) - Windows
    ("Arial", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("Calibri", "C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf"),
    ("Segoe UI", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
    ("Verdana", "C:/Windows/Fonts/verdana.ttf", "C:/Windows/Fonts/verdanab.ttf"),
    ("Tahoma", "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/tahomabd.ttf"),
    ("Times", "C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/timesbd.ttf"),
    ("Georgia", "C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/georgiab.ttf"),
    ("Trebuchet", "C:/Windows/Fonts/trebuc.ttf", "C:/Windows/Fonts/trebucbd.ttf"),
    # Linux / Kaggle
    ("DejaVu Sans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("DejaVu Serif", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
    ("Liberation Sans", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ("Liberation Serif", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
    ("FreeSans", "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
     "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"),
]


def available_families():
    fams = [(n, r, b) for n, r, b in _FONT_CANDIDATES if os.path.exists(r) and os.path.exists(b)]
    if len(fams) < 2:
        raise SystemExit("Need at least two TrueType font families; none of the expected "
                         "Windows or Linux fonts were found.")
    return fams


_FONT_CACHE: dict = {}


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


# ----------------------------------------------------------------------------
# Synthetic content (no real people or companies)
# ----------------------------------------------------------------------------
FIRST = ["Aarav", "Vivaan", "Aditya", "Arjun", "Sai", "Ishaan", "Rohan", "Kabir", "Anaya",
         "Diya", "Priya", "Sneha", "Kavya", "Meera", "Riya", "Nisha", "Rahul", "Vikram",
         "Karthik", "Deepa", "Lakshmi", "Suresh", "Ramesh", "Pooja", "Neha", "Arpita",
         "Harish", "Gaurav", "Swati", "Manoj", "Divya", "Siddharth", "Ananya", "Varun"]
LAST = ["Sharma", "Verma", "Iyer", "Reddy", "Nair", "Patel", "Gupta", "Singh", "Das",
        "Mehta", "Rao", "Kulkarni", "Joshi", "Menon", "Chatterjee", "Bose", "Pillai",
        "Agarwal", "Mishra", "Pandey", "Naidu", "Shetty", "Kapoor", "Saxena", "Desai"]
CO_A = ["Sunrise", "Lotus", "Vertex", "Indus", "Nimbus", "Pinnacle", "Saffron", "Orbit",
        "Bluepeak", "Greenleaf", "Trident", "Ganga", "Aravali", "Kaveri", "Zenith", "Navya"]
CO_B = ["Technologies", "Solutions", "Infotech", "Traders", "Industries", "Enterprises",
        "Systems", "Logistics", "Pharma", "Textiles", "Foods", "Engineering"]
CO_SUFFIX = ["Pvt. Ltd.", "Private Limited", "LLP", "Ltd."]
STREETS = ["MG Road", "Residency Road", "Anna Salai", "Linking Road", "Park Street",
           "Banjara Hills Road No. 3", "Sector 18", "Ring Road", "Station Road", "Nehru Nagar"]
CITY_BY_STATE = {"27": "Pune", "29": "Bengaluru", "33": "Chennai", "07": "New Delhi",
                 "24": "Ahmedabad", "36": "Hyderabad", "19": "Kolkata", "09": "Noida",
                 "32": "Kochi", "06": "Gurugram"}
DESIG = ["Software Engineer", "Senior Analyst", "Accounts Executive", "Sales Manager",
         "HR Associate", "Team Lead", "Data Analyst", "Operations Executive", "Consultant"]
DEPT = ["Engineering", "Finance", "Sales", "Human Resources", "Operations", "Analytics"]
BANKS = [("State Bank of India", "SBIN"), ("HDFC Bank", "HDFC"), ("ICICI Bank", "ICIC"),
         ("Axis Bank", "UTIB"), ("Canara Bank", "CNRB"), ("Kotak Mahindra Bank", "KKBK")]
GOODS = [("Laptop Computer", "8471"), ("LED Monitor 24 inch", "8528"), ("Office Chair", "9401"),
         ("Printer Cartridge", "8443"), ("A4 Paper Ream", "4802"), ("Network Switch", "8517"),
         ("Steel Almirah", "9403"), ("Cotton Fabric (m)", "5208"), ("Basmati Rice 25kg", "1006"),
         ("Consulting Services", "998311"), ("Software Licence", "997331"),
         ("Annual Maintenance", "998713"), ("Transport Charges", "996511"),
         ("LED Bulb 9W", "8539"), ("Ceiling Fan", "8414"), ("Mobile Phone", "8517")]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def company(rng):
    return f"{rng.choice(CO_A)} {rng.choice(CO_B)} {rng.choice(CO_SUFFIX)}"


def address(rng, state_code):
    return (f"{rng.randint(1, 999)}, {rng.choice(STREETS)}, {CITY_BY_STATE[state_code]}, "
            f"{STATES[state_code]} - {rng.randint(110001, 699999)}")


def rand_date(rng, start=date(2024, 4, 1), end=date(2026, 11, 30)):
    return start + timedelta(days=rng.randint(0, (end - start).days))


def dstr(d: date, style: int) -> str:
    return d.strftime("%d/%m/%Y") if style % 2 == 0 else d.strftime("%d-%b-%Y")


# ----------------------------------------------------------------------------
# Value models (inputs -> rendered strings). Re-running with modified inputs gives
# the "consistent" tamper: every dependent field changes together.
# ----------------------------------------------------------------------------
def salary_inputs(rng):
    basic = rng.randrange(15000, 120000, 100)
    hra_pct = rng.choice([0.4, 0.5])
    sc = rng.choice(list(STATES))
    bank, code = rng.choice(BANKS)
    m = rng.randint(0, 11)
    y = rng.choice([2024, 2025, 2026])
    return {
        "company": company(rng), "co_address": address(rng, sc),
        "month": f"{MONTHS[m]} {y}", "pay_date": dstr(date(y, m + 1, 28), rng.randint(0, 1)),
        "emp_name": person(rng), "emp_id": f"EMP{rng.randint(10000, 99999)}",
        "designation": rng.choice(DESIG), "department": rng.choice(DEPT),
        "doj": dstr(rand_date(rng, date(2015, 1, 1), date(2024, 1, 1)), rng.randint(0, 1)),
        "pan": make_pan(rng, "P"), "bank": bank,
        "account": "".join(rng.choice("0123456789") for _ in range(rng.choice([11, 12, 14]))),
        "ifsc": make_ifsc(rng, code), "paid_days": str(rng.choice([28, 30, 31])),
        "basic": basic, "hra": round(basic * hra_pct), "conveyance": rng.choice([1600, 1920]),
        "medical": 1250, "special": rng.randrange(2000, 40000, 50),
        "pf_capped": rng.random() < 0.3, "ptax": 200, "tds_rate": rng.choice([0, 0.05, 0.1]),
    }


def salary_values(inp):
    gross = inp["basic"] + inp["hra"] + inp["conveyance"] + inp["medical"] + inp["special"]
    pf = round(0.12 * (min(inp["basic"], 15000) if inp["pf_capped"] else inp["basic"]))
    tds = round(max(0, gross - 50000) * inp["tds_rate"])
    ded = pf + inp["ptax"] + tds
    net = gross - ded
    v = {k: inp[k] for k in ["company", "co_address", "month", "pay_date", "emp_name", "emp_id",
                             "designation", "department", "doj", "pan", "bank", "account",
                             "ifsc", "paid_days"]}
    for k, x in [("basic", inp["basic"]), ("hra", inp["hra"]), ("conveyance", inp["conveyance"]),
                 ("medical", inp["medical"]), ("special", inp["special"]), ("pf", pf),
                 ("ptax", inp["ptax"]), ("tds", tds), ("gross", gross), ("total_ded", ded),
                 ("net", net)]:
        v[k] = fmt_inr(x)
    v["net_words"] = amount_in_words(net)
    return v


def invoice_inputs(rng):
    inv_date = rand_date(rng)
    seller_sc = rng.choice(list(STATES))
    buyer_sc = seller_sc if rng.random() < 0.5 else rng.choice(list(STATES))
    rates = [r for r in valid_gst_rates(inv_date) if r in (5, 12, 18, 28)] or [18]
    rate = rng.choice(rates)
    items = []
    for _ in range(rng.randint(2, 6)):
        desc, hsn = rng.choice(GOODS)
        qty = rng.randint(1, 40)
        price = round(rng.choice([rng.uniform(50, 900), rng.uniform(900, 25000)]), 0)
        items.append({"desc": desc, "hsn": hsn, "qty": qty, "rate": price})
    bank, code = rng.choice(BANKS)
    return {
        "seller": company(rng), "seller_address": address(rng, seller_sc),
        "seller_gstin": make_gstin(rng, seller_sc), "seller_state": seller_sc,
        "buyer": company(rng), "buyer_address": address(rng, buyer_sc),
        "buyer_gstin": make_gstin(rng, buyer_sc), "buyer_state": buyer_sc,
        "inv_no": f"INV/{inv_date.year % 100:02d}-{(inv_date.year + 1) % 100:02d}/{rng.randint(1, 9999):04d}",
        "inv_date_obj": inv_date, "date_style": rng.randint(0, 1),
        "due_days": rng.choice([15, 30, 45]), "rate": rate, "items": items,
        "bank": bank, "account": "".join(rng.choice("0123456789") for _ in range(12)),
        "ifsc": make_ifsc(rng, code),
    }


def invoice_values(inp):
    v = {k: inp[k] for k in ["seller", "seller_address", "seller_gstin", "buyer", "buyer_address",
                             "buyer_gstin", "inv_no", "bank", "account", "ifsc"]}
    v["inv_date"] = dstr(inp["inv_date_obj"], inp["date_style"])
    v["due_date"] = dstr(inp["inv_date_obj"] + timedelta(days=inp["due_days"]), inp["date_style"])
    v["place"] = f"{STATES[inp['buyer_state']]} ({inp['buyer_state']})"
    taxable = 0.0
    for i, it in enumerate(inp["items"]):
        amt = it["qty"] * it["rate"]
        taxable += amt
        v[f"item{i}_desc"] = it["desc"]
        v[f"item{i}_hsn"] = it["hsn"]
        v[f"item{i}_qty"] = str(it["qty"])
        v[f"item{i}_rate"] = fmt_inr(it["rate"])
        v[f"item{i}_amount"] = fmt_inr(amt)
    v["taxable"] = fmt_inr(taxable)
    intra = inp["seller_state"] == inp["buyer_state"]
    r = inp["rate"]
    if intra:
        half = round(taxable * r / 200, 2)
        v["cgst_label"] = f"CGST @ {r / 2:g}%"
        v["sgst_label"] = f"SGST @ {r / 2:g}%"
        v["cgst"] = fmt_inr(half)
        v["sgst"] = fmt_inr(half)
        total = taxable + 2 * half
    else:
        tax = round(taxable * r / 100, 2)
        v["igst_label"] = f"IGST @ {r:g}%"
        v["igst"] = fmt_inr(tax)
        total = taxable + tax
    v["total"] = fmt_inr(total)
    v["total_words"] = amount_in_words(total)
    return v


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
class Canvas:
    def __init__(self, style, fams):
        self.style = style
        srng = random.Random(1000 + style["id"])
        self.fam = fams[style["id"] % len(fams)]
        self.alt_fams = [f for f in fams if f[0] != self.fam[0]]
        bg = (255, 255, 255) if srng.random() < 0.6 else (252, 251, 246)
        self.bg = bg
        self.img = Image.new("RGB", (W, H), bg)
        self.d = ImageDraw.Draw(self.img)
        self.fields = {}
        self.ink = (20, 20, 20) if srng.random() < 0.5 else (0, 0, 0)
        self.accent = srng.choice([(20, 60, 140), (120, 20, 30), (20, 100, 70), (60, 60, 60)])
        self.shade = srng.choice([(235, 240, 250), (240, 240, 240), (245, 238, 230)])
        self.base = srng.choice([19, 20, 21])
        self.dx = srng.randint(-20, 20)

    def f(self, size_off=0, bold=False):
        return font(self.fam[2] if bold else self.fam[1], self.base + size_off)

    def text(self, xy, s, size_off=0, bold=False, anchor="la", fill=None):
        self.d.text(xy, s, font=self.f(size_off, bold), fill=fill or self.ink, anchor=anchor)

    def field(self, key, xy, s, size_off=0, bold=False, anchor="la"):
        fnt = self.f(size_off, bold)
        self.d.text(xy, s, font=fnt, fill=self.ink, anchor=anchor)
        bbox = self.d.textbbox(xy, s, font=fnt, anchor=anchor)
        self.fields[key] = {"text": s, "xy": list(xy), "anchor": anchor,
                            "font": fnt.path, "size": fnt.size, "bbox": list(bbox)}

    def hline(self, y, x0=60, x1=W - 60, w=2, color=None):
        self.d.line([(x0, y), (x1, y)], fill=color or self.ink, width=w)

    def rect(self, box, fill=None, outline=None, w=1):
        self.d.rectangle(box, fill=fill, outline=outline, width=w)


def render_salary(v, c: Canvas):
    L, R = 70 + c.dx, W - 70 + c.dx
    # header
    if c.style["id"] % 3 == 0:
        c.rect([0, 0, W, 150], fill=c.accent)
        c.d.text((W // 2, 45), v["company"], font=c.f(14, True), fill=(255, 255, 255), anchor="ma")
        c.d.text((W // 2, 100), v["co_address"], font=c.f(-3), fill=(235, 235, 235), anchor="ma")
        top = 185
    else:
        c.field("company", (L, 50), v["company"], 14, True)
        c.text((L, 100), v["co_address"], -3)
        c.hline(140, L, R, 3, c.accent)
        top = 175
    c.text((L, top), "Payslip for the month of", 3, True)
    w = c.d.textlength("Payslip for the month of ", font=c.f(3, True))
    c.field("month", (L + w, top), v["month"], 3, True)
    # employee block
    y = top + 70
    left = [("Employee Name", "emp_name"), ("Employee ID", "emp_id"), ("Designation", "designation"),
            ("Department", "department"), ("Date of Joining", "doj")]
    right = [("PAN", "pan"), ("Bank", "bank"), ("Bank A/c No.", "account"), ("IFSC", "ifsc"),
             ("Paid Days", "paid_days"), ("Pay Date", "pay_date")]
    for i, (lab, k) in enumerate(left):
        c.text((L, y + i * 38), lab, -1, fill=(90, 90, 90))
        c.field(k, (L + 200, y + i * 38), v[k], -1)
    for i, (lab, k) in enumerate(right):
        c.text((L + 600, y + i * 38), lab, -1, fill=(90, 90, 90))
        c.field(k, (L + 780, y + i * 38), v[k], -1)
    # earnings / deductions table
    ty = y + 6 * 38 + 40
    cols = [L, L + 330, L + 550, L + 880, R]
    c.rect([L, ty, R, ty + 46], fill=c.shade)
    for x, lab, anc in [(cols[0] + 12, "Earnings", "la"), (cols[2] - 12, "Amount (Rs.)", "ra"),
                        (cols[2] + 12, "Deductions", "la"), (cols[4] - 12, "Amount (Rs.)", "ra")]:
        c.text((x, ty + 12), lab, 0, True, anchor=anc)
    earn = [("Basic Salary", "basic"), ("House Rent Allowance", "hra"),
            ("Conveyance Allowance", "conveyance"), ("Medical Allowance", "medical"),
            ("Special Allowance", "special")]
    ded = [("Provident Fund", "pf"), ("Professional Tax", "ptax"), ("Income Tax (TDS)", "tds")]
    ry = ty + 46
    for i in range(5):
        yy = ry + i * 44
        if c.style["id"] % 2 == 1 and i % 2 == 1:
            c.rect([L, yy, R, yy + 44], fill=(248, 248, 248))
        c.text((cols[0] + 12, yy + 11), earn[i][0], -1)
        c.field(earn[i][1], (cols[2] - 12, yy + 11), v[earn[i][1]], -1, anchor="ra")
        if i < len(ded):
            c.text((cols[2] + 12, yy + 11), ded[i][0], -1)
            c.field(ded[i][1], (cols[4] - 12, yy + 11), v[ded[i][1]], -1, anchor="ra")
    gy = ry + 5 * 44
    c.rect([L, gy, R, gy + 48], fill=c.shade)
    c.text((cols[0] + 12, gy + 13), "Gross Earnings", 0, True)
    c.field("gross", (cols[2] - 12, gy + 13), v["gross"], 0, True, anchor="ra")
    c.text((cols[2] + 12, gy + 13), "Total Deductions", 0, True)
    c.field("total_ded", (cols[4] - 12, gy + 13), v["total_ded"], 0, True, anchor="ra")
    c.rect([L, ty, R, gy + 48], outline=(120, 120, 120), w=1)
    c.d.line([(cols[2], ty), (cols[2], gy + 48)], fill=(120, 120, 120), width=1)
    # net pay
    ny = gy + 90
    c.rect([L, ny, R, ny + 64], outline=c.accent, w=2)
    c.text((L + 16, ny + 17), "Net Pay (Rs.)", 5, True)
    c.field("net", (R - 16, ny + 17), v["net"], 5, True, anchor="ra")
    c.text((L, ny + 90), "Net Pay in words:", -2, fill=(90, 90, 90))
    c.field("net_words", (L, ny + 120), v["net_words"], -1)
    c.text((L, H - 120), "This is a computer-generated payslip and does not require a signature.",
           -4, fill=(110, 110, 110))


def render_invoice(v, c: Canvas, n_items, intra):
    L, R = 60 + c.dx, W - 60 + c.dx
    c.d.text((W // 2, 40), "TAX INVOICE", font=c.f(12, True), fill=c.accent, anchor="ma")
    c.field("seller", (L, 110), v["seller"], 8, True)
    c.text((L, 155), v["seller_address"], -3)
    c.text((L, 190), "GSTIN:", -1, True)
    c.field("seller_gstin", (L + 90, 190), v["seller_gstin"], -1)
    # invoice meta (right)
    mx = R - 380
    for i, (lab, k) in enumerate([("Invoice No.", "inv_no"), ("Invoice Date", "inv_date"),
                                  ("Due Date", "due_date"), ("Place of Supply", "place")]):
        c.text((mx, 240 + i * 34), lab, -2, fill=(90, 90, 90))
        c.field(k, (mx + 170, 240 + i * 34), v[k], -2)
    c.hline(232, L, mx - 30, 1, (150, 150, 150))
    c.text((L, 245), "Bill To", -1, True, fill=c.accent)
    c.field("buyer", (L, 280), v["buyer"], 0, True)
    c.text((L, 315), v["buyer_address"][:60], -4)
    c.text((L, 345), "GSTIN:", -2, True)
    c.field("buyer_gstin", (L + 85, 345), v["buyer_gstin"], -2)
    # items table
    ty = 410
    cols = [L, L + 70, L + 520, L + 680, L + 790, L + 960, R]
    c.rect([L, ty, R, ty + 46], fill=c.shade)
    heads = [("S.No", cols[0] + 10, "la"), ("Description", cols[1] + 10, "la"),
             ("HSN/SAC", cols[2] + 10, "la"), ("Qty", cols[4] - 10, "ra"),
             ("Rate", cols[5] - 10, "ra"), ("Amount", cols[6] - 10, "ra")]
    for lab, x, anc in heads:
        c.text((x, ty + 12), lab, -1, True, anchor=anc)
    for i in range(n_items):
        yy = ty + 46 + i * 46
        if c.style["id"] % 2 == 0 and i % 2 == 1:
            c.rect([L, yy, R, yy + 46], fill=(248, 248, 248))
        c.text((cols[0] + 10, yy + 12), str(i + 1), -2)
        c.field(f"item{i}_desc", (cols[1] + 10, yy + 12), v[f"item{i}_desc"], -2)
        c.field(f"item{i}_hsn", (cols[2] + 10, yy + 12), v[f"item{i}_hsn"], -2)
        c.field(f"item{i}_qty", (cols[4] - 10, yy + 12), v[f"item{i}_qty"], -2, anchor="ra")
        c.field(f"item{i}_rate", (cols[5] - 10, yy + 12), v[f"item{i}_rate"], -2, anchor="ra")
        c.field(f"item{i}_amount", (cols[6] - 10, yy + 12), v[f"item{i}_amount"], -2, anchor="ra")
    by = ty + 46 + n_items * 46
    c.rect([L, ty, R, by], outline=(120, 120, 120), w=1)
    # summary
    sx, vx = R - 480, R - 10
    rows = [("Taxable Value", "taxable")]
    rows += ([("cgst_label", "cgst"), ("sgst_label", "sgst")] if intra else [("igst_label", "igst")])
    y = by + 30
    for lab, k in rows:
        label = v[lab] if lab.endswith("_label") else lab
        if lab.endswith("_label"):
            c.field(lab, (sx, y), label, -1)
        else:
            c.text((sx, y), label, -1)
        c.field(k, (vx, y), v[k], -1, anchor="ra")
        y += 40
    c.hline(y, sx, R, 2, c.accent)
    c.text((sx, y + 14), "Total (Rs.)", 3, True)
    c.field("total", (vx, y + 14), v["total"], 3, True, anchor="ra")
    wy = y + 80
    c.text((L, wy), "Amount in words:", -2, fill=(90, 90, 90))
    c.field("total_words", (L, wy + 30), v["total_words"], -2)
    # bank details + signature
    fy = wy + 110
    c.text((L, fy), "Bank Details", -1, True, fill=c.accent)
    c.text((L, fy + 36), "Bank:", -2)
    c.field("bank", (L + 110, fy + 36), v["bank"], -2)
    c.text((L, fy + 70), "A/c No.:", -2)
    c.field("account", (L + 110, fy + 70), v["account"], -2)
    c.text((L, fy + 104), "IFSC:", -2)
    c.field("ifsc", (L + 110, fy + 104), v["ifsc"], -2)
    c.text((R, fy + 140), f"For {v['seller'][:38]}", -2, anchor="ra")
    c.text((R, fy + 220), "Authorised Signatory", -2, anchor="ra", fill=(90, 90, 90))


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
def jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def ring_bg(img: Image.Image, box, pad=4):
    """Median colour of a thin ring just outside box: the local background."""
    a = np.asarray(img)
    x0, y0, x1, y1 = [int(round(t)) for t in box]
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(a.shape[1], x1 + pad), min(a.shape[0], y1 + pad)
    outer = a[Y0:Y1, X0:X1].reshape(-1, 3)
    inner_mask = np.zeros((Y1 - Y0, X1 - X0), bool)
    inner_mask[max(0, y0 - Y0):y1 - Y0, max(0, x0 - X0):x1 - X0] = True
    ring = a[Y0:Y1, X0:X1][~inner_mask]
    if len(ring) == 0:
        ring = outer
    # take the bright half of the ring so stray ink does not darken the fill
    lum = ring.mean(1)
    bright = ring[lum >= np.median(lum)]
    return tuple(int(t) for t in np.median(bright, 0))


def union(b1, b2):
    return [min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])]


def pad_box(b, p, shape=None):
    out = [b[0] - p, b[1] - p, b[2] + p, b[3] + p]
    if shape is not None:
        out = [max(0, out[0]), max(0, out[1]), min(shape[0], out[2]), min(shape[1], out[3])]
    return [int(round(t)) for t in out]


# ----------------------------------------------------------------------------
# Tampering
# ----------------------------------------------------------------------------
def pick_font(f, rng, fams, c: Canvas):
    """Near-matching font: same font usually, sometimes off by one size or another family."""
    r = rng.random()
    path, size = f["font"], f["size"]
    if r < 0.45:
        return font(path, size), "same"
    if r < 0.75:
        return font(path, size + rng.choice([-1, 1])), "size"
    alt = rng.choice(c.alt_fams)
    bold = "bd" in os.path.basename(path).lower() or "bold" in path.lower() or path.lower().endswith("b.ttf")
    return font(alt[2] if bold else alt[1], size), "family"


def op_retype(img, mask, f, new_text, rng, fams, c):
    d = ImageDraw.Draw(img)
    old = pad_box(f["bbox"], 2, img.size)
    bg = ring_bg(img, f["bbox"])
    d.rectangle(old, fill=bg)
    fnt, how = pick_font(f, rng, fams, c)
    ink = tuple(max(0, min(255, v + rng.randint(-25, 25))) for v in c.ink)
    x, y = f["xy"]
    x += rng.choice([-1, 0, 0, 1])
    y += rng.choice([-1, 0, 0, 1])
    d.text((x, y), new_text, font=fnt, fill=ink, anchor=f["anchor"])
    nb = d.textbbox((x, y), new_text, font=fnt, anchor=f["anchor"])
    box = pad_box(union(old, nb), 1, img.size)
    mask[box[1]:box[3], box[0]:box[2]] = 255
    return {"method": "retype", "font_change": how, "box": box}


def op_splice(img, mask, f, new_text, rng, fams, c):
    d = ImageDraw.Draw(img)
    old = pad_box(f["bbox"], 3, img.size)
    bg = ring_bg(img, f["bbox"])
    fnt, how = pick_font(f, rng, fams, c)
    x, y = f["xy"]
    nb = d.textbbox((x, y), new_text, font=fnt, anchor=f["anchor"])
    region = pad_box(union(old, nb), 3, img.size)
    pw, ph = region[2] - region[0], region[3] - region[1]
    patch = Image.new("RGB", (pw, ph), bg)
    pd = ImageDraw.Draw(patch)
    pd.text((x - region[0], y - region[1]), new_text, font=fnt, fill=c.ink, anchor=f["anchor"])
    if rng.random() < 0.5:  # resample like a screenshot or scaled paste
        s = rng.uniform(0.92, 1.08)
        patch = patch.resize((max(1, int(pw * s)), max(1, int(ph * s))), Image.BICUBIC).resize((pw, ph), Image.BICUBIC)
    patch = jpeg(patch, rng.randint(55, 85))
    img.paste(patch, (region[0], region[1]))
    mask[region[1]:region[3], region[0]:region[2]] = 255
    return {"method": "splice", "font_change": how, "box": region}


def char_spans(f, text=None):
    """x-ranges of each character of a rendered field."""
    text = text or f["text"]
    fnt = font(f["font"], f["size"])
    total = fnt.getlength(text)
    x, _ = f["xy"]
    left = x - total if f["anchor"][0] == "r" else x
    spans = []
    for i in range(len(text)):
        a = left + fnt.getlength(text[:i])
        spans.append((a, a + fnt.getlength(text[i])))
    return spans


def line_rows(f):
    fnt = font(f["font"], f["size"])
    asc, desc = fnt.getmetrics()
    y = f["xy"][1]
    return int(y - 1), int(y + asc + desc + 1)


def op_copymove(img, mask, f, fields, rng, fams, c):
    """Replace one digit with the same digit glyph copied from another field."""
    t = f["text"]
    whole = t.split(".")[0] if "," in t or "." in t else t  # rupee digits only, never paise
    digit_pos = [i for i, ch in enumerate(whole) if ch.isdigit()]
    if not digit_pos:
        return None, None
    # prefer the leading digit of an amount (inflating it is the classic fraud)
    i = digit_pos[0] if rng.random() < 0.6 else rng.choice(digit_pos)
    old = t[i]
    choices = [d for d in "123456789" if d != old and (i != digit_pos[0] or d > old)] or \
              [d for d in "0123456789" if d != old]
    rng.shuffle(choices)
    for new in choices:
        for k, g in fields.items():
            if g is f or g["font"] != f["font"] or g["size"] != f["size"] or new not in g["text"]:
                continue
            j = g["text"].index(new)
            sx0, sx1 = char_spans(g)[j]
            sy0, sy1 = line_rows(g)
            tx0, tx1 = char_spans(f)[i]
            ty0, _ = line_rows(f)
            crop = img.crop((int(sx0), sy0, int(math.ceil(sx1)), sy1))
            bg = ring_bg(img, [tx0, ty0, tx1, ty0 + (sy1 - sy0)])
            ImageDraw.Draw(img).rectangle([int(tx0), ty0, int(math.ceil(tx1)), ty0 + (sy1 - sy0)], fill=bg)
            img.paste(crop, (int(tx0), ty0))
            box = pad_box([tx0, ty0, max(tx1, tx0 + crop.size[0]), ty0 + crop.size[1]], 1, img.size)
            mask[box[1]:box[3], box[0]:box[2]] = 255
            return t[:i] + new + t[i + 1:], {"method": "copymove", "font_change": "none",
                                             "box": box, "source_field": k}
    return None, None


def inflate(text, rng):
    """New amount string, 1.2x to 3x larger, same format."""
    from finguard.textutils import parse_amount
    x = parse_amount(text) or 1000.0
    new = round(x * rng.uniform(1.2, 3.0), -2 if x > 1000 else 0)
    return fmt_inr(new)


def tamper(img, c: Canvas, doc_type, inputs, values, rng, fams):
    mask = np.zeros((img.size[1], img.size[0]), np.uint8)
    fields = c.fields
    edits = []
    kind = rng.choices(["inconsistent", "consistent", "identity"], [0.5, 0.3, 0.2])[0]

    def edit_field(key, new_text, allow_copymove=True):
        f = fields[key]
        if allow_copymove and rng.random() < 0.4:
            res, info = op_copymove(img, mask, f, fields, rng, fams, c)
            if res is not None:
                edits.append({"field": key, "old": f["text"], "new": res, **info})
                return
        op = op_retype if rng.random() < 0.6 else op_splice
        info = op(img, mask, f, new_text, rng, fams, c)
        edits.append({"field": key, "old": f["text"], "new": new_text, **info})

    if kind == "inconsistent":
        if doc_type == "salary":
            key = rng.choices(["net", "basic", "gross", "hra", "special"], [0.4, 0.2, 0.15, 0.1, 0.15])[0]
        else:
            n = len(inputs["items"])
            key = rng.choices(["total", "taxable", f"item{rng.randrange(n)}_amount", "cgst" if "cgst" in fields else "igst"],
                              [0.4, 0.2, 0.3, 0.1])[0]
        edit_field(key, inflate(fields[key]["text"], rng))
    elif kind == "consistent":
        new_inp = deepcopy(inputs)
        if doc_type == "salary":
            new_inp["special"] += rng.randrange(5000, 40000, 500)
            new_vals = salary_values(new_inp)
        else:
            it = rng.randrange(len(new_inp["items"]))
            new_inp["items"][it]["qty"] += rng.randint(1, 20)
            new_vals = invoice_values(new_inp)
        changed = [k for k in new_vals if k in fields and new_vals[k] != values[k]]
        for k in changed:
            edit_field(k, new_vals[k], allow_copymove=False)
    else:  # identity
        if doc_type == "salary":
            key = rng.choice(["emp_name", "month", "account", "pan", "pay_date"])
            if key == "emp_name":
                new = person(rng)
            elif key == "month":
                new = f"{rng.choice(MONTHS)} {rng.choice([2024, 2025, 2026])}"
            elif key == "pan":
                new = make_pan(rng, "P")
            else:
                new = None
        else:
            key = rng.choice(["inv_date", "buyer", "account", "buyer_gstin", "seller_gstin"])
            if key == "inv_date":
                new = dstr(rand_date(rng), inputs["date_style"])
            elif key == "buyer":
                new = company(rng)
            else:
                new = None
        if new is None:  # digit-level change on an ID: copy-move or retype a digit
            t = fields[key]["text"]
            res, info = op_copymove(img, mask, fields[key], fields, rng, fams, c)
            if res is not None:
                edits.append({"field": key, "old": t, "new": res, **info})
            else:
                pos = [i for i, ch in enumerate(t) if ch.isdigit()]
                i = rng.choice(pos)
                new = t[:i] + rng.choice([d for d in "0123456789" if d != t[i]]) + t[i + 1:]
                edit_field(key, new, allow_copymove=False)
        else:
            edit_field(key, new, allow_copymove=False)
    return mask, kind, edits


# ----------------------------------------------------------------------------
# Degradations (applied identically to image and mask geometry)
# ----------------------------------------------------------------------------
def degrade(img, mask, name, rng):
    m = Image.fromarray(mask)
    p = {"name": name}
    if name == "whatsapp":
        s = 1600 / max(img.size)
        size = (int(img.size[0] * s), int(img.size[1] * s))
        img, m = img.resize(size, Image.BILINEAR), m.resize(size, Image.NEAREST)
        q = rng.randint(70, 80)
    elif name == "scan":
        ang = rng.uniform(-1.2, 1.2)
        img = img.rotate(ang, Image.BILINEAR, fillcolor=(255, 255, 255))
        m = m.rotate(ang, Image.NEAREST, fillcolor=0)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.1)))
        a = np.asarray(img).astype(np.int16)
        a = a + np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(2, 5), a.shape[:2])[..., None]
        a = (a * rng.uniform(0.93, 1.0) + rng.uniform(0, 10))
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        q = rng.randint(75, 90)
        p["angle"] = round(ang, 2)
    elif name == "q60_double":
        img = jpeg(img, rng.randint(60, 70))
        q = 60
    elif name == "q75":
        q = 75
    else:  # light
        q = rng.randint(88, 96)
    p["quality"] = q
    return img, np.asarray(m), p  # caller saves as JPEG at p["quality"]


TRAIN_DEGRADATIONS = (["light"] * 3 + ["q75"] * 2 + ["q60_double", "whatsapp", "scan"])
TEST_VARIANTS = ["light", "q75", "q60_double", "whatsapp", "scan"]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def make_doc(idx, tampered, rng, fams, n_styles=8):
    doc_type = "salary" if rng.random() < 0.5 else "invoice"
    style = {"id": rng.randrange(n_styles)}
    if doc_type == "salary":
        inputs = salary_inputs(rng)
        values = salary_values(inputs)
    else:
        inputs = invoice_inputs(rng)
        values = invoice_values(inputs)
    c = Canvas(style, fams)
    if doc_type == "salary":
        render_salary(values, c)
    else:
        render_invoice(values, c, len(inputs["items"]), inputs["seller_state"] == inputs["buyer_state"])
    img = c.img
    if rng.random() < 0.5:  # light capture noise before the first save
        a = np.asarray(img).astype(np.int16)
        a = a + np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(0.5, 2.0), a.shape[:2])[..., None]
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    q1 = rng.randint(82, 97)
    img = jpeg(img, q1)  # the "original file"
    if tampered:
        mask, kind, edits = tamper(img, c, doc_type, inputs, values, rng, fams)
    else:
        mask, kind, edits = np.zeros((H, W), np.uint8), "genuine", []
    split = "train" if style["id"] < n_styles - 2 else ("val" if style["id"] == n_styles - 2 else "test")
    fields_out = {k: {"text": f["text"], "bbox": f["bbox"]} for k, f in c.fields.items()}
    for e in edits:
        if e["field"] in fields_out:
            fields_out[e["field"]]["text"] = e["new"]
    meta = {"id": f"{idx:05d}", "doc_type": doc_type, "style": style["id"], "split": split,
            "tampered": bool(tampered), "edit_kind": kind, "edits": edits, "q1": q1,
            "fields": fields_out, "font_family": c.fam[0],
            "tampered_pixel_ratio": float((mask > 0).mean())}
    return img, mask, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/finguard_in")
    ap.add_argument("--n_genuine", type=int, default=200)
    ap.add_argument("--n_tampered", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out)
    for sub in ["images", "masks", "meta", "splits"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    for v in TEST_VARIANTS:
        (out / "test" / v / "images").mkdir(parents=True, exist_ok=True)
        (out / "test" / v / "masks").mkdir(parents=True, exist_ok=True)

    fams = available_families()
    print("Fonts:", ", ".join(f[0] for f in fams))
    rng = random.Random(args.seed)
    flags = [False] * args.n_genuine + [True] * args.n_tampered
    rng.shuffle(flags)
    splits = {"train": [], "val": [], "test": []}
    stats = {"tampered": 0, "genuine": 0, "kinds": {}, "methods": {}}
    for idx, t in enumerate(flags):
        img, mask, meta = make_doc(idx, t, rng, fams)
        did = meta["id"]
        if meta["split"] == "test":
            meta["variants"] = {}
            for v in TEST_VARIANTS:
                im2, m2, p = degrade(img, mask, v, rng)
                im2.save(out / "test" / v / "images" / f"{did}.jpg", "JPEG", quality=p["quality"])
                Image.fromarray(m2).save(out / "test" / v / "masks" / f"{did}.png")
                meta["variants"][v] = p
        else:
            name = rng.choice(TRAIN_DEGRADATIONS)
            im2, m2, p = degrade(img, mask, name, rng)
            im2.save(out / "images" / f"{did}.jpg", "JPEG", quality=p["quality"])
            Image.fromarray(m2).save(out / "masks" / f"{did}.png")
            meta["degradation"] = p
        with open(out / "meta" / f"{did}.json", "w") as fh:
            json.dump(meta, fh, indent=1)
        splits[meta["split"]].append(did)
        stats["tampered" if t else "genuine"] += 1
        stats["kinds"][meta["edit_kind"]] = stats["kinds"].get(meta["edit_kind"], 0) + 1
        for e in meta["edits"]:
            stats["methods"][e["method"]] = stats["methods"].get(e["method"], 0) + 1
        if (idx + 1) % 50 == 0:
            print(f"  {idx + 1}/{len(flags)} documents")
    for s, ids in splits.items():
        (out / "splits" / f"{s}.txt").write_text("\n".join(ids))
    stats["splits"] = {s: len(v) for s, v in splits.items()}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
