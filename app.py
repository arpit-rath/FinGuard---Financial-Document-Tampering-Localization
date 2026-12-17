"""FinGuard demo: upload a salary slip or invoice, see edited regions and the reasons.

  python app.py            # then open http://127.0.0.1:7860
"""
from __future__ import annotations

import glob
from pathlib import Path

import gradio as gr
import numpy as np

from finguard.pipeline import analyze, draw, fields_table, get_model, report_markdown

CKPT = "checkpoints/best.pt"


def run(img, use_pixels, use_rules):
    if img is None:
        return None, "Upload a document image first.", []
    img = np.asarray(img.convert("RGB")) if hasattr(img, "convert") else img[..., :3]
    res = analyze(img, use_pixels=use_pixels, use_rules=use_rules, ckpt=CKPT)
    return draw(img, res), report_markdown(res), fields_table(res)


def examples():
    demo = sorted(glob.glob("demo_docs/*.jpg"))
    if demo:  # curated cases, named by what was edited
        return [[f, True, True] for f in demo]
    ex = []
    for v in ["light", "whatsapp", "scan"]:
        files = sorted(glob.glob(f"data/finguard_in/test/{v}/images/*.jpg"))[:2]
        ex += [[f, True, True] for f in files]
    return ex


with gr.Blocks(title="FinGuard") as demo:
    gr.Markdown("# FinGuard: financial document tampering localization\n"
                "Upload a salary slip or GST invoice (photo, scan or screenshot). FinGuard marks regions "
                "that were **edited** (red) and fields that are **inconsistent** (amber), with the reason for each.")
    if get_model(CKPT) is None:
        gr.Markdown(f"⚠️ No pixel model found at `{CKPT}`: running with financial rules only.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="numpy", label="Document")
            with gr.Row():
                px = gr.Checkbox(True, label="Pixel forensics model")
                rl = gr.Checkbox(True, label="Financial rule checks")
            btn = gr.Button("Analyse", variant="primary")
            ex = examples()
            if ex:
                gr.Examples(ex, [inp, px, rl], label="Test documents", examples_per_page=15)
        with gr.Column(scale=1):
            out_img = gr.Image(label="Suspicious regions")
            out_md = gr.Markdown()
            out_tab = gr.Dataframe(headers=["Field", "Value read", "Rules"], label="Fields read by OCR")
    btn.click(run, [inp, px, rl], [out_img, out_md, out_tab])

if __name__ == "__main__":
    demo.launch()
