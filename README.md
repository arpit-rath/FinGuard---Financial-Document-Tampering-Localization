# FinGuard: Financial Document Tampering Localization

FinGuard finds **where** a salary slip or GST invoice was edited (amounts, dates, names, account numbers, GSTINs), even after JPEG compression, WhatsApp forwarding or scanning, and explains **why** each region is suspicious. Instead of only classifying a document as fake, it outputs a pixel mask of the edited regions, a risk level, and a plain-language reason for each flag.

Two models are included:

| Model | Trained on | Location |
| --- | --- | --- |
| **v2 (default)** | FinGuard-IN + DocTwin receipts (CORD, WildReceipt) | `checkpoints/best.pt` (threshold 0.96) |
| v1 | FinGuard-IN only | `checkpoints/v1_finguard_only/best.pt` (threshold 0.95) |

## 1. Problem

Loan, insurance, audit and tax teams receive salary slips, invoices and bank documents as photos, scans and WhatsApp forwards. Fraudsters change a figure (net pay, invoice total), a date or an identifier, and the edit is invisible to the eye and to plain OCR. Two things make this hard:

- **Edits are tiny:** in our dataset, edited pixels average 0.5% of a page (median 0.2%).
- **Documents are degraded:** every re-save, resize or scan destroys the faint traces that forgery detectors rely on.

## 2. Approach

```
Document image ──► Pixel stream:    SegFormer (MiT-b2) on RGB + SRM noise residuals ──► probability map
               └─► Semantic stream: EasyOCR (+ deskew) ──► field extraction ──► financial rule checks
                                                      │
                          Late fusion: rule violations strengthen weak pixel evidence on the implicated field
                                                      │
                          Output: tampered regions (red), inconsistent fields (amber), risk level, reasons
```

### 2.1 Pixel model (FinGuardNet)

| Item | Detail |
| --- | --- |
| Architecture | SegFormer semantic segmentation: hierarchical Mix Transformer (MiT) encoder + all-MLP decoder |
| Backbone | `nvidia/mit-b2`, pretrained on ImageNet-1k (Hugging Face Transformers) |
| Encoder | 4 stages, hidden sizes 64 / 128 / 320 / 512, depths 3 / 4 / 6 / 3, overlapping patch embeddings, efficient self-attention |
| Decoder | MLP head, 768 channels, 1 output channel (tampered-pixel logit), upsampled to input size |
| Input | 6 channels = ImageNet-normalised RGB (3) + SRM noise residuals (3) |
| SRM stream | 3 fixed high-pass filters (SRM 5x5 kernels) on the grayscale image, clipped to ±3 and scaled. They expose noise and compression inconsistencies left by retyping, pasting and re-saving. |
| Input adaptation | The first patch-embedding conv was widened from 3 to 6 input channels: pretrained RGB weights kept, the 3 new channels initialised near zero |
| Parameters | about 27 million (110 MB checkpoint, fp32) |
| Inference | Sliding window over the full page: 512x512 tiles, stride 384, probabilities averaged in overlaps |

### 2.2 Semantic stream (financial rules)

1. **OCR:** EasyOCR (English) reads words with boxes. The page is deskewed first (projection-profile search over ±3°, in 0.1° steps), and boxes are mapped back to the original image.
2. **Phrase merging:** neighbouring word tokens on one line are joined (e.g. "Net" "Pay" "(Rs.)"); amounts are never merged.
3. **Field extraction:** label → value matching on the same row (e.g. "Net Pay" → nearest amount to its right). Invoice line items are read by column (Qty, Rate, Amount). GSTIN and PAN are found by pattern, with OCR look-alike correction (O/0, I/1, S/5, B/8).
4. **Rule checks:**

| Document | Rule |
| --- | --- |
| Salary slip | Earnings (basic + HRA + conveyance + medical + special) = gross earnings |
| Salary slip | PF + professional tax + TDS = total deductions |
| Salary slip | Gross − deductions = net pay |
| Salary slip | PF = 12% of basic (or of the ₹15,000 wage ceiling) |
| Salary slip | Net pay in words matches net pay in figures |
| Salary slip | Pay date is a valid date; PAN matches the PAN format |
| Invoice | Quantity × rate = line amount, for every row |
| Invoice | Line amounts add up to the taxable value |
| Invoice | CGST = SGST (intra-state); each tax = rate × taxable value |
| Invoice | Taxable value + tax = invoice total |
| Invoice | GST rate is a valid slab **for the invoice date** (5/12/18/28% before 22 Sep 2025; 5/18/40% from then) |
| Invoice | GSTIN check digit is valid (seller and buyer) |
| Invoice | Amount in words matches the total; due date is not before the invoice date |

Tolerance is ₹0.50. Each violation records the fields involved.

### 2.3 Late fusion and explanations

- A broken rule says "one of these fields is wrong" but not which one. The pixel scores of the involved fields pick the culprit (the strongest field or fields).
- The rule boost is **gated by the pixel map**: it only strengthens pixels the model already finds suspicious, so it never paints a whole field box. A rule break with no pixel evidence is reported as **inconsistent** (possibly an honest error), never as **tampered**.
- Regions above the threshold become boxes. Each is matched to the fields it covers and given a reason, e.g. *"Net pay: edited - pixel traces of editing (score 0.91); Net pay ₹2,93,000.00 is not gross minus deductions (₹1,56,795.00)"*.
- Risk: **HIGH** if any tampered region, **MEDIUM** if only inconsistencies or weak pixel evidence, **LOW** otherwise.
- The decision threshold is chosen on the validation split with `calibrate.py` (0.95 for the released model; 0.5 if no `checkpoints/threshold.json` exists).

## 3. Datasets

### 3.1 FinGuard-IN (synthetic, built for this project)

No public dataset covers Indian salary slips and GST invoices with pixel masks, so `generate_data.py` builds one. All names, companies, PANs, GSTINs (with valid check digits), IFSCs and account numbers are synthetic.

| Item | Value |
| --- | --- |
| Documents | 800: 200 genuine, 600 tampered |
| Types | Salary slips and GST tax invoices (intra-state CGST+SGST and inter-state IGST) |
| Page size | A4 at 150 DPI (1240 x 1754 px), rendered with Pillow |
| Template styles | 8 (font family, header layout, colours, row shading, offsets) |
| Split (by style, so test layouts are never seen in training) | Train 598 (styles 0 to 5), validation 95 (style 6), test 107 (style 7: 84 tampered, 23 genuine) |
| Edit types | Inconsistent 304 docs, consistent 187, identity 109 |
| Tamper methods (field edits) | Retype 776, splice 603, copy-move 144 |
| Labels | Pixel mask per image + JSON with every field's text and box, every edit (field, old, new, method, box), and degradation parameters |

**Tamper methods:**

| Method | How it works |
| --- | --- |
| Retype | Erase the field with the local background colour and retype the new value; 55% of the time in a slightly different size or font family, with small ink and offset jitter |
| Splice | Render the new value on a separate patch, sometimes rescale it, JPEG-compress it separately (q55 to 85), and paste it in |
| Copy-move | Copy a digit glyph from another field on the same page over one rupee digit (e.g. ₹1,06,800 → ₹2,06,800) |

**Edit types:**

| Type | Example | What can catch it |
| --- | --- | --- |
| Inconsistent | Net pay inflated, nothing else changed | Pixels and rules |
| Consistent | Special allowance, gross, net pay and amount in words all changed together | Pixels only |
| Identity | Name, month, PAN, account number, GSTIN or date changed | Pixels (+ GSTIN and date rules) |

**Compression history:** every page is saved once as JPEG (q82 to 97) as the "original file". It is then optionally tampered, degraded and saved again. Genuine and tampered pages therefore share the same double-JPEG history, so the model cannot detect tampering from compression alone.

**Degradations:**
- **Training pages:** a random degradation each: light JPEG, q75, double JPEG q60, WhatsApp-style resize to 1600 px + JPEG q70 to 80, or simulated scan.
- **Test pages:** each saved in all five conditions.
- **The simulated scan** applies rotation up to ±1.2°, Gaussian blur, sensor noise, brightness and contrast shift, then JPEG q75 to 90. Masks are rotated identically.

### 3.2 DocTwin (public benchmark of AI-generated document forgeries)

[DocTwin](https://github.com/UCSB-AI/DocTwin) (UCSB and Amazon, 2026; data on [Hugging Face](https://huggingface.co/datasets/rippleripple/DocTwin)) pairs every forged page with its genuine "twin" that differs only by the edit. Forgeries are made with two image-editing models (FLUX.2 klein and Qwen-Image-Edit) on receipts (CORD, SROIE, WildReceipt), business documents (DocILE, Ghega) and multilingual forms (XFUND).

| How FinGuard uses it | Detail |
| --- | --- |
| Training | DocTwin's train split for **CORD and WildReceipt** only (receipts; 5.7 GB). XFUND forms (7.8 GB) and DocILE were not used |
| Forgery scopes | **F2** (one field spliced) and **F3** (2 to 4 consistent fields spliced) plus their genuine twins. **F1** (whole page regenerated) is excluded from training, because its mask is the entire page |
| Masks | Edited-line **rectangles** from `tampered_bboxes`, not pixel-tight outlines, so DocTwin pixel scores are not directly comparable with FinGuard-IN's |
| Validation | Pages from DocTwin's own val split |
| Test | **400 random rows of DocTwin-Bench** (its official test split, all five corpora): each row is a forgery and its genuine twin. Ghega, SROIE and XFUND were never seen in training |
| Licence | DocTwin code is Apache 2.0; its pages remain under each source corpus's terms |

## 4. Training

### 4.1 Shared settings (v1 run shown)

| Setting | Value |
| --- | --- |
| Hardware | Kaggle, 1x NVIDIA Tesla T4 (16 GB). Single GPU: with transformers 5.x, `nn.DataParallel` replicas mix up SegFormer's hidden states |
| Software | PyTorch 2.11 (CUDA 13), Transformers 5.20 |
| Precision | Mixed precision (fp16 autocast + GradScaler) |
| Optimiser | AdamW, weight decay 0.01; learning rate 1e-4 (encoder), 1e-3 (decoder head) |
| Schedule | 200-iteration linear warm-up, then cosine decay to 5% over a 75-minute wall-clock budget |
| Batch | 8 crops of 512x512 |
| Sampling | Tamper-aware cropping: 70% of crops centred near tampered pixels (they average only 0.5% of a page) |
| Online augmentation | JPEG re-compression q60 to 95 (p = 0.5), down-and-up rescale 0.75 to 0.95 (p = 0.15), brightness/contrast jitter (p = 0.2) |
| Loss | 10 x focal loss (α = 0.75, γ = 2) + soft Dice (Dice only on crops that contain tampering) |
| Validation | Every 400 iterations, full-page sliding-window prediction on 60 validation pages; pixel F1 at threshold 0.5 |
| Run | 8,215 iterations in 75 minutes (about 17.4 crops/s), about 65,700 crops in total |
| Best checkpoint | Iteration 7,200 (65.7 min), validation pixel F1 0.469 |

**Validation curve (from `checkpoints/log.csv`):**

| Iteration | Minutes | Training loss | Validation F1 | Validation AUC |
| --- | --- | --- | --- | --- |
| 400 | 3.8 | 0.636 | 0.172 | 0.667 |
| 2,000 | 18.8 | 0.430 | 0.386 | 0.694 |
| 4,400 | 40.6 | 0.257 | 0.448 | 0.733 |
| 6,000 | 55.0 | 0.229 | 0.455 | 0.740 |
| 7,200 | 65.7 | 0.217 | **0.469** | 0.721 |
| 8,215 | 75.0 | 0.202 | 0.443 | 0.741 |

### 4.2 v2: FinGuard-IN + DocTwin

Same architecture, loss, optimiser and augmentation as v1, trained from ImageNet weights again with these differences:

| Setting | v2 |
| --- | --- |
| Data | FinGuard-IN train (598 pages) repeated to make about half the samples, plus DocTwin CORD + WildReceipt train (F2, F3 and genuine twins) |
| Budget | 90 minutes: 9,698 iterations on one Tesla T4 |
| Validation | Every 400 iterations on 60 FinGuard-IN and 40 DocTwin validation pages; best checkpoint by the **mean** of the two F1 scores |
| Best checkpoint | Iteration 9,600 (88.6 min): validation F1 0.455 (FinGuard-IN) and 0.899 (DocTwin) at threshold 0.5 |
| Calibrated threshold | **0.96**, maximising the mean validation F1: 0.723 (FinGuard-IN, 95 pages) and 0.912 (DocTwin, 120 pages) |

**v2 validation curve (threshold 0.5, from `checkpoints/log.csv`):**

| Iteration | Minutes | Loss | FinGuard-IN F1 | DocTwin F1 | DocTwin AUC |
| --- | --- | --- | --- | --- | --- |
| 400 | 3.1 | 0.693 | 0.275 | 0.477 | 0.935 |
| 2,400 | 21.9 | 0.389 | 0.285 | 0.745 | 0.982 |
| 4,400 | 40.5 | 0.294 | 0.386 | 0.866 | 0.994 |
| 6,400 | 59.0 | 0.268 | 0.410 | 0.913 | 0.997 |
| 9,600 | 88.6 | 0.213 | **0.455** | **0.899** | 0.997 |

## 5. Results

### 5.1 v1 vs v2 on the FinGuard-IN test set

107 documents in a template style never seen in training (84 tampered, 23 genuine), each in 5 conditions; pixel-only scores, each model at its own calibrated threshold.

| Test condition | v1 pixel F1 | v2 pixel F1 | v1 image AUC | v2 image AUC |
| --- | --- | --- | --- | --- |
| Light JPEG (q88 to 96) | **0.734** | 0.670 | 0.873 | **0.894** |
| JPEG q75 | **0.742** | 0.666 | 0.856 | **0.898** |
| Double JPEG q60 | **0.645** | 0.561 | 0.816 | 0.818 |
| WhatsApp resize + JPEG | **0.678** | 0.631 | **0.867** | 0.843 |
| Simulated scan | **0.644** | 0.635 | 0.851 | **0.876** |

- **v1 localizes better on FinGuard-IN** (F1 higher by 0.01 to 0.08): it specialised on these templates and tamper methods.
- **v2 separates tampered from genuine pages better** in 3 conditions (AUC +0.02 to +0.04), about the same after double JPEG, and worse after WhatsApp (−0.02).
- **v2 misses more edited pixels:** its recall is lower in every condition (0.50 to 0.59 vs 0.60 to 0.71 for v1).
- **v2 also works on documents and forgery methods it never saw** (5.2), which v1 was never tested on. That is why v2 is the default.

### 5.2 v2 on DocTwin-Bench (independent public test set)

400 random rows of DocTwin's official test split, threshold 0.96. Pixel scores on F2/F3 forgeries (edited-line rectangles); AUC compares each forgery with its genuine twin.

| Group | Pixel F1 | Precision | Recall | IoU | Image AUC | Images |
| --- | --- | --- | --- | --- | --- | --- |
| **All (F2 + F3)** | **0.733** | 0.810 | 0.669 | 0.578 | **0.951** | 640 |
| CORD (seen corpus) | 0.722 | 0.999 | 0.566 | 0.565 | 0.989 | 62 |
| WildReceipt (seen corpus) | 0.732 | 0.985 | 0.583 | 0.578 | 0.992 | 146 |
| SROIE (unseen corpus) | 0.778 | 0.817 | 0.742 | 0.637 | 0.983 | 150 |
| Ghega (unseen corpus) | 0.776 | 0.849 | 0.714 | 0.633 | 0.866 | 150 |
| XFUND forms (unseen corpus) | 0.635 | 0.646 | 0.625 | 0.465 | 0.899 | 132 |
| FLUX.2 klein forgeries | 0.710 | 0.753 | 0.672 | 0.551 | 0.939 | 346 |
| Qwen-Image-Edit forgeries | 0.758 | 0.879 | 0.666 | 0.610 | 0.965 | 294 |
| F2: one field | 0.765 | 0.795 | 0.736 | 0.619 | 0.931 | 408 |
| F3: 2 to 4 fields | 0.710 | 0.822 | 0.625 | 0.551 | 0.984 | 232 |
| F1: whole page regenerated (not trained on) | - | - | - | - | 0.638 | 160 |

- **Generalises across corpora:** SROIE and Ghega, never seen in training, score F1 0.78, higher than the two training corpora (0.72 to 0.73, where precision is near 0.99 but recall is lower). XFUND forms are the hardest (0.64).
- **Whole-page regeneration is the gap:** with no single edited region, F1 forgeries are barely separated from their twins (AUC 0.64).

### 5.3 v1 details

#### v1 pixel model (calibrated threshold 0.95)

| Test condition | Pixel F1 | Precision | Recall | IoU | Image AUC |
| --- | --- | --- | --- | --- | --- |
| Light JPEG (q88 to 96) | **0.734** | 0.821 | 0.664 | 0.580 | 0.873 |
| JPEG q75 | **0.742** | 0.801 | 0.691 | 0.590 | 0.856 |
| Double JPEG q60 | **0.645** | 0.592 | 0.709 | 0.476 | 0.816 |
| WhatsApp resize + JPEG | **0.678** | 0.772 | 0.604 | 0.512 | 0.867 |
| Simulated scan | **0.644** | 0.688 | 0.605 | 0.475 | 0.851 |

#### Effect of threshold calibration (v1)

| Test condition | F1 at 0.5 | F1 at 0.95 (calibrated) |
| --- | --- | --- |
| Light JPEG | 0.550 | 0.734 |
| JPEG q75 | 0.552 | 0.742 |
| Double JPEG q60 | 0.493 | 0.645 |
| WhatsApp | 0.508 | 0.678 |
| Simulated scan | 0.521 | 0.644 |

At 0.5 the model found 83 to 87% of edited pixels, but only 34 to 41% of what it marked was edited. Calibrating on validation traded some recall for much higher precision and raised F1 by 0.12 to 0.19 in every condition. The best value sat at the top of the searched range (0.95), so a finer search above 0.95 may help a little more.

#### By edit type (v1, pixel F1, calibrated)

| Test condition | Inconsistent (single field) | Consistent (several fields) | Identity (digit, name, date) |
| --- | --- | --- | --- |
| Light JPEG | 0.707 | 0.778 | 0.255 |
| JPEG q75 | 0.665 | 0.801 | 0.235 |
| Double JPEG q60 | 0.459 | 0.805 | 0.128 |
| WhatsApp | 0.706 | 0.723 | 0.166 |
| Simulated scan | 0.584 | 0.727 | 0.131 |

Multi-field edits are localised with 95 to 98% precision. Single-digit and identity edits (one copied digit, a changed name or date) are the hardest.

### 5.4 Financial rules (both models)

- **Document level:** the rules flag **48 of 84 tampered** test documents and **0 of 23 genuine** ones, in every condition (no false alarms).
- **What they catch:** every edit that breaks arithmetic, a date or the GSTIN check digit.
- **What they can't catch:** consistent edits and most name or account changes pass the rules by design, so those depend on the pixel model.

**Pixel + rules fusion:** the rule boost does **not** improve pixel F1. With v1 it changes F1 by −0.006 to −0.015; with v2 by −0.006 to +0.001, because a broken rule implicates several fields (e.g. gross *and* net pay) and boosting the innocent one adds false pixels. In FinGuard, the rules' value is:
- a separate, verifiable signal that catches 48 of 84 tampered documents with zero false alarms
- the **reason** shown for each flag
- "inconsistent" warnings when pixels show nothing

Improving the fusion (for example, boosting only the single most suspicious field, or learning the fusion) is future work.

**OCR check** (8 test pages, light and scan versions): 83% of fields were read exactly, and rule outcomes from OCR matched the ground-truth rule outcomes on 14 of 16 pages.

## 6. How to run

```bash
conda create -n finguard python=3.11 -y && conda activate finguard
# PyTorch with CUDA: copy the install command from https://pytorch.org/get-started/locally/
pip install -r requirements.txt

python generate_data.py --out data/finguard_in --n_genuine 200 --n_tampered 600   # ~2 min
# Train on Kaggle with kaggle_train.ipynb (GPU T4, Internet on), or locally:
python train.py --data data/finguard_in --minutes 75 --out checkpoints            # add --backbone nvidia/mit-b0 --batch 4 on a 6 GB GPU
python calibrate.py --data data/finguard_in --ckpt checkpoints/best.pt            # threshold from validation
python evaluate.py --ckpt checkpoints/best.pt --ocr gt                            # or --ocr easyocr
python app.py                                                                     # demo at http://127.0.0.1:7860
```

**v2 with DocTwin (Kaggle):** upload `finguard_in` and the code as two Kaggle datasets, import `kaggle_doctwin.ipynb`, enable GPU and Internet, and run it. It downloads the DocTwin train split for CORD and WildReceipt, trains for 90 minutes, calibrates on both validation sets and evaluates on FinGuard-IN and DocTwin-Bench:

```bash
python train.py --data data/finguard_in --doctwin_repo /tmp/DocTwin --minutes 90 --out checkpoints
python calibrate.py --data data/finguard_in --ckpt checkpoints/best.pt --doctwin_repo /tmp/DocTwin
python evaluate_doctwin.py --ckpt checkpoints/best.pt --max 400                   # DocTwin-Bench from Hugging Face
```

`demo_docs/` holds 15 test documents named by what was edited (e.g. `01_salary_net_pay_inflated.jpg`, `09_invoice_buyer_gstin_digit_changed.jpg`, `15_genuine_salary_slip.jpg`), including WhatsApp and scan versions.

## 7. Project structure

```
generate_data.py      synthetic dataset with tampering masks and metadata
train.py              SegFormer + SRM training with a wall-clock budget
calibrate.py          pick the pixel threshold on the validation split
evaluate.py           pixel-only vs pixel + rules, per test condition and edit type
evaluate_doctwin.py   pixel and image-level scores on DocTwin-Bench
app.py                Gradio demo
kaggle_train.ipynb    v1: train + evaluate on Kaggle (FinGuard-IN)
kaggle_doctwin.ipynb  v2: download DocTwin, train, calibrate, evaluate on Kaggle
checkpoints/          v2 model (best.pt, git-ignored), threshold, training log; v1_finguard_only/
results/              v1_finguard_only/ and v2_finguard_doctwin/ result tables
finguard/
  model.py            FinGuardNet (SegFormer + SRM), sliding-window inference
  data.py             datasets (FinGuard-IN, optional DocTamper LMDB), tamper-aware crops, augmentation
  doctwin.py          DocTwin manifests, line-rectangle masks, training and validation pages
  rules.py            OCR with deskew, field extraction, financial rules
  fusion.py           pixel-gated late fusion, regions and explanations
  pipeline.py         end-to-end analysis and drawing for the demo
  metrics.py          pixel precision/recall/F1/IoU, image-level AUC
  textutils.py        Indian number format, amount in words, GSTIN/PAN/IFSC
```

## 8. Limitations and future work

- **FinGuard-IN is synthetic:** 2 document types and 8 template styles. DocTwin adds real receipt pages with AI-generated edits, but there are still no real Indian salary slips or invoices.
- **DocTwin masks are line rectangles,** so its pixel scores measure line-level localization; only 400 of its test rows were scored, and whole-page regeneration (F1) is not handled (AUC 0.64).
- **v2 trades some FinGuard-IN localization for generality** (F1 0.56 to 0.67 vs 0.65 to 0.74 for v1).
- **Layout-specific extraction:** the OCR field extraction is tuned to these layouts; a layout model (LayoutLMv3 or Donut) would generalise better.
- **Simulated scans:** print-scan is simulated, not physically printed and scanned.
- **Single-digit and identity edits** remain hard for the pixel model (F1 0.13 to 0.26).
- **The rule-boost fusion** lowers pixel F1 slightly; the rules are best used as a separate signal and for explanations.
- **Future work:** add DocTwin's XFUND and DocILE splits, pretraining on DocTamper, learned (cross-attention) fusion, bank statements, a real print-scan test set, and comparison with DTD and TruFor (DocTwin ships baseline runners for both).
