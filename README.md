# FinGuard: Financial Document Tampering Localization

FinGuard finds **where** a salary slip or GST invoice was edited (amounts, dates, names, account numbers, GSTINs), even after JPEG compression, WhatsApp forwarding or scanning, and explains **why** each region is suspicious. Instead of only classifying a document as fake, it outputs a pixel mask of the edited regions, a risk level, and a plain-language reason for each flag.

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

## 3. Dataset: FinGuard-IN (synthetic)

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

## 4. Training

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

## 5. Results

**Test set:** 107 documents in a template style never seen in training (84 tampered, 23 genuine), each in 5 conditions. Pixel threshold **0.95**, chosen on the validation split with `calibrate.py` (validation F1 0.692 at 0.95 vs 0.452 at 0.5). "Pixel + rules" uses the rule engine with ground-truth field boxes (oracle OCR); `--ocr easyocr` runs the full OCR pipeline.

### 5.1 Pixel model (calibrated threshold 0.95)

| Test condition | Pixel F1 | Precision | Recall | IoU | Image AUC |
| --- | --- | --- | --- | --- | --- |
| Light JPEG (q88 to 96) | **0.734** | 0.821 | 0.664 | 0.580 | 0.873 |
| JPEG q75 | **0.742** | 0.801 | 0.691 | 0.590 | 0.856 |
| Double JPEG q60 | **0.645** | 0.592 | 0.709 | 0.476 | 0.816 |
| WhatsApp resize + JPEG | **0.678** | 0.772 | 0.604 | 0.512 | 0.867 |
| Simulated scan | **0.644** | 0.688 | 0.605 | 0.475 | 0.851 |

### 5.2 Effect of threshold calibration

| Test condition | F1 at 0.5 | F1 at 0.95 (calibrated) |
| --- | --- | --- |
| Light JPEG | 0.550 | 0.734 |
| JPEG q75 | 0.552 | 0.742 |
| Double JPEG q60 | 0.493 | 0.645 |
| WhatsApp | 0.508 | 0.678 |
| Simulated scan | 0.521 | 0.644 |

At 0.5 the model found 83 to 87% of edited pixels, but only 34 to 41% of what it marked was edited. Calibrating on validation traded some recall for much higher precision and raised F1 by 0.12 to 0.19 in every condition. The best value sat at the top of the searched range (0.95), so a finer search above 0.95 may help a little more.

### 5.3 By edit type (pixel F1, calibrated)

| Test condition | Inconsistent (single field) | Consistent (several fields) | Identity (digit, name, date) |
| --- | --- | --- | --- |
| Light JPEG | 0.707 | 0.778 | 0.255 |
| JPEG q75 | 0.665 | 0.801 | 0.235 |
| Double JPEG q60 | 0.459 | 0.805 | 0.128 |
| WhatsApp | 0.706 | 0.723 | 0.166 |
| Simulated scan | 0.584 | 0.727 | 0.131 |

Multi-field edits are localised with 95 to 98% precision. Single-digit and identity edits (one copied digit, a changed name or date) are the hardest.

### 5.4 Financial rules

- **Document level:** the rules flag **48 of 84 tampered** test documents and **0 of 23 genuine** ones, in every condition (no false alarms).
- **What they catch:** every edit that breaks arithmetic, a date or the GSTIN check digit.
- **What they can't catch:** consistent edits and most name or account changes pass the rules by design, so those depend on the pixel model.

**Pixel + rules fusion:** the rule boost does **not** improve pixel F1. It changes F1 by −0.006 to −0.015, because a broken rule implicates several fields (e.g. gross *and* net pay) and boosting the innocent one adds false pixels. In FinGuard, the rules' value is:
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

`demo_docs/` holds 15 test documents named by what was edited (e.g. `01_salary_net_pay_inflated.jpg`, `09_invoice_buyer_gstin_digit_changed.jpg`, `15_genuine_salary_slip.jpg`), including WhatsApp and scan versions.

## 7. Project structure

```
generate_data.py      synthetic dataset with tampering masks and metadata
train.py              SegFormer + SRM training with a wall-clock budget
calibrate.py          pick the pixel threshold on the validation split
evaluate.py           pixel-only vs pixel + rules, per test condition and edit type
app.py                Gradio demo
kaggle_train.ipynb    train + evaluate on Kaggle
finguard/
  model.py            FinGuardNet (SegFormer + SRM), sliding-window inference
  data.py             datasets (FinGuard-IN, optional DocTamper LMDB), tamper-aware crops, augmentation
  rules.py            OCR with deskew, field extraction, financial rules
  fusion.py           pixel-gated late fusion, regions and explanations
  pipeline.py         end-to-end analysis and drawing for the demo
  metrics.py          pixel precision/recall/F1/IoU, image-level AUC
  textutils.py        Indian number format, amount in words, GSTIN/PAN/IFSC
```

## 8. Limitations and future work

- **Synthetic data only:** 2 document types and 8 template styles. Real documents need fine-tuning.
- **Layout-specific extraction:** the OCR field extraction is tuned to these layouts; a layout model (LayoutLMv3 or Donut) would generalise better.
- **Simulated scans:** print-scan is simulated, not physically printed and scanned.
- **Single-digit and identity edits** remain hard for the pixel model (F1 0.13 to 0.26).
- **The rule-boost fusion** lowers pixel F1 slightly; the rules are best used as a separate signal and for explanations.
- **Future work:** pretraining on DocTamper, learned (cross-attention) fusion, bank statements and receipts, a real print-scan test set, and comparison with DTD and TruFor.
