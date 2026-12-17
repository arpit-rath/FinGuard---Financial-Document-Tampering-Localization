# FinGuard-IN test results (107 documents, OCR: gt, threshold 0.95)

| Test condition | Pixel-only F1 | Pixel + rules F1 | Pixel-only IoU | Pixel + rules IoU | Image AUC (pixel / fused) |
| --- | --- | --- | --- | --- | --- |
| Light JPEG (q88-96) | 0.734 | 0.728 | 0.580 | 0.572 | 0.873 / 0.874 |
| JPEG q75 | 0.742 | 0.733 | 0.590 | 0.579 | 0.856 / 0.862 |
| Double JPEG q60 | 0.645 | 0.630 | 0.476 | 0.459 | 0.816 / 0.821 |
| WhatsApp resize + JPEG | 0.678 | 0.663 | 0.512 | 0.496 | 0.867 / 0.870 |
| Simulated scan (rotate, blur, noise) | 0.644 | 0.638 | 0.475 | 0.469 | 0.851 / 0.856 |

Pixel F1 by edit type (pixel-only -> pixel + rules):

| Test condition | Inconsistent edits | Consistent edits | Identity edits |
| --- | --- | --- | --- |
| Light JPEG (q88-96) | 0.707 -> 0.672 | 0.778 -> 0.778 | 0.255 -> 0.257 |
| JPEG q75 | 0.665 -> 0.622 | 0.801 -> 0.801 | 0.235 -> 0.238 |
| Double JPEG q60 | 0.459 -> 0.412 | 0.805 -> 0.805 | 0.128 -> 0.130 |
| WhatsApp resize + JPEG | 0.706 -> 0.626 | 0.723 -> 0.723 | 0.166 -> 0.168 |
| Simulated scan (rotate, blur, noise) | 0.584 -> 0.558 | 0.727 -> 0.727 | 0.131 -> 0.132 |
