# FinGuard-IN test results (107 documents, OCR: gt, threshold 0.96)

| Test condition | Pixel-only F1 | Pixel + rules F1 | Pixel-only IoU | Pixel + rules IoU | Image AUC (pixel / fused) |
| --- | --- | --- | --- | --- | --- |
| Light JPEG (q88-96) | 0.670 | 0.667 | 0.504 | 0.500 | 0.894 / 0.896 |
| JPEG q75 | 0.666 | 0.662 | 0.499 | 0.494 | 0.898 / 0.899 |
| Double JPEG q60 | 0.561 | 0.555 | 0.390 | 0.384 | 0.818 / 0.820 |
| WhatsApp resize + JPEG | 0.631 | 0.631 | 0.461 | 0.461 | 0.843 / 0.846 |
| Simulated scan (rotate, blur, noise) | 0.635 | 0.636 | 0.465 | 0.466 | 0.876 / 0.883 |

Pixel F1 by edit type (pixel-only -> pixel + rules):

| Test condition | Inconsistent edits | Consistent edits | Identity edits |
| --- | --- | --- | --- |
| Light JPEG (q88-96) | 0.694 -> 0.676 | 0.703 -> 0.703 | 0.197 -> 0.199 |
| JPEG q75 | 0.685 -> 0.662 | 0.702 -> 0.702 | 0.185 -> 0.186 |
| Double JPEG q60 | 0.439 -> 0.420 | 0.703 -> 0.703 | 0.092 -> 0.092 |
| WhatsApp resize + JPEG | 0.776 -> 0.773 | 0.625 -> 0.625 | 0.275 -> 0.275 |
| Simulated scan (rotate, blur, noise) | 0.658 -> 0.661 | 0.664 -> 0.664 | 0.191 -> 0.192 |
