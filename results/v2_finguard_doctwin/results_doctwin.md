# DocTwin-Bench results (400 random rows, threshold 0.96)

Pixel scores on F2/F3 forgeries (masks are edited-line rectangles); AUC = forgery vs genuine twin.

| Group | Pixel F1 | Precision | Recall | IoU | Image AUC | Images |
| --- | --- | --- | --- | --- | --- | --- |
| all | 0.733 | 0.810 | 0.669 | 0.578 | 0.951 | 640 |
| corpus / cord | 0.722 | 0.999 | 0.566 | 0.565 | 0.989 | 62 |
| corpus / ghega | 0.776 | 0.849 | 0.714 | 0.633 | 0.866 | 150 |
| corpus / sroie | 0.778 | 0.817 | 0.742 | 0.637 | 0.983 | 150 |
| corpus / wildreceipt | 0.732 | 0.985 | 0.583 | 0.578 | 0.992 | 146 |
| corpus / xfund | 0.635 | 0.646 | 0.625 | 0.465 | 0.899 | 132 |
| generator / flux2-klein | 0.710 | 0.753 | 0.672 | 0.551 | 0.939 | 346 |
| generator / qwen-image-edit | 0.758 | 0.879 | 0.666 | 0.610 | 0.965 | 294 |
| scope / F1 whole page (image level only) | - | - | - | - | 0.638 | 160 |
| scope / F2 | 0.765 | 0.795 | 0.736 | 0.619 | 0.931 | 408 |
| scope / F3 | 0.710 | 0.822 | 0.625 | 0.551 | 0.984 | 232 |
