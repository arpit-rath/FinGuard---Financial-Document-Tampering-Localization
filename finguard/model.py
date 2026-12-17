"""FinGuard pixel model: SegFormer encoder-decoder fed RGB + SRM noise residuals.

The SRM high-pass filters expose noise inconsistencies left by retyping, pasting and
re-compression. They are fixed (not learned) and concatenated with the normalised RGB
image, so the first patch-embedding layer of SegFormer takes 6 channels instead of 3.
Pretrained RGB weights are kept; the 3 new input channels start near zero.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_SRM = np.array([
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
], dtype=np.float32) / np.array([4, 12, 2], dtype=np.float32).reshape(3, 1, 1)


class SRM(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("k", torch.from_numpy(_SRM).unsqueeze(1))  # (3,1,5,5)

    def forward(self, rgb01):
        gray = (0.299 * rgb01[:, 0:1] + 0.587 * rgb01[:, 1:2] + 0.114 * rgb01[:, 2:3]) * 255.0
        r = F.conv2d(gray, self.k, padding=2)
        return torch.clamp(r, -3.0, 3.0) / 3.0


class FinGuardNet(nn.Module):
    def __init__(self, backbone: str = "nvidia/mit-b2", pretrained: bool = True, use_srm: bool = True,
                 config_dict: dict | None = None):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        self.backbone_name = backbone
        self.use_srm = use_srm
        if config_dict is not None:  # rebuilding from a checkpoint: no download needed
            cfg = SegformerConfig.from_dict({**config_dict, "num_channels": 3})
            self.seg = SegformerForSemanticSegmentation(cfg)
        elif pretrained:
            self.seg = SegformerForSemanticSegmentation.from_pretrained(
                backbone, num_labels=1, ignore_mismatched_sizes=True)
        else:
            try:
                cfg = SegformerConfig.from_pretrained(backbone)
            except Exception:  # offline: fall back to the default (MiT-b0 sized) config
                cfg = SegformerConfig()
            cfg.num_labels = 1
            self.seg = SegformerForSemanticSegmentation(cfg)
        self.srm = SRM()
        if use_srm:
            # first conv that takes the 3-channel image = the stage-1 patch embedding
            # (found by search so it works across transformers 4.x and 5.x layouts)
            name, old = next((n, m) for n, m in self.seg.named_modules()
                             if isinstance(m, nn.Conv2d) and m.in_channels == 3)
            new = nn.Conv2d(6, old.out_channels, old.kernel_size, old.stride, old.padding)
            with torch.no_grad():
                new.weight[:, :3] = old.weight
                nn.init.normal_(new.weight[:, 3:], std=1e-3)
                new.bias.copy_(old.bias)
            parent = self.seg.get_submodule(name.rsplit(".", 1)[0]) if "." in name else self.seg
            setattr(parent, name.rsplit(".", 1)[-1], new)
            self.seg.config.num_channels = 6

    def forward(self, rgb01):
        """rgb01: (B,3,H,W) float in [0,1]. Returns logits (B,1,H,W)."""
        x = (rgb01 - IMAGENET_MEAN.to(rgb01.device)) / IMAGENET_STD.to(rgb01.device)
        if self.use_srm:
            x = torch.cat([x, self.srm(rgb01)], 1)
        logits = self.seg(pixel_values=x).logits
        return F.interpolate(logits, size=rgb01.shape[-2:], mode="bilinear", align_corners=False)


def save_checkpoint(path, model, extra=None):
    m = model.module if isinstance(model, nn.DataParallel) else model
    torch.save({"state_dict": m.state_dict(), "backbone": m.backbone_name,
                "use_srm": m.use_srm, "config": m.seg.config.to_dict(), **(extra or {})}, path)


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FinGuardNet(ck["backbone"], pretrained=False, use_srm=ck.get("use_srm", True),
                    config_dict=ck.get("config"))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


@torch.no_grad()
def predict_full(model, img_rgb_uint8: np.ndarray, tile=512, stride=384, batch=8, device="cuda"):
    """Sliding-window prediction over a whole page. Returns a float32 prob map (H,W)."""
    h, w = img_rgb_uint8.shape[:2]
    ph = max(tile, math.ceil((h - tile) / stride) * stride + tile) if h > tile else tile
    pw = max(tile, math.ceil((w - tile) / stride) * stride + tile) if w > tile else tile
    pad = np.full((ph, pw, 3), 255, np.uint8)
    pad[:h, :w] = img_rgb_uint8
    x = torch.from_numpy(pad).permute(2, 0, 1).float().div(255.0)
    prob = torch.zeros(ph, pw)
    cnt = torch.zeros(ph, pw)
    coords = [(y, xx) for y in range(0, ph - tile + 1, stride) for xx in range(0, pw - tile + 1, stride)]
    use_amp = str(device).startswith("cuda")
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        tiles = torch.stack([x[:, y:y + tile, xx:xx + tile] for y, xx in cs]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            p = torch.sigmoid(model(tiles).float()).cpu()
        for (y, xx), pi in zip(cs, p):
            prob[y:y + tile, xx:xx + tile] += pi[0]
            cnt[y:y + tile, xx:xx + tile] += 1
    return (prob / cnt.clamp(min=1))[:h, :w].numpy()
