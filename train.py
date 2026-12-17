"""Train the FinGuard pixel model (SegFormer + SRM) with a wall-clock time budget.

Kaggle (GPU T4 x2):
  !pip install -q transformers lmdb
  !python train.py --data /kaggle/input/finguard-in/finguard_in --minutes 90 --out /kaggle/working/ckpt
  # optional, if DocTamper is attached:
  #   --doctamper /kaggle/input/<doctamper>/DocTamperV1-TrainingSet --doctamper_max 20000

Laptop fallback (6 GB GPU):
  python train.py --data data/finguard_in --backbone nvidia/mit-b0 --batch 4 --minutes 45
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from finguard.data import DocTamperLMDB, FolderDataset, inspect_lmdb, read_mask, read_rgb
from finguard.metrics import PixelMeter
from finguard.model import FinGuardNet, predict_full, save_checkpoint


def loss_fn(logits, target, alpha=0.75, gamma=2.0):
    """Focal BCE + soft Dice. alpha weights the rare tampered class."""
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    at = alpha * target + (1 - alpha) * (1 - target)
    focal = (at * (1 - pt) ** gamma * bce).mean()
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    # Dice only on crops that contain tampering; empty crops are handled by focal
    has = (target.sum((1, 2, 3)) > 0).float()
    dice = (dice * has).sum() / has.sum().clamp(min=1)
    return 10 * focal + dice


def finguard_val_pages(root, ids):
    def loader(did):
        return lambda: (read_rgb(Path(root) / "images" / f"{did}.jpg"), read_mask(Path(root) / "masks" / f"{did}.png"))
    return [loader(d) for d in ids]


@torch.no_grad()
def validate(model, val_sets, device):
    """val_sets: {name: [callable -> (img, mask)]}. Returns per-set results and the mean F1."""
    m = model.module if isinstance(model, nn.DataParallel) else model
    m.eval()
    out = {}
    for name, pages in val_sets.items():
        meter = PixelMeter(0.5)
        for load in pages:
            img, gt = load()
            meter.update(predict_full(m, img, device=device), gt)
        out[name] = meter.result()
    m.train()
    out["mean_f1"] = float(np.mean([r["f1"] for k, r in out.items() if k != "mean_f1"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=False)
    ap.add_argument("--doctamper", default=None, help="path to a DocTamper LMDB folder (optional)")
    ap.add_argument("--doctamper_max", type=int, default=20000)
    ap.add_argument("--doctwin_repo", default=None, help="clone of github.com/UCSB-AI/DocTwin with train data unpacked")
    ap.add_argument("--doctwin_share", type=float, default=0.5, help="share of training samples from DocTwin")
    ap.add_argument("--doctwin_val", type=int, default=40, help="DocTwin val pages per validation")
    ap.add_argument("--backbone", default="nvidia/mit-b2")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--no_srm", action="store_true", help="ablation: RGB only")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--minutes", type=float, default=90, help="wall-clock training budget")
    ap.add_argument("--max_iters", type=int, default=0, help="stop after N iters (0 = time budget only)")
    ap.add_argument("--val_every", type=int, default=400)
    ap.add_argument("--val_max", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--multi_gpu", action="store_true", help="DataParallel (only with transformers 4.x)")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inspect_lmdb", default=None)
    args = ap.parse_args()

    if args.inspect_lmdb:
        inspect_lmdb(args.inspect_lmdb)
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- data
    fg = FolderDataset(args.data, "train", args.crop, train=True)
    sets = [fg]
    if args.doctamper:
        dt = DocTamperLMDB(args.doctamper, args.crop, max_items=args.doctamper_max)
        # keep FinGuard-IN at roughly 40% of samples
        rep = max(1, round(0.67 * len(dt) / max(1, len(fg))))
        sets = [FolderDataset(args.data, "train", args.crop, train=True, repeat=rep), dt]
        print(f"DocTamper items: {len(dt)}, FinGuard-IN repeated x{rep}")
    if args.doctwin_repo:
        from finguard.doctwin import DocTwinDataset, load_items
        items, droot, man, st = load_items(args.doctwin_repo, "train")
        print(f"DocTwin train ({man}): {json.dumps(st)}")
        dtw = DocTwinDataset(items, droot, args.crop, train=True)
        n_fg = len(sets[0]) if not args.doctamper else sum(len(s_) for s_ in sets)
        # balance: DocTwin gets about doctwin_share of the samples
        want_fg = len(dtw) * (1 - args.doctwin_share) / max(args.doctwin_share, 1e-6)
        rep = max(1, round(want_fg / max(1, len(sets[0]))))
        sets[0] = FolderDataset(args.data, "train", args.crop, train=True, repeat=rep)
        sets.append(dtw)
        print(f"DocTwin train images: {len(dtw)}, FinGuard-IN repeated x{rep} ({len(sets[0])})")
    train_ds = ConcatDataset(sets)
    dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_ids = (Path(args.data) / "splits" / "val.txt").read_text().split()
    val_sets = {"finguard": finguard_val_pages(args.data, val_ids[:args.val_max])}
    if args.doctwin_repo:
        from finguard.doctwin import val_pages
        val_sets["doctwin"] = val_pages(args.doctwin_repo, args.doctwin_val)
    print(f"train samples/epoch: {len(train_ds)}, val pages: " + ", ".join(f"{k} {len(v)}" for k, v in val_sets.items()))

    # ---- model
    model = FinGuardNet(args.backbone, pretrained=not args.no_pretrained, use_srm=not args.no_srm)
    start_iter, best = 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        start_iter, best = ck.get("iter", 0), ck.get("best_f1", -1.0)
        print(f"resumed from {args.resume} at iter {start_iter}, best F1 {best:.4f}")
    model = model.to(device)
    # One GPU by default: transformers 5.x collects SegFormer hidden states in a way that is not
    # thread-safe, so nn.DataParallel replicas mix up each other's feature maps.
    if args.multi_gpu and torch.cuda.device_count() > 1:
        print(f"using {torch.cuda.device_count()} GPUs (DataParallel)")
        model = nn.DataParallel(model)
    head = [p for n, p in model.named_parameters() if "decode_head" in n]
    body = [p for n, p in model.named_parameters() if "decode_head" not in n]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}],
                            weight_decay=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    log_path = out / "log.csv"
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if start_iter == 0:
        log.writerow(["iter", "minutes", "loss", "val_mean_f1", "finguard_f1", "finguard_auc",
                      "doctwin_f1", "doctwin_auc"])

    budget = args.minutes * 60
    t0 = time.time()
    it = start_iter
    running = 0.0
    model.train()
    done = False
    while not done:
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # lr: 200-iter warmup, then cosine over the time budget
            prog = min(1.0, (time.time() - t0) / budget)
            warm = min(1.0, (it - start_iter + 1) / 200)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running = 0.98 * running + 0.02 * loss.item() if it > start_iter else loss.item()
            it += 1
            elapsed = time.time() - t0
            if it % 50 == 0:
                rate = (it - start_iter) * args.batch / elapsed
                print(f"iter {it}  loss {running:.4f}  {rate:.1f} img/s  {elapsed / 60:.1f} min")
            stop = elapsed > budget or (args.max_iters and it - start_iter >= args.max_iters)
            if it % args.val_every == 0 or stop:
                r = validate(model, val_sets, device)
                fg_, dt_ = r["finguard"], r.get("doctwin")
                print(f"  val: mean F1 {r['mean_f1']:.4f} | FinGuard-IN F1 {fg_['f1']:.4f} AUC {fg_['image_auc']:.3f}"
                      + (f" | DocTwin F1 {dt_['f1']:.4f} AUC {dt_['image_auc']:.3f}" if dt_ else ""))
                log.writerow([it, round(elapsed / 60, 2), round(running, 5), round(r["mean_f1"], 5),
                              round(fg_["f1"], 5), round(fg_["image_auc"], 4),
                              round(dt_["f1"], 5) if dt_ else "", round(dt_["image_auc"], 4) if dt_ else ""])
                logf.flush()
                extra = {"iter": it, "best_f1": max(best, r["mean_f1"]), "val": r, "args": vars(args)}
                save_checkpoint(out / "last.pt", model, extra)
                if r["mean_f1"] > best:
                    best = r["mean_f1"]
                    save_checkpoint(out / "best.pt", model, extra)
                    print(f"  saved best.pt (F1 {best:.4f})")
            if stop:
                done = True
                break
    logf.close()
    (out / "summary.json").write_text(json.dumps({"best_val_f1": best, "iters": it,
                                                  "minutes": (time.time() - t0) / 60}, indent=1))
    print(f"done: {it} iters, best val F1 {best:.4f}. Weights: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
