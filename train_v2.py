"""FMA 8 tür için yeni eğitim tarifi: ısınma + cosine lr, weight decay 1e-2 (yalnız ağırlıklarda), EMA.

Veri GPU'da tutulur; SpecAugment/mixup/rastgele kesit GPU'da yapılır. Test bölmesine bu betik
DOKUNMAZ: epoch ve tarif seçimi yalnızca doğrulamayla yapılır.

    python train_v2.py --run fma8_v2a
    python train_v2.py --run fma8_v2b --random-crop --mixup 0.2
    python train_v2.py --run fma8_v2c --random-crop --mixup 0.2 --arch res --width 48
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

import config
from common import get_device, load_meta, load_split, set_seed, track_level
from model import build_model, count_parameters
from train import plot_history

T = config.N_FRAMES


class GpuSplit:
    """Bölmenin tamamı GPU'da (kare, mel) float16; bir parçanın segmentleri ardışık ve zaman sıralı."""

    def __init__(self, feat, split, meta, device):
        X, y, t = load_split(feat, split, meta, in_memory=False)
        n = len(X)
        self.frames = torch.empty((n * T, X.shape[1]), dtype=torch.float16, device=device)
        for a in range(0, n, 2048):
            b = torch.from_numpy(np.array(X[a:a + 2048], dtype=np.float16)).to(device)  # (b, mel, T)
            self.frames[a * T:(a + len(b)) * T] = b.transpose(1, 2).reshape(-1, X.shape[1])
        self.y_np, self.track, self.n = y, t, n
        self.y = torch.from_numpy(y).to(device)
        cut = np.r_[0, np.flatnonzero(np.diff(t)) + 1]
        cnt = np.diff(np.r_[cut, n])
        assert len(np.unique(t)) == len(cut), "parça segmentleri ardışık değil"
        self.first, self.count = np.repeat(cut, cnt), np.repeat(cnt, cnt)  # segment -> parçası
        self.offs = torch.arange(T, device=device)

    def crop(self, start):
        """start: (B,) global kare başlangıcı -> (B, 1, mel, T) float32"""
        x = self.frames[start[:, None] + self.offs[None]]
        return x.transpose(1, 2).unsqueeze(1).float()

    def segments(self, idx):
        return self.crop(torch.as_tensor(np.asarray(idx), device=self.frames.device) * T)


def spec_augment_gpu(x, n=2, max_f=15, max_t=20):
    """common.spec_augment ile aynı, GPU'da."""
    B, _, H, W = x.shape
    d = x.device
    fi = torch.arange(H, device=d).view(1, 1, H, 1)
    ti = torch.arange(W, device=d).view(1, 1, 1, W)
    for _ in range(n):
        f = torch.randint(0, max_f + 1, (B, 1, 1, 1), device=d)
        f0 = (torch.rand(B, 1, 1, 1, device=d) * (H - f)).long()
        x = x.masked_fill((fi >= f0) & (fi < f0 + f), 0.0)
    for _ in range(n):
        t = torch.randint(0, max_t + 1, (B, 1, 1, 1), device=d)
        t0 = (torch.rand(B, 1, 1, 1, device=d) * (W - t)).long()
        x = x.masked_fill((ti >= t0) & (ti < t0 + t), 0.0)
    return x


@torch.no_grad()
def predict(model, ds, mean, std, bs=256):
    model.eval()
    out = []
    for a in range(0, ds.n, bs):
        x = ds.segments(np.arange(a, min(ds.n, a + bs)))
        out.append(torch.softmax(model((x - mean) / std), 1).cpu().numpy())
    return np.concatenate(out)


def metrics(p, y, track):
    tp, ty, _ = track_level(p, y, track)
    nll = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-8)).mean())
    return nll, float((p.argmax(1) == y).mean()), float((tp.argmax(1) == ty).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fma_small")
    ap.add_argument("--features", default=None)
    ap.add_argument("--run", required=True)
    ap.add_argument("--arch", default="cnn", choices=["cnn", "res"])
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--random-crop", action="store_true")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--max-steps", type=int, default=0, help="deneme: epoch başına en fazla adım")
    ap.add_argument("--patience", type=int, default=0, help="erken durdurma sabrı (0: kapalı); lr planı değişmez")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = get_device()
    feat = args.features or str(config.FEATURE_DIR / args.dataset)
    out = str(config.OUTPUT_DIR / args.run)
    os.makedirs(out, exist_ok=True)
    meta = load_meta(feat)
    classes = meta["classes"]
    tr, va = GpuSplit(feat, "train", meta, dev), GpuSplit(feat, "val", meta, dev)
    mean = torch.tensor(meta["mean"], dtype=torch.float32, device=dev).view(1, 1, -1, 1)
    std = torch.tensor(meta["std"], dtype=torch.float32, device=dev).view(1, 1, -1, 1)

    model = build_model(args.arch, len(classes), args.width).to(dev)
    ema = build_model(args.arch, len(classes), args.width).to(dev)
    ema.load_state_dict(model.state_dict())
    print(f"{args}\nparametre {count_parameters(model):,} | cihaz {dev}", flush=True)

    cnt = np.bincount(tr.y_np, minlength=len(classes)).astype(np.float64)
    cw = torch.tensor(cnt.sum() / (len(classes) * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)
    opt = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": args.weight_decay},
         {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}], lr=args.lr)
    steps = math.ceil(tr.n / args.batch_size)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    warm, total = steps, steps * args.epochs  # 1 epoch ısınma

    def lr_factor(s):
        f = s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
        return max(f, 1e-3)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    best_p, last_p = os.path.join(out, "best_model.pt"), os.path.join(out, "last_model.pt")
    best, hist, ep0 = -1.0, [], 1

    def ckpt(epoch, score):
        return {"model": ema.state_dict(), "classes": classes, "width": args.width, "arch": args.arch,
                "temporal": "none", "mean": meta["mean"], "std": meta["std"], "epoch": epoch,
                "val_acc": score, "dataset": args.dataset, "seed": args.seed, "mixup": args.mixup}

    if args.resume and os.path.exists(last_p):
        st = torch.load(last_p, map_location=dev, weights_only=False)
        model.load_state_dict(st["raw"]); ema.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"]); sched.load_state_dict(st["scheduler"])
        best, hist, ep0 = st["best"], st["history"], st["epoch"] + 1
        np.random.set_state(st["numpy_rng"]); torch.set_rng_state(st["torch_rng"].cpu())
        print(f"Devam: epoch {ep0}", flush=True)

    for epoch in range(ep0, args.epochs + 1):
        model.train()
        t0, tot, cor, n = time.time(), 0.0, 0, 0
        order = np.random.permutation(tr.n)
        for s in range(steps):
            b = order[s * args.batch_size:(s + 1) * args.batch_size]
            if len(b) < 2:
                continue
            y = tr.y[torch.from_numpy(b).to(dev)]
            if args.random_crop:  # segment yerine aynı parçada rastgele 3 sn
                hi = (tr.count[b] - 1) * T
                start = tr.first[b] * T + (np.random.rand(len(b)) * (hi + 1)).astype(np.int64)
                x = tr.crop(torch.from_numpy(start).to(dev))
            else:
                x = tr.segments(b)
            x = spec_augment_gpu((x - mean) / std)
            if args.mixup > 0:
                lam = float(np.random.beta(args.mixup, args.mixup))
                lam = max(lam, 1 - lam)
                perm = torch.randperm(len(y), device=dev)
                logits = model(lam * x + (1 - lam) * x[perm])
                loss = lam * crit(logits, y) + (1 - lam) * crit(logits, y[perm])
            else:
                logits = model(x)
                loss = crit(logits, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():  # EMA: parametreler + BN istatistikleri
                msd = model.state_dict()
                for key, v in ema.state_dict().items():
                    if v.dtype.is_floating_point:
                        v.mul_(args.ema).add_(msd[key], alpha=1 - args.ema)
                    else:
                        v.copy_(msd[key])
            tot += loss.item() * len(y); cor += (logits.argmax(1) == y).sum().item(); n += len(y)
        p = predict(ema, va, mean, std)
        vl, seg, trk = metrics(p, va.y_np, va.track)
        score = 0.5 * (seg + trk)  # epoch ve tarif seçimi bununla
        hist.append({"epoch": epoch, "train_loss": tot / n, "train_acc": cor / n, "val_loss": vl, "val_acc": seg,
                     "val_track_acc": trk, "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        print(f"Epoch {epoch:3d} | train {tot / n:.4f} acc {cor / n:.3f} | val {vl:.4f} seg {seg:.4f} "
              f"parça {trk:.4f} | lr {opt.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f}s", flush=True)
        if not np.isfinite(tot):
            raise SystemExit("Kayıp sonlu değil.")
        if score > best:
            best = score
            torch.save(ckpt(epoch, score), best_p)
            np.savez(os.path.join(out, "val_proba.npz"), proba=p, y=va.y_np, track=va.track, epoch=epoch)
        st = ckpt(epoch, score)
        st.update({"raw": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                   "best": best, "history": hist, "numpy_rng": np.random.get_state(),
                   "torch_rng": torch.get_rng_state()})
        torch.save(st, last_p + ".tmp"); os.replace(last_p + ".tmp", last_p)
        with open(os.path.join(out, "history.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(hist[0])); wr.writeheader(); wr.writerows(hist)
        plot_history(hist, os.path.join(out, "training_curves.png"))
        top = max(hist, key=lambda h: h["val_acc"] + h["val_track_acc"])["epoch"]
        if args.patience and epoch - top >= args.patience:
            print(f"Erken durdurma: {args.patience} epoch boyunca iyileşme yok.", flush=True)
            break
    print(f"Eğitim bitti. En iyi doğrulama skoru {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
