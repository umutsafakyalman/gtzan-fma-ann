"""Uzun girdi (bağlam) ile eğitim: ardışık segmentler uç uca eklenip K x 3 sn'lik girdi yapılır.

Eğitimde her epoch parça başına (10 / K) rastgele kesit alınır (kesit segment sınırından bağımsızdır).
Böylece epoch başına toplam süre ve adım sayısı 3 sn'lik eğitimle hemen hemen aynı kalır.
Doğrulama/testte 1 segment (3 sn) kaydırmalı pencereler kullanılır, pencere olasılıkları ortalanır.

Kullanım:
    python train_context.py --dataset gtzan --context 2 --temporal gru --out outputs/deneme
    python train_context.py --dataset fma_small --context 2 --run fma_8sinif_ctx2 --test
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

import config
from common import (Normalizer, get_device, load_meta, load_split, set_seed, spec_augment,
                    track_level)
from model import GenreCNN, count_parameters
from train import plot_history

SEG_T = config.N_FRAMES


class TrackIndex:
    """Segmentleri parça bazında gruplar (parçanın segmentleri dizide ardışık ve zaman sıralı)."""

    def __init__(self, X, y, track):
        self.X, self.y = X, y
        cut = np.flatnonzero(np.diff(track)) + 1
        self.start = np.r_[0, cut]
        self.n = np.diff(np.r_[self.start, len(track)])
        self.ids = track[self.start]
        assert len(np.unique(self.ids)) == len(self.ids), "parça segmentleri ardışık değil"
        self.labels = y[self.start]

    def crop(self, i, k, offset):
        """i. parçadan offset'ten (kare) başlayan k*130 karelik kesit: (128, k*130)."""
        a, w = self.start[i], k * SEG_T
        s0, s1 = offset // SEG_T, -(-(offset + w) // SEG_T)
        idx = a + np.arange(s0, s1) % self.n[i]          # kısa parçada başa sarar
        seg = self.X[idx[0]:idx[-1] + 1] if idx[-1] - idx[0] == len(idx) - 1 else self.X[idx]
        full = seg.transpose(1, 0, 2).reshape(seg.shape[1], -1)
        return full[:, offset - s0 * SEG_T: offset - s0 * SEG_T + w]

    def windows(self, k):
        """Değerlendirme pencereleri: (parça sırası, kare ofseti), 1 segment kaydırmalı."""
        out = []
        for i, n in enumerate(self.n):
            for s in range(max(1, n - k + 1)):
                out.append((i, s * SEG_T))
        return out

    def random_windows(self, k):
        out = []
        for i, n in enumerate(self.n):
            hi = max(0, (n - k) * SEG_T)
            for _ in range(max(1, round(n / k))):
                out.append((i, np.random.randint(0, hi + 1)))
        return out


def batches(ti, wins, k, bs):
    for j in range(0, len(wins), bs):
        part = wins[j:j + bs]
        x = np.stack([ti.crop(i, k, o) for i, o in part])
        yield x, np.array([ti.labels[i] for i, _ in part]), np.array([ti.ids[i] for i, _ in part])


@torch.no_grad()
def predict(model, ti, k, normalizer, device, bs=64):
    model.eval()
    P, Y, T = [], [], []
    for x, y, t in batches(ti, ti.windows(k), k, max(1, bs // k)):
        P.append(torch.softmax(model(normalizer(x).to(device)), 1).cpu().numpy())
        Y.append(y); T.append(t)
    return np.concatenate(P), np.concatenate(Y), np.concatenate(T)


def scores(p, y, t):
    tp, ty, _ = track_level(p, y, t)
    nll = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-8)).mean())
    return nll, float((p.argmax(1) == y).mean()), float((tp.argmax(1) == ty).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--features", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--context", type=int, default=2, help="girdi = context x 3 sn")
    ap.add_argument("--temporal", default="none", choices=["none", "gru"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64, help="3 sn eşdeğeri; gerçek = bu / context")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--test", action="store_true", help="eğitim bitince test bölmesini değerlendir")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    k = args.context
    feat = args.features or str(config.FEATURE_DIR / args.dataset)
    out = args.out or str(config.OUTPUT_DIR / (args.run or args.dataset))
    os.makedirs(out, exist_ok=True)
    meta = load_meta(feat)
    classes = meta["classes"]
    tr = TrackIndex(*load_split(feat, "train", meta))
    va = TrackIndex(*load_split(feat, "val", meta))
    nz = Normalizer(meta["mean"], meta["std"])
    bs = max(1, args.batch_size // k)

    model = GenreCNN(len(classes), args.width, temporal=args.temporal).to(device)
    print(f"Sınıflar ({len(classes)}): {classes}")
    print(f"girdi {3 * k} sn | temporal {args.temporal} | batch {bs} | cihaz: {device} | "
          f"eğitim parça {len(tr.ids)} / val {len(va.ids)} | parametre {count_parameters(model):,}", flush=True)

    counts = np.bincount(tr.y, minlength=len(classes)).astype(np.float64)
    w = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    best, bad, hist, ep0 = -1.0, 0, [], 1
    best_p, last_p = os.path.join(out, "best_model.pt"), os.path.join(out, "last_model.pt")

    def ckpt(epoch, acc):
        return {"model": model.state_dict(), "classes": classes, "width": args.width,
                "temporal": args.temporal, "context": k, "mean": meta["mean"], "std": meta["std"],
                "epoch": epoch, "val_acc": acc, "dataset": args.dataset, "seed": args.seed, "mixup": 0.0}

    if args.resume and os.path.exists(last_p):
        st = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"]); sched.load_state_dict(st["scheduler"])
        best, bad, hist, ep0 = st["best"], st["bad"], st["history"], st["epoch"] + 1
        torch.set_rng_state(st["torch_rng"].cpu()); np.random.set_state(st["numpy_rng"])
        print(f"Devam: epoch {ep0}", flush=True)

    for epoch in range(ep0, args.epochs + 1):
        if bad >= args.patience:
            break
        model.train()
        t0, tot, cor, n = time.time(), 0.0, 0, 0
        wins = tr.random_windows(k)
        wins = [wins[j] for j in np.random.permutation(len(wins))]
        for x, y, _ in batches(tr, wins, k, bs):
            if len(y) < 2:
                continue
            xb = spec_augment(nz(x), n_time_masks=2 * k).to(device)  # maske sayısı süreyle orantılı
            yb = torch.from_numpy(y).to(device)
            logits = model(xb)
            loss = crit(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); cor += (logits.argmax(1) == yb).sum().item(); n += len(y)
        vl, va_acc, vt = scores(*predict(model, va, k, nz, device))
        sched.step(va_acc)
        hist.append({"epoch": epoch, "train_loss": tot / n, "train_acc": cor / n, "val_loss": vl,
                     "val_acc": va_acc, "val_track_acc": vt, "lr": opt.param_groups[0]["lr"],
                     "sec": time.time() - t0})
        print(f"Epoch {epoch:3d} | train {tot / n:.4f} acc {cor / n:.3f} | val {vl:.4f} acc {va_acc:.3f} "
              f"(parça {vt:.3f}) | lr {opt.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f}s", flush=True)
        if not np.isfinite(tot):
            raise SystemExit("Kayıp sonlu değil, durduruldu.")
        if va_acc > best:
            best, bad = va_acc, 0
            torch.save(ckpt(epoch, va_acc), best_p)
        else:
            bad += 1
        st = ckpt(epoch, va_acc)
        st.update({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "best": best, "bad": bad,
                   "history": hist, "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state()})
        torch.save(st, last_p + ".tmp"); os.replace(last_p + ".tmp", last_p)
        with open(os.path.join(out, "history.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(hist[0])); wr.writeheader(); wr.writerows(hist)
        plot_history(hist, os.path.join(out, "training_curves.png"))
    print(f"Eğitim bitti. En iyi val {best:.3f}", flush=True)

    # En iyi epoch: doğrulama (karar için) ve test (yalnızca rapor için) olasılıkları
    ck = torch.load(best_p, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    for name, ti in [("val", va)] + ([("test", TrackIndex(*load_split(feat, "test", meta)))] if args.test else []):
        p, y, t = predict(model, ti, k, nz, device)
        np.savez(os.path.join(out, f"{name}_proba.npz"), proba=p, y=y, track=t, epoch=ck["epoch"])
        print(name, "NLL %.4f pencere %.4f parça %.4f" % scores(p, y, t), flush=True)


if __name__ == "__main__":
    main()
