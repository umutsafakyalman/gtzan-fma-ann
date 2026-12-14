"""Birden fazla eğitilmiş modelin olasılıklarını ortalayarak (ensemble) değerlendirir.

Kullanım:
    python ensemble.py --dataset gtzan --runs gtzan gtzan_mixup_s42 gtzan_mixup_s1
    python ensemble.py --dataset fma_small --runs fma_4sinif fma_4sinif_s1 --split val

Her model kendi normalizasyon istatistikleriyle çalışır; sınıf listeleri aynı olmalıdır.
Önce her modelin tek başına doğruluğu, sonra ensemble doğruluğu yazdırılır.
"""
import argparse
import os

import numpy as np
import torch

import config
from common import (Normalizer, get_device, load_checkpoint, load_meta, load_split,
                    predict_proba, select_classes, track_level)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="outputs/ altındaki klasör adları")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--features", default=None)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count())
    device = get_device()
    feat_dir = args.features or str(config.FEATURE_DIR / args.dataset)
    meta = load_meta(feat_dir)
    X_all, y_all, t_all = load_split(feat_dir, args.split, meta, in_memory=False)

    probs, classes = [], None
    for run in args.runs:
        path = os.path.join(config.OUTPUT_DIR, run, f"{args.checkpoint}_model.pt")
        model, ckpt = load_checkpoint(path, device)
        if classes is None:
            classes = ckpt["classes"]
            X, y, t = (select_classes(X_all, y_all, t_all, meta["classes"], classes)
                       if classes != meta["classes"] else (X_all, y_all, t_all))
        elif ckpt["classes"] != classes:
            raise SystemExit(f"{run}: sınıf listesi farklı, ensemble yapılamaz")
        p = predict_proba(model, X, Normalizer(ckpt["mean"], ckpt["std"]), device=device)
        probs.append(p)
        tp, tt, _ = track_level(p, y, t)
        print(f"{run:28s} segment {np.mean(p.argmax(1) == y):.4f} | "
              f"parça {np.mean(tp.argmax(1) == tt):.4f}  (epoch {ckpt['epoch']})")

    p = np.mean(probs, axis=0)
    tp, tt, _ = track_level(p, y, t)
    print("-" * 70)
    print(f"{'ENSEMBLE (' + str(len(probs)) + ' model)':28s} segment {np.mean(p.argmax(1) == y):.4f} | "
          f"parça {np.mean(tp.argmax(1) == tt):.4f}   [{args.dataset} / {args.split}]")


if __name__ == "__main__":
    main()
