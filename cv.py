"""GTZAN için parça bazında 5 katlı çapraz doğrulama (cross-validation, CV).

CV bir model değil, ölçüm yöntemidir: aynı GenreCNN her kat için sıfırdan eğitilir ve her parça
tam olarak bir kez, modelin hiç görmediği test katında değerlendirilir.

Her katta: %70 eğitim / %10 doğrulama (en iyi epoch seçimi) / %20 test. Aynı parçanın segmentleri
tek bölmede kalır, normalizasyon istatistikleri yalnızca o katın eğitim verisinden hesaplanır.
Tüm varyantlar aynı katları, seed'i, epoch ve sabır değerlerini kullanır; tek fark mixup'tır.

Kullanım:
    python cv.py                 # mixup'sız + mixup'lı, sonra rapor (yarım kalırsa devam eder)
    python cv.py --report-only
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split

import config
from common import (Normalizer, get_device, load_checkpoint, load_meta, load_split,
                    predict_proba, track_level)

SPLITS = ("train", "val", "test")
VARIANTS = {"baseline": 0.0, "mixup": 0.2}  # varyant adı -> mixup alfa


def load_all(feat_dir):
    meta = load_meta(feat_dir)
    parts = [load_split(feat_dir, s, meta) for s in SPLITS]
    X, y, track = (np.concatenate([p[i] for p in parts]) for i in range(3))
    return meta, X, y, track


def make_folds(y, track, k):
    tracks, first = np.unique(track, return_index=True)
    labels = y[first]
    folds = []
    skf = StratifiedKFold(k, shuffle=True, random_state=config.SEED)
    for rest, test in skf.split(tracks, labels):
        # doğrulama = tüm verinin %10'u
        tr, va = train_test_split(rest, test_size=0.1 * k / (k - 1), stratify=labels[rest],
                                  random_state=config.SEED)
        folds.append({"train": tracks[tr], "val": tracks[va], "test": tracks[test]})
    return tracks, folds


def check_folds(tracks, folds):
    for f in folds:
        a, b, c = (set(f[s].tolist()) for s in SPLITS)
        assert not (a & b or a & c or b & c), "parça sızıntısı var"
        assert a | b | c == set(tracks.tolist()), "eksik parça var"
    tested = np.concatenate([f["test"] for f in folds])
    assert len(tested) == len(set(tested.tolist())) == len(tracks), "her parça bir kez test edilmeli"


def write_fold(path, meta, X, y, track, fold):
    """Kat verisini train.py'nin okuduğu öznitelik klasörü biçiminde yazar."""
    if os.path.exists(os.path.join(path, "meta.json")):
        return
    os.makedirs(path, exist_ok=True)
    counts, out = {}, dict(meta)
    for s in SPLITS:
        sel = np.nonzero(np.isin(track, fold[s]))[0]
        Xs = X[sel]
        counts[s] = len(sel)
        np.save(os.path.join(path, f"{s}_X.npy"), Xs)
        np.save(os.path.join(path, f"{s}_y.npy"), y[sel])
        np.save(os.path.join(path, f"{s}_track.npy"), track[sel])
        if s == "train":
            s1 = s2 = 0.0
            for i in range(0, len(Xs), 2048):
                c = Xs[i:i + 2048].astype(np.float64)
                s1 = s1 + c.sum(axis=(0, 2))
                s2 = s2 + (c ** 2).sum(axis=(0, 2))
            n = len(Xs) * config.N_FRAMES
            mean = s1 / n
            out["mean"] = mean.tolist()
            out["std"] = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-8)).tolist()
    out["counts"] = counts
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)


def train_fold(feat, out, mixup, args):
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "train.py", "--dataset", "gtzan", "--features", feat, "--out", out,
           "--mixup", str(mixup), "--epochs", str(args.epochs), "--patience", str(args.patience),
           "--seed", str(config.SEED)]
    if os.path.exists(os.path.join(out, "last_model.pt")):
        cmd.append("--resume")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(os.path.join(out, "train_log.txt"), "a", encoding="utf-8") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True,
                       cwd=config.ROOT)


def predict_fold(feat, out):
    device = get_device()
    meta = load_meta(feat)
    X, y, t = load_split(feat, "test", meta)
    model, ck = load_checkpoint(os.path.join(out, "best_model.pt"), device)
    p = predict_proba(model, X, Normalizer(ck["mean"], ck["std"]), device=device)
    np.savez(os.path.join(out, "test_proba.npz"), proba=p, y=y, track=t, epoch=ck["epoch"],
             val_acc=ck["val_acc"])


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def report(args, classes, root):
    lines, correct = [], {}
    for v in args.variants:
        files = [os.path.join(root, v, f"fold{i}", "test_proba.npz") for i in range(args.folds)]
        done = sum(map(os.path.exists, files))
        if done < args.folds:
            lines.append(f"{v}: katlar tamamlanmadı ({done}/{args.folds})\n")
            continue
        seg, trk, T, P, ids = [], [], [], [], []
        for f in files:
            d = np.load(f)
            tp, tt, ti = track_level(d["proba"], d["y"], d["track"])
            seg.append((d["proba"].argmax(1) == d["y"]).mean())
            trk.append((tp.argmax(1) == tt).mean())
            T.append(tt)
            P.append(tp.argmax(1))
            ids.append(ti)
        T, P, ids = map(np.concatenate, (T, P, ids))
        ok = (T == P)[np.argsort(ids)]
        correct[v] = ok
        lo, hi = wilson(ok.sum(), len(ok))
        lines.append(
            f"=== {v} (mixup={VARIANTS[v]}) ===\n"
            f"segment: {np.mean(seg):.4f} ± {np.std(seg, ddof=1):.4f}  katlar {np.round(seg, 3).tolist()}\n"
            f"parça  : {np.mean(trk):.4f} ± {np.std(trk, ddof=1):.4f}  katlar {np.round(trk, 3).tolist()}\n"
            f"parça (tüm katlar): {ok.sum()}/{len(ok)} = {ok.mean():.4f}  %95 GA [{lo:.3f}, {hi:.3f}]\n\n"
            + classification_report(T, P, target_names=classes, digits=3, zero_division=0))
    if len(correct) == 2:
        (na, a), (nb, b) = correct.items()
        only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        lines.append(f"=== {na} - {nb} (aynı parçalarda, kesin McNemar) ===\n"
                     f"yalnız {na} doğru: {only_a} | yalnız {nb} doğru: {only_b} | p = {p:.4f}\n")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(root, "cv_report.txt"), "w", encoding="utf-8") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--name", default="gtzan", help="sonuç klasörü: outputs/cv/<name>")
    ap.add_argument("--check-only", action="store_true", help="katları kontrol et, eğitme")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    root = str(config.OUTPUT_DIR / "cv" / args.name)
    meta, X, y, track = load_all(str(config.FEATURE_DIR / "gtzan"))
    if not args.report_only:
        tracks, folds = make_folds(y, track, args.folds)
        check_folds(tracks, folds)
        print("Katlar sızıntısız. Parça sayıları (train/val/test):",
              [tuple(len(f[s]) for s in SPLITS) for f in folds], flush=True)
        if args.check_only:
            return
        feats = [str(config.FEATURE_DIR / "gtzan_cv" / f"k{args.folds}_fold{i}")
                 for i in range(args.folds)]
        for feat, fold in zip(feats, folds):
            write_fold(feat, meta, X, y, track, fold)
        del X
        for v in args.variants:
            for i, feat in enumerate(feats):
                out = os.path.join(root, v, f"fold{i}")
                if os.path.exists(os.path.join(out, "test_proba.npz")):
                    continue
                print(f"-> {v} / kat {i}", flush=True)
                train_fold(feat, out, VARIANTS[v], args)
                predict_fold(feat, out)
    os.makedirs(root, exist_ok=True)
    report(args, meta["classes"], root)


if __name__ == "__main__":
    main()
