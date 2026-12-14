"""FMA 8 tür son ölçüm: kazanan tarifin 3 seed'i (a1, s1, s2) ortalanır.

Kural (testten önce kondu):
  * Asıl sonuç = 3 modelin olasılık ortalaması, parça bazında.
  * Parça birleştirme (lojistik regresyon) yalnızca doğrulamada 5 katlı CV ile düz ortalamayı
    en az 1,0 puan geçerse kullanılır; aksi halde düz ortalama.
  * Tek tek modeller ve eski model sadece kıyas için raporlanır, aralarından seçim yapılmaz.

    python final_v2.py          # yalnız doğrulama, kararı outputs/fma8_v2_final/val.json'a yazar
    python final_v2.py --test   # kararı okur, testi BİR KEZ ölçer (ikinci kez çalışmaz)
"""
import argparse
import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from common import get_device, load_checkpoint, load_meta, track_level
from train_v2 import GpuSplit, predict

OUT = config.OUTPUT_DIR / "fma8_v2_final"
OLD = "fma_8sinif"


def probs(run, ds, dev):
    model, ck = load_checkpoint(str(config.OUTPUT_DIR / run / "best_model.pt"), dev)
    mean, std = (torch.tensor(ck[k], device=dev).float().view(1, 1, -1, 1) for k in ("mean", "std"))
    return predict(model, ds, mean, std)


def track_feats(p, track):
    """Parça başına log-olasılıkların ortalaması ve standart sapması (track_level ile aynı sıra)."""
    lp = np.log(np.clip(p, 1e-6, 1.0))
    ids = np.unique(track)
    return np.stack([np.r_[lp[track == i].mean(0), lp[track == i].std(0)] for i in ids])


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))


def acc(p, y, track):
    tp, ty, _ = track_level(p, y, track)
    return float((p.argmax(1) == y).mean()), float((tp.argmax(1) == ty).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dec = json.load(open(config.OUTPUT_DIR / "fma8_v2_decision.json", encoding="utf-8"))
    runs = [f"fma8_v2_{r}" for r in dec["ensemble"]]
    fd = str(config.FEATURE_DIR / "fma_small")
    meta, dev = load_meta(fd), get_device()
    names = meta["classes"]
    va = GpuSplit(fd, "val", meta, dev)
    pv = {r: probs(r, va, dev) for r in [OLD, *runs]}
    ens_v = np.mean([pv[r] for r in runs], 0)
    for r in pv:
        print(f"val  {r:14s} seg {acc(pv[r], va.y_np, va.track)[0]:.4f} parça {acc(pv[r], va.y_np, va.track)[1]:.4f}")
    print(f"val  {'ENSEMBLE':14s} seg {acc(ens_v, va.y_np, va.track)[0]:.4f} parça {acc(ens_v, va.y_np, va.track)[1]:.4f}")

    tp, ty, _ = track_level(ens_v, va.y_np, va.track)
    F = track_feats(ens_v, va.track)
    assert (np.array([va.y_np[va.track == i][0] for i in np.unique(va.track)]) == ty).all()
    avg_hit = tp.argmax(1) == ty
    cvs = []
    for s in range(5):  # 5 farklı katlama, tek katlamanın şansını azaltır
        pr = cross_val_predict(clf(), F, ty, cv=StratifiedKFold(5, shuffle=True, random_state=s))
        cvs.append((pr == ty).mean())
    gain = float(np.mean(cvs) - avg_hit.mean())
    use_lr = gain >= 0.01
    print(f"parça birleştirme: ortalama {avg_hit.mean():.4f} | LR CV {np.mean(cvs):.4f} "
          f"({min(cvs):.4f}-{max(cvs):.4f}) | fark {gain:+.4f} -> {'LR' if use_lr else 'düz ortalama'}")
    json.dump({"runs": runs, "use_lr": bool(use_lr), "lr_gain_cv": gain,
               "val": {r: acc(pv[r], va.y_np, va.track) for r in pv}, "val_ens": acc(ens_v, va.y_np, va.track)},
              open(OUT / "val.json", "w", encoding="utf-8"), indent=1)
    if not args.test:
        return

    if (OUT / "test.json").exists():
        sys.exit("Test zaten ölçüldü (outputs/fma8_v2_final/test.json). Tekrar ölçülmez.")
    te = GpuSplit(fd, "test", meta, dev)
    pt = {r: probs(r, te, dev) for r in [OLD, *runs]}
    ens = np.mean([pt[r] for r in runs], 0)
    tpe, tye, _ = track_level(ens, te.y_np, te.track)
    if use_lr:
        c = clf().fit(F, ty)
        pred = c.predict(track_feats(ens, te.track))
    else:
        pred = tpe.argmax(1)
    told = track_level(pt[OLD], te.y_np, te.track)[0].argmax(1)
    res = {"primary": "LR" if use_lr else "ortalama", "singles": {r: acc(pt[r], te.y_np, te.track) for r in pt},
           "ens_seg": float((ens.argmax(1) == te.y_np).mean()), "ens_track_avg": float((tpe.argmax(1) == tye).mean()),
           "track": float((pred == tye).mean()), "macro_f1": float(f1_score(tye, pred, average="macro"))}
    hit, hold = pred == tye, told == tye
    rng = np.random.default_rng(0)
    bi = rng.integers(0, len(hit), (10000, len(hit)))
    res["ci95"] = np.percentile(hit[bi].mean(1), [2.5, 97.5]).tolist()
    res["diff_old"] = float(hit.mean() - hold.mean())
    res["diff_ci95"] = np.percentile(hit[bi].mean(1) - hold[bi].mean(1), [2.5, 97.5]).tolist()
    from scipy.stats import binomtest
    b, d = int((hit & ~hold).sum()), int((~hit & hold).sum())
    res["mcnemar"] = {"yeni_dogru": b, "eski_dogru": d, "p": float(binomtest(min(b, d), b + d).pvalue) if b + d else 1.0}
    top = np.argsort(-tpe, 1)
    res["top2"], res["top3"] = (float((top[:, :k] == tye[:, None]).any(1).mean()) for k in (2, 3))
    res["recall"] = {n: [float((told[tye == i] == i).mean()), float((pred[tye == i] == i).mean())]
                     for i, n in enumerate(names)}
    json.dump(res, open(OUT / "test.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    np.savez(OUT / "test_proba.npz", ens=ens, y=te.y_np, track=te.track, pred=pred)
    with open(OUT / "test_report.txt", "w", encoding="utf-8") as f:
        f.write(json.dumps(res, indent=1, ensure_ascii=False) + "\n\n" +
                classification_report(tye, pred, target_names=names, digits=3) + "\n" +
                str(confusion_matrix(tye, pred)) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print(confusion_matrix(tye, pred))


if __name__ == "__main__":
    main()
