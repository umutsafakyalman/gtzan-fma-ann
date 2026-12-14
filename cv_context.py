"""Uzun girdi denemeleri: cv.py'nin GTZAN katlarında (aynı bölme, seed, 80 epoch, sabır 15).

Varyantlar (hepsi 3 sn'lik mixup'sız baseline ile kıyaslanır):
    rc3        3 sn, rastgele kesit (kontrol: yalnız rastgele kesitin etkisi)
    ctx6       6 sn, aynı CNN        (süre etkisi)
    ctx6_gru   6 sn + GRU            (zaman katmanı etkisi)
    ctx15_gru  15 sn + GRU           (yalnızca 6 sn'lilerden biri baseline'dan geri kalmazsa)

Önceden belirlenen karar kuralı: doğrulama parça doğruluğu ortalaması baseline'dan en az 1,0 puan
yüksek VE en az 3/5 katta yüksekse "başarılı". Seçim yalnızca doğrulamayla yapılır; test raporlanır.
Adaylar: ctx6, ctx6_gru, ctx15_gru (rc3 yalnız kontrol).
"""
import json
import os
import subprocess
import sys

import numpy as np
from scipy.stats import binomtest

import config
from common import Normalizer, get_device, load_checkpoint, load_meta, load_split, predict_proba, track_level

VARIANTS = {"rc3": (1, "none"), "ctx6": (2, "none"), "ctx6_gru": (2, "gru"), "ctx15_gru": (5, "gru")}
CANDIDATES = ("ctx6", "ctx6_gru", "ctx15_gru")
K, ROOT = 5, config.OUTPUT_DIR / "cv" / "gtzan"


def feat(i):
    return str(config.FEATURE_DIR / "gtzan_cv" / f"k5_fold{i}")


def baseline_val():
    """Baseline modellerinin doğrulama olasılıkları (yoksa hesaplar)."""
    dev = get_device()
    for i in range(K):
        d = ROOT / "baseline" / f"fold{i}"
        if (d / "val_proba.npz").exists():
            continue
        X, y, t = load_split(feat(i), "val", load_meta(feat(i)))
        model, ck = load_checkpoint(str(d / "best_model.pt"), dev)
        p = predict_proba(model, X, Normalizer(ck["mean"], ck["std"]), device=dev)
        np.savez(str(d / "val_proba.npz"), proba=p, y=y, track=t, epoch=ck["epoch"])


def run(v):
    k, temporal = VARIANTS[v]
    for i in range(K):
        out = ROOT / v / f"fold{i}"
        if (out / "test_proba.npz").exists():
            continue
        os.makedirs(out, exist_ok=True)
        print(f"-> {v} / kat {i}", flush=True)
        cmd = [sys.executable, "train_context.py", "--dataset", "gtzan", "--features", feat(i), "--out", str(out),
               "--context", str(k), "--temporal", temporal, "--epochs", "80", "--patience", "15", "--test",
               "--resume"]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        with open(out / "train_log.txt", "a", encoding="utf-8") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True, cwd=config.ROOT)


def accs(v, split):
    """Kat bazında (pencere, parça) doğruluğu ve parça bazında doğru/yanlış (id sıralı)."""
    win, trk, ok, ids = [], [], [], []
    for i in range(K):
        d = np.load(ROOT / v / f"fold{i}" / f"{split}_proba.npz")
        tp, ty, ti = track_level(d["proba"], d["y"], d["track"])
        win.append((d["proba"].argmax(1) == d["y"]).mean())
        c = tp.argmax(1) == ty
        trk.append(c.mean()); ok.append(c); ids.append(ti)
    ids = np.concatenate(ids); o = np.argsort(ids, kind="stable")
    return np.array(win), np.array(trk), np.concatenate(ok)[o]


def complete(v):
    return all((ROOT / v / f"fold{i}" / "test_proba.npz").exists() for i in range(K))


def report():
    L = []
    P = L.append
    done = [v for v in VARIANTS if complete(v)]
    _, bv, _ = accs("baseline", "val")
    bw, bt, bok = accs("baseline", "test")
    f = lambda a: f"{a.mean():.4f} ± {a.std(ddof=1):.4f}"
    P("=== Doğrulama (karar için) ===")
    P(f"baseline   parça {f(bv)}  katlar {bv.round(3).tolist()}")
    passed = {}
    for v in done:
        w, t, _ = accs(v, "val")
        d = t - bv
        passed[v] = bool(d.mean() >= 0.01 and (d > 0).sum() >= 3)
        P(f"{v:10s} parça {f(t)}  fark {d.mean() * 100:+.2f} puan, katlar {(d * 100).round(1).tolist()}, "
          f"kural {'GEÇTİ' if passed[v] else 'geçmedi'}{'' if v in CANDIDATES else ' (kontrol, aday değil)'}")
    P("\n=== Test (yalnızca rapor; 5 kat) ===")
    P(f"baseline   segment {f(bw)}  parça {f(bt)}")
    for v in done:
        w, t, ok = accs(v, "test")
        a, b = int((bok & ~ok).sum()), int((~bok & ok).sum())
        p = binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
        P(f"{v:10s} pencere {f(w)}  parça {f(t)}  katlar {t.round(3).tolist()}  "
          f"(yalnız baseline doğru {a}, yalnız {v} doğru {b}, McNemar p={p:.3f})")
    cand = {v: accs(v, "val")[1].mean() for v in done if v in CANDIDATES and passed[v]}
    best = max(cand, key=cand.get) if cand else None
    P(f"\nKARAR: {'başarılı -> ' + best if best else 'başarısız -> eski ayarlar (3 sn, GRU yok)'}")
    dec = {"success": best is not None, "variant": best,
           "context": VARIANTS[best][0] if best else 1, "temporal": VARIANTS[best][1] if best else "none"}
    with open(ROOT / "context_decision.json", "w", encoding="utf-8") as fh:
        json.dump(dec, fh)
    with open(ROOT / "context_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("\n".join(L), flush=True)


def main():
    baseline_val()
    _, bv, _ = accs("baseline", "val")
    for v in ("ctx6_gru", "ctx6", "rc3"):
        run(v)
    best6 = max(accs(v, "val")[1].mean() for v in ("ctx6", "ctx6_gru"))
    if best6 >= bv.mean():
        run("ctx15_gru")
    report()


if __name__ == "__main__":
    main()
