"""FMA 8 tür deneme zinciri. Seçim kuralı (önceden kondu): doğrulama skoru = (segment + parça) / 2,
her koşunun en iyi epoch'u. Daha karmaşık seçenek ancak en az +0,5 puan kazandırırsa seçilir.
Test bölmesi hiç kullanılmaz.

    a1  cnn32, lr 1e-3      a2  cnn32, lr 3e-4       (lr seçimi)
    b   + rastgele kesit + mixup 0.2
    c   res32 (artık bağlantılı), seçilen tarifle
    s1, s2  kazananın seed 1 ve 2 tekrarı (ensemble için; sabır 10 ile erken durdurma)

Not: c koşusu kullanıcının isteğiyle epoch 35'te kesildi (en iyi epoch 18, skor 0.6053, gereken 0.6199).
"""
import json
import os
import subprocess
import sys

import numpy as np

import config
from train_v2 import metrics

OUT = config.OUTPUT_DIR
MARGIN = 0.005
CONF = {}


def run(name, lr, seed=42, extra=()):
    CONF[name] = {"lr": lr, "seed": seed, "extra": list(extra)}
    out = OUT / f"fma8_v2_{name}"
    os.makedirs(out, exist_ok=True)
    done = out / "BITTI"
    if not done.exists():
        print(f"-> {name} {CONF[name]}", flush=True)
        cmd = [sys.executable, "train_v2.py", "--run", f"fma8_v2_{name}", "--lr", str(lr), "--seed", str(seed),
               "--resume", *extra]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        with open(out / "train_log.txt", "a", encoding="utf-8") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True, cwd=config.ROOT)
        done.write_text("ok")
    d = np.load(out / "val_proba.npz")
    nll, seg, trk = metrics(d["proba"], d["y"], d["track"])
    CONF[name].update(val_seg=seg, val_trk=trk, score=0.5 * (seg + trk), epoch=int(d["epoch"]))
    print(f"{name}: epoch {int(d['epoch'])} val seg {seg:.4f} parça {trk:.4f} skor {CONF[name]['score']:.4f}", flush=True)
    return CONF[name]["score"]


def better(challenger, incumbent):
    return challenger >= incumbent + MARGIN


def main():
    sa2 = run("a2", 3e-4)
    sa1 = run("a1", 1e-3)
    lr, best, best_s = (1e-3, "a1", sa1) if sa1 > sa2 else (3e-4, "a2", sa2)
    recipe = []
    sb = run("b", lr, extra=["--random-crop", "--mixup", "0.2"])
    if better(sb, best_s):
        best, best_s, recipe = "b", sb, ["--random-crop", "--mixup", "0.2"]
    sc = run("c", lr, extra=["--arch", "res", *recipe])
    final_extra = ["--arch", "res", *recipe] if better(sc, best_s) else recipe
    if better(sc, best_s):
        best, best_s = "c", sc
    print(f"KAZANAN: {best} (skor {best_s:.4f})", flush=True)
    for seed in (1, 2):
        run(f"s{seed}", lr, seed=seed, extra=[*final_extra, "--patience", "10"])
    with open(OUT / "fma8_v2_decision.json", "w", encoding="utf-8") as f:
        json.dump({"winner": best, "runs": CONF, "ensemble": [best, "s1", "s2"]}, f, indent=1)
    print("V2_BITTI", flush=True)


if __name__ == "__main__":
    main()
