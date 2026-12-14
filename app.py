"""Web arayüzü: şarkı yükle / mikrofondan kaydet -> müzik türü tahmini.

Kullanım:
    python app.py
Tarayıcıda http://127.0.0.1:7860 adresi açılır.

Örnek olarak gösterilecek kendi ses dosyalarınızı proje içindeki `ornekler/` klasörüne koyabilirsiniz.
"""
import html
import json
import os
import random
import sys
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
import model_inspect as mi
from audio_features import segment_melspecs
from common import Normalizer, get_device, load_checkpoint, predict_proba

torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
DEVICE = get_device()

# outputs/<run>/best_model.pt dosyalarını bul
MODELS = {p.parent.name: p for p in sorted(config.OUTPUT_DIR.glob("*/best_model.pt"))}

# Ana modeller: arayüzde öne çıkanlar ve testte ölçülen sonuçları
MAIN = {
    "gtzan": ("GTZAN · 10 tür", "%85,0 (5 katlı çapraz doğrulama)",
              "blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock"),
    "fma_4sinif": ("FMA · 4 tür", "%80,0 (resmi test, 400 parça)", "Hip-Hop, Rock, Electronic, Folk"),
    "fma_8sinif": ("FMA · 8 tür", "yaklaşık %52–56 (resmi test, 800 parça)",
                   "Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop, Rock"),
}
MAIN_CHOICES = [(v[0], k) for k, v in MAIN.items() if k in MODELS]
OTHER_CHOICES = [k for k in MODELS if k not in MAIN]
DEFAULT = "gtzan" if "gtzan" in MODELS else next(iter(MODELS), None)

# Renkler: sunumla aynı palet
INK, MUTED, BLUE, ORANGE, GREEN = "#151A2E", "#4C5366", "#2456B8", "#D2601A", "#1B8A6B"
PALETTE = ["#2456B8", "#D2601A", "#1B8A6B", "#7A4FB5", "#C49A00", "#D04F7F", "#5FB7C9", "#8A6F4E", "#5C6BC0", "#8A8FA0"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9C3B6", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlecolor": INK, "legend.frameon": False})

_cache = {}


def get_model(name):
    if name not in _cache:
        model, ckpt = load_checkpoint(MODELS[name], DEVICE)
        _cache[name] = (model, ckpt, Normalizer(ckpt["mean"], ckpt["std"]))
    return _cache[name]


def tr_pct(v, d=1):
    return f"%{100 * v:.{d}f}".replace(".", ",")


def nice(c):
    return c[:1].upper() + c[1:]


# ---------------------------------------------------------------- grafikler
def timeline_plot(seg_proba, classes, top=4):
    """Şarkı boyunca her 3 sn'lik segmentte en olası türler (yığılmış alan)."""
    n = len(seg_proba)
    t = np.arange(n) * config.SEGMENT_SECONDS + config.SEGMENT_SECONDS / 2
    order = np.argsort(-seg_proba.mean(0))
    keep = order[:top]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    if n == 1:
        ax.bar([nice(classes[i]) for i in order], seg_proba[0][order],
               color=[PALETTE[i % len(PALETTE)] for i in range(len(order))])
        ax.set_ylabel("olasılık")
    else:
        layers = [seg_proba[:, i] for i in keep] + [seg_proba[:, order[top:]].sum(1)]
        labels = [nice(classes[i]) for i in keep] + ["Diğer"]
        colors = PALETTE[:len(keep)] + ["#D8D3C8"]
        ax.stackplot(t, layers, labels=labels, colors=colors, alpha=0.95)
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 1)
        ax.set_xlabel("zaman (sn)"); ax.set_ylabel("olasılık")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(labels))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"%{v * 100:.0f}"))
    ax.set_title("Şarkı boyunca tahmin (her 3 saniye)")
    fig.tight_layout()
    return fig


def spectrogram_plot(mels):
    """İlk 30 saniyenin log-mel spektrogramı (modelin gördüğü girdi)."""
    spec = np.concatenate(list(mels[:10]), axis=1).astype(np.float32)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    dur = spec.shape[1] * config.HOP_LENGTH / config.SAMPLE_RATE
    im = ax.imshow(spec, origin="lower", aspect="auto", cmap="magma", extent=[0, dur, 0, config.N_MELS])
    for k in range(1, min(len(mels), 10)):
        ax.axvline(k * config.SEGMENT_SECONDS, color="white", lw=0.6, alpha=0.6)
    ax.set_xlabel("zaman (sn)"); ax.set_ylabel("mel bandı (frekans)")
    ax.set_title("Modelin gördüğü görüntü: log-mel spektrogram (çizgiler: 3 sn'lik kesitler)")
    fig.colorbar(im, ax=ax, label="dB", fraction=0.03)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- sonuç kartı
def result_html(classes, proba, votes, n_seg, model_name, truth=None, source=None):
    order = np.argsort(-proba)
    best = int(order[0]); p = float(proba[best])
    if p >= 0.6:
        badge, cls, hint = "Yüksek güven", "hi", ("Model bu türden emin. Not: model müzik olmayan seslere (konuşma, "
                                                  "metronom) de yüksek güvenle bir tür verebilir.")
    elif p >= 0.4:
        badge, cls, hint = "Orta güven", "mid", "Model iki-üç tür arasında kalmış olabilir; ikinci sıradaki türe de bakın."
    else:
        badge, cls, hint = "Düşük güven", "lo", ("Model kararsız. Bu tür bilinen türlerden biri olmayabilir ya da ses "
                                                 "müzik olmayabilir: model yine de bildiği türlerden birini seçer.")
    rows = []
    for k, i in enumerate(order[:5]):
        w = max(1.0, 100 * float(proba[i]))
        rows.append(
            f'<div class="g-row{" g-first" if k == 0 else ""}"><span class="g-name">{html.escape(nice(classes[i]))}</span>'
            f'<span class="g-track"><span class="g-fill" style="width:{w:.1f}%"></span></span>'
            f'<span class="g-val">{tr_pct(proba[i])}</span></div>')
    label = MAIN.get(model_name, (model_name,))[0]
    truth_html = ""
    if truth is not None:
        if truth not in classes:
            truth_html = (f'<div class="truth unk">Gerçek tür: <b>{html.escape(nice(truth))}</b> · '
                          'bu model bu türü bilmiyor</div>')
        elif truth == classes[best]:
            truth_html = f'<div class="truth ok">✓ Doğru · gerçek tür: <b>{html.escape(nice(truth))}</b></div>'
        else:
            truth_html = f'<div class="truth bad">✗ Yanlış · gerçek tür: <b>{html.escape(nice(truth))}</b></div>'
    src_html = f'<p class="res-model">Parça: {html.escape(source)}</p>' if source else ""
    return f"""
<div class="res">{truth_html}
  <div class="res-head"><span class="res-kicker">Tahmin edilen tür</span><span class="badge {cls}">{badge}</span></div>
  <div class="res-genre">{html.escape(nice(classes[best]))}</div>
  <div class="res-sub">{tr_pct(p)} olasılık · {votes[best]}/{n_seg} kesit bu türü seçti ·
    {n_seg * config.SEGMENT_SECONDS:.0f} sn incelendi</div>
  <div class="g-list">{''.join(rows)}</div>
  <p class="res-hint">{hint}</p>
  <p class="res-model">Model: {html.escape(label)}</p>{src_html}
</div>"""


EMPTY = """<div class="res res-empty"><div class="res-kicker">Sonuç</div>
<p>Bir ses dosyası yükleyin, mikrofonla kaydedin ya da test setinden bir parça seçin. Tahmin otomatik başlar.</p></div>"""


def model_card(name):
    if not name or name not in MODELS:
        return ""
    if name in MAIN:
        title, acc, genres = MAIN[name]
        return (f'<div class="mcard"><b>{title}</b><span>Test doğruluğu: {acc}</span>'
                f'<span class="mgen">Bildiği türler: {genres}</span></div>')
    _, ckpt, _ = get_model(name)
    return (f'<div class="mcard"><b>Deneme modeli: {html.escape(name)}</b>'
            f'<span>Doğrulama skoru {tr_pct(ckpt["val_acc"])} (epoch {ckpt["epoch"]})</span>'
            f'<span class="mgen">Bildiği türler: {", ".join(ckpt["classes"])}</span></div>')


# ---------------------------------------------------------------- işlevler
def load_audio(audio_path):
    if not audio_path:
        raise gr.Error("Önce bir ses dosyası yükleyin ya da kayıt yapın.")
    mels = segment_melspecs(audio_path, max_segments=None, max_duration=300.0)
    if mels is None:
        raise gr.Error("Ses okunamadı ya da 3 saniyeden kısa.")
    return mels


def classify(audio_path, model_name):
    if not audio_path:
        return EMPTY, None, None, gr.update()
    if model_name not in MODELS:
        raise gr.Error("Model bulunamadı. Önce train.py ile model eğitin.")
    model, ckpt, norm = get_model(model_name)
    classes = ckpt["classes"]
    mels = load_audio(audio_path)
    seg_proba = predict_proba(model, mels, norm, device=DEVICE)
    proba = seg_proba.mean(axis=0)
    votes = np.bincount(seg_proba.argmax(1), minlength=len(classes))
    return (result_html(classes, proba, votes, len(mels), model_name), timeline_plot(seg_proba, classes),
            spectrogram_plot(mels), gr.update(maximum=max(1, len(mels))))


# ---------------------------------------------------------------- test seti
# Modelin eğitimde hiç görmediği test parçaları. Spektrogramlar features/<veri seti>/test_*.npy
# dosyalarında hazır olduğu için ham ses dosyaları olmadan da çalışır.
_tests = {}


def test_set(ds):
    if ds not in _tests:
        d = config.FEATURE_DIR / ds
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        X = np.load(d / "test_X.npy", mmap_mode="r")
        y = np.load(d / "test_y.npy"); t = np.load(d / "test_track.npy")
        idx = {}
        for i, tid in enumerate(t.tolist()):
            idx.setdefault(tid, []).append(i)
        labels = {tid: meta["classes"][int(y[ii[0]])] for tid, ii in idx.items()}
        _tests[ds] = (X, idx, labels)
    return _tests[ds]


def has_test(ds):
    return (config.FEATURE_DIR / ds / "test_X.npy").exists()


def model_dataset(model_name):
    """Modelin sınıfları GTZAN türleriyse GTZAN test seti, değilse FMA test seti."""
    _, ckpt, _ = get_model(model_name)
    gtzan = {"blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"}
    return "gtzan" if set(ckpt["classes"]) <= gtzan else "fma_small"


def track_name(ds, tid, label):
    return f"{label}.{tid % 100:05d}" if ds == "gtzan" else f"FMA #{tid:06d}"


def raw_audio(ds, tid, label):
    """Ham ses dosyası bu bilgisayarda varsa yolunu döndür (dinlemek için)."""
    try:
        if ds == "gtzan":
            return next((str(p) for p in (config.DATA_DIR / "gtzan").rglob(f"{track_name(ds, tid, label)}.*")), None)
        for root in (config.DATA_DIR / "fma").rglob("fma_small"):
            p = root / f"{tid:06d}"[:3] / f"{tid:06d}.mp3"
            if p.exists():
                return str(p)
    except OSError:
        pass
    return None


def test_choices(model_name, genre):
    if not model_name or model_name not in MODELS:
        return []
    ds = model_dataset(model_name)
    if not has_test(ds):
        return []
    _, ckpt, _ = get_model(model_name)
    _, _, labels = test_set(ds)
    out = []
    for tid, lab in sorted(labels.items(), key=lambda kv: (kv[1].lower(), kv[0])):
        if lab in ckpt["classes"] and genre in (None, "", "Hepsi", lab):
            out.append((f"{track_name(ds, tid, lab)}  ·  {nice(lab)}", f"{ds}:{tid}"))
    return out


def test_info(model_name):
    if not model_name or model_name not in MODELS:
        return ""
    ds = model_dataset(model_name)
    if not has_test(ds):
        return '<p class="tinfo">Bu bilgisayarda test seti öznitelikleri yok (features/).</p>'
    _, ckpt, _ = get_model(model_name)
    n = len(test_choices(model_name, "Hepsi"))
    name = "GTZAN" if ds == "gtzan" else "FMA small"
    return (f'<p class="tinfo"><b>{name} test seti</b> · {n} parça · modelin eğitimde hiç görmediği parçalar. '
            'Seçince tahmin otomatik başlar ve gerçek türle karşılaştırılır.</p>')


def refresh_test(model_name, genre, track):
    """Model değişince tür ve parça listelerini o modelin test setine göre yenile."""
    if not model_name or model_name not in MODELS:
        return gr.update(choices=["Hepsi"], value="Hepsi"), gr.update(choices=[], value=None), ""
    _, ckpt, _ = get_model(model_name)
    genres = ["Hepsi"] + list(ckpt["classes"])
    genre = genre if genre in genres else "Hepsi"
    ch = test_choices(model_name, genre)
    track = track if track in [v for _, v in ch] else None
    return (gr.update(choices=[(nice(g), g) for g in genres], value=genre), gr.update(choices=ch, value=track),
            test_info(model_name))


def filter_tracks(model_name, genre):
    return gr.update(choices=test_choices(model_name, genre), value=None)


def test_mels(src):
    ds, tid = src.split(":"); tid = int(tid)
    X, idx, labels = test_set(ds)
    return np.asarray(X[idx[tid]], dtype=np.float32), labels[tid], ds, tid


def classify_test(src, model_name):
    model, ckpt, norm = get_model(model_name)
    classes = ckpt["classes"]
    mels, truth, ds, tid = test_mels(src)
    seg_proba = predict_proba(model, mels, norm, device=DEVICE)
    proba = seg_proba.mean(axis=0)
    votes = np.bincount(seg_proba.argmax(1), minlength=len(classes))
    name = ("GTZAN test · " if ds == "gtzan" else "FMA test · ") + track_name(ds, tid, truth)
    return (result_html(classes, proba, votes, len(mels), model_name, truth=truth, source=name),
            timeline_plot(seg_proba, classes), spectrogram_plot(mels), gr.update(maximum=max(1, len(mels))))


def run(audio_path, model_name, src):
    """Kaynak seçili test parçasıysa onu, değilse yüklenen sesi sınıflandır."""
    if src:
        if model_name in MODELS and src.split(":")[0] == model_dataset(model_name):
            return classify_test(src, model_name)
        return (EMPTY, None, None, gr.update())
    return classify(audio_path, model_name)


def pick_test(src, model_name):
    if not src:
        return (None, gr.update(), gr.update(visible=False)) + (gr.update(),) * 4
    _, truth, ds, tid = test_mels(src)
    raw = raw_audio(ds, tid, truth)
    player = gr.update(value=raw, visible=True) if raw else gr.update(value=None, visible=False)
    return (src, gr.update(value=None), player) + run(None, model_name, src)


def random_test(model_name, genre):
    ch = test_choices(model_name, genre)
    if not ch:
        raise gr.Error("Bu model için test parçası bulunamadı.")
    src = random.choice(ch)[1]
    return (gr.update(value=src),) + pick_test(src, model_name)


def on_audio(audio_path, model_name):
    """Kullanıcı ses yükleyince/kaydedince test seçimini bırak. Ses temizlenince sonuca dokunma."""
    if not audio_path:
        return (gr.update(),) * 6
    return (None, gr.update(value=None)) + classify(audio_path, model_name)


def inspect(audio_path, model_name, seg_no, src=None):
    """'Modelin içi' sekmesi: seçilen 3 sn'lik segment için katmanlar ve nöronlar."""
    if model_name not in MODELS:
        raise gr.Error("Model bulunamadı. Önce train.py ile model eğitin.")
    model, ckpt, norm = get_model(model_name)
    mels = test_mels(src)[0] if src else load_audio(audio_path)
    i = min(max(int(seg_no), 1), len(mels)) - 1
    res = mi.inspect_segment(model, norm, mels[i], ckpt["classes"], DEVICE)
    cls = ckpt["classes"][res["pred"]]
    s0 = i * config.SEGMENT_SECONDS
    header = (
        f"### Kesit {i + 1}/{len(mels)} ({s0:.0f}–{s0 + config.SEGMENT_SECONDS:.0f}. sn) → "
        f"**{nice(cls)}** ({tr_pct(res['proba'][res['pred']])})\n"
        "Tablo, bu kesit ağdan geçerken her katmanda kaç nöronun etkinleştiğini (ReLU çıktısı > 0) gösterir.\n\n"
        + mi.layer_table(model, res)
    )
    return (header, mi.gradcam_plot(res), mi.featuremap_plot(res), mi.dense_plot(model, res), mi.filters_plot(model))


def pick_model(main, other):
    return other if other else main


def example_files():
    """GTZAN test setinden (modelin görmediği) her türden bir parça ve ornekler/ klasöründeki dosyalar."""
    out = []
    try:
        from datasets import list_gtzan
        items, _ = list_gtzan(config.DATA_DIR / "gtzan")
        seen = set()
        for path, label, split, _ in items:
            if split == "test" and label not in seen and Path(path).exists():
                seen.add(label); out.append([path])
    except Exception:
        pass
    own = config.ROOT / "ornekler"
    if own.is_dir():
        out += [[str(p)] for p in sorted(own.iterdir()) if p.suffix.lower() in {".wav", ".mp3", ".au", ".flac", ".ogg", ".m4a"}]
    return out


def models_table():
    rows = ["| Model | Veri | Test doğruluğu (parça) | Not |", "|---|---|---|---|",
            "| GTZAN · 10 tür | GTZAN, 999 parça | **%85,0** | 5 katlı çapraz doğrulama; tek bölmede %83,0 |",
            "| FMA · 4 tür | FMA small, 4 tür | **%80,0** | Folk'un %31'i Rock sanılıyor |",
            "| FMA · 8 tür | FMA small, 8 tür | **~%52–56** | Pop, Folk, Experimental karışıyor |"]
    return "\n".join(rows)


def training_curve(name):
    p = config.OUTPUT_DIR / name / "training_curves.png"
    return str(p) if p.exists() else None


# ---------------------------------------------------------------- görünüm
THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#EEF3FB", c100="#DCE6F6", c200="#B9CCEC", c300="#8EAADF", c400="#5B86D8",
                                c500="#2456B8", c600="#1E4A9F", c700="#183D84", c800="#13316A", c900="#0E2550",
                                c950="#0A1B3B"),
    neutral_hue="stone",
    font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "Arial", "sans-serif"],
    radius_size="md",
).set(
    body_background_fill="#F7F5F0", body_background_fill_dark="#12151F",
    block_background_fill="#FFFDF8", block_background_fill_dark="#1B1F2C",
    block_border_color="#E3DED2", block_border_color_dark="#2C3242",
    button_primary_background_fill="#2456B8", button_primary_background_fill_hover="#1E4A9F",
    button_primary_text_color="#FFFFFF",
)

CSS = """
.gradio-container { max-width: 1240px !important; margin: 0 auto; }
#hero { padding: 8px 4px 4px; }
#hero h1 { font-size: 34px; margin: 0 0 6px; letter-spacing: -0.5px; }
#hero p { color: var(--body-text-color-subdued); font-size: 16px; margin: 0; max-width: 780px; }
.stats { display: flex; gap: 12px; margin-top: 16px; flex-wrap: wrap; }
.stat { flex: 1; min-width: 180px; border: 1px solid var(--block-border-color); border-radius: 10px;
        padding: 12px 16px; background: var(--block-background-fill); }
.stat b { display: block; font-size: 26px; color: #2456B8; line-height: 1.1; }
.stat span { font-size: 13px; color: var(--body-text-color-subdued); }
.res { border: 1px solid var(--block-border-color); border-radius: 12px; padding: 20px 22px;
       background: var(--block-background-fill); min-height: 340px; }
.res-empty p { color: var(--body-text-color-subdued); font-size: 15px; }
.res-head { display: flex; justify-content: space-between; align-items: center; }
.res-kicker { font-size: 12px; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase; color: #A8470F; }
.res-genre { font-size: 46px; font-weight: 700; line-height: 1.1; margin: 8px 0 4px; letter-spacing: -0.5px; }
.res-sub { font-size: 14px; color: var(--body-text-color-subdued); margin-bottom: 16px; }
.badge { font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 999px; }
.badge.hi { background: #DDEFE7; color: #135E49; }
.badge.mid { background: #FBEFD9; color: #7A5200; }
.badge.lo { background: #FBE3D3; color: #8A3A0C; }
.g-list { display: flex; flex-direction: column; gap: 8px; }
.g-row { display: grid; grid-template-columns: 130px 1fr 64px; align-items: center; gap: 10px; font-size: 14px; }
.g-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.g-track { height: 12px; border-radius: 6px; background: var(--neutral-200); overflow: hidden; }
.dark .g-track { background: #2C3242; }
.g-fill { display: block; height: 100%; border-radius: 6px; background: #8EAADF; }
.g-first .g-fill { background: #2456B8; }
.g-first .g-name { font-weight: 600; }
.g-val { text-align: right; font-variant-numeric: tabular-nums; color: var(--body-text-color-subdued); }
.res-hint { font-size: 13px; color: var(--body-text-color-subdued); margin: 16px 0 0; }
.res-model { font-size: 12px; color: var(--body-text-color-subdued); margin: 6px 0 0; }
.mcard { display: flex; flex-direction: column; gap: 2px; font-size: 13px; padding: 10px 12px;
         border-radius: 8px; background: var(--neutral-100); }
.dark .mcard { background: #232838; }
.mcard b { font-size: 14px; }
.mgen { color: var(--body-text-color-subdued); }
footer { display: none !important; }
.truth { font-size: 14px; padding: 8px 12px; border-radius: 8px; margin: 0 0 14px; }
.truth.ok { background: #E3F2EC; color: #135E49; }
.truth.bad { background: #FBE9DF; color: #9A4310; }
.truth.unk { background: var(--neutral-100); color: var(--body-text-color-subdued); }
.dark .truth.ok { background: #16352D; color: #8FD6BE; }
.dark .truth.bad { background: #3A2417; color: #F0B48F; }
.tinfo { font-size: 13px; color: var(--body-text-color-subdued); margin: 0; }
"""

HERO = """
<div id="hero">
  <h1>Müzik türü sınıflandırma</h1>
  <p>Bir şarkı yükleyin; ses 3 saniyelik kesitlere bölünür, her kesitin spektrogramı sıfırdan eğitilmiş bir
  evrişimli sinir ağından geçer ve kesitlerin ortalamasıyla türe karar verilir.</p>
  <div class="stats">
    <div class="stat"><b>%85,0</b><span>GTZAN · 10 tür</span></div>
    <div class="stat"><b>%80,0</b><span>FMA · 4 tür</span></div>
    <div class="stat"><b>~%52–56</b><span>FMA · 8 tür</span></div>
    <div class="stat"><b>1,3 M</b><span>parametre, önceden eğitilmiş model yok</span></div>
  </div>
</div>
"""

with gr.Blocks(title="Müzik Türü Sınıflandırma") as demo:
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("Tahmin"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                     label="Ses dosyası veya kayıt (wav, mp3, au, flac)")
                    main_model = gr.Radio(MAIN_CHOICES, value=DEFAULT if DEFAULT in MAIN else None,
                                          label="Model", info="Modelin bildiği türler sonucu belirler.")
                    with gr.Accordion("Deneme modelleri", open=False):
                        other_model = gr.Dropdown([("Kullanma (yukarıdaki model)", "")] + [(c, c) for c in OTHER_CHOICES],
                                                  value="", label="Eğitim denemelerinden bir model seç")
                    current = gr.State(DEFAULT)
                    card = gr.HTML(model_card(DEFAULT))
                    btn = gr.Button("Türü tahmin et", variant="primary", size="lg")
                    with gr.Accordion("Test setinden parça seç", open=True):
                        tinfo = gr.HTML(test_info(DEFAULT) if DEFAULT else "")
                        with gr.Row():
                            tgenre = gr.Dropdown([("Hepsi", "Hepsi")], value="Hepsi", label="Tür", scale=2)
                            trand = gr.Button("Rastgele parça", scale=1, min_width=130)
                        ttrack = gr.Dropdown([], value=None, label="Parça (yazarak arayabilirsiniz)", filterable=True)
                        tplayer = gr.Audio(label="Parçayı dinle", interactive=False, visible=False)
                    src = gr.State(None)
                    ex = example_files()
                    if ex:
                        gr.Examples(ex, inputs=[audio], label="Örnekler (modelin görmediği parçalar)")
                with gr.Column(scale=6):
                    result = gr.HTML(EMPTY)
            with gr.Row():
                timeline = gr.Plot(label="Şarkı boyunca tahmin", show_label=False)
            with gr.Row():
                spec = gr.Plot(label="Spektrogram", show_label=False)

        with gr.Tab("Modelin içi"):
            gr.Markdown("Yüklediğiniz şarkının seçilen 3 saniyelik kesiti ağdan geçirilir: hangi katmanda kaç nöron "
                        "etkinleşiyor, ağ kararı verirken spektrogramın neresine bakıyor (Grad-CAM), filtreler ne görüyor.")
            with gr.Row():
                seg_no = gr.Slider(1, 10, value=1, step=1, label="Kesit numarası (1 = ilk 3 saniye)")
                ibtn = gr.Button("Modelin içini göster", variant="primary")
            itable = gr.Markdown()
            icam = gr.Plot(label="Grad-CAM: model nereye bakıyor?")
            ifmap = gr.Plot(label="Evrişim bloklarının çıktıları")
            idense = gr.Plot(label="Gizli katman nöronları ve çıktı")
            ifilt = gr.Plot(label="İlk katmanın öğrenilmiş filtreleri")

        with gr.Tab("Modeller hakkında"):
            gr.Markdown(models_table())
            gr.Markdown("**Nasıl okunmalı?** Model yalnızca eğitildiği türlerden birini seçebilir. Müzik olmayan bir ses "
                        "ya da bilmediği bir tür verildiğinde de bir tür söyler; bu yüzden güven düşükse sonuca temkinli bakın.")
            curve_sel = gr.Dropdown([(MAIN[k][0], k) for k in MAIN if k in MODELS] + [(c, c) for c in OTHER_CHOICES],
                                    value=DEFAULT, label="Eğitim eğrisini göster")
            curve_img = gr.Image(value=training_curve(DEFAULT) if DEFAULT else None, show_label=False,
                                 interactive=False)

    run_inputs = [audio, current, src]
    run_outputs = [result, timeline, spec, seg_no]

    def set_model(main, other):
        name = pick_model(main, other)
        return name, model_card(name)

    for comp in (main_model, other_model):
        (comp.change(set_model, [main_model, other_model], [current, card])
             .then(refresh_test, [current, tgenre, ttrack], [tgenre, ttrack, tinfo])
             .then(lambda t: t, ttrack, src)
             .then(run, run_inputs, run_outputs))
    audio.change(on_audio, [audio, current], [src, ttrack] + run_outputs)
    btn.click(run, run_inputs, run_outputs)
    tgenre.input(filter_tracks, [current, tgenre], ttrack)
    ttrack.input(pick_test, [ttrack, current], [src, audio, tplayer] + run_outputs)
    trand.click(random_test, [current, tgenre], [ttrack, src, audio, tplayer] + run_outputs)
    ibtn.click(inspect, [audio, current, seg_no, src], [itable, icam, ifmap, idense, ifilt])
    demo.load(refresh_test, [current, tgenre, ttrack], [tgenre, ttrack, tinfo])
    curve_sel.change(training_curve, curve_sel, curve_img)

if __name__ == "__main__":
    if not MODELS:
        print("Uyarı: outputs/*/best_model.pt bulunamadı. Önce train.py ile model eğitin.")
    demo.launch(inbrowser="--no-browser" not in sys.argv, allowed_paths=[str(config.DATA_DIR), str(config.OUTPUT_DIR)],
                theme=THEME, css=CSS)
