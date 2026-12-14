# Müzik Türü Sınıflandırma: Sıfırdan Bir CNN

Bir şarkının türünü sesinden tahmin eden, **tamamen sıfırdan tasarlanıp eğitilmiş** bir evrişimli sinir ağı (CNN).
Önceden eğitilmiş model ya da hazır mimari kullanılmadı: ağın bütün katmanları `model.py` içinde tanımlanır,
rastgele ağırlıklarla başlar ve GTZAN ile FMA veri setlerinde eğitilir. Proje; veri hattı, eğitim, istatistiksel
değerlendirme ve modelin içini gösteren bir web arayüzünü uçtan uca kapsar.

> **English summary:** A music genre classifier built from scratch in PyTorch (no pretrained weights).
> Audio is split into 3-second clips, converted to log-mel spectrograms and classified by a 1.3M-parameter CNN;
> clip probabilities are averaged per track. **85.0 % ± 2.9** track accuracy on GTZAN (10 genres, 5-fold CV),
> **80.0 %** on FMA (4 genres), **~52–56 %** on FMA (8 genres, artist-disjoint split). Includes a Gradio app with
> Grad-CAM, feature-map and neuron views, McNemar tests and confidence intervals for every comparison.

| | GTZAN · 10 tür | FMA · 4 tür | FMA · 8 tür |
|---|---|---|---|
| **Parça doğruluğu** | **%85,0 ± 2,9** (5 katlı CV) | **%80,0** | **~%52–56** |
| Rastgele tahmin | %10 | %25 | %12,5 |

![Web arayüzü: test setinden seçilen parçanın tahmini](docs/arayuz.png)

## Öne çıkanlar

- **Sıfırdan model:** 4 evrişim bloğu + global havuzlama, ~1,3 milyon parametre. Transfer öğrenme yok.
- **Sızıntısız değerlendirme:** Bölme şarkı bazında yapılır, aynı şarkının parçaları hem eğitimde hem testte olamaz.
  FMA'da resmi, sanatçıya göre ayrılmış bölme kullanılır.
- **İstatistiksel titizlik:** 5 katlı çapraz doğrulama, %95 güven aralıkları, modeller arası McNemar testi.
  Model seçimi yalnızca doğrulama setiyle yapıldı, test bir kez ölçüldü.
- **Açıklanabilirlik:** Arayüzde Grad-CAM (model spektrogramın neresine bakıyor), her bloğun filtre çıktıları,
  gizli katman nöronları ve ilk katmanın öğrendiği filtreler.
- **Hazır modeller:** Eğitilmiş 3 model repoda. Yeniden eğitmeden tek komutla çalışır, GPU gerekmez.
- **Donanımdan bağımsız:** NVIDIA / AMD (ROCm) GPU, Apple Silicon (MPS) ve CPU'da çalışır.

## Hızlı başlangıç (eğitim gerekmez)

```bash
git clone https://github.com/umutsafakyalman/gtzan-fma-ann.git
cd gtzan-fma-ann
pip install -r requirements.txt

# Web arayüzü → http://127.0.0.1:7860
python app.py

# Komut satırından tek dosya
python predict.py sarki.mp3 --run gtzan        # 10 tür
python predict.py sarki.mp3 --run fma_4sinif   # 4 tür
python predict.py sarki.mp3 --run fma_8sinif   # 8 tür
```

Arayüzde şarkı yükleyebilir ya da mikrofonla kayıt yapabilirsiniz. Veri setleri ve öznitelikleri indirildiyse
(aşağıya bakın) modelin hiç görmediği test parçalarından seçip sonucu gerçek türle karşılaştırabilirsiniz.

## Nasıl çalışıyor?

```
ses dosyası (30 sn)
   └─► 22050 Hz mono
        └─► 10 × 3 sn'lik kesit
             └─► her kesitten 128 × 130 log-mel spektrogram (STFT 2048 / hop 512, 128 mel bandı, dB)
                  └─► mel bandı bazında normalizasyon
                       └─► GenreCNN ──► softmax ──► kesit olasılıkları ──► ortalama ──► şarkının türü
```

Spektrogram, sesi bir görüntüye çevirir: yatay eksen zaman, dikey eksen frekans (bas → tiz), renk enerji.
CNN bu görüntüdeki ritim, tını ve armoni desenlerini öğrenir.

![Şarkı boyunca tahmin ve modelin gördüğü spektrogram](docs/zaman_spektrogram.png)

### Model mimarisi (`model.py` → `GenreCNN`)

| Katman | Çıktı boyutu |
|---|---|
| Girdi (log-mel spektrogram) | 1 × 128 × 130 |
| Blok 1: [Conv 3×3 → BatchNorm → ReLU] ×2 → MaxPool 2×2 → Dropout | 32 × 64 × 65 |
| Blok 2 | 64 × 32 × 32 |
| Blok 3 | 128 × 16 × 16 |
| Blok 4 | 256 × 8 × 8 |
| Global ortalama + global maksimum havuzlama | 512 |
| Dropout 0,5 → Dense 256 → ReLU → Dropout 0,5 | 256 |
| Dense + softmax | tür sayısı |

`--width 32` ile ~1,3M parametre (varsayılan), `--width 16` ile ~360 bin parametre ve 2 kat hız.

### Eğitim

- **Kayıp:** Cross-entropy, label smoothing 0,1, sınıf dengesizliğine karşı sınıf ağırlıkları
- **Optimizasyon:** AdamW (lr 1e-3, weight decay 1e-4), doğrulama durursa lr yarıya iner (ReduceLROnPlateau)
- **Düzenlileştirme:** BatchNorm, Dropout, SpecAugment (rastgele frekans / zaman maskeleri), isteğe bağlı mixup
- **Erken durdurma:** 10 epoch iyileşme yoksa durur, en iyi doğrulama epoch'u saklanır; `--resume` ile kaldığı yerden devam
- **İki seviyede değerlendirme:** 3 sn'lik kesit doğruluğu ve 30 sn'lik parça doğruluğu (kesit olasılıklarının ortalaması)

### Modelin içi

![Grad-CAM ve evrişim bloklarının çıktıları](docs/modelin_ici.png)

Bu örnekte Grad-CAM, "metal" kararında modelin en çok üst frekans bantlarına (distorsiyonlu gitar ve zillerin enerjisi) baktığını gösteriyor.
Bloklar derinleştikçe filtreler ince doku yerine daha soyut, geniş desenlere tepki veriyor.

## Sonuçlar

Hepsi sıfırdan eğitildi. "Parça" doğruluğu, bir şarkının 10 kesitinin olasılık ortalamasıyla verilen karardır.

| Deney | Test parça sayısı | Kesit | Parça | Not |
|---|---|---|---|---|
| **GTZAN, 5 katlı CV** (10 tür) | 999 | %79,8 ± 2,5 | **%85,0 ± 2,9** | katlar 80,4 – 88,0 arası |
| GTZAN, tek bölme (80/10/10) | 100 | %79,3 | %83,0 | tek bölme belirsiz, CV esas alındı |
| **FMA small, 4 tür** (Hip-Hop, Rock, Electronic, Folk) | 400 | %76,0 | **%80,0** | resmi bölme |
| **FMA small, 8 tür** | 800 | %51,8 | **%54,6** (%95 GA 51,2 – 58,0) | resmi bölme |
| FMA small, 8 tür, 3 modelin birleşimi | 800 | – | %51,8 – 55,8 | farklar anlamlı değil (p ≥ 0,077) |

GTZAN'da en iyi ayrılan türler classical, hiphop ve blues; en çok karışanlar disco, rock ve pop.
FMA 8'de Hip-Hop %90, Electronic %74 recall alırken Pop %21'de kalıyor.

Eğitim eğrileri, karışıklık matrisleri ve sınıf bazında precision / recall / F1 raporları her model için
`outputs/<model>/` altında.

### Denenip kazanç vermeyenler

Sonuçları iyileştirmek için denenen ve doğrulamada fark yaratmayan yöntemler de kayıtlı:

| Deneme | Sonuç |
|---|---|
| GTZAN, mixup 0,2 (5 katlı CV) | parça %85,0, mixup'sız ile aynı (McNemar p = 1,00) |
| GTZAN, 6 sn girdi / 6 sn + GRU zaman katmanı | %81,1 / %82,8, temel modelden kötü |
| FMA 8: cosine lr + güçlü weight decay + EMA | doğrulama skoru 61,1 – 61,5 (temel model 61,5) |
| FMA 8: rastgele kesit + mixup, residual ağ | 60,8 / 60,5 |
| FMA 8: aynı ayar, 3 farklı seed | 61,2 – 62,6; yalnızca seed değişimi ~1,4 puan oynatıyor |

Çıkarım: FMA 8'de sınır modelde değil verinin kendisinde. Etiketlerin bir kısmı sesle değil coğrafya
(International), vokal yokluğu (Instrumental) ya da popülerlikle (Pop) tanımlı; ayrıca resmi bölme sanatçıya göre
ayrıldığı için doğrulama ve test seti farklı sanatçılardan oluşuyor. Ayrıntılı rapor: `outputs/fma8_v2_final/rapor.md`.

### Sınırlılıklar

- Model müzik olmayan seslere de (konuşma, gürültü) güvenle bir tür verebilir; "müzik değil" sınıfı yok.
- Eğitim setinde olmayan türler (ör. funk) en yakın bilinen türe atanır.
- GTZAN küçük (1000 parça) ve aynı sanatçının parçaları farklı katlara düşebiliyor; bu yüzden GTZAN sonuçları
  FMA'nın sanatçıya göre ayrılmış sonuçlarından iyimserdir.
- FMA'da doğrulama ve test performansı bazı türlerde belirgin farklı (ör. Folk: doğrulama %88, test %38).

## Kendi modelinizi eğitmek

### 1. Veri setleri

```bash
python download_data.py gtzan        # ~1,2 GB
python download_data.py fma_small    # ~7,7 GB + 360 MB metadata
```

Elle indirirseniz klasör yapısı:

```
data/
├── gtzan/genres/blues/blues.00000.au ... rock/rock.00099.au
└── fma/
    ├── fma_metadata/tracks.csv
    └── fma_small/000/000002.mp3 ...
```

### 2. Öznitelik çıkarma, eğitim, test

```bash
python extract_features.py --dataset gtzan
python train.py --dataset gtzan
python evaluate.py --dataset gtzan

# Belirli türlerle eğitim; sonuçlar outputs/<run>/ altına
python extract_features.py --dataset fma_small
python train.py --dataset fma_small --classes "Hip-Hop,Rock,Electronic,Folk" --run fma_4sinif
python evaluate.py --dataset fma_small --run fma_4sinif

# 5 katlı çapraz doğrulama (rapor: outputs/cv/gtzan/cv_report.txt)
python cv.py
```

Eğitim yarıda kalırsa komutun sonuna `--resume` ekleyin. RAM yetmezse `--disk` öznitelikleri diskten okur.
Arayüz `outputs/` altındaki bütün modelleri otomatik listeler.

**Donanım:** Kod cihazı kendisi seçer: CUDA (NVIDIA ya da ROCm ile AMD) → Apple Silicon `mps` → `cpu`.
ROCm'da MIOpen'ın BatchNorm çekirdeği bazı kartlarda hata verdiği için yalnızca BatchNorm'da MIOpen kapatılır
(geri açmak için `GENRE_MIOPEN=1`).

| Süre / epoch (`--width 32`) | GTZAN (~8 bin kesit) | FMA small (~60 bin kesit) |
|---|---|---|
| 12 çekirdekli CPU | ~2,2 dk | ~18 dk |
| AMD RX 7700 XT (ROCm) | ~11 sn | – |

## Proje yapısı

| Dosya | Görev |
|---|---|
| `config.py` | ortak ayarlar (örnekleme hızı, kesit süresi, mel sayısı...) |
| `datasets.py` | GTZAN / FMA parçalarını listeleme, sızıntısız train / val / test bölme |
| `audio_features.py`, `extract_features.py` | kesitleme ve log-mel spektrogram çıkarma |
| `model.py` | **sıfırdan CNN mimarisi** |
| `common.py` | normalizasyon, SpecAugment, parça bazında oylama, cihaz seçimi |
| `train.py`, `evaluate.py`, `predict.py` | eğitim, test, tek dosya tahmini |
| `app.py`, `model_inspect.py` | Gradio web arayüzü, Grad-CAM ve katman görselleştirme |
| `cv.py`, `cv_context.py`, `train_context.py` | 5 katlı CV, uzun girdi / GRU denemeleri |
| `train_v2.py`, `run_v2.py`, `final_v2.py`, `ensemble.py` | FMA 8 iyileştirme denemeleri, model birleştirme |
| `download_data.py` | veri setlerini indirme |
| `outputs/` | eğitilmiş modeller, eğriler, karışıklık matrisleri, raporlar |

## Veri setleri ve lisans notu

- **GTZAN** (Tzanetakis & Cook, 2002): 10 tür × 100 parça, 30 sn. Araştırma amaçlı yaygın kullanılan bir veri seti.
- **FMA** (Defferrard ve ark., 2017): Free Music Archive; `fma_small` 8 tür × 1000 parça. Şarkılar kendi
  Creative Commons lisanslarıyla dağıtılır.

Veri setleri repoda yer almaz; `download_data.py` ile indirilir. Repodaki modeller bu veri setleriyle eğitildiği için
ticari kullanımdan önce veri setlerinin lisans koşulları ayrıca değerlendirilmelidir.

## Teknolojiler

Python · PyTorch · librosa · NumPy · scikit-learn · pandas · Matplotlib · Gradio
