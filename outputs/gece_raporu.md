# Gece raporu (1 Aralık 2026)

## 1) GTZAN: uzun girdi denemesi (5 kat, parça doğruluğu)

Karar kuralı önceden kondu: doğrulamada baseline'dan en az +1,0 puan VE en az 3/5 katta yüksek.
Seçim yalnızca doğrulamayla; test sadece raporlandı. rc3 kontrol, aday değil.

| Model | Doğrulama | Fark | Test | Test McNemar p (baseline'a karşı) |
|---|---|---|---|---|
| Baseline (3 sn, sabit kesit) | 84,8 | - | 85,0 ± 2,9 | - |
| rc3: 3 sn, rastgele kesit (kontrol) | 86,0 | +1,2 | 85,1 ± 3,1 | 1,000 |
| ctx6: 6 sn, aynı CNN | 83,2 | -1,6 | 81,1 ± 3,3 | <0,001 |
| ctx6_gru: 6 sn + GRU | 84,2 | -0,6 | 82,8 ± 1,4 | 0,033 |

**Karar: başarısız.** 15 sn + GRU, 6 sn'liler doğrulamada baseline'ı geçemediği için kural gereği çalıştırılmadı.
rc3'ün doğrulama kazancı teste yansımadı (34'e 33 parça, fark yok).

Sınırlar: tek seed. Uzun girdi tek bir ayarla denendi (lr, batch = 64/K). ctx6 5 katın 4'ünde 80 epoch
sınırına ulaştı, yani biraz az eğitilmiş olabilir. Bu "uzun girdi hiçbir zaman işe yaramaz" demek değil.

## 2) FMA small, 8 tür (eski ayarlar: 3 sn, GenreCNN width 32, mixup yok, seed 42)

25 epoch'ta erken durdu, en iyi epoch 15, ~96 sn/epoch (GPU). Resmi bölme: 6394 / 800 / 800 parça.

| Bölme | Segment | Parça |
|---|---|---|
| Eğitim | 67,7 | 71,9 |
| Doğrulama | 59,0 | 64,0 |
| **Test** | **51,8** | **54,6** (%95 GA 51,2-58,0) |

Test top-2 %75,4, top-3 %85,4. Rastgele tahmin %12,5.

| Tür | Eğitim | Doğrulama | Test (parça recall) |
|---|---|---|---|
| Hip-Hop | 89 | 71 | 90 |
| Electronic | 81 | 66 | 74 |
| Rock | 78 | 78 | 63 |
| International | 81 | 75 | 59 |
| Instrumental | 70 | 53 | 47 |
| Experimental | 65 | 69 | 45 |
| Folk | 78 | 88 | 38 |
| Pop | 32 | 12 | 21 |

Testteki büyük karışmalar (100 parçada): Instrumental->Folk 28, Folk->Experimental 27, International->Folk 24,
Pop->Hip-Hop 21, Experimental->Instrumental 18.

Gözlem:
- Pop eğitimde bile %32. Bu ezberden çok, modelin Pop'u diğer türlerden ayıramadığını gösteriyor.
- Folk doğrulamada 88, testte 38. 4 tür modelinde de benzer düşüş vardı (94 -> 62): doğrulama/test farkı büyük.
- Epoch 15'ten sonra eğitim doğruluğu artmaya devam ederken doğrulama yerinde saydı.
- Literatürdeki %60-64,5 (ResNet-18, ResMamba) 30 sn girdi, 11-15M parametre ve 10 katlı CV ile;
  bizimki resmi bölme. Birebir kıyas değil.

## Dosyalar
- `outputs/fma_8sinif/` (model, rapor, karışıklık matrisleri)
- `outputs/cv/gtzan/context_report.txt`, `context_decision.json`
- Commit yapılmadı.
