# FMA 8 tür: yeni tarif denemeleri ve son test (1 Aralık 2026)

Resmi bölme (6394 / 800 / 800 parça). Seçim yalnızca doğrulamayla. Seçim skoru = (val segment + val parça) / 2.
Test bu deneme serisinde bir kez ölçüldü (`test.json`), ama eski modelin test skoru (54,6) denemelere başlamadan
önce biliniyordu. Yani test tamamen görülmemiş değildi.

## Doğrulama

| Koşu | En iyi epoch | Segment | Parça | Skor |
|---|---|---|---|---|
| Eski model (`fma_8sinif`) | 15 | 59,0 | 64,0 | 61,5 |
| a2: lr 3e-4, cosine, wd 1e-2, EMA | 23 | 59,2 | 63,1 | 61,1 |
| a1: aynısı, lr 1e-3 (kazanan) | 15 | 59,1 | 63,9 | 61,5 |
| b: a1 + rastgele kesit + mixup 0.2 | 12 | 58,3 | 63,4 | 60,8 |
| c: residual ağ, width 32 | 18 | 57,9 | 63,1 | 60,5 |
| s1: a1, seed 1 | 17 | 60,0 | 65,1 | 62,6 |
| s2: a1, seed 2 | 11 | 59,1 | 63,3 | 61,2 |
| a1 + s1 + s2 ortalaması | - | 60,1 | 65,0 | 62,5 |

- c, kullanıcının isteğiyle epoch 35'te elle kesildi (16 epoch'tur yeni en iyi yoktu).
- s1 ve s2 sabır 10 ile erken durdu; a2, a1 ve b 40 epoch sürdü.
- Parça birleştirme (lojistik regresyon): 5 katlı CV (5 farklı katlama) 67,4, düz ortalama 65,0. Fark +2,4 puan,
  önceden konan eşik +1,0 olduğu için **asıl yöntem olarak seçildi.**

## Test (parça doğruluğu)

| Model | Test segment | Test parça |
|---|---|---|
| Eski model | 51,8 | 54,6 |
| a1 | 52,0 | 54,8 |
| s1 | 51,9 | 56,5 |
| s2 | 50,5 | 53,5 |
| Ensemble, düz ortalama (ikincil) | 52,4 | 55,8 |
| **Ensemble + LR (önceden ilan edilen asıl sonuç)** | - | **51,8** (%95 GA 48,3-55,3) |

- Asıl sonuç eski modelden 2,9 puan **düşük** (%95 GA -5,9 ile +0,2; McNemar p = 0,077; 66'ya 89 parça).
- Macro F1: 51,5. Düz ortalamanın top-2 doğruluğu 74,3, top-3 doğruluğu 83,8 (eski: 75,4 ve 85,4).
- Düz ortalama 55,8 çıktı ama test görüldükten sonra ona geçmek teste göre seçim olur, "sonuç" diye sunulmamalı.
  Eskiyle farkı +1,1 puan, eşli karşılaştırmada %95 GA -0,9 ile +3,1, McNemar p = 0,32 (37'ye 28 parça): anlamlı değil.
  LR ile düz ortalama arasındaki fark -4,0 puan (GA -6,9 ile -1,1, p = 0,008): LR bu testte gerçekten zarar verdi.

| Tür | Eski model recall | Asıl sonuç recall |
|---|---|---|
| Hip-Hop | 90 | 82 |
| Electronic | 74 | 63 |
| Rock | 63 | 68 |
| International | 59 | 61 |
| Instrumental | 47 | 55 |
| Experimental | 45 | 25 |
| Folk | 38 | 24 |
| Pop | 21 | 36 |

Asıl modelde en büyük karışmalar (100 parçada): Folk->Instrumental 43, Experimental->Instrumental 29,
Instrumental->Folk 23, Experimental->Pop 21, International->Folk 17, Pop->Folk 17.

Not: 54,6'yı ana sonuç diye öne çıkarmak da test sonucunu gördükten sonraki bir tercihtir. Doğrulama, LR'li yöntemi
seçmişti (67,4'e 64,0) ve o testte 51,8 verdi. Fark anlamlı olmadığı için FMA 8 için "yaklaşık %52-56" denmelidir.

## Yorum

- Denenen tariflerin hiçbiri (cosine/EMA/weight decay, rastgele kesit + mixup, residual ağ) anlamlı kazanç vermedi.
  Doğrulamadaki oynama seed oynaması (61,2-62,6) kadar.
- LR doğrulamada +2,4 puan kazandırdı, testte kaybettirdi. Olası neden (sınanmadı): doğrulama ve test farklı
  sanatçılardan. Doğrulamada Folk 88 iken testte 38 olması bu kaymayı gösteriyor. LR doğrulama dağılımına göre
  ayarlandı, ayrıca CV katları aynı sanatçıyı paylaşabildiği için kazancı olduğundan yüksek ölçmüş olabilir.
- Ders: doğrulamadaki +1 eşiği, farklı dağılımdaki teste aktarılacağını garanti etmiyor.
