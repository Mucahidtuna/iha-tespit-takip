# İHA Görüntülerinde Gerçek Zamanlı Nesne Tespiti ve Takibi

Sivil arama-kurtarma ve trafik izleme için İHA videolarındaki insan ve araçları
tespit eden (YOLOv8s) ve takip eden (ByteTrack) bir sistem.

**Danışman:** Dr. Öğr. Üyesi Ayşe KALE
**Ekip:** Mücahid Rasül Tuna, Volkan Atayolu
**Dönem:** 2026–2027 Güz (Tasarım Projesi)

## Amaç
- VisDrone veri setinde 10 sınıfın tespiti (YOLOv8s)
- Tespit edilen nesnelerin çoklu takibi (ByteTrack)
- Küçük nesnelerde takip başarısını artıran kendi yöntemimiz: **KN-ByteTrack**

## Klasör Yapısı
| Klasör | İçerik |
|---|---|
| `scripts/` | Eğitim, değerlendirme ve çalıştırma betikleri |
| `trackers/` | KN-ByteTrack (kendi takip algoritmamız) |
| `notebooks/` | Colab not defterleri (eğitim ve deneyler) |
| `results/` | Deney sonuçları, grafikler ve tablolar |

## Yol Haritası (Güz)
- [x] Depo ve proje yapısı
- [x] YOLOv8s modelinin VisDrone üzerinde eğitimi
- [x] Standart ByteTrack ile takip ve ölçüm (baseline)
- [x] KN-ByteTrack geliştirme ve karşılaştırma (v1, v2)
- [ ] Sonuçların rapora eklenmesi

## Sonuçlar

### Tespit – YOLOv8s, 640 px, 50 epoch (VisDrone2019-DET doğrulama kümesi)

| Sınıf | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| **Tümü** | 0.526 | 0.386 | **0.392** | **0.227** |
| pedestrian | 0.523 | 0.413 | 0.418 | 0.183 |
| people | 0.567 | 0.289 | 0.327 | 0.119 |
| bicycle | 0.295 | 0.172 | 0.136 | 0.057 |
| car | 0.713 | 0.784 | 0.784 | 0.534 |
| van | 0.542 | 0.436 | 0.451 | 0.311 |
| truck | 0.582 | 0.356 | 0.385 | 0.254 |
| tricycle | 0.449 | 0.280 | 0.285 | 0.157 |
| awning-tricycle | 0.338 | 0.180 | 0.151 | 0.092 |
| bus | 0.709 | 0.514 | 0.539 | 0.379 |
| motor | 0.539 | 0.435 | 0.440 | 0.188 |

**Gözlemler:**
- Büyük nesnelerde (car, bus) başarı yüksek, küçük nesnelerde (bicycle, people) düşük.
- `max_det` 300'den 1000'e çıkarıldığında sonuç değişmedi (0.391 → 0.392); darboğaz nesne sayısı değil, küçük nesne tespiti.
- Eğitim grafikleri: `results/v8s_640/results.png`

![Eğitim grafikleri](results/v8s_640/results.png)

### Takip – VisDrone2019-MOT doğrulama kümesi (7 video)

Bütün takipçiler aynı YOLOv8s tespitleri üzerinde çalıştırılmıştır (640 px, conf ≥ 0.1).
Değerlendirme 5 sınıf (pedestrian, car, van, truck, bus), IoU ≥ 0.5; ölçüm kodu: `scripts/mot_olcum.py`.

| Yöntem | MOTA ↑ | IDF1 ↑ | ID değişimi ↓ | FP ↓ | FN ↓ |
|---|---|---|---|---|---|
| ByteTrack (hazır, baseline) | **0.257** | 0.490 | 945 | **23481** | 29575 |
| v1 – Sabit tampon %30 | 0.229 | 0.514 | 845 | 26920 | 28310 |
| v1 – Adaptif tampon k=3 | 0.243 | 0.503 | 877 | 25035 | 29096 |
| v1 – Adaptif tampon k=5 | 0.234 | 0.505 | 882 | 25976 | 28841 |
| v1 – Adaptif tampon k=8 | 0.223 | 0.498 | 858 | 27060 | 28542 |
| **KN-ByteTrack v2 – Sabit %30** | 0.243 | **0.523** | **727** | 25536 | **28750** |
| KN-ByteTrack v2 – Adaptif k=3 | 0.250 | 0.506 | 848 | 24443 | 29235 |
| KN-ByteTrack v2 – Adaptif k=5 | 0.245 | 0.507 | 820 | 24934 | 29123 |

**KN-ByteTrack** (`trackers/kn_bytetrack.py`): ByteTrack'in eşleştirme adımında kutulara tampon ekleyerek küçük nesnelerde kaybolan örtüşmeyi geri kazandırır.

**Gözlemler:**
- **v1** (tampon bütün izlere): ID değişimi azaldı, IDF1 arttı; ancak onaylanmamış izler de büyüdüğü için gürültü yeni iz olarak onaylandı ve FP arttı.
- **v2** (tampon yalnızca onaylanmış izlere): Her ayarda v1'den daha iyi. Sabit %30 tamponla ID değişimi **945 → 727 (%23 azalma)**, IDF1 **0.490 → 0.523**.
- MOTA'da baseline'ın biraz altında kalındı (0.257 → 0.243–0.250); sebep artan FP. Sonraki adım: yeni iz onay eşiğinin ayarlanması.
- Adaptif tampon MOTA'da, sabit tampon kimlik korumada (IDF1, ID değişimi) daha iyi; ikisi arasında ödünleşim var.
