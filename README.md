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
- [ ] Standart ByteTrack ile takip ve ölçüm (baseline)
- [ ] KN-ByteTrack geliştirme ve karşılaştırma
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
