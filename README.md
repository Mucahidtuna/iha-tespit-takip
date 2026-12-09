\# İHA Görüntülerinde Gerçek Zamanlı Nesne Tespiti ve Takibi



Sivil arama-kurtarma ve trafik izleme için İHA videolarındaki insan ve araçları

tespit eden (YOLOv8s) ve takip eden (ByteTrack) bir sistem.



\*\*Danışman:\*\* Dr. Öğr. Üyesi Ayşe KALE

\*\*Ekip:\*\* Mücahid Rasül Tuna, Volkan Atayolu

\*\*Dönem:\*\* 2026–2027 Güz (Tasarım Projesi)



\## Amaç

\- VisDrone veri setinde 10 sınıfın tespiti (YOLOv8s)

\- Tespit edilen nesnelerin çoklu takibi (ByteTrack)

\- Küçük nesnelerde takip başarısını artıran kendi yöntemimiz: \*\*KN-ByteTrack\*\*



\## Klasör Yapısı

| Klasör | İçerik |

|---|---|

| `scripts/` | Eğitim, değerlendirme ve çalıştırma betikleri |

| `trackers/` | KN-ByteTrack (kendi takip algoritmamız) |

| `results/` | Deney sonuçları, grafikler ve tablolar |



\## Yol Haritası (Güz)

\- \[x] Depo ve proje yapısı

\- \[ ] YOLOv8s modelinin VisDrone üzerinde eğitimi

\- \[ ] Standart ByteTrack ile takip ve ölçüm (baseline)

\- \[ ] KN-ByteTrack geliştirme ve karşılaştırma

\- \[ ] Sonuçların rapora eklenmesi

