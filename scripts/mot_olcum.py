"""
VisDrone-MOT üzerinde takip başarısını ölçen yardımcı fonksiyonlar.

Ölçütler:
  MOTA        = 1 - (FN + FP + ID değişimi) / toplam gerçek kutu   (CLEAR MOT)
  IDF1        = 2 * IDTP / (gerçek kutu + tahmin kutusu)
  ID değişimi = bir gerçek nesnenin eşleştiği takip numarasının değişme sayısı

Eşleştirme eşiği IoU >= 0.5.
Değerlendirme VisDrone-MOT'un resmi 5 sınıfı üzerinde yapılır:
pedestrian, car, van, truck, bus.

Not: VisDrone'un resmi araç kiti "yoksayılan bölgeleri" özel olarak ele alır;
bu kod almaz. Bu yüzden sayılar resmi puanla birebir aynı olmayabilir, ancak
bütün takipçiler aynı kodla ölçüldüğü için karşılaştırma adildir.
"""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

GT_SINIFLAR = [1, 4, 5, 6, 9]      # VisDrone etiket numaraları: pedestrian, car, van, truck, bus
MODEL_SINIFLAR = [0, 3, 4, 5, 8]   # aynı sınıfların YOLO modelimizdeki numaraları


def gt_oku(yol):
    """VisDrone-MOT etiket dosyasını oku -> satırlar [kare, id, x, y, w, h]."""
    a = np.loadtxt(yol, delimiter=",", ndmin=2)
    a = a[(a[:, 6] == 1) & np.isin(a[:, 7], GT_SINIFLAR)]
    return a[:, :6]


def iou_matrisi(a, b):
    """İki kutu listesi arasındaki IoU matrisi. Kutular (x, y, w, h)."""
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    gen = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    yuk = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    kes = gen * yuk
    return kes / (a[:, 2:3] * a[:, 3:4] + (b[:, 2] * b[:, 3])[None] - kes + 1e-9)


def olc(gt, tahmin, esik=0.5):
    """gt ve tahmin: satırları [kare, id, x, y, w, h] olan diziler."""
    fn = fp = idsw = 0
    onceki = {}                  # gerçek nesne -> en son eşleştiği takip numarası
    cift = defaultdict(int)      # (gerçek id, takip id) -> birlikte görüldükleri kare sayısı
    kareler = np.union1d(gt[:, 0], tahmin[:, 0])
    for k in kareler:
        G = gt[gt[:, 0] == k]
        P = tahmin[tahmin[:, 0] == k]
        if len(G) == 0:
            fp += len(P)
            continue
        if len(P) == 0:
            fn += len(G)
            continue
        M = iou_matrisi(G[:, 2:6], P[:, 2:6])
        for i, j in zip(*np.where(M >= esik)):
            cift[(G[i, 1], P[j, 1])] += 1

        # 1) Önceki eşleşme hâlâ geçerliyse koru
        eslesme = {}
        p_sira = {pid: j for j, pid in enumerate(P[:, 1])}
        for i, gid in enumerate(G[:, 1]):
            j = p_sira.get(onceki.get(gid))
            if j is not None and M[i, j] >= esik and j not in eslesme.values():
                eslesme[i] = j
        # 2) Kalanları Macar algoritmasıyla eşleştir
        kalan_g = [i for i in range(len(G)) if i not in eslesme]
        kalan_p = [j for j in range(len(P)) if j not in eslesme.values()]
        if kalan_g and kalan_p:
            alt = M[np.ix_(kalan_g, kalan_p)]
            r, c = linear_sum_assignment(-alt)
            for a, b in zip(r, c):
                if alt[a, b] >= esik:
                    eslesme[kalan_g[a]] = kalan_p[b]
        # 3) Say
        for i, j in eslesme.items():
            gid, pid = G[i, 1], P[j, 1]
            if gid in onceki and onceki[gid] != pid:
                idsw += 1
            onceki[gid] = pid
        fn += len(G) - len(eslesme)
        fp += len(P) - len(eslesme)

    # IDF1: her gerçek nesneye en çok örtüştüğü tek bir takip numarası ata
    idtp = 0
    if len(tahmin):
        g_ids, p_ids = np.unique(gt[:, 1]), np.unique(tahmin[:, 1])
        gi = {g: i for i, g in enumerate(g_ids)}
        pi = {p: j for j, p in enumerate(p_ids)}
        C = np.zeros((len(g_ids), len(p_ids)))
        for (g, p), n in cift.items():
            C[gi[g], pi[p]] = n
        r, c = linear_sum_assignment(-C)
        idtp = C[r, c].sum()
    return dict(gt=len(gt), tahmin=len(tahmin), fn=fn, fp=fp, idsw=idsw, idtp=idtp)


def ozet(s):
    """Sayımlardan MOTA ve IDF1 hesapla."""
    mota = 1 - (s["fn"] + s["fp"] + s["idsw"]) / s["gt"]
    idf1 = 2 * s["idtp"] / (s["gt"] + s["tahmin"])
    return mota, idf1


def takipci_olustur(TakipSinifi, ayar):
    """Ultralytics sürümüne göre takipçiyi oluştur."""
    try:
        return TakipSinifi(ayar, frame_rate=30)   # eski sürümler
    except TypeError:
        return TakipSinifi(ayar)                  # 8.4 ve sonrası


def takip_et(TakipSinifi, kareler, ayar):
    """Kaydedilmiş tespitler (her kare için ultralytics Boxes) üzerinde takipçiyi çalıştır."""
    takipci = takipci_olustur(TakipSinifi, ayar)
    satirlar = []
    for k, b in enumerate(kareler, start=1):
        b = b[np.isin(b.cls, MODEL_SINIFLAR)]
        for x1, y1, x2, y2, iz_id, *_ in takipci.update(b):
            satirlar.append([k, iz_id, x1, y1, x2 - x1, y2 - y1])
    return np.array(satirlar).reshape(-1, 6)
