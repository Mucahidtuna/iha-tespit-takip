"""
KN-ByteTrack: Küçük nesnelere duyarlı ByteTrack.

ByteTrack, ardışık karelerdeki kutuları örtüşme oranına (IoU) bakarak eşleştirir.
İHA görüntülerinde nesneler çok küçük olduğu için birkaç piksellik kayma bile
IoU'yu sıfıra düşürür ve nesnenin takip numarası (ID) değişir.

KN-ByteTrack, eşleştirmeden önce kutuları büyütür (tampon ekler), böylece küçük
kutular kayma olsa bile örtüşmeye devam eder.

Sürümler:
  v1 (KNByteTrackerV1): Bütün izlere tampon uygular.
      Sonuç: ID değişimi azaldı ama yanlış alarm (FP) arttı, çünkü onaylanmamış
      (yeni, şüpheli) izler de büyüyüp gürültüyle eşleşerek onaylandı.
  v2 (KNByteTracker):   Tamponu SADECE onaylanmış izlere uygular.
      Onaylanmamış izler normal IoU ile eşleşir. Böylece takip edilen nesnelerin
      kimliği korunurken gürültünün yeni iz olarak onaylanması kolaylaşmaz.

Tampon modları:
  - Sabit:   k=None  -> her kutu b_max oranında büyütülür.
  - Adaptif: k=sayı  -> oran = k / sqrt(kutu alanı), en fazla b_max.
             Küçük kutular çok, büyük kutular az büyütülür.

Ultralytics 8.4.231 ile denenmiştir (BYTETracker.get_dists metodu ezilir).
"""

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.utils import matching


def iou_xyxy(a, b):
    """İki kutu listesi arasındaki IoU matrisi. Kutular (x1, y1, x2, y2)."""
    gen = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    yuk = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    kes = gen * yuk
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / (alan_a[:, None] + alan_b[None, :] - kes + 1e-9)


def tampon_ekle(xyxy, k, b_max):
    """Kutuları büyüt. k=None ise sabit oran (b_max), değilse boyuta göre adaptif."""
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    if k is None:
        b = np.full_like(w, b_max)
    else:
        b = np.clip(k / np.sqrt(np.maximum(w * h, 1.0)), 0.0, b_max)
    return np.stack([xyxy[:, 0] - b * w, xyxy[:, 1] - b * h,
                     xyxy[:, 2] + b * w, xyxy[:, 3] + b * h], axis=1)


class KNByteTrackerV1(BYTETracker):
    """v1: Tamponu bütün izlere uygular (karşılaştırma için tutuluyor)."""
    k = 3.0
    b_max = 0.5

    def get_dists(self, tracks, detections):
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)
        a = tampon_ekle(np.array([t.xyxy for t in tracks]), self.k, self.b_max)
        b = tampon_ekle(np.array([d.xyxy for d in detections]), self.k, self.b_max)
        dists = 1.0 - iou_xyxy(a, b)
        if self.args.fuse_score:
            dists = matching.fuse_score(dists, detections)
        return dists


class KNByteTracker(KNByteTrackerV1):
    """v2 (nihai): Tamponu sadece onaylanmış izlere uygular.

    Varsayılan ayar: sabit %30 tampon (deneylerde en düşük ID değişimi).
    Adaptif kullanım için k değeri verin, örn. k=3.0, b_max=0.5.
    """
    k = None
    b_max = 0.3

    def get_dists(self, tracks, detections):
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)
        a = np.array([t.xyxy for t in tracks])
        b = np.array([d.xyxy for d in detections])

        normal = 1.0 - iou_xyxy(a, b)
        tamponlu = 1.0 - iou_xyxy(tampon_ekle(a, self.k, self.b_max),
                                  tampon_ekle(b, self.k, self.b_max))

        onayli = np.array([t.is_activated for t in tracks])
        dists = np.where(onayli[:, None], tamponlu, normal)

        if self.args.fuse_score:
            dists = matching.fuse_score(dists, detections)
        return dists


def varyant(Taban, k, b_max):
    """Farklı k / b_max ayarlarıyla yeni bir takipçi sınıfı üret."""
    return type(f"{Taban.__name__}_k{k}_b{b_max}", (Taban,), {"k": k, "b_max": b_max})
