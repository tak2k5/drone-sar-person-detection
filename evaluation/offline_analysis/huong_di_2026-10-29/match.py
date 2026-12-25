"""AP kiểu COCO với tiêu chí khớp tuỳ chọn: IoU ở nhiều ngưỡng, hoặc "trúng tâm" (tâm người nằm trong box, box không quá to)."""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/an5")
from evlib import *  # noqa: F401,F403  (ap_parts, load_test, load_preds, boot_diff, SP)
import numpy as np


def _iou_iod(d, b):
    ix = min(d[0] + d[2], b[0] + b[2]) - max(d[0], b[0]); iy = min(d[1] + d[3], b[1] + b[3]) - max(d[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0, 0.0
    i = ix * iy
    return i / (d[2] * d[3] + b[2] * b[3] - i), i / max(d[2] * d[3], 1e-9)


def sim_iou(thr):
    def f(d, b, crowd, s):
        iou, iod = _iou_iod(d, b)
        v = iod if crowd else iou
        return v if v >= thr else -1.0
    return f


def sim_center(cap_min_1920=32 * 32, cap_mult=4.0):
    """Khớp khi tâm người nằm trong box dự đoán, hoặc tâm box dự đoán nằm trong box người,
    và diện tích box dự đoán không quá max(cap_mult × diện tích người, cap_min). Vùng bỏ qua: tâm box dự đoán nằm trong vùng."""
    def f(d, b, crowd, s):
        dcx, dcy = d[0] + d[2] / 2, d[1] + d[3] / 2
        gcx, gcy = b[0] + b[2] / 2, b[1] + b[3] / 2
        d_in_g = b[0] <= dcx <= b[0] + b[2] and b[1] <= dcy <= b[1] + b[3]
        if crowd:
            return 1.0 if d_in_g else -1.0
        g_in_d = d[0] <= gcx <= d[0] + d[2] and d[1] <= gcy <= d[1] + d[3]
        if not (d_in_g or g_in_d):
            return -1.0
        if d[2] * d[3] > max(cap_mult * b[2] * b[3], cap_min_1920 * s * s):
            return -1.0
        iou, _ = _iou_iod(d, b)
        return iou + 1e-6  # ưu tiên người có IoU cao hơn khi nhiều người cùng đạt
    return f


def per_image_sim(ims, gts, preds, sim, keep_gt=None, maxdet=100):
    """Giống evlib.per_image nhưng tiêu chí khớp là sim(d, b, crowd, scale) >= 0."""
    res = {}
    for iid, im in ims.items():
        s = im["width"] / 1920.0
        g = []
        for a in gts.get(iid, []):
            c = a["iscrowd"] or (keep_gt is not None and not keep_gt(a))
            g.append((a, 1 if c else 0))
        g.sort(key=lambda t: t[1])
        gb = [t[0]["bbox"] for t in g]; gc = [t[1] for t in g]
        n_gt = sum(1 for c in gc if not c)
        ds = sorted(preds.get(iid, []), key=lambda d: -d["score"])[:maxdet]
        matched = np.zeros(len(g), bool)
        sc, tp, ign, mi = [], [], [], []
        for d in ds:
            best, bj = -0.5, -1
            for j in range(len(g)):
                if matched[j] and not gc[j]:
                    continue
                if bj > -1 and not gc[bj] and gc[j]:
                    break
                v = sim(d["bbox"], gb[j], gc[j], s)
                if v < 0 or v < best:
                    continue
                best, bj = v, j
            sc.append(d["score"])
            if bj == -1:
                tp.append(0); ign.append(0); mi.append(-1)
            else:
                if not gc[bj]:
                    matched[bj] = True
                tp.append(0 if gc[bj] else 1); ign.append(1 if gc[bj] else 0); mi.append(bj)
        res[iid] = (np.array(sc, float), np.array(tp, int), np.array(ign, int), n_gt, [t[0] for t in g], np.array(mi, int))
    return res


def recall_at_fppi(parts, n_img, fppi=0.1):
    sc = np.concatenate([p[0] for p in parts]); tp = np.concatenate([p[1] for p in parts]); ig = np.concatenate([p[2] for p in parts])
    n = sum(p[3] for p in parts); k = ig == 0; sc, tp = sc[k], tp[k]
    o = np.argsort(-sc, kind="mergesort"); tp = tp[o]; ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    idx = np.searchsorted(cfp, fppi * n_img, side="right") - 1
    return 100 * (ctp[idx] / n if idx >= 0 and n else 0)


def no_bg(ims, gts, preds, thr=0.1):
    """Bỏ mọi box không chạm người nào (IoU < thr với mọi box người, kể cả vùng bỏ qua)."""
    out = {}
    for i in ims:
        g = gts.get(i, [])
        out[i] = [d for d in preds.get(i, []) if any(_iou_iod(d["bbox"], a["bbox"])[0] >= thr for a in g)]
    return out
