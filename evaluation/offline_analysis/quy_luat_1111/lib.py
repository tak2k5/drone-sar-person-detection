import json, gzip, numpy as np, pandas as pd
from collections import defaultdict
SP = "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad"
RUNS = {"L": f"{SP}/kqL/z/ket_qua_Lp2tnd", "Ld2": f"{SP}/k0909b/ld2/ket_qua_Ld2", "Ld2s1": f"{SP}/k1011/s2/ket_qua_Ld2s1",
        "Ld3": f"{SP}/k0909b/ld3/ket_qua_Ld3", "Ld3s1": f"{SP}/k1011/s3/ket_qua_Ld3s1"}


def iou(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b): return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    i = iw * ih
    return i / (a[:, 2:3] * a[:, 3:4] + (b[:, 2] * b[:, 3])[None] - i + 1e-9)


def load_eval(path):
    e = json.load(gzip.open(path))
    return e


def match(gt, dets, thr=0.5):
    """COCO-style greedy matching per image at IoU thr. Returns (gt_rows, det_rows).
    gt_rows: ann_id -> matched score (nan if unmatched); det_rows: list of (image_id, score, tp, ignore, best_iou)."""
    G = defaultdict(list)
    for a in gt["annotations"]:
        G[a["image_id"]].append(a)
    D = defaultdict(list)
    for d in dets:
        D[d["image_id"]].append(d)
    gscore, drows = {}, []
    for im in gt["images"]:
        i = im["id"]; g = G.get(i, []); d = sorted(D.get(i, []), key=lambda x: -x["score"])
        real = [a for a in g if not a.get("iscrowd")]; ign = [a for a in g if a.get("iscrowd")]
        for a in real: gscore[a["id"]] = np.nan
        M = iou([x["bbox"] for x in d], [a["bbox"] for a in real]); Mi = iou([x["bbox"] for x in d], [a["bbox"] for a in ign])
        used = set()
        for t, x in enumerate(d):
            best, bj = thr, -1
            for j in range(len(real)):
                if j in used: continue
                if M[t, j] >= best: best, bj = M[t, j], j
            mx = float(M[t].max()) if len(real) else 0.0
            if bj >= 0:
                used.add(bj); gscore[real[bj]["id"]] = x["score"]; drows.append((i, x["score"], 1, 0, mx, x["bbox"]))
            else:
                ig = bool(len(ign) and (Mi[t] >= thr).any())
                drows.append((i, x["score"], 0, int(ig), mx, x["bbox"]))
    return gscore, drows


def ap_from(gscores, fp_scores):
    """AP (101-pt COCO interpolation) given per-GT matched score (nan = missed) and list of FP scores."""
    gs = np.asarray(gscores, float); n = len(gs)
    if n == 0: return np.nan
    tp = gs[~np.isnan(gs)]
    s = np.concatenate([tp, np.asarray(fp_scores, float)]); lab = np.concatenate([np.ones(len(tp)), np.zeros(len(fp_scores))])
    o = np.argsort(-s, kind="mergesort"); lab = lab[o]
    ctp = np.cumsum(lab); cfp = np.cumsum(1 - lab)
    rec = ctp / n; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    for k in range(len(prec) - 2, -1, -1): prec[k] = max(prec[k], prec[k + 1])
    rs = np.linspace(0, 1, 101); idx = np.searchsorted(rec, rs, side="left")
    return float(np.mean([prec[k] if k < len(prec) else 0 for k in idx]) * 100)
