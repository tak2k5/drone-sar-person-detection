"""COCO-style AP (maxDets 100, iscrowd = vùng bỏ qua) theo ảnh, gộp theo nhóm, bootstrap theo actor."""
import json, gzip, pickle
import numpy as np
from collections import defaultdict

SP = "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad"


def iou_m(d, g, crowd):
    out = np.zeros(len(g))
    dx0, dy0, dx1, dy1 = d[0], d[1], d[0] + d[2], d[1] + d[3]
    for j, (b, c) in enumerate(zip(g, crowd)):
        ix = min(dx1, b[0] + b[2]) - max(dx0, b[0]); iy = min(dy1, b[1] + b[3]) - max(dy0, b[1])
        if ix <= 0 or iy <= 0:
            continue
        i = ix * iy
        out[j] = i / (d[2] * d[3]) if c else i / (d[2] * d[3] + b[2] * b[3] - i)
    return out


def per_image(ims, gts, preds, thr=0.5, keep_gt=None, maxdet=100):
    """ims: {iid: im}; gts: {iid: [ann]}; preds: {iid: [det]}. keep_gt(ann) False -> GT thành vùng bỏ qua.
    Trả {iid: (score, tp, ign, n_gt, gt_matched_idx_list, det_iou)}"""
    res = {}
    for iid in ims:
        g0 = gts.get(iid, [])
        g = []
        for a in g0:
            c = a["iscrowd"] or (keep_gt is not None and not keep_gt(a))
            g.append((a, 1 if c else 0))
        g.sort(key=lambda t: t[1])
        gb = [t[0]["bbox"] for t in g]; gc = [t[1] for t in g]
        n_gt = sum(1 for c in gc if not c)
        ds = sorted(preds.get(iid, []), key=lambda d: -d["score"])[:maxdet]
        matched = np.zeros(len(g), bool)
        sc, tp, ign, mi = [], [], [], []
        for d in ds:
            ious = iou_m(d["bbox"], gb, gc) if g else np.zeros(0)
            best, bj = thr - 1e-10, -1
            for j in range(len(g)):
                if matched[j] and not gc[j]:
                    continue
                if bj > -1 and not gc[bj] and gc[j]:
                    break
                if ious[j] < best:
                    continue
                best, bj = ious[j], j
            sc.append(d["score"])
            if bj == -1:
                tp.append(0); ign.append(0); mi.append(-1)
            else:
                if not gc[bj]:
                    matched[bj] = True
                tp.append(0 if gc[bj] else 1); ign.append(1 if gc[bj] else 0); mi.append(bj)
        res[iid] = (np.array(sc, float), np.array(tp, int), np.array(ign, int), n_gt,
                    [t[0] for t in g], np.array(mi, int))
    return res


def ap_parts(parts):
    if not parts:
        return float("nan")
    sc = np.concatenate([p[0] for p in parts]); tp = np.concatenate([p[1] for p in parts])
    ig = np.concatenate([p[2] for p in parts]); n = sum(p[3] for p in parts)
    if n == 0:
        return float("nan")
    keep = ig == 0
    sc, tp = sc[keep], tp[keep]
    o = np.argsort(-sc, kind="mergesort")
    tp = tp[o]; fp = 1 - tp
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    rc = ctp / n; pc = ctp / np.maximum(ctp + cfp, 1e-12)
    if len(pc):
        pc = np.maximum.accumulate(pc[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rc, rs, side="left")
    pc0 = np.append(pc, 0.0)
    q = pc0[np.minimum(idx, len(pc))]
    return 100 * q.mean()


def max_recall(parts):
    n = sum(p[3] for p in parts)
    return 100 * sum(int(p[1].sum()) for p in parts) / max(n, 1)


def load_test():
    L = pickle.load(open(f"{SP}/ev/lab/nomad_lab.pkl", "rb"))
    t = L["clean"]["test"]
    ims = {im["id"]: im for im in t["images"]}
    gts = defaultdict(list)
    for a in t["annotations"]:
        gts[a["image_id"]].append(a)
    return ims, gts, L


def load_preds(path):
    op = gzip.open if str(path).endswith(".gz") else open
    d = json.load(op(path))
    dets = d["dets"] if isinstance(d, dict) else d
    pr = defaultdict(list)
    for x in dets:
        pr[x["image_id"]].append(x)
    return pr


def boot_diff(byA, byB, actors, B=2000, seed=0):
    """byX: {actor: [parts]}. Bootstrap theo actor, cùng mẫu cho A và B."""
    rng = np.random.default_rng(seed)
    ra, rb, dd = [], [], []
    for _ in range(B):
        s = rng.choice(actors, len(actors), replace=True)
        a = ap_parts([p for x in s for p in byA[x]]); b = ap_parts([p for x in s for p in byB[x]])
        ra.append(a); rb.append(b); dd.append(a - b)
    dd = np.array(dd)
    return dict(ci_a=np.percentile(ra, [2.5, 97.5]).round(1).tolist(), ci_b=np.percentile(rb, [2.5, 97.5]).round(1).tolist(),
                ci_d=np.percentile(dd, [2.5, 97.5]).round(1).tolist(), p_le0=float((dd <= 0).mean()), sd_d=float(dd.std()))
