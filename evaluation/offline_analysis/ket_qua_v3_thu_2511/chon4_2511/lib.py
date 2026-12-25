"""25/11 tối: chấm lại mọi run dòng COCO trên val NOMAD 10-50 m, ghép WBF (C.fuse_runs), AP50 nhanh theo ảnh (như boot25)."""
import gzip, json, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import fa26_common as C
import fa26_t5 as T

R = Path(__file__).resolve().parent.parent / "runs"
RUNS = sorted(p.name for p in R.iterdir())


def load(run):
    swa = (R / run / "eval_nomad_val_swa.json.gz").exists()
    e = json.load(gzip.open(R / run / ("eval_nomad_val_swa.json.gz" if swa else "eval_nomad_val.json.gz")))
    return e, swa


E, SWA = {}, {}
for r in RUNS:
    E[r], SWA[r] = load(r)
gt = E["T13nb"]["gt"]
for r, e in E.items():
    assert e["gt_md5"] == E["T13nb"]["gt_md5"], r
    assert e["meta"]["infer"] == "imgsz1920f", (r, e["meta"]["infer"])
ids = set(T.nomad_ids(gt, (10, 30, 50)))
G, GC = defaultdict(list), defaultdict(list)
for a in gt["annotations"]:
    if a["image_id"] in ids:
        (GC if a.get("iscrowd") else G)[a["image_id"]].append(a["bbox"])
DV = {r: [d for d in E[r]["dets"] if d["image_id"] in ids] for r in RUNS}
by_actor = defaultdict(list)
for im in gt["images"]:
    if im["id"] in ids:
        by_actor[im["actor"]].append(im["id"])
IDS = sorted(ids)


def iou(b, g, crowd=False):
    bx, by, bw, bh = b
    ix = max(0.0, min(bx + bw, g[0] + g[2]) - max(bx, g[0]))
    iy = max(0.0, min(by + bh, g[1] + g[3]) - max(by, g[1]))
    i = ix * iy
    return i / (bw * bh + 1e-12) if crowd else i / (bw * bh + g[2] * g[3] - i + 1e-12)


def per_image(dets):
    D = defaultdict(list)
    for d in dets:
        D[d["image_id"]].append(d)
    out = {}
    for i in IDS:
        ds = sorted(D.get(i, []), key=lambda d: -d["score"])[:100]
        gs, used, rec = G.get(i, []), set(), []
        for d in ds:
            best, bj = 0.5 - 1e-10, -1
            for j, g in enumerate(gs):
                if j in used:
                    continue
                u = iou(d["bbox"], g)
                if u >= best:
                    best, bj = u, j
            if bj >= 0:
                used.add(bj)
            elif any(iou(d["bbox"], g, True) >= 0.5 for g in GC.get(i, [])):
                continue
            rec.append((d["score"], bj >= 0))
        out[i] = (np.array([r[0] for r in rec], float), np.array([r[1] for r in rec], bool), len(gs))
    return out


def ap(packs):
    s = np.concatenate([p[0] for p in packs]); t = np.concatenate([p[1] for p in packs]); n = sum(p[2] for p in packs)
    o = np.argsort(-s, kind="mergesort"); t = t[o]
    tp = np.cumsum(t); fp = np.cumsum(~t)
    rc = tp / max(n, 1); pr = tp / np.maximum(tp + fp, 1e-12)
    pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
    q = np.zeros(101)
    for k, r in enumerate(np.linspace(0, 1, 101)):
        j = np.searchsorted(rc, r, side="left")
        q[k] = pr[j] if j < len(pr) else 0.0
    return 100 * q.mean()


def pack(members):
    d = DV[members[0]] if len(members) == 1 else C.fuse_runs([DV[m] for m in members])
    return per_image(d)
