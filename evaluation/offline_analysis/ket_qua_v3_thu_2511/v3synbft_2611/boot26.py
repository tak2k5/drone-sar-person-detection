"""25/11: bootstrap theo actor nhanh cho test NOMAD 10-50 m: ghép cặp từng ảnh một lần (như COCO, IoU 0.5, tối đa 100 box/ảnh),
rồi mỗi lần lấy mẫu lại chỉ cộng danh sách (điểm, đúng/sai) và số người của các ảnh được chọn (có lặp).
python3 boot25.py <r25 dir> <n>"""
import sys as _s; _s.path.insert(0, ".")
import gzip, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import fa26_common as C
import fa26_t5 as T

R, NB = Path(sys.argv[1]), int(sys.argv[2])
F = {"Lad": "test/ket_qua_Lfin4thad/test_Lfin4thad", "Lms": "test/ket_qua_Lfin4thadms/test_Lfin4thadms",
     "nb": "test/ket_qua_T13nb/test_T13nbswa", "nbs1": "test/ket_qua_T13nbs1/test_T13nbs1swa",
     "syn": "syn/ket_qua_V3syn/test_V3synswa", "ft": "ft/test_V3synbftswa", "Ld4v": "test/ket_qua_Ld4v/test_Ld4v", "Ld4s1v": "test/ket_qua_Ld4s1v/test_Ld4s1v"}
SYS = {"V2": ["Ld4v", "Ld4s1v"], "V3a": ["Lad", "Lms", "nb", "ft"], "V3": ["Lad", "Lms", "nb", "syn"]}
L = {k: json.load(gzip.open(R / f"{F[k]}_nomad.json.gz")) for k in F if k != "nbs1" or True}
gt = L["nb"]["gt"]
ids = set(T.nomad_ids(gt, (10, 30, 50)))
G, GC = defaultdict(list), defaultdict(list)
for a in gt["annotations"]:
    if a["image_id"] in ids:
        (GC if a.get("iscrowd") else G)[a["image_id"]].append(a["bbox"])


def iou(b, g, crowd=False):
    bx, by, bw, bh = b
    ix = max(0.0, min(bx + bw, g[0] + g[2]) - max(bx, g[0]))
    iy = max(0.0, min(by + bh, g[1] + g[3]) - max(by, g[1]))
    i = ix * iy
    return i / (bw * bh + 1e-12) if crowd else i / (bw * bh + g[2] * g[3] - i + 1e-12)


def per_image(dets):
    D = defaultdict(list)
    for d in dets:
        if d["image_id"] in ids:
            D[d["image_id"]].append(d)
    out = {}
    for i in ids:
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
                continue   # như COCO: khớp vùng iscrowd thì bỏ qua, không tính là sai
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


PK = {}
for name, mem in SYS.items():
    d = C.fuse_runs([L[k]["dets"] for k in mem])
    PK[name] = per_image(d)
    ref = C.coco_metrics(gt, d, img_ids=sorted(ids))["AP50"]
    print(name, "AP nhanh", round(ap(list(PK[name].values())), 2), "pycocotools", ref, flush=True)
by_actor = defaultdict(list)
for im in gt["images"]:
    if im["id"] in ids:
        by_actor[im["actor"]].append(im["id"])
actors = sorted(by_actor)
rng = random.Random(0)
D = {"V3-V2": [], "V3-V3a": [], "V3a-V2": []}
for b in range(NB):
    pick = [rng.choice(actors) for _ in actors]
    sel = [i for a in pick for i in by_actor[a]]
    v = {n: ap([PK[n][i] for i in sel]) for n in PK}
    D["V3-V2"].append(v["V3"] - v["V2"]); D["V3-V3a"].append(v["V3"] - v["V3a"]); D["V3a-V2"].append(v["V3a"] - v["V2"])
res = {}
for k, x in D.items():
    x = np.sort(np.array(x))
    res[k] = {"ci95": [round(float(np.quantile(x, 0.025)), 2), round(float(np.quantile(x, 0.975)), 2)],
              "p_le0": round(float((x <= 0).mean()), 4), "n": NB, "actors": len(actors)}
print(json.dumps(res, ensure_ascii=False))
json.dump(res, open("../boot26.json", "w"), indent=1)
