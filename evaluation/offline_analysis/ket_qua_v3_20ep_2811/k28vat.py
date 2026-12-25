"""28/11 (Kiet ý 4), BẢN TEST (test đã mở cho các hệ này từ trước, chỉ để mô tả, không chọn gì): AP50 theo mức thấy x độ cao trên test NOMAD, cho các cặp so có/không synthetic; CI bootstrap theo actor.
Chấm nhanh theo ảnh, cùng luật bỏ qua của pycocotools (box khác mức thấy = vùng bỏ qua), kiểm vài ô với C.coco_metrics."""
import sys; sys.path.insert(0, ".")
import json, random
from collections import defaultdict
import numpy as np
import gzip
from pathlib import Path
import fa26_common as C, fa26_t5 as T
from lib import ap
R0 = Path("../../r25")
F = {"T13nb": "test/ket_qua_T13nb/test_T13nbswa", "T13nbs1": "test/ket_qua_T13nbs1/test_T13nbs1swa", "Lfin4thadms": "test/ket_qua_Lfin4thadms/test_Lfin4thadms",
     "ftS": "ft/test_V3synbftswa", "ad20S": "v20/test_V3ad20swa", "V3syn": "syn/ket_qua_V3syn/test_V3synswa"}
E = {k: json.load(gzip.open(R0 / f"{v}_nomad.json.gz")) for k, v in F.items()}
assert len({e["gt_md5"] for e in E.values()}) == 1
gt = E["T13nb"]["gt"]
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
ALTS = (10, 30, 50, 70, 90)
VIS = (20, 40, 70, 100)
IM = {im["id"]: im for im in gt["images"] if im.get("distance_m") in ALTS}
GTS = defaultdict(list)
for a in gt["annotations"]:
    if a["image_id"] in IM:
        GTS[a["image_id"]].append(a)
by_actor = defaultdict(list)
for i, im in IM.items():
    by_actor[im["actor"]].append(i)
ACT = sorted(by_actor)
def iou(b, g, crowd):
    ix = max(0.0, min(b[0] + b[2], g[0] + g[2]) - max(b[0], g[0])); iy = max(0.0, min(b[1] + b[3], g[1] + g[3]) - max(b[1], g[1]))
    i = ix * iy
    return i / (b[2] * b[3] + 1e-12) if crowd else i / (b[2] * b[3] + g[2] * g[3] - i + 1e-12)
def per_image(dets, v):
    D = defaultdict(list)
    for d in dets:
        if d["image_id"] in IM:
            D[d["image_id"]].append(d)
    out = {}
    for i in IM:
        gs = sorted(GTS.get(i, []), key=lambda a: (bool(a.get("iscrowd")) or a.get("vis") != v))
        ign = [bool(a.get("iscrowd")) or a.get("vis") != v for a in gs]
        cr = ign   # pycocotools: box bỏ qua = iscrowd 1 (IoU theo diện tích dự đoán, khớp lại nhiều lần)
        used = [False] * len(gs); rec = []
        for d in sorted(D.get(i, []), key=lambda d: -d["score"])[:100]:
            best, m = 0.5 - 1e-10, -1
            for j, g in enumerate(gs):
                if used[j] and not cr[j]:
                    continue
                if m > -1 and not ign[m] and ign[j]:
                    break
                u = iou(d["bbox"], g["bbox"], cr[j])
                if u < best:
                    continue
                best, m = u, j
            if m == -1:
                rec.append((d["score"], False))
            elif not ign[m]:
                used[m] = True; rec.append((d["score"], True))
            else:
                used[m] = True
        out[i] = (np.array([r[0] for r in rec], float), np.array([r[1] for r in rec], bool), sum(1 for x in ign if not x))
    return out
def det(n):
    return C.fuse_runs([E[m]["dets"] for m in n]) if isinstance(n, tuple) else E[n]["dets"]
SYS = {"T13nb": "T13nb", "V3syn": "V3syn",
       "V3": ("ad20S", "Lfin4thadms", "T13nb", "ftS"), "V3_khong_syn_4": ("ad20S", "Lfin4thadms", "T13nb", "T13nbs1"),
       "V3_khong_syn_3": ("ad20S", "Lfin4thadms", "T13nb")}
PAIRS = [("V3syn", "T13nb", "syn nguyên, 8 ep từ COCO"), ("V3", "V3_khong_syn_4", "hệ: thành viên synbft thay bằng T13nbs1"),
         ("V3", "V3_khong_syn_3", "hệ: bỏ thành viên synthetic")]
DETS = {k: det(n) for k, n in SYS.items()}
PK = {(k, v): per_image(DETS[k], v) for k in SYS for v in VIS}
GROUPS = {f"{a}m": (a,) for a in ALTS} | {"10-50m": (10, 30, 50), "70-90m": (70, 90)}
def cell(pk, sel):
    packs = [pk[i] for i in sel]
    return ap(packs) if sum(p[2] for p in packs) else None
res = {"n_gt": {}, "ap": {}, "pairs": {}}
for g, al in GROUPS.items():
    for v in VIS:
        sel = [i for i in IM if IM[i]["distance_m"] in al]
        res["n_gt"][f"{g}|v{v}"] = int(sum(PK[("T13nb", v)][i][2] for i in sel))
        for k in SYS:
            res["ap"].setdefault(k, {})[f"{g}|v{v}"] = cell(PK[(k, v)], sel)
# kiểm với pycocotools vài ô
for k, g, v in (("T13nb", "10-50m", 20), ("V3", "30m", 40), ("V3syn", "70-90m", 100)):
    kk = k
    ref = C.coco_metrics(gt, DETS[kk], img_ids=[i for i in IM if IM[i]["distance_m"] in GROUPS[g]], ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)["AP50"]
    print("kiểm", k, g, v, round(res["ap"][kk][f"{g}|v{v}"], 2), ref, flush=True)
    assert abs(res["ap"][kk][f"{g}|v{v}"] - ref) < 0.05
rng = random.Random(0)
boots = [[i for a in [rng.choice(ACT) for _ in ACT] for i in by_actor[a]] for _ in range(NB)]
for a_, b_, why in PAIRS:
    R = {}
    for g, al in GROUPS.items():
        for v in VIS:
            key = f"{g}|v{v}"
            if not res["n_gt"][key]:
                continue
            pa, pb = PK[(a_, v)], PK[(b_, v)]
            xs = []
            for sel in boots:
                s2 = [i for i in sel if IM[i]["distance_m"] in al]
                ca, cb = cell(pa, s2), cell(pb, s2)
                if ca is not None:
                    xs.append(ca - cb)
            xs = np.array(xs)
            R[key] = {"d": round(res["ap"][a_][key] - res["ap"][b_][key], 2), "ci": [round(float(np.quantile(xs, .025)), 2), round(float(np.quantile(xs, .975)), 2)],
                      "p_le0": round(float((xs <= 0).mean()), 3)}
    res["pairs"][f"{a_}-{b_}"] = {"mo_ta": why, **R}
    print(a_, "-", b_, flush=True)
res["meta"] = {"actors": len(ACT), "boot": NB, "systems": {k: list(n) if isinstance(n, tuple) else n for k, n in SYS.items()}}
json.dump(res, open("../k28vat.json", "w"), indent=1)
