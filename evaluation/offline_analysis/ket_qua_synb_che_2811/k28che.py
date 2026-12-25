"""28/11: V3synbche theo luật goi_synb_che_2811 (README). A: model đơn SWA so với V3synbft SWA trên val NOMAD 10-50 m, ô v20+40 gộp,
v100, chênh (v20+40) - (v100), TN; bootstrap theo actor 2000. B: thay V3synbft SWA trong V3 (61.84, TN 20). Thêm bảng mức thấy x độ cao."""
import sys; sys.path.insert(0, ".")
import json, random
from collections import defaultdict
import numpy as np
from lib import E, gt, C, T, ap
import tn as TNm
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
out = {"single": {}, "system": {}}
for r in ("cheS", "cheL", "ftS"):
    out["single"][r] = TNm.sysm([r]); print("single", r, out["single"][r], flush=True)
V3 = ["ad20S", "Lfin4thadms", "T13nb", "ftS"]
out["system"]["V3"] = TNm.sysm(V3); print("V3", out["system"]["V3"], flush=True)
for n in ("cheS", "cheL"):
    out["system"][n] = TNm.sysm([n if m == "ftS" else m for m in V3]); print("V3 thay", n, out["system"][n], flush=True)
# A: các ô mức thấy, bộ chấm nhanh như k28va (bỏ qua = iscrowd của pycocotools)
ALTS = (10, 30, 50, 70, 90)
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
def per_image(dets, vs):
    D = defaultdict(list)
    for d in dets:
        if d["image_id"] in IM:
            D[d["image_id"]].append(d)
    res = {}
    for i in IM:
        gs = sorted(GTS.get(i, []), key=lambda a: (bool(a.get("iscrowd")) or a.get("vis") not in vs))
        ign = [bool(a.get("iscrowd")) or a.get("vis") not in vs for a in gs]
        used = [False] * len(gs); rec = []
        for d in sorted(D.get(i, []), key=lambda d: -d["score"])[:100]:
            best, m = 0.5 - 1e-10, -1
            for j, g in enumerate(gs):
                if used[j] and not ign[j]:
                    continue
                if m > -1 and not ign[m] and ign[j]:
                    break
                u = iou(d["bbox"], g["bbox"], ign[j])
                if u < best:
                    continue
                best, m = u, j
            if m == -1:
                rec.append((d["score"], False))
            elif not ign[m]:
                used[m] = True; rec.append((d["score"], True))
            else:
                used[m] = True
        res[i] = (np.array([r[0] for r in rec], float), np.array([r[1] for r in rec], bool), sum(1 for x in ign if not x))
    return res
CELLS = {"v20+40": (20, 40), "v20": (20,), "v40": (40,), "v70": (70,), "v100": (100,)}
GROUPS = {"10-50m": (10, 30, 50), "10m": (10,), "30m": (30,), "50m": (50,), "70-90m": (70, 90)}
PK = {(r, c): per_image(E[r]["dets"], vs) for r in ("cheS", "ftS") for c, vs in CELLS.items()}
def cell(pk, sel):
    p = [pk[i] for i in sel]
    return ap(p) if sum(x[2] for x in p) else None
sel_g = {g: [i for i in IM if IM[i]["distance_m"] in al] for g, al in GROUPS.items()}
pt = {g: {c: {r: cell(PK[(r, c)], sel_g[g]) for r in ("cheS", "ftS")} for c in CELLS} for g in GROUPS}
ref = C.coco_metrics(gt, E["cheS"]["dets"], img_ids=sel_g["10-50m"], ignore=lambda a: a.get("vis") not in (20, 40), skip_empty=True)["AP50"]
print("kiểm v20+40 10-50 cheS nhanh", round(pt["10-50m"]["v20+40"]["cheS"], 2), "pycocotools", ref, flush=True)
assert abs(pt["10-50m"]["v20+40"]["cheS"] - ref) < 0.05
rng = random.Random(0)
boots = [[i for a in [rng.choice(ACT) for _ in ACT] for i in by_actor[a]] for _ in range(NB)]
A = {}
for g, al in GROUPS.items():
    xs = defaultdict(list)
    for sel in boots:
        s2 = [i for i in sel if IM[i]["distance_m"] in al]
        dd = {}
        for c in CELLS:
            a_, b_ = cell(PK[("cheS", c)], s2), cell(PK[("ftS", c)], s2)
            if a_ is not None and b_ is not None:
                dd[c] = a_ - b_; xs[c].append(dd[c])
        if "v20+40" in dd and "v100" in dd:
            xs["occ-v100"].append(dd["v20+40"] - dd["v100"])
    A[g] = {}
    for k, x in xs.items():
        x = np.array(x)
        pd = (pt[g]["v20+40"]["cheS"] - pt[g]["v20+40"]["ftS"]) - (pt[g]["v100"]["cheS"] - pt[g]["v100"]["ftS"]) if k == "occ-v100" else pt[g][k]["cheS"] - pt[g][k]["ftS"]
        A[g][k] = {"d": round(pd, 2), "ci": [round(float(np.quantile(x, .025)), 2), round(float(np.quantile(x, .975)), 2)], "p_le0": round(float((x <= 0).mean()), 4)}
    print(g, {k: (v["d"], v["ci"]) for k, v in A[g].items()}, flush=True)
out["A_point"] = {g: {c: {r: (round(v, 2) if v is not None else None) for r, v in d.items()} for c, d in x.items()} for g, x in pt.items()}
out["A_boot"] = A; out["meta"] = {"actors": len(ACT), "boot": NB}
json.dump(out, open("../k28che.json", "w"), indent=1)
