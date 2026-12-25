import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
from collections import Counter

def iou1(d, b):
    ix = min(d[0]+d[2], b[0]+b[2]) - max(d[0], b[0]); iy = min(d[1]+d[3], b[1]+b[3]) - max(d[1], b[1])
    if ix <= 0 or iy <= 0: return 0.0
    i = ix*iy; return i/(d[2]*d[3]+b[2]*b[3]-i)

def analyze(name, ims, gts, pr, thr, sel_dist=(10, 30)):
    gt_cat = Counter(); gt_cat_v = defaultdict(Counter); fp_cat = Counter(); fp_loc = Counter(); n_img = 0
    fp_score = []
    for iid, im in ims.items():
        if im["distance_m"] not in sel_dist: continue
        n_img += 1
        g = [a for a in gts.get(iid, []) if not a["iscrowd"]]
        crowd = [a for a in gts.get(iid, []) if a["iscrowd"]]
        ds = sorted(pr.get(iid, []), key=lambda d: -d["score"])[:100]
        for a in g:
            ious = [(iou1(d["bbox"], a["bbox"]), d["score"]) for d in ds]
            hi = [s for v, s in ious if v >= 0.5]
            if hi and max(hi) >= thr: c = "1_dung"
            elif hi: c = "2_diem_thap"
            elif any(v >= 0.1 and s >= thr for v, s in ious): c = "3_lech_hop"
            elif any(v >= 0.1 for v, s in ious): c = "4_lech_va_thap"
            else: c = "5_khong_co"
            gt_cat[c] += 1; gt_cat_v[a.get("vis")][c] += 1
        # FP: det >= thr không khớp GT (IoU .5, mỗi GT một det, theo điểm)
        used = set()
        for d in ds:
            if d["score"] < thr: break
            best, bj = 0.5, -1
            for j, a in enumerate(g):
                if j in used: continue
                v = iou1(d["bbox"], a["bbox"])
                if v >= best: best, bj = v, j
            if bj >= 0: used.add(bj); continue
            # bỏ qua vùng crowd
            if any((min(d["bbox"][0]+d["bbox"][2], c["bbox"][0]+c["bbox"][2]) - max(d["bbox"][0], c["bbox"][0])) > 0 and
                   (min(d["bbox"][1]+d["bbox"][3], c["bbox"][1]+c["bbox"][3]) - max(d["bbox"][1], c["bbox"][1])) > 0 for c in crowd):
                continue
            mx = max([iou1(d["bbox"], a["bbox"]) for a in g] or [0])
            if mx >= 0.5: k = "trung_lap"
            elif mx >= 0.1: k = "lech_hop"
            else: k = "nen"
            fp_cat[k] += 1; fp_loc[(im["location"], k)] += 1; fp_score.append(d["score"])
    n = sum(gt_cat.values())
    print(f"\n== {name} | 10–30 m | ngưỡng {thr} | {n_img} ảnh, {n} người")
    for c in sorted(gt_cat): print(f"   {c:15} {gt_cat[c]:5d}  {100*gt_cat[c]/n:5.1f}%")
    for v in sorted(gt_cat_v, key=lambda x: (x is None, x)):
        t = sum(gt_cat_v[v].values())
        print(f"   vis {v}: n={t} " + " ".join(f"{c[2:]} {100*gt_cat_v[v][c]/t:4.1f}%" for c in sorted(gt_cat)))
    print("   FP (≥ngưỡng):", dict(fp_cat), "| FP/ảnh", round(sum(fp_cat.values())/n_img, 3))
    locs = sorted({l for l, _ in fp_loc})
    print("   FP nền theo địa điểm:", {l: fp_loc[(l, "nen")] for l in locs})
    return gt_cat, fp_cat


import json
ims, gts, L = load_test()
pr = load_preds(f"{SP}/r4/results/nomad_yolo26m-p2_joint-v5s3z/nomad_yolo26m-p2_joint-v5s3z_preds.json")
gt_cat_v = defaultdict(Counter)
thr = 0.25
for iid, im in ims.items():
    if im["distance_m"] not in (10, 30): continue
    g = [a for a in gts.get(iid, []) if not a["iscrowd"]]
    ds = sorted(pr.get(iid, []), key=lambda d: -d["score"])[:100]
    for a in g:
        ious = [(iou1(d["bbox"], a["bbox"]), d["score"]) for d in ds]
        hi = [s for v, s in ious if v >= 0.5]
        if hi and max(hi) >= thr: c = "dung"
        elif hi: c = "diem_thap"
        elif any(v >= 0.1 for v, s in ious): c = "lech"
        else: c = "khong_co"
        gt_cat_v[a.get("vis")][c] += 1
print(json.dumps({str(k): dict(v) for k, v in gt_cat_v.items()}))
