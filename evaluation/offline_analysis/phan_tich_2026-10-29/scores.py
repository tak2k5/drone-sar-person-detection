import sys; sys.path.insert(0, ".")
from evlib import *
import numpy as np
def iou1(d, b):
    ix = min(d[0]+d[2], b[0]+b[2]) - max(d[0], b[0]); iy = min(d[1]+d[3], b[1]+b[3]) - max(d[1], b[1])
    if ix <= 0 or iy <= 0: return 0.0
    i = ix*iy; return i/(d[2]*d[3]+b[2]*b[3]-i)
ims, gts, L = load_test()
pr = load_preds(f"{SP}/r4/results/nomad_yolo26m-p2_joint-v5s3z/nomad_yolo26m-p2_joint-v5s3z_preds.json")
tp_sc = defaultdict(list); bg = []
for iid, im in ims.items():
    if im["distance_m"] not in (10, 30): continue
    g = gts.get(iid, [])
    ds = sorted(pr.get(iid, []), key=lambda d: -d["score"])[:100]
    for a in g:
        if a["iscrowd"]: continue
        s = [d["score"] for d in ds if iou1(d["bbox"], a["bbox"]) >= 0.5]
        if s: tp_sc[a.get("vis")].append(max(s))
    for d in ds:
        if all(iou1(d["bbox"], a["bbox"]) < 0.1 for a in g): bg.append(d["score"])
bg = np.array(bg)
print("background det count", len(bg), "per img", len(bg)/3400)
for q in (0.5, 0.9, 0.99, 0.999): print(" bg score quantile", q, round(float(np.quantile(bg, q)), 3))
print(" bg >= 0.25:", int((bg >= 0.25).sum()), " >=0.1:", int((bg >= 0.1).sum()), " >= 0.05:", int((bg >= 0.05).sum()))
for v in sorted(tp_sc, key=lambda x: (x is None, x)):
    s = np.array(tp_sc[v]); print(f" vis {v}: n {len(s)} median best-TP score {np.median(s):.3f}  frac < 0.25 {np.mean(s < 0.25):.2f}  frac < 0.1 {np.mean(s < 0.1):.2f}")
# how many bg dets outrank the median vis-20 TP
m20 = float(np.median(tp_sc[20])); print(" bg dets with score > median vis-20 TP score:", int((bg > m20).sum()))
