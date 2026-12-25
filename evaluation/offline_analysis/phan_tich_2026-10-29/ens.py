import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
import numpy as np

def iou1(d, b):
    ix = min(d[0]+d[2], b[0]+b[2]) - max(d[0], b[0]); iy = min(d[1]+d[3], b[1]+b[3]) - max(d[1], b[1])
    if ix <= 0 or iy <= 0: return 0.0
    i = ix*iy; return i/(d[2]*d[3]+b[2]*b[3]-i)

def wbf(lists, weights, iou_thr=0.55, skip=0.001, conf_type="avg"):
    """WBF một lớp: lists = [dets model k]; điểm gộp = tổng(w*s)/tổng(w) của các model (model vắng = 0)."""
    allb = []
    for k, (L, w) in enumerate(zip(lists, weights)):
        for d in L:
            if d["score"] >= skip:
                allb.append((d["score"] * w, k, d))
    allb.sort(key=lambda t: -t[0])
    clusters = []  # [fused_box, members]
    for s, k, d in allb:
        best, bj = iou_thr, -1
        for j, c in enumerate(clusters):
            v = iou1(c[0], d["bbox"])
            if v > best: best, bj = v, j
        if bj < 0:
            clusters.append([list(d["bbox"]), [(s, k, d)]])
        else:
            c = clusters[bj]; c[1].append((s, k, d))
            ws = np.array([m[0] for m in c[1]]); bs = np.array([[m[2]["bbox"][0], m[2]["bbox"][1], m[2]["bbox"][0]+m[2]["bbox"][2], m[2]["bbox"][1]+m[2]["bbox"][3]] for m in c[1]])
            x = (ws[:, None] * bs).sum(0) / ws.sum(); c[0] = [x[0], x[1], x[2]-x[0], x[3]-x[1]]
    out = []
    W = sum(weights)
    for box, mem in clusters:
        # mỗi model góp điểm cao nhất của nó trong cụm
        per = {}
        for s, k, d in mem: per[k] = max(per.get(k, 0), s)
        sc = sum(per.values()) / W
        out.append({"bbox": box, "score": sc})
    return out

a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
b = load_val(f"{SP}/r4/val_eval_ref_joint_v4_nomad.json.gz")
ims, gts = a[0], a[1]
pa, pb = a[2], b[2]
def topk(L, k=100): return sorted(L, key=lambda d: -d["score"])[:k]
fused = {i: topk(wbf([topk(pa.get(i, []), 150), topk(pb.get(i, []), 150)], [1, 1])) for i in ims}
groups = {"all": list(ims), "10-30": [i for i in ims if ims[i]["distance_m"] in (10, 30)], "10m": [i for i in ims if ims[i]["distance_m"] == 10],
          "30m": [i for i in ims if ims[i]["distance_m"] == 30], "50m": [i for i in ims if ims[i]["distance_m"] == 50],
          "70-90": [i for i in ims if ims[i]["distance_m"] in (70, 90)]}
for name, P in (("S3", pa), ("v4", pb), ("WBF S3+v4", fused)):
    R = per_image(ims, gts, P)
    print(f"{name:10}", " ".join(f"{g}:{ap_parts([R[i] for i in s]):5.1f}" for g, s in groups.items()))
pickle.dump(fused, open("val_wbf.pkl", "wb"))
