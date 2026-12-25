"""Báo nhầm TN ở cùng recall test: HE_CUOI so với DAN2_CAP (mô tả, sau test)."""
import gzip, json, numpy as np
from collections import defaultdict
W = "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/k1411/w/he_cuoi"
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    i = max(0, x2-x1)*max(0, y2-y1); return i/(a[2]*a[3]+b[2]*b[3]-i+1e-9)
def curve(name, dists):
    e = json.load(gzip.open(f"{W}/test_wbf_{name}_nomad.json.gz")); g = e["gt"]
    ids = {i["id"] for i in g["images"] if i.get("distance_m") in dists}
    G = defaultdict(list)
    for a in g["annotations"]:
        if a["image_id"] in ids: G[a["image_id"]].append(a)
    ng = sum(1 for v in G.values() for a in v if not (a.get("iscrowd") or a.get("ignore")))
    D = defaultdict(list)
    for d in e["dets"]:
        if d["image_id"] in ids: D[d["image_id"]].append(d)
    S, TP = [], []
    for im, ds in D.items():
        used = set()
        for d in sorted(ds, key=lambda x: -x["score"]):
            best, bj = 0.5, None
            for j, a in enumerate(G[im]):
                if j in used or a.get("iscrowd") or a.get("ignore"): continue
                v = iou(d["bbox"], a["bbox"])
                if v >= best: best, bj = v, j
            if bj is not None: used.add(bj); S.append(d["score"]); TP.append(1)
            else: S.append(d["score"]); TP.append(0)
    o = np.argsort(-np.array(S)); s = np.array(S)[o]; rec = np.cumsum(np.array(TP)[o])/ng
    return s, rec, e["meta"]["thr"]
tn = {n: json.load(gzip.open(f"{W}/tn_dets_{n}.json.gz")) for n in ("HE_CUOI", "DAN2_CAP")}
ims = tn["HE_CUOI"]["images"]
for lab, dists in (("10-50 m", (10, 30, 50)), ("70-90 m", (70, 90)), ("mọi độ cao", (10, 30, 50, 70, 90))):
    tims = {i["id"] for i in ims if i["distance_m"] in dists and i.get("role") != "val"}
    fa = lambda n, t: sum(1 for x in tn[n]["dets"] if x["score"] >= t and x["image_id"] in tims)
    sh, rh, th = curve("HE_CUOI", dists); s2, r2, t2 = curve("DAN2_CAP", dists)
    th = th["nomad"] if isinstance(th, dict) else th; t2 = t2["nomad"] if isinstance(t2, dict) else t2
    rec_h = rh[np.searchsorted(-sh, -th, side="right")-1]; rec_2 = r2[np.searchsorted(-s2, -t2, side="right")-1]
    tt = float(sh[np.searchsorted(rh, rec_2)])   # ngưỡng HE_CUOI cho recall = recall vận hành của DAN2_CAP
    print(f"{lab} ({len(tims)} ảnh TN actor test): DAN2_CAP thr {t2} recall {100*rec_2:.1f} báo nhầm {fa('DAN2_CAP', t2)} | "
          f"HE_CUOI thr {th} recall {100*rec_h:.1f} báo nhầm {fa('HE_CUOI', th)} | HE_CUOI ở cùng recall {100*rec_2:.1f}: thr {tt:.4f} báo nhầm {fa('HE_CUOI', tt)}")
