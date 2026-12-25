import sys; sys.path.insert(0, ".")
from evlib import *
import numpy as np
src = open("ens.py").read().split("a = load_val(")[0]
exec(src.split("from val_load import load_val")[1])
def loadfp(p):
    d = json.load(gzip.open(p))
    ims = {im["id"]: im for im in d["gt"]["images"]}
    gts = defaultdict(list)
    for a in d["gt"]["annotations"]: gts[a["image_id"]].append(a)
    pr = defaultdict(list)
    for x in d["dets"]: pr[x["image_id"]].append(x)
    return ims, gts, pr, d["gt_md5"], d["meta"]
A = loadfp(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_fp.json.gz")
B = loadfp(f"{SP}/r4/val_eval_ref_joint_v4_fp.json.gz")
assert A[3] == B[3]
ims, gts = A[0], A[1]
def topk(L, k=100): return sorted(L, key=lambda d: -d["score"])[:k]
fused = {i: topk(wbf([topk(A[2].get(i, []), 150), topk(B[2].get(i, []), 150)], [1, 1])) for i in ims}
for name, P in (("S3", A[2]), ("v4", B[2]), ("WBF", fused)):
    aps = []
    for t in np.arange(0.5, 0.951, 0.05):
        R = per_image(ims, gts, P, thr=t)
        aps.append(ap_parts(list(R.values())))
    print(f"{name:4} FP val AP50 {aps[0]:.2f} AP50:95 {np.mean(aps):.2f}")
