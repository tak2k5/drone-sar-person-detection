import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
P = pickle.load(open("val_parts.pkl", "rb"))
V, vims = P["V"], P["vims"]
a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
ims, gts = a[0], a[1]
fused = pickle.load(open("val_wbf.pkl", "rb"))
RW = per_image(ims, gts, fused)
RS, RV = V["S3@1920f"], V["joint_v4@1920f"]
def g(R, dist, ex=()): return ap_parts([R[i] for i, im in vims.items() if im["distance_m"] in dist and im["actor"] not in ex])
for ex in ((), (61,), (78,)):
    for nm, d in (("10-30", (10, 30)), ("10", (10,)), ("30", (30,))):
        s, v, w = g(RS, d, ex), g(RV, d, ex), g(RW, d, ex)
        print("excl", ex, nm, f"S3 {s:.1f} v4 {v:.1f} WBF {w:.1f} | WBF-S3 {w-s:+.1f} WBF-v4 {w-v:+.1f}")
# per actor 10-30 WBF vs best single
for act in sorted({im["actor"] for im in vims.values()}):
    s, v, w = g(RS, (10, 30), tuple(x for x in {im["actor"] for im in vims.values()} if x != act)), g(RV, (10, 30), tuple(x for x in {im["actor"] for im in vims.values()} if x != act)), g(RW, (10, 30), tuple(x for x in {im["actor"] for im in vims.values()} if x != act))
    print("actor", act, f"S3 {s:.1f} v4 {v:.1f} WBF {w:.1f}")
