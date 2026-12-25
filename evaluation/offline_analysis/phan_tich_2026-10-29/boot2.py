import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
b = load_val(f"{SP}/r4/val_eval_ref_joint_v4_nomad.json.gz")
ims, gts = a[0], a[1]
fused = pickle.load(open("val_wbf.pkl", "rb"))
RS = per_image(ims, gts, a[2]); RV = per_image(ims, gts, b[2]); RW = per_image(ims, gts, fused)
acts = sorted({im["actor"] for im in ims.values()})
def by(R, dist):
    d = defaultdict(list)
    for i, im in ims.items():
        if im["distance_m"] in dist: d[im["actor"]].append(R[i])
    return d
for nm, dist in (("10-30", (10, 30)), ("all", (10, 30, 50, 70, 90))):
    print(nm, "WBF - S3", boot_diff(by(RW, dist), by(RS, dist), acts, B=1000))
    print(nm, "WBF - v4", boot_diff(by(RW, dist), by(RV, dist), acts, B=1000))
# TEST S3 vs joint v4@3840 (khác cỡ suy luận, chỉ để tham khảo)
ims_t, gts_t, L = load_test()
R = pickle.load(open("test_parts.pkl", "rb"))
acts_t = sorted({im["actor"] for im in ims_t.values()})
def byt(Rk, dist):
    d = defaultdict(list)
    for i, im in ims_t.items():
        if im["distance_m"] in dist: d[im["actor"]].append(Rk[i])
    return d
for nm, dist in (("10-30", (10, 30)), ("all", (10, 30, 50, 70, 90))):
    print("TEST", nm, "S3@1920f - joint_v4@3840", boot_diff(byt(R["S3@1920f"], dist), byt(R["joint_v4@3840"], dist), acts_t, B=1000))
