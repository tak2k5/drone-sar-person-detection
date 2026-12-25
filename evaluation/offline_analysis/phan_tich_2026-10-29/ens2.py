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
RR = {i: (RV[i] if vims[i]["distance_m"] == 10 else RS[i]) for i in vims}
def g(R, dist): return ap_parts([R[i] for i, im in vims.items() if im["distance_m"] in dist])
for nm, R in (("S3", RS), ("v4", RV), ("WBF", RW), ("route", RR)):
    print(nm, " ".join(f"{k}:{g(R, d):.1f}" for k, d in (("all", (10,30,50,70,90)), ("10-30", (10,30)), ("10", (10,)), ("30", (30,)), ("50", (50,)), ("70", (70,)), ("90", (90,)), ("70-90", (70,90)))))
# AP50:95 not computed here
