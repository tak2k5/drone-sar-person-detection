import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
b = load_val(f"{SP}/r4/val_eval_ref_joint_v4_nomad.json.gz")
ims, gts = a[0], a[1]
import numpy as np
for nm, pr in (("S3", a[2]), ("v4", b[2])):
    ids = [i for i, im in ims.items() if im["actor"] == 61 and im["distance_m"] == 10]
    cats = defaultdict(int); szr = []
    for i in ids:
        g = [x for x in gts.get(i, []) if not x["iscrowd"]]
        for d in pr.get(i, []):
            if d["score"] < 0.25: continue
            ious = iou_m(d["bbox"], [x["bbox"] for x in g], [0]*len(g)) if g else np.zeros(0)
            m = ious.max() if len(ious) else 0
            c = "tp" if m >= 0.5 else ("loc" if m >= 0.1 else "bg")
            cats[c] += 1
            if c == "loc" and g:
                j = int(ious.argmax()); gb = g[j]["bbox"]
                szr.append((d["bbox"][2]*d["bbox"][3])/(gb[2]*gb[3]))
    print(nm, dict(cats), "area ratio det/gt (loc) median", np.median(szr) if szr else None, "n", len(szr))
    # GT size
gsz = [x["bbox"][2]*x["bbox"][3] for i, im in ims.items() if im["actor"] == 61 and im["distance_m"] == 10 for x in gts.get(i, []) if not x["iscrowd"]]
print("GT area median px^2 (1920 frame)", np.median(gsz), "side ~", np.sqrt(np.median(gsz)))
