import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
ims, gts, pr = a[0], a[1], a[2]
import numpy as np
ids = sorted([i for i, im in ims.items() if im["actor"] == 61 and im["distance_m"] == 10], key=lambda i: ims[i]["file_name"])
rows = []
for i in ids:
    g = [x for x in gts.get(i, []) if not x["iscrowd"]]
    for d in pr.get(i, []):
        if d["score"] < 0.25: continue
        ious = iou_m(d["bbox"], [x["bbox"] for x in g], [0]*len(g)) if g else np.zeros(0)
        if (ious.max() if len(ious) else 0) < 0.1:
            rows.append((ims[i]["file_name"].split("/")[-1], [round(v) for v in d["bbox"]], round(d["score"], 2), [round(v) for v in g[0]["bbox"]] if g else None))
for r in rows[:12]: print(r)
print("...", len(rows))
xs = np.array([r[1][0] for r in rows]); ys = np.array([r[1][1] for r in rows]); ws = np.array([r[1][2] for r in rows]); hs = np.array([r[1][3] for r in rows])
print("x range", xs.min(), xs.max(), "y range", ys.min(), ys.max(), "w med", np.median(ws), "h med", np.median(hs))
