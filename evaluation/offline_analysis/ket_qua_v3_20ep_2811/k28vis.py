import sys; sys.path.insert(0, ".")
import json
from lib import *
out = {}
for n in ["T13nb", "V3syn", "ftS", "fcS", "nb20L", "synb20L", "synb20S"]:
    d = E[n]["dets"]; ii = sorted(ids); r = {}
    for v in (20, 40, 70, 100):
        r[f"v{v}"] = C.coco_metrics(gt, d, img_ids=ii, ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)["AP50"]
    out[n] = r; print(n, r, flush=True)
json.dump(out, open("../k28vis.json", "w"), indent=1)
