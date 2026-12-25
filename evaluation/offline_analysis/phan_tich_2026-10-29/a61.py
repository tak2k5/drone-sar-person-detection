import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
P = pickle.load(open("val_parts.pkl", "rb"))
V, vims = P["V"], P["vims"]
a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
ims, gts = a[0], a[1]
from collections import Counter
for act in (61, 78):
    for dist in (10, 30):
        ids = [i for i, im in vims.items() if im["actor"] == act and im["distance_m"] == dist]
        vc = Counter(g.get("vis") for i in ids for g in gts.get(i, []) if not g["iscrowd"])
        tn = Counter(ims[i].get("tn") for i in ids)
        out = [f"actor {act} {dist}m imgs {len(ids)} vis {dict(vc)} tn {dict(tn)}"]
        for k in V:
            parts = [V[k][i] for i in ids]
            nfp = sum(int(((p[0] >= 0.25) & (p[1] == 0) & (p[2] == 0)).sum()) for p in parts)
            ntp = sum(int(((p[0] >= 0.25) & (p[1] == 1)).sum()) for p in parts)
            ngt = sum(p[3] for p in parts)
            out.append(f"  {k}: AP50 {ap_parts(parts):.1f} R50 {max_recall(parts):.1f} TP@.25 {ntp}/{ngt} FP@.25 {nfp}")
        print("\n".join(out))
