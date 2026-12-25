import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
b = load_val(f"{SP}/r4/val_eval_ref_joint_v4_nomad.json.gz")
ims, gts = a[0], a[1]
sel = {i: im for i, im in ims.items() if im["distance_m"] in (10, 30)}
acts = sorted({im["actor"] for im in sel.values()})
for name, keep in (("vis20", lambda g: g.get("vis") == 20), ("vis40", lambda g: g.get("vis") == 40), ("vis20+40", lambda g: g.get("vis") in (20, 40))):
    RA = per_image(sel, gts, a[2], keep_gt=keep); RB = per_image(sel, gts, b[2], keep_gt=keep)
    def by(R):
        d = defaultdict(list)
        for i, im in sel.items(): d[im["actor"]].append(R[i])
        return d
    r = boot_diff(by(RA), by(RB), acts, B=1000)
    print(name, "S3", round(ap_parts(list(RA.values())), 1), "v4", round(ap_parts(list(RB.values())), 1), r)
