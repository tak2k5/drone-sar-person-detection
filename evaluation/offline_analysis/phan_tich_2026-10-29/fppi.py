import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
import numpy as np
def r_at_fppi(parts, n_img, fppis=(0.05, 0.1, 0.5)):
    sc = np.concatenate([p[0] for p in parts]); tp = np.concatenate([p[1] for p in parts]); ig = np.concatenate([p[2] for p in parts])
    n = sum(p[3] for p in parts); k = ig == 0; sc, tp = sc[k], tp[k]
    o = np.argsort(-sc, kind="mergesort"); tp = tp[o]; ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    out = {}
    for f in fppis:
        lim = f * n_img; idx = np.searchsorted(cfp, lim, side="right") - 1
        out[f] = round(100 * (ctp[idx] / n if idx >= 0 else 0), 1)
    return out
def run(name, ims, gts, pr):
    sel = {i: im for i, im in ims.items() if im["distance_m"] in (10, 30)}
    R = per_image(sel, gts, pr)
    print(f"{name:22} 10–30 m recall @FPPI", r_at_fppi(list(R.values()), len(sel)))
ims, gts, L = load_test()
run("TEST S3@1920f", ims, gts, load_preds(f"{SP}/r4/results/nomad_yolo26m-p2_joint-v5s3z/nomad_yolo26m-p2_joint-v5s3z_preds.json"))
run("TEST joint_v4@3840", ims, gts, load_preds("/mnt/project-files/nomad_yolo26m-p2_joint-v4-m_preds.json"))
a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
b = load_val(f"{SP}/r4/val_eval_ref_joint_v4_nomad.json.gz")
run("VAL S3@1920f", a[0], a[1], a[2]); run("VAL joint_v4@1920f", b[0], b[1], b[2])
run("VAL WBF S3+v4", a[0], a[1], pickle.load(open("val_wbf.pkl", "rb")))
