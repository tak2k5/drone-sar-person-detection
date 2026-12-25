import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val

def iou1(d, b):
    ix = min(d[0]+d[2], b[0]+b[2]) - max(d[0], b[0]); iy = min(d[1]+d[3], b[1]+b[3]) - max(d[1], b[1])
    if ix <= 0 or iy <= 0: return 0.0
    i = ix*iy; return i/(d[2]*d[3]+b[2]*b[3]-i)

def run(name, ims, gts, pr, dist=(10, 30)):
    sel = {i: im for i, im in ims.items() if im["distance_m"] in dist}
    base = per_image(sel, gts, pr)
    # O1: bỏ mọi box không chạm người nào (IoU < 0.1 với mọi GT, kể cả crowd)
    pr1 = {}
    for i in sel:
        g = gts.get(i, [])
        pr1[i] = [d for d in pr.get(i, []) if any(iou1(d["bbox"], a["bbox"]) >= 0.1 for a in g)]
    o1 = per_image(sel, gts, pr1)
    o2 = per_image(sel, gts, pr, keep_gt=lambda a: a.get("vis") != 20)
    o3 = per_image(sel, gts, pr, thr=0.3)
    o4 = per_image(sel, gts, pr1, keep_gt=lambda a: a.get("vis") != 20)
    f = lambda R: round(ap_parts(list(R.values())), 1)
    print(f"{name:22} AP50 {f(base)} | bỏ hết báo nhầm nền {f(o1)} | bỏ người vis 20 khỏi chấm {f(o2)} | IoU .3 {f(o3)} | cả hai đầu {f(o4)}")

ims, gts, L = load_test()
for k, p in (("TEST S3@1920f", f"{SP}/r4/results/nomad_yolo26m-p2_joint-v5s3z/nomad_yolo26m-p2_joint-v5s3z_preds.json"),
             ("TEST joint_v4@3840", "/mnt/project-files/nomad_yolo26m-p2_joint-v4-m_preds.json")):
    run(k, ims, gts, load_preds(p))
for k, f in (("VAL S3@1920f", "val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz"), ("VAL joint_v4@1920f", "val_eval_ref_joint_v4_nomad.json.gz")):
    vims, vgts, vpr, meta, bad = load_val(f"{SP}/r4/{f}")
    run(k, vims, vgts, vpr)
