import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
def vis_table(name, ims, gts, pr, dist=(10, 30)):
    sel = {i: im for i, im in ims.items() if im["distance_m"] in dist}
    out = []
    for lv in (20, 40, 70, 100):
        R = per_image(sel, gts, pr, keep_gt=lambda a, lv=lv: a.get("vis") == lv)
        out.append(f"vis{lv}: {ap_parts(list(R.values())):5.1f}")
    # router: none
    print(f"{name:22}", " ".join(out))
ims, gts, L = load_test()
vis_table("TEST S3@1920f", ims, gts, load_preds(f"{SP}/r4/results/nomad_yolo26m-p2_joint-v5s3z/nomad_yolo26m-p2_joint-v5s3z_preds.json"))
vis_table("TEST joint_v4@3840", ims, gts, load_preds("/mnt/project-files/nomad_yolo26m-p2_joint-v4-m_preds.json"))
vis_table("TEST nomad_v4@3840", ims, gts, load_preds("/mnt/project-files/nomad_yolo26m-p2_result-v4-m_preds.json"))
a = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
b = load_val(f"{SP}/r4/val_eval_ref_joint_v4_nomad.json.gz")
vis_table("VAL S3@1920f", a[0], a[1], a[2])
vis_table("VAL joint_v4@1920f", b[0], b[1], b[2])
fused = pickle.load(open("val_wbf.pkl", "rb"))
vis_table("VAL WBF S3+v4", a[0], a[1], fused)
# định tuyến theo độ cao: v4 ở 10 m, S3 ở 30 m (chọn trên val -> chỉ để tham khảo)
ims_v, gts_v = a[0], a[1]
route = {i: (b[2].get(i, []) if ims_v[i]["distance_m"] == 10 else a[2].get(i, [])) for i in ims_v}
sel = {i: im for i, im in ims_v.items() if im["distance_m"] in (10, 30)}
print("VAL định tuyến (v4@10m, S3@30m) 10-30:", round(ap_parts(list(per_image(sel, gts_v, route).values())), 1))
