import sys; sys.path.insert(0, ".")
from evlib import *
ims, gts, L = load_test()
runs = {"nomad_v4@3840": "/mnt/project-files/nomad_yolo26m-p2_result-v4-m_preds.json",
        "joint_v4@3840": "/mnt/project-files/nomad_yolo26m-p2_joint-v4-m_preds.json",
        "S3@1920f": f"{SP}/r4/results/nomad_yolo26m-p2_joint-v5s3z/nomad_yolo26m-p2_joint-v5s3z_preds.json"}
R = {}
for k, p in runs.items():
    pr = load_preds(p)
    R[k] = per_image(ims, gts, pr)
    print(k, "AP50", round(ap_parts(list(R[k].values())), 2), "R50", round(max_recall(list(R[k].values())), 2), "ndet", sum(len(v) for v in pr.values()))
pickle.dump(R, open("test_parts.pkl", "wb"))
