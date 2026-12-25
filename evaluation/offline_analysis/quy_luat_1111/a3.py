import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",200)
P = pd.read_csv("z1/thong_ke/nguoi.csv.gz", low_memory=False)
V = P[(P.source == "nomad") & (P.split == "val")].copy()
out = {}
for k, d in RUNS.items():
    e = load_eval(f"{d}/eval_nomad_val.json.gz")
    gt = e["gt"]
    for thr in (0.5, 0.25, 0.1):
        gs, dr = match(gt, e["dets"], thr)
        out[(k, thr)] = (gs, dr)
    if k == "L":
        A = pd.DataFrame(gt["annotations"]); IMG = pd.DataFrame(gt["images"]).set_index("id")
        A["file"] = A.image_id.map(IMG.file_name)
        print("gt anns", len(A), "nguoi val", len(V))
        # khớp theo file + bbox
        V["key"] = V.file + "|" + V.x.round(1).astype(str) + "|" + V.y.round(1).astype(str)
        A["key"] = A.file + "|" + A.bbox.map(lambda b: f"{round(b[0],1)}|{round(b[1],1)}")
        print("khớp key:", V.key.isin(set(A.key)).mean(), "ann_id khớp:", V.ann_id.isin(set(A.id)).mean())
import pickle
pickle.dump(out, open("code/val_match.pkl", "wb"))
