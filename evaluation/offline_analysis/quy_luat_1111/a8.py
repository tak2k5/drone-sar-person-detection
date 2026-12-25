import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import pickle
e = json.load(gzip.open(f"{RUNS['L']}/test_Lp2tnd_nomad.json.gz"))
gt = e["gt"]; print(gt["images"][0]); print(gt["annotations"][0])
T = json.load(gzip.open("z1/nhan/test_nomad_fp.json.gz"))
print([im for im in T["images"] if im["source"] == "nomad"][0]); print([a for a in T["annotations"]][-1])
P = pd.read_csv("z1/thong_ke/nguoi.csv.gz", low_memory=False)
Tt = P[(P.source == "nomad") & (P.split == "test")].copy()
# khớp: file_name + thứ tự box
IMG = {im["id"]: im for im in gt["images"]}
gs, dr = match(gt, e["dets"], 0.5); gs10, _ = match(gt, e["dets"], 0.1); gs25, _ = match(gt, e["dets"], 0.25)
rows = []
for a in gt["annotations"]:
    if a.get("iscrowd"): continue
    im = IMG[a["image_id"]]; sx = 1920 / im["width"]
    rows.append({"file": im["file_name"] if im["file_name"].startswith("nomad/") else "nomad/" + im["file_name"], "gx": a["bbox"][0] * sx, "gy": a["bbox"][1] * sx,
                 "s_L_50": gs[a["id"]], "s_L_25": gs25[a["id"]], "s_L_10": gs10[a["id"]]})
G = pd.DataFrame(rows); print(len(G), len(Tt), G.file.iloc[0], Tt.file.iloc[0])
m = Tt.merge(G, on="file", how="left")
m["d"] = (m.x - m.gx).abs() + (m.y - m.gy).abs()
m = m.sort_values("d").drop_duplicates("ann_id")
print("khớp:", (m.d < 1.5).mean(), m.d.describe().round(2).to_dict())
m[m.d < 1.5].to_pickle("code/T.pkl")
# FP dets của test để tính AP theo nhóm
pickle.dump({"dr": [(IMG[i]["file_name"], s, tp, ig) for (i, s, tp, ig, mx, bb) in dr]}, open("code/test_dr.pkl", "wb"))
