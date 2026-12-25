import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import pickle
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",200)
P = pd.read_csv("z1/thong_ke/nguoi.csv.gz", low_memory=False)
V = P[(P.source == "nomad") & (P.split == "val")].copy().set_index("ann_id")
out = pickle.load(open("code/val_match.pkl", "rb"))
for (k, thr), (gs, dr) in out.items():
    V[f"s_{k}_{int(thr*100)}"] = pd.Series(gs)
V.to_pickle("code/V.pkl")
# AP theo IoU và độ cao
def ap_sub(k, thr, mask):
    gs, dr = out[(k, thr)]
    ids = set(V.index[mask]); imgs = set(V.image_id[mask])
    g = [gs[i] for i in ids]
    fp = [s for (i, s, tp, ig, mx, bb) in dr if not tp and not ig and i in imgs]
    return ap_from(g, fp)
rows = []
for name, m in [("10", V.dist == 10), ("30", V.dist == 30), ("50", V.dist == 50), ("70", V.dist == 70), ("90", V.dist == 90), ("10-50", V.dist <= 50), ("all", V.dist > 0)]:
    for k in RUNS:
        rows.append({"dist": name, "run": k, **{f"AP@{int(t*100)}": round(ap_sub(k, t, m), 1) for t in (0.5, 0.25, 0.1)}})
R = pd.DataFrame(rows)
print(R.pivot(index="dist", columns="run", values=["AP@50", "AP@25", "AP@10"]).to_string())
# Lưu ý: AP theo dải lấy FP chỉ từ ảnh cùng dải (như cách chấm theo độ cao)
print("\nRecall ở điểm >= 0.15 (IoU .5 | .25 | .1), model L, theo vis_raw x dist")
for t in (50, 25, 10):
    V[f"d{t}"] = (V[f"s_L_{t}"] >= 0.15)
print(V.groupby(["vis_raw", "dist"])["d50"].mean().unstack().round(2).to_string())
print(V.groupby(["vis_raw", "dist"])["d10"].mean().unstack().round(2).to_string())
print("\nn:", V.groupby(["vis_raw", "dist"]).size().unstack().to_string())
print("\nRecall L >= 0.15 theo cỡ box (size1920) x IoU")
V["sz"] = pd.cut(V.size1920, [0, 4, 6, 8, 11, 16, 24, 40, 400])
print(V.groupby("sz", observed=True)[["d50", "d25", "d10"]].agg(["mean"]).round(2).assign(n=V.groupby("sz", observed=True).size()).to_string())
