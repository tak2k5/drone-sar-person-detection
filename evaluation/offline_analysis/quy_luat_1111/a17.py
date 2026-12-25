import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from sheet import *
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400); pd.set_option("display.max_colwidth",80)
M = pd.read_csv("z1/muc_luc.csv.gz", low_memory=False)
F = M[M.cat == "crop_bao_nham_val"].copy()
print(F[["crop","file_name","bbox","score","models","actor","dist","stratum","crop_side","bbox_in_crop"]].head(3).to_string())
F["actor"] = F.file_name.str.extract(r"Actor(\d+)")[0].astype(int); F["dist"] = F.file_name.str.extract(r"_a(\d+)_")[0].astype(int)
print(F.groupby(["actor","dist"]).size().unstack().fillna(0).astype(int).to_string())
print(F.models.value_counts().to_string())
print(F.score.describe().round(3).to_string())
# số chỗ riêng biệt: cùng actor+dist, tâm box gần nhau (báo nhầm lặp qua nhiều khung)
import json
F["cx"] = F.bbox.map(lambda b: json.loads(b)[0] + json.loads(b)[2] / 2); F["cy"] = F.bbox.map(lambda b: json.loads(b)[1] + json.loads(b)[3] / 2); F["sz"] = F.bbox.map(lambda b: (json.loads(b)[2] * json.loads(b)[3]) ** .5)
def nclus(g):
    pts = g[["cx", "cy"]].values; used = np.zeros(len(pts), bool); n = 0
    for i in range(len(pts)):
        if used[i]: continue
        n += 1; used |= (np.hypot(*(pts - pts[i]).T) < 40)
    return n
print("\nsố chỗ riêng (bán kính 40 px) theo actor x dist:"); print(F.groupby(["actor","dist"]).apply(nclus).unstack().fillna(0).astype(int).to_string())
print("\ncỡ box báo nhầm theo dist:"); print(F.groupby("dist").sz.describe().round(1).to_string())
F = F.sort_values("score", ascending=False)
# một ô đại diện cho mỗi cụm: điểm cao nhất
reps = []
for (a, d), g in F.groupby(["actor", "dist"]):
    pts = g[["cx", "cy"]].values; used = np.zeros(len(pts), bool)
    for i in range(len(pts)):
        if used[i]: continue
        near = np.hypot(*(pts - pts[i]).T) < 40; r = g.iloc[i].copy(); r["nrep"] = int((near & ~used).sum()); used |= near; reps.append(r)
Rp = pd.DataFrame(reps).sort_values(["nrep", "score"], ascending=False)
print(len(Rp), "cụm; lặp >= 5 khung:", (Rp.nrep >= 5).sum(), "| tổng khung trong cụm lặp>=5:", Rp[Rp.nrep >= 5].nrep.sum())
sheet(Rp.head(60), "z1", "sheets/fa_val_top.jpg", ncol=12, scale=2, label=lambda r: f"A{r.actor} {r.dist}m x{r.nrep} {r.score:.2f} {r.models}")
