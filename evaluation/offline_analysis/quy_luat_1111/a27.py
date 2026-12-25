import pandas as pd, numpy as np
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
E = pd.read_pickle("code/E3.pkl"); N = pd.read_pickle("code/N.pkl")
# (c) tỉ lệ box tí hon trong train
t = N[N.split == "train"]
print("train NOMAD: tỉ lệ box <= 4 px / <= 6 px theo dist:"); print(pd.DataFrame({"<=4": t.groupby("dist").apply(lambda d: (d.size1920 <= 4).mean()), "<=6": t.groupby("dist").apply(lambda d: (d.size1920 <= 6).mean()), "<=8": t.groupby("dist").apply(lambda d: (d.size1920 <= 8).mean())}).round(3).to_string())
print("toàn bộ train:", round((t.size1920 <= 4).mean(), 3), round((t.size1920 <= 6).mean(), 3), "| 10-50 m:", round((t[t.dist <= 50].size1920 <= 6).mean(), 3))
# (g) recall người thấy >= 50 % theo actor, 30 và 50 m
v = E[E.vis_raw >= 50]
r = v.groupby(["split", "actor", "dist"]).det.mean().unstack()
for sp in ("val", "test"):
    x = r.loc[sp]
    print(sp, "số actor có recall(thấy>=50%) < 0,5:", {int(d): f"{int((x[d] < 0.5).sum())}/{len(x)}" for d in (10, 30, 50)}, "| >= 0,9:", {int(d): f"{int((x[d] >= 0.9).sum())}/{len(x)}" for d in (10, 30, 50)})
    print("   khoảng recall theo actor:", {int(d): (round(x[d].min(), 2), round(x[d].median(), 2), round(x[d].max(), 2)) for d in (10, 30, 50)})
# nền quanh người: cây cỏ hay không (green_ring), người che vừa và nặng
for sp in ("val", "test"):
    d = E[(E.split == sp) & (E.dist <= 30) & (E.size1920 > 6)].copy()
    d["nen"] = np.where(d.green_ring >= 0.3, "cây cỏ xanh", "không xanh"); d["vg"] = pd.cut(d.vis_raw, [0, 20, 40, 60, 100])
    print(sp, "recall 10-30 m theo nền quanh người x mức thấy:"); print(d.groupby(["nen", "vg"], observed=True).det.agg(["mean", "size"]).unstack().round(2).to_string())
    print("   số actor mỗi loại nền:", d.groupby("nen").actor.nunique().to_dict())
# mùa
print(E[E.dist <= 50].groupby(["split", "season"]).det.agg(["mean", "size"]).round(2).to_string(), E[E.dist <= 50].groupby(["split", "season"]).actor.nunique().to_dict())
print(E[E.dist <= 50].groupby(["split", "location"]).det.agg(["mean", "size"]).round(2).to_string()); print(E.groupby(["split","location"]).actor.nunique().to_string())
