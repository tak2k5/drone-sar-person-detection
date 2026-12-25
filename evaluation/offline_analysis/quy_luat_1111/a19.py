import pandas as pd, numpy as np
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
I = pd.read_csv("z1/thong_ke/anh.csv.gz", low_memory=False)
N = I[I.source == "nomad"].copy()
C = N.groupby(["split", "actor", "dist"])[["bright", "contrast", "sat", "colorful", "green", "sharp", "edges", "entropy"]].median().reset_index()
for c in ["bright", "contrast", "sat", "green", "sharp", "edges"]:
    print(c, C.groupby("split")[c].describe(percentiles=[.05, .25, .5, .75, .95]).round(2).to_string())
# clip val/test nằm ngoài khoảng [p2, p98] của train
tr = C[C.split == "train"]
out = []
for c in ["bright", "contrast", "sat", "colorful", "green", "sharp", "edges", "entropy"]:
    lo, hi = tr[c].quantile([.02, .98])
    o = C[(C.split != "train") & ((C[c] < lo) | (C[c] > hi))]
    for _, r in o.iterrows(): out.append((r.split, int(r.actor), int(r.dist), c, round(r[c], 2), round(lo, 2), round(hi, 2)))
print(pd.DataFrame(out, columns=["split", "actor", "dist", "feat", "value", "train_p2", "train_p98"]).to_string())
# độ nét theo độ cao: ảnh xa có mờ hơn không
print("\nsharp (Laplacian var ở 960 px) trung vị theo split x dist"); print(N.groupby(["split", "dist"]).sharp.median().unstack().round(0).to_string())
P = pd.read_csv("z1/thong_ke/nguoi.csv.gz", low_memory=False); P = P[P.source == "nomad"]
print("\nsharp_ring trung vị theo split x dist"); print(P.groupby(["split", "dist"]).sharp_ring.median().unstack().round(1).to_string())
# vị trí người trong clip: độ lệch chuẩn của tâm (px ở 1920) trong một clip
g = P.groupby(["split", "actor", "dist"]).agg(sx=("cx", lambda s: s.std() * 1920), sy=("cy", lambda s: s.std() * 1080), n=("cx", "size")).reset_index()
print("\nđộ lệch chuẩn vị trí người trong một clip (px):"); print(g.groupby(["split", "dist"])[["sx", "sy"]].median().unstack().round(0).to_string())
