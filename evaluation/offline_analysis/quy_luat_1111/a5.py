import pandas as pd, numpy as np
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",300)
V = pd.read_pickle("code/V.pkl")
V["det"] = V.s_L_50 >= 0.15; V["det10"] = V.s_L_10 >= 0.15
V["smean"] = V[[f"s_{k}_50" for k in ("L","Ld2","Ld2s1","Ld3","Ld3s1")]].fillna(0).mean(axis=1)
H = V[(V.vis_raw >= 70)]
print("vis>=70: recall theo actor x dist (L, >=0.15, IoU .5)"); print(H.groupby(["actor","dist"])["det"].mean().unstack().round(2).assign(loc=H.groupby("actor").location.first(), act=H.groupby("actor").activity.agg(lambda s: s.value_counts().index[0])).to_string())
print("\nmọi vis: recall theo actor x dist"); print(V.groupby(["actor","dist"])["det"].mean().unstack().round(2).assign(n=V.groupby("actor").size(), vis_mean=V.groupby("actor").vis_raw.mean().round(0)).to_string())
print("\nvis>=70, 30-50 m: đặc trưng người phát hiện được và bị sót (trung vị)")
h = H[H.dist.isin([30, 50])]
cols = ["size1920","w","h","dL","dE","ring_std","in_std","L_in","L_ring","sharp_in","sharp_ring","edge_in","edge_ring","green_ring","cx","cy"]
print(h.groupby("det")[cols].median().round(2).T.assign(n=None).to_string()); print(h.det.value_counts())
print("\nvis>=70: recall theo activity x dist"); print(H.groupby(["activity","dist"])["det"].agg(["mean","size"]).unstack().round(2).to_string())
print("\nrecall theo dE (độ nổi màu) x dist, vis>=50")
M = V[V.vis_raw >= 50].copy(); M["dEb"] = pd.cut(M.dE, [0, 4, 8, 12, 18, 30, 200])
print(M.groupby(["dEb","dist"], observed=True)["det"].agg(["mean","size"]).unstack().round(2).to_string())
print("\nrecall theo dE x vis nhóm, 10-50 m")
M = V[V.dist <= 50].copy(); M["dEb"] = pd.cut(M.dE, [0, 4, 8, 12, 18, 30, 200]); M["vg"] = pd.cut(M.vis_raw, [0, 20, 40, 60, 100])
print(M.groupby(["dEb","vg"], observed=True)["det"].agg(["mean","size"]).unstack().round(2).to_string())
