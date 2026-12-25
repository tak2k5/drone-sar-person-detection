import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
N = pd.read_pickle("code/N.pkl").set_index("ann_id", drop=False)
V = pd.read_pickle("code/V.pkl"); T = pd.read_pickle("code/T.pkl").set_index("ann_id", drop=False)
E = pd.concat([V.assign(split="val", season=N.loc[N.split == "val"].set_index("ann_id").season.reindex(V.index).values)[["split","actor","dist","vis_raw","location","activity","season","size1920","dL","dE","ring_std","in_std","L_in","L_ring","a_in","b_in","a_ring","b_ring","sharp_in","sharp_ring","edge_in","edge_ring","green_in","green_ring","cx","cy","s_L_50","s_L_25","s_L_10"]],
               T.assign(season=T.file.map(dict(zip(N.file, N.season))))[["split","actor","dist","vis_raw","location","activity","season","size1920","dL","dE","ring_std","in_std","L_in","L_ring","a_in","b_in","a_ring","b_ring","sharp_in","sharp_ring","edge_in","edge_ring","green_in","green_ring","cx","cy","s_L_50","s_L_25","s_L_10"]]])
E["det"] = E.s_L_50 >= 0.15; E["det10"] = E.s_L_10 >= 0.15
E.to_pickle("code/E.pkl")
print("TEST: recall L (>=0.15, IoU .5) theo actor x dist, mọi vis | vis>=50")
t = E[E.split == "test"]
a = t.groupby(["actor", "dist"])["det"].mean().unstack().round(2)
b = t[t.vis_raw >= 50].groupby(["actor", "dist"])["det"].mean().unstack().round(2)
info = t.groupby("actor").agg(loc=("location", "first"), season=("season", "first"), vis=("vis_raw", "mean"))
print(pd.concat([a, b.add_prefix("v50+_"), info], axis=1).round(2).to_string())
print("\nrecall theo vis_raw x dist, TEST"); print(t.groupby(["vis_raw", "dist"])["det"].mean().unstack().round(2).to_string())
# phân rã: bao nhiêu biến thiên của recall là do actor (cảnh)
for sp in ("val", "test"):
    d = E[(E.split == sp)]
    tot = d.det.var()
    for keys in (["dist"], ["vis_raw"], ["dist", "vis_raw"], ["actor"], ["actor", "dist"], ["dist", "vis_raw", "actor"]):
        m = d.groupby(keys)["det"].transform("mean")
        print(sp, keys, "R2 =", round(1 - ((d.det - m) ** 2).mean() / tot, 3))
