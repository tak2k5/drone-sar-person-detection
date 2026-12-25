import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from sheet import *
V = pd.read_pickle("code/V.pkl")
M = pd.read_csv("z1/muc_luc.csv.gz", low_memory=False)
C = M[M.cat == "crop_nomad_val"].set_index("ann_id")
V = V.join(C[["crop", "bbox_in_crop", "crop_side"]])
for actor in (61, 83, 10, 72, 78, 19, 40, 76, 43, 69):
    rows = []
    for d in (10, 30, 50, 70):
        s = V[(V.actor == actor) & (V.dist == d)].sort_values("frame")
        s = s.iloc[np.linspace(0, len(s) - 1, 10).astype(int)]
        rows.append(s)
    r = pd.concat(rows)
    sheet(r, "z1", f"sheets/val_actor{actor:03d}.jpg", ncol=10, scale=2,
          label=lambda r: f"{int(r.dist)}m v{int(r.vis_raw)} s{r.size1920:.0f} L{(0 if np.isnan(r.s_L_50) else r.s_L_50):.2f}")
