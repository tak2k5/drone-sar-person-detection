import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from sheet import *
E = pd.read_pickle("code/E.pkl")
M = pd.read_csv("z1/muc_luc.csv.gz", low_memory=False)
C = M[M.cat.isin(["crop_nomad_val", "crop_nomad_test"])].set_index("ann_id")
E = E.join(C[["crop", "bbox_in_crop", "crop_side", "file"]])
E.to_pickle("code/E2.pkl")
t = E[(E.split == "test") & (E.vis_raw >= 50)]
# mỗi actor một hàng 12 ô: 6 ô ở 30 m, 6 ô ở 50 m
def rows_for(actors):
    out = []
    for a in actors:
        for d in (30, 50):
            s = t[(t.actor == a) & (t.dist == d)].sort_values("vis_raw")
            if len(s): out.append(s.iloc[np.linspace(0, len(s) - 1, 6).astype(int)])
    return pd.concat(out)
lab = lambda r: f"A{int(r.actor)} {int(r.dist)}m v{int(r.vis_raw)} s{r.size1920:.0f} L{(0 if np.isnan(r.s_L_50) else r.s_L_50):.2f}"
sheet(rows_for([75, 28, 50, 86, 33, 6]), "z1", "sheets/test_hard.jpg", ncol=12, scale=2, label=lab)
sheet(rows_for([62, 46, 39, 13, 63, 52]), "z1", "sheets/test_mid.jpg", ncol=12, scale=2, label=lab)
sheet(rows_for([37, 98, 66, 54, 34, 80]), "z1", "sheets/test_easy.jpg", ncol=12, scale=2, label=lab)
