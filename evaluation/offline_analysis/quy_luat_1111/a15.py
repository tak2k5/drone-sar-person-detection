import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from sheet import *
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400); pd.set_option("display.max_colwidth",80)
M = pd.read_csv("z3/muc_luc.csv.gz", low_memory=False)
D = M[M.cat == "crop_dan"].copy()
print(D[["crop","image","set","bbox","vis","kind","src","src_dist","masked","crop_x0","crop_y0","crop_side","distance_m","stratum"]].head(5).to_string())
print(D.groupby(["set","kind"]).size().unstack()); print(D.groupby(["set","kind","masked"], dropna=False).size().unstack().to_string())
D["dist"] = D.stratum.str.extract(r"/(\d+)/")[0]
print(D.stratum.head(3).tolist())
D.to_pickle("code/Dan.pkl")
