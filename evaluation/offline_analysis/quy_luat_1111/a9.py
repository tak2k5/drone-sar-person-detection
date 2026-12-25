import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
# season, weather theo ảnh
meta = {}
for f in ("joint_train", "joint_val", "test_nomad_fp"):
    J = json.load(gzip.open(f"z1/nhan/{f}.json.gz"))
    for im in J["images"]:
        if im.get("source") == "nomad":
            meta[im["file_name"]] = (im.get("season"), im.get("weather"))
P = pd.read_csv("z1/thong_ke/nguoi.csv.gz", low_memory=False)
N = P[P.source == "nomad"].copy()
N["season"] = N.file.map(lambda f: meta.get(f, (None, None))[0]); N["weather"] = N.file.map(lambda f: meta.get(f, (None, None))[1])
print("season share by split (%)"); print((N.groupby(["split", "season"]).size().unstack(0) / N.groupby("split").size() * 100).round(1))
print("weather share by split (%)"); print((N.groupby(["split", "weather"]).size().unstack(0) / N.groupby("split").size() * 100).round(1))
A = N.groupby(["split", "actor"]).agg(loc=("location", "first"), season=("season", "first"), weather=("weather", "first"), act=("activity", lambda s: s.value_counts().index[0])).reset_index()
print(A[A.split != "train"].to_string())
print("\ntrain actors: location x season"); print(A[A.split == "train"].groupby(["loc", "season"]).size().unstack().fillna(0).astype(int))
print("\nval/test actors: location x season"); print(A[A.split != "train"].groupby(["split", "loc", "season"]).size().unstack().fillna(0).astype(int))
N.to_pickle("code/N.pkl")
