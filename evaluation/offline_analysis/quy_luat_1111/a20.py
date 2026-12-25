import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import os, glob
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
man = json.load(open("z3/tn_manifest.json")); TN = {m["name"]: m for m in man["images"]}
print(len(TN), list(man.keys()), man["images"][0])
THR = {"Ld2": 0.150, "Ld2s1": 0.123, "Ld3": 0.137, "Ld3s1": 0.102}
rows = []
for k in THR:
    e = json.load(gzip.open(f"{RUNS[k]}/tn_dets.json.gz"))
    if k == "Ld2": print(e.keys() if isinstance(e, dict) else type(e)); print({kk: (vv if not isinstance(vv, (list, dict)) else type(vv).__name__ + str(len(vv))) for kk, vv in e.items()})
    dets = e["dets"]; ims = e.get("images") or e.get("gt", {}).get("images")
    if k == "Ld2": print(dets[0], ims[0] if ims else None)
    idn = {im["id"]: im for im in ims} if ims else None
    for d in dets:
        im = idn[d["image_id"]] if idn else None
        name = im.get("name") or os.path.basename(im["file_name"])
        rows.append({"run": k, "name": name, "score": d["score"], "bbox": d["bbox"], "w": im.get("width")})
D = pd.DataFrame(rows); print(D.head(3).to_string()); print(D.name.isin(set(TN)).mean())
D["role"] = D.name.map(lambda n: TN.get(n, {}).get("role")); D["dist"] = D.name.map(lambda n: TN.get(n, {}).get("distance_m")); D["actor"] = D.name.map(lambda n: TN.get(n, {}).get("actor"))
D["thr"] = D.run.map(THR); D["sz"] = D.bbox.map(lambda b: (b[2] * b[3]) ** .5)
D.to_pickle("code/TNd.pkl")
ev = D[D.role.isin(["val", "test"])]
print("\nBáo nhầm TN ở ngưỡng vận hành riêng, theo độ cao:"); print(ev[ev.score >= ev.thr].groupby(["run", "dist"]).size().unstack().fillna(0).astype(int).assign(tong=lambda x: x.sum(1)).to_string())
print("\nỞ ngưỡng chung 0,15:"); print(ev[ev.score >= 0.15].groupby(["run", "dist"]).size().unstack().fillna(0).astype(int).assign(tong=lambda x: x.sum(1)).to_string())
print("\nỞ ngưỡng chung 0,25:"); print(ev[ev.score >= 0.25].groupby(["run", "dist"]).size().unstack().fillna(0).astype(int).assign(tong=lambda x: x.sum(1)).to_string())
print("\ncỡ box báo nhầm (px ở ảnh file) theo run x dist, ngưỡng riêng:"); print(ev[ev.score >= ev.thr].groupby(["run", "dist"]).sz.median().unstack().round(1).to_string())
print("\nsố ảnh TN đánh giá theo dist:", pd.Series([m["distance_m"] for m in TN.values() if m["role"] in ("val", "test")]).value_counts().sort_index().to_dict())
