import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
e = load_eval(f"{RUNS['L']}/eval_nomad_val.json.gz"); gt = e["gt"]
G = defaultdict(list); D = defaultdict(list)
for a in gt["annotations"]:
    if not a.get("iscrowd"): G[a["image_id"]].append(a)
for d in e["dets"]:
    if d["score"] >= 0.15: D[d["image_id"]].append(d)
IM = {im["id"]: im for im in gt["images"]}
rows = []
for i, g in G.items():
    d = D.get(i, [])
    if not d: continue
    M = iou([x["bbox"] for x in d], [a["bbox"] for a in g])
    for j, a in enumerate(g):
        t = int(M[:, j].argmax())
        if M[t, j] < 0.1: continue
        b, c = d[t]["bbox"], a["bbox"]
        rows.append({"dist": IM[i]["distance_m"], "vis_raw": a["vis_raw"], "iou": M[t, j], "score": d[t]["score"], "gsz": (c[2] * c[3]) ** .5,
                     "rw": b[2] / c[2], "rh": b[3] / c[3], "ra": (b[2] * b[3]) / (c[2] * c[3]),
                     "dx": (b[0] + b[2] / 2 - c[0] - c[2] / 2), "dy": (b[1] + b[3] / 2 - c[1] - c[3] / 2)})
R = pd.DataFrame(rows); R["cerr"] = np.hypot(R.dx, R.dy); R["cerr_rel"] = R.cerr / R.gsz
R["vg"] = pd.cut(R.vis_raw, [0, 20, 40, 60, 100]); R["lo"] = R.iou < 0.5
print("n", len(R), "| IoU<0.5:", R.lo.mean().round(3))
print(R.groupby("dist")[["iou", "rw", "rh", "ra", "cerr", "cerr_rel", "lo"]].median().round(2).assign(lo_mean=R.groupby("dist").lo.mean().round(3), n=R.groupby("dist").size()).to_string())
print(R.groupby("vg", observed=True)[["iou", "rw", "rh", "ra", "cerr", "cerr_rel"]].median().round(2).assign(lo_mean=R.groupby("vg", observed=True).lo.mean().round(3), n=R.groupby("vg", observed=True).size()).to_string())
lo = R[R.lo]
print("\nTrong các ca IoU<0.5: tỉ lệ diện tích dự đoán/nhãn:", lo.ra.describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_dict())
print("  box dự đoán to hơn 1,5 lần:", (lo.ra > 1.5).mean().round(2), "| nhỏ hơn 0,67 lần:", (lo.ra < 0.67).mean().round(2), "| lệch tâm > 0,5 cỡ box:", (lo.cerr_rel > 0.5).mean().round(2))
print("  theo vis:", lo.groupby("vg", observed=True).ra.median().round(2).to_dict(), lo.groupby("vg", observed=True).size().to_dict())
# nếu co/giãn box theo một hệ số chung thì AP50 đổi thế nào? (chỉ để hiểu, không dùng để chỉnh)
print("\nTrung vị rw, rh theo cỡ nhãn:"); R["gb"] = pd.cut(R.gsz, [0, 6, 9, 13, 20, 40, 400]); print(R.groupby("gb", observed=True)[["rw", "rh", "ra", "iou"]].median().round(2).assign(n=R.groupby("gb", observed=True).size(), lo=R.groupby("gb", observed=True).lo.mean().round(2)).to_string())
