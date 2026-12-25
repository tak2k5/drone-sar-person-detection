import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import os, glob, cv2
D = pd.read_pickle("code/TNd.pkl")
have = {os.path.basename(p): p for p in glob.glob("z3/tn/**/*.jpg", recursive=True)}
print("TN có trong zip:", len(have), pd.Series([p.split("/")[2] for p in have.values()]).value_counts().to_dict())
ev = D[D.role.isin(["val", "test"]) & (D.score >= D.thr)].copy()
ev["have"] = ev.name.isin(have); print("báo nhầm trên ảnh có sẵn:", ev.groupby("run").have.mean().round(2).to_dict())
# gộp theo chỗ: cùng ảnh, IoU >= 0.3
spots = []
for name, g in ev.groupby("name"):
    g = g.sort_values("score", ascending=False); kept = []
    for _, r in g.iterrows():
        for k in kept:
            if iou(r.bbox, k["bbox"])[0, 0] >= 0.3: k["runs"][r.run] = max(k["runs"].get(r.run, 0), r.score); break
        else: kept.append({"name": name, "bbox": r.bbox, "runs": {r.run: r.score}, "dist": r.dist, "role": r.role, "actor": r.actor})
    spots += kept
S = pd.DataFrame(spots)
S["ctl"] = S.runs.map(lambda r: sum(k in r for k in ("Ld2", "Ld2s1"))); S["d3"] = S.runs.map(lambda r: sum(k in r for k in ("Ld3", "Ld3s1")))
print("số chỗ:", len(S)); print(pd.crosstab(S.ctl, S.d3))
print("chỗ chỉ dan-3 thấy (ctl=0) theo dist:", S[(S.ctl == 0)].groupby("dist").size().to_dict(), "| chỉ đối chứng thấy:", S[(S.d3 == 0)].groupby("dist").size().to_dict(), "| cả hai:", S[(S.ctl > 0) & (S.d3 > 0)].groupby("dist").size().to_dict())
S["sz"] = S.bbox.map(lambda b: (b[2] * b[3]) ** .5)
print("cỡ box: chỉ dan-3", S[S.ctl == 0].sz.describe().round(1).to_dict()); print("cỡ box: chỉ đối chứng", S[S.d3 == 0].sz.describe().round(1).to_dict())
def tiles_for(sub, tag):
    out = []
    for _, r in sub.iterrows():
        if r["name"] not in have: continue
        im = cv2.imread(have[r["name"]]); x, y, w, h = r.bbox
        Sd = int(max(96, 4 * max(w, h))); cx, cy = int(x + w / 2), int(y + h / 2)
        x0, y0 = max(0, min(im.shape[1] - Sd, cx - Sd // 2)), max(0, min(im.shape[0] - Sd, cy - Sd // 2))
        c = cv2.resize(im[y0:y0 + Sd, x0:x0 + Sd], (256, 256), interpolation=cv2.INTER_CUBIC); f = 256 / Sd
        cv2.rectangle(c, (int((x - x0) * f) - 3, int((y - y0) * f) - 3), (int((x + w - x0) * f) + 3, int((y + h - y0) * f) + 3), (0, 0, 255), 1)
        cv2.rectangle(c, (0, 0), (256, 14), (0, 0, 0), -1)
        cv2.putText(c, f"{tag} A{r.actor} {r.dist}m " + " ".join(f"{k[2:]}:{v:.2f}" for k, v in r.runs.items()), (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(c)
    return out
T = tiles_for(S[(S.ctl == 0)].sort_values("d3", ascending=False), "D3") [:30] + tiles_for(S[(S.ctl > 0) & (S.d3 > 0)], "CA2")[:20] + tiles_for(S[S.d3 == 0], "DC")[:10]
ncol = 10; nrow = (len(T) + ncol - 1) // ncol; Sh = np.zeros((nrow * 256, ncol * 256, 3), np.uint8)
for i, t in enumerate(T): Sh[(i // ncol) * 256:(i // ncol + 1) * 256, (i % ncol) * 256:(i % ncol + 1) * 256] = t
cv2.imwrite("sheets/tn_fa.jpg", Sh, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(Sh.shape, len(T))
