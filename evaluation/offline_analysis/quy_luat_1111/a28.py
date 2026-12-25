import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import re
def static_share(path, scale_to_1920=True, thr=0.25):
    e = json.load(gzip.open(path)); gt = e["gt"]
    gs, dr = match(gt, e["dets"], 0.5)
    IMG = {im["id"]: im for im in gt["images"]}
    rows = []
    for (i, s, tp, ig, mx, bb) in dr:
        if tp or ig or s < thr or mx >= 0.1: continue
        im = IMG[i]; f = 1920 / im["width"]
        rows.append({"clip": (im["actor"], im["distance_m"]), "cx": (bb[0] + bb[2] / 2) * f, "cy": (bb[1] + bb[3] / 2) * f, "score": s, "img": i})
    F = pd.DataFrame(rows); tot = len(F); rep = 0; nobj = 0; per_clip = []
    for c, g in F.groupby("clip"):
        pts = g[["cx", "cy"]].values; used = np.zeros(len(pts), bool); o = np.argsort(-g.score.values)
        for i in o:
            if used[i]: continue
            near = (np.hypot(*(pts - pts[i]).T) < 40) & ~used; used |= near
            nimg = g.img.values[near]; k = len(set(nimg))
            if k >= 5: rep += int(near.sum()); nobj += 1
    nclip = len({(im["actor"], im["distance_m"]) for im in gt["images"]})
    return tot, rep, nobj, nclip, F["clip"].nunique()
for name, p in [("L val", f"{RUNS['L']}/eval_nomad_val.json.gz"), ("L TEST", f"{RUNS['L']}/test_Lp2tnd_nomad.json.gz")]:
    tot, rep, nobj, nclip, nc = static_share(p)
    print(f"{name}: báo nhầm điểm >= 0,25 ở chỗ không có người: {tot}; trong đó thuộc vật lặp >= 5 khung: {rep} ({rep/tot*100:.0f} %), từ {nobj} vật; {nc}/{nclip} clip có báo nhầm")
