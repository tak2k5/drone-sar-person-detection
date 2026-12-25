import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from cut import *
import json, glob, os
man = json.load(open("z3/dan3r_manifest.json")); its = {it["name"]: it for it in (man.get("items") or man["images"])}
tn = {os.path.basename(p): p for p in glob.glob("z3/tn/train/*.jpg")}
have = [os.path.basename(p) for p in glob.glob("z3/dan3r/**/*.jpg", recursive=True)]
print(len(have), "ảnh dan3r;", sum(its[n]["bg"] in tn for n in have if n in its), "có nền TN trong zip")
tiles = []; stat = {"ok": 0, "fail": 0}
for n in sorted(have):
    it = its.get(n)
    if not it or it["bg"] not in tn: continue
    comp = cv2.imread(glob.glob(f"z3/dan3r/**/{n}", recursive=True)[0]); bg = cv2.imread(tn[it["bg"]])
    if comp.shape != bg.shape: print("shape", n, comp.shape, bg.shape); continue
    # nhiễu JPEG ngoài vùng dán
    d = cv2.absdiff(comp, bg).max(axis=2); print(n, it["distance_m"], "diff p50/p99/max ngoài box:", np.percentile(d, 50), np.percentile(d, 99), d.max())
    for b in it["boxes"]:
        if b.get("kind") not in ("alt", "fp") or not b.get("masked") or b.get("vis", 0) < 70: continue
        r = extract_cutout(comp, bg, b["bbox"])
        if r is None: stat["fail"] += 1; continue
        stat["ok"] += 1
        c, a, bx, frac = r
        g = np.full_like(c, (0, 255, 0)); vis = (c * a[..., None] + g * (1 - a[..., None])).astype(np.uint8)
        t = np.hstack([cv2.resize(c, (96, 96), interpolation=cv2.INTER_NEAREST), cv2.resize(vis, (96, 96), interpolation=cv2.INTER_NEAREST)])
        cv2.putText(t, f"{it['distance_m']}m {b['kind']} {frac:.2f}", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1)
        tiles.append(t)
print(stat)
ncol = 8; tiles = tiles[:64]; nrow = (len(tiles) + ncol - 1) // ncol; S = np.zeros((nrow * 96, ncol * 192, 3), np.uint8)
for i, t in enumerate(tiles): S[(i // ncol) * 96:(i // ncol + 1) * 96, (i % ncol) * 192:(i % ncol + 1) * 192] = t
cv2.imwrite("sheets/cutouts.jpg", S); print(S.shape)
