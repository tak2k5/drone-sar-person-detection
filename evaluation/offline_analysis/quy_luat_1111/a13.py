import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import cv2, pickle, os
e = json.load(gzip.open(f"{RUNS['L']}/test_Lp2tnd_nomad.json.gz"))
IMG = {im["file_name"]: im for im in e["gt"]["images"]}
GT = defaultdict(list); DT = defaultdict(list)
for a in e["gt"]["annotations"]: GT[a["image_id"]].append(a)
for d in e["dets"]: DT[d["image_id"]].append(d)
pickle.dump({"IMG": IMG, "GT": dict(GT), "DT": dict(DT)}, open("code/test_L_dets.pkl", "wb"))
def draw(fn, out, thr=0.05):
    im = IMG[fn.replace("nomad/", "", 1)]; s = 1920 / im["width"]
    a = cv2.imread("z1/khung_nomad_test/" + fn)
    for g in GT[im["id"]]:
        x, y, w, h = [v * s for v in g["bbox"]]
        cv2.rectangle(a, (int(x) - 12, int(y) - 12), (int(x + w) + 12, int(y + h) + 12), (0, 255, 255), 2)
        cv2.putText(a, f"GT v{g.get('vis_raw')}", (int(x) - 12, int(y) - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    for d in DT[im["id"]]:
        if d["score"] < thr: continue
        x, y, w, h = [v * s for v in d["bbox"]]
        cv2.rectangle(a, (int(x) - 4, int(y) - 4), (int(x + w) + 4, int(y + h) + 4), (0, 0, 255), 2)
        cv2.putText(a, f"{d['score']:.2f}", (int(x), int(y + h) + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(out, a, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(out, a.shape)
os.makedirs("sheets/frames", exist_ok=True)
for fn in sys.argv[1:]:
    draw(fn, "sheets/frames/" + os.path.basename(fn))
