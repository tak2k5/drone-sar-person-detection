"""Ước lượng thời gian sinh cho tập A: đếm ảnh có người che được (theo nhãn), đo thời gian một lần gọi có/không tạo ảnh."""
import json, pickle, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import fa26_occ as O

nomad_pkl, fp_pkl, sel, tb = sys.argv[1:5]
A = json.load(open(sel, encoding="utf-8"))["A"]
cnt = {}
for src, pkl, k, keep in (("nomad", nomad_pkl, 1920 / 5472, lambda im: im["actor"] in set(A["nomad_actors"])),
                          ("fp", fp_pkl, 1.0, lambda im: im["seq"] in set(A["fp_videos"]))):
    d = pickle.load(open(pkl, "rb"))["clean"]["train"]
    by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append({**a, "bbox": [v * k for v in a["bbox"]]})
    n = prod = ign = 0
    pe = 0
    for im in d["images"]:
        if not keep(im):
            continue
        n += 1
        anns = by.get(im["id"], [])
        if any(a.get("iscrowd") for a in anns):
            ign += 1
            continue
        e = [a for a in anns if O.eligible(a)]
        pe += len(e)
        prod += bool(e)
    cnt[src] = {"images": n, "with_ignore": ign, "with_eligible_person": prod, "eligible_persons": pe}
print(json.dumps(cnt, ensure_ascii=False))

man = json.load(open(Path(tb) / "testbed.json", encoding="utf-8"))
T = {(m, p): [] for m in "PE" for p in (True, False)}
io = []
for i, m in enumerate(man):
    t = time.time()
    bgr = cv2.imread(str(Path(tb) / m["file"]))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    anns = [{**a, "iscrowd": a.get("iscrowd") or 0} for a in m["anns"]]
    for c in range(3):
        for mode in "PE":
            t0 = time.time()
            r = O.synth(rgb, anns, source=m["source"], mode=mode, seed=(7, i, c))
            T[(mode, r is not None)].append(time.time() - t0)
            if r is not None and mode == "P":
                t1 = time.time()
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(r[0], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                io.append(time.time() - t1)
for k, v in T.items():
    if v:
        print(k, "n", len(v), "mean %.3f s" % np.mean(v), "p90 %.3f s" % np.percentile(v, 90))
print("encode jpg %.3f s" % np.mean(io))
