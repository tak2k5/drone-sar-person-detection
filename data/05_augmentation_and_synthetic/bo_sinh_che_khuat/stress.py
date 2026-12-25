"""Kiểm bộ sinh trên ảnh thử với nhiều seed: không lỗi, box mới nằm trong box cũ, mức thấy >= 20, P và E cùng người."""
import json, time, traceback, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import fa26_occ as O
tb = Path(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
man = json.load(open(tb / "testbed.json"))
imgs = [(m, cv2.cvtColor(cv2.imread(str(tb / m["file"])), cv2.COLOR_BGR2RGB)) for m in man]
err, n_ok, n_none, T = [], Counter(), Counter(), Counter()
cov, tex, fam, paired, dis = [], Counter(), Counter(), [], Counter()
t0 = time.time()
for rep in range(reps):
    for i, (m, img) in enumerate(imgs):
        anns = [{**a, "iscrowd": a.get("iscrowd") or 0} for a in m["anns"]]
        out = {}
        for mode in ("P", "E"):
            t = time.time()
            try:
                r = O.synth(img, anns, source=m["source"], mode=mode, seed=(7, i, rep))
            except Exception:
                err.append((m["file"], mode, rep, traceback.format_exc()[-800:])); continue
            T[mode] += time.time() - t
            if r is None:
                n_none[mode] += 1; continue
            n_ok[mode] += 1
            img2, new, info = r
            out[mode] = [a["id"] for a in new if a.get("occ")]
            assert img2.shape == img.shape and img2.dtype == np.uint8
            for a0, a1 in zip(anns, new):
                x, y, w, h = a1["bbox"]; X, Y, W_, H_ = a0["bbox"]
                assert x >= X - 1e-6 and y >= Y - 1e-6 and x + w <= X + W_ + 1e-6 and y + h <= Y + H_ + 1e-6, (a0, a1)
                if a1.get("occ"):
                    cov.append((mode, a1["occ"], O.vis_raw_of(a0), a1["vis_raw"], a1["bbox"][2] * a1["bbox"][3] / (W_ * H_)))
                    assert a1["vis_cont"] >= 20 - 1e-6
            for p in info["persons"]:
                if mode == "P" and p["ok"]:
                    fam[p["family"]] += 1; tex[p.get("tex")] += 1
            for d in info["distractors"]:
                dis[(mode, d["ok"])] += 1
        if "P" in out and "E" in out:
            paired.append(out["P"] == out["E"])
print("lỗi:", len(err)); [print(e) for e in err[:3]]
print("ảnh tạo được:", dict(n_ok), "không che được:", dict(n_none))
print("thời gian trung bình (s/ảnh):", {k: round(T[k] / max(1, n_ok[k] + n_none[k]), 2) for k in T})
for mode in ("P", "E"):
    c = [x for x in cov if x[0] == mode]
    print(mode, "người bị che", len(c), "| phần che trung vị", round(float(np.median([x[1] for x in c])), 2),
          "| mức thấy mới:", dict(sorted(Counter(O.VIS_MAIN[x[3]] for x in c).items())), "| mức gốc:", dict(sorted(Counter(x[2] for x in c).items())),
          "| box mới/cũ trung vị", round(float(np.median([x[4] for x in c])), 2), "| box co lại:", sum(1 for x in c if x[4] < 0.98))
print("họ:", dict(fam), "| nguồn vân:", dict(tex), "| vật che nền:", dict(dis))
print("P và E che đúng cùng người:", f"{sum(paired)}/{len(paired)}")
print("tổng", round(time.time() - t0, 1), "s")
