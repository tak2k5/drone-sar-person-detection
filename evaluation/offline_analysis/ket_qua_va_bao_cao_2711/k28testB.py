"""28/11: l40fp trừ m40fp trên TEST của B (Bảng XVI), NOMAD AP50 10-50 m (như Bảng XVI), theo độ cao, 70-90 m; FP AP50.
Bootstrap cặp theo actor NOMAD (FP: theo chuỗi/video), 2000 lần. Chấm nhanh theo ảnh, kiểm với pycocotools."""
import sys; sys.path.insert(0, ".")
import gzip, json, random
from collections import defaultdict
import numpy as np
import fa26_common as C, fa26_t5 as T
from lib import ap
Z = sys.argv[1]; NB = int(sys.argv[2])
def iou(b, g, crowd):
    ix = max(0.0, min(b[0] + b[2], g[0] + g[2]) - max(b[0], g[0])); iy = max(0.0, min(b[1] + b[3], g[1] + g[3]) - max(b[1], g[1]))
    i = ix * iy
    return i / (b[2] * b[3] + 1e-12) if crowd else i / (b[2] * b[3] + g[2] * g[3] - i + 1e-12)
def per_image(gt, dets, ids):
    G = defaultdict(list)
    for a in gt["annotations"]:
        if a["image_id"] in ids:
            G[a["image_id"]].append(a)
    D = defaultdict(list)
    for d in dets:
        if d["image_id"] in ids:
            D[d["image_id"]].append(d)
    res = {}
    for i in ids:
        gs = sorted(G.get(i, []), key=lambda a: bool(a.get("iscrowd")))
        ign = [bool(a.get("iscrowd")) for a in gs]
        used = [False] * len(gs); rec = []
        for d in sorted(D.get(i, []), key=lambda d: -d["score"])[:100]:
            best, m = 0.5 - 1e-10, -1
            for j, g in enumerate(gs):
                if used[j] and not ign[j]:
                    continue
                if m > -1 and not ign[m] and ign[j]:
                    break
                u = iou(d["bbox"], g["bbox"], ign[j])
                if u < best:
                    continue
                best, m = u, j
            if m == -1:
                rec.append((d["score"], False))
            elif not ign[m]:
                used[m] = True; rec.append((d["score"], True))
            else:
                used[m] = True
        res[i] = (np.array([r[0] for r in rec], float), np.array([r[1] for r in rec], bool), sum(1 for x in ign if not x))
    return res
out = {}
for src in ("nomad", "fp"):
    L = {m: json.load(gzip.open(f"{Z}/{d}/testB_{m}_{src}.json.gz")) for m, d in (("yolo26m-p2", "m40/ket_qua_yolo26m-p2_fp40"), ("yolo26l-p2", "l40/ket_qua_yolo26l-p2_fp40"))}
    assert L["yolo26m-p2"]["gt_md5"] == L["yolo26l-p2"]["gt_md5"], src
    gt = L["yolo26m-p2"]["gt"]
    groups = ({"10-50m": (10, 30, 50), "10m": (10,), "30m": (30,), "50m": (50,), "70-90m": (70, 90)} if src == "nomad" else {"fp": None})
    unit = (lambda im: im.get("actor")) if src == "nomad" else (lambda im: im.get("seq") or im.get("video") or im["file_name"].rsplit("/", 1)[0])
    for g, al in groups.items():
        ids = set(T.nomad_ids(gt, al)) if al else {im["id"] for im in gt["images"]}
        P = {m: per_image(gt, L[m]["dets"], ids) for m in L}
        by = defaultdict(list)
        for im in gt["images"]:
            if im["id"] in ids:
                by[unit(im)].append(im["id"])
        U = sorted(by, key=str); rng = random.Random(0)
        base = {m: ap([P[m][i] for i in ids]) for m in P}
        ref = C.coco_metrics(gt, L["yolo26l-p2"]["dets"], img_ids=sorted(ids))["AP50"]
        assert abs(base["yolo26l-p2"] - ref) < 0.05, (g, base, ref)
        xs = []
        for _ in range(NB):
            sel = [i for u in [rng.choice(U) for _ in U] for i in by[u]]
            xs.append(ap([P["yolo26l-p2"][i] for i in sel]) - ap([P["yolo26m-p2"][i] for i in sel]))
        xs = np.array(xs)
        out[g] = {"m40": round(base["yolo26m-p2"], 2), "l40": round(base["yolo26l-p2"], 2), "d": round(base["yolo26l-p2"] - base["yolo26m-p2"], 2),
                  "ci95": [round(float(np.quantile(xs, .025)), 2), round(float(np.quantile(xs, .975)), 2)], "p_le0": round(float((xs <= 0).mean()), 4),
                  "units": len(U), "n_img": len(ids)}
        print(g, out[g], flush=True)
json.dump(out, open("../k28testB.json", "w"), indent=1)
