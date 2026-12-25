"""28/11: chấm test MỘT lần cho hệ V3 mới theo luật goi_v3_20ep_2511 (V3ad20 SWA thay Lfin4thad), so với V3 hiện tại và V2."""
import sys as _s; _s.path.insert(0, ".")
import gzip, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import fa26_common as C
import fa26_t5 as T
R, NB = Path(sys.argv[1]), int(sys.argv[2])
F = {"Lad": "test/ket_qua_Lfin4thad/test_Lfin4thad", "Lms": "test/ket_qua_Lfin4thadms/test_Lfin4thadms",
     "nb": "test/ket_qua_T13nb/test_T13nbswa", "ft": "ft/test_V3synbftswa", "ad20": "v20/test_V3ad20swa",
     "Ld4v": "test/ket_qua_Ld4v/test_Ld4v", "Ld4s1v": "test/ket_qua_Ld4s1v/test_Ld4s1v"}
SYS = {"V2": ["Ld4v", "Ld4s1v"], "V3cu": ["Lad", "Lms", "nb", "ft"], "V3moi": ["ad20", "Lms", "nb", "ft"], "ad20": ["ad20"], "Lad": ["Lad"]}
out = {}
for s in ("nomad", "fp"):
    L = {k: json.load(gzip.open(R / f"{F[k]}_{s}.json.gz")) for k in F}
    assert len({L[k]["gt_md5"] for k in L}) == 1, s
    gt = L["nb"]["gt"]
    for n, mem in SYS.items():
        d = C.fuse_runs([L[k]["dets"] for k in mem]) if len(mem) > 1 else L[mem[0]]["dets"]
        if s == "nomad":
            ids = T.nomad_ids(gt, (10, 30, 50))
            r = {"10-50": C.coco_metrics(gt, d, img_ids=ids)["AP50"]}
            for dd in (10, 30, 50):
                r[f"{dd}m"] = C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, (dd,)))["AP50"]
            r["70-90"] = C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, (70, 90)))["AP50"]
            for v in (20, 40):
                r[f"v{v}"] = C.coco_metrics(gt, d, img_ids=ids, ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)["AP50"]
            out.setdefault(n, {}).update(r); out[n]["_d"] = d
        else:
            out.setdefault(n, {})["FP"] = C.coco_metrics(gt, d)["AP50"]
    if s == "nomad":
        GT = gt
for n, r in out.items():
    print(f"{n:6s} " + " ".join(f"{k} {v:5.2f}" for k, v in r.items() if not k.startswith("_")), flush=True)
gt = GT
ids = set(T.nomad_ids(gt, (10, 30, 50)))
G, GC = defaultdict(list), defaultdict(list)
for a in gt["annotations"]:
    if a["image_id"] in ids:
        (GC if a.get("iscrowd") else G)[a["image_id"]].append(a["bbox"])
exec(open("_fast.py").read())
PK = {n: per_image(out[n]["_d"]) for n in ("V2", "V3cu", "V3moi")}
for n in PK:
    print(n, "AP nhanh", round(ap(list(PK[n].values())), 2), flush=True)
by_actor = defaultdict(list)
for im in gt["images"]:
    if im["id"] in ids:
        by_actor[im["actor"]].append(im["id"])
actors = sorted(by_actor); rng = random.Random(0)
Dd = {"moi-V2": [], "moi-cu": []}
for b in range(NB):
    pick = [rng.choice(actors) for _ in actors]
    sel = [i for a in pick for i in by_actor[a]]
    v = {n: ap([PK[n][i] for i in sel]) for n in PK}
    Dd["moi-V2"].append(v["V3moi"] - v["V2"]); Dd["moi-cu"].append(v["V3moi"] - v["V3cu"])
res = {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in out.items()}
for k, x in Dd.items():
    x = np.array(x)
    res[k] = {"ci95": [round(float(np.quantile(x, .025)), 2), round(float(np.quantile(x, .975)), 2)], "p_le0": round(float((x <= 0).mean()), 4), "n": NB, "actors": len(actors)}
    print(k, res[k], flush=True)
json.dump(res, open("../k28test.json", "w"), indent=1)
