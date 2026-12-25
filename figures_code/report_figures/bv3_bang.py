"""B-V3 numbers for the branch B result tables (report thread request 29/11). Run inside r25b/an: python bv3_bang.py <scratchpad> <out.json>"""
import sys as _s; _s.path.insert(0, ".")
import gzip, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import fa26_common as C
import fa26_t5 as T
S = Path(sys.argv[1]); R = S / "r25"; RV = S / "r25b/runs"
F = {"Lms": "test/ket_qua_Lfin4thadms/test_Lfin4thadms", "nb": "test/ket_qua_T13nb/test_T13nbswa",
     "ft": "ft/test_V3synbftswa", "ad20": "v20/test_V3ad20swa", "Ld4v": "test/ket_qua_Ld4v/test_Ld4v", "Ld4s1v": "test/ket_qua_Ld4s1v/test_Ld4s1v"}
V3, V2 = ["ad20", "Lms", "nb", "ft"], ["Ld4v", "Ld4s1v"]
def m4(m): return {k: m[k] for k in ("AP", "AP50", "AP75", "AR100")}
out = {"note": "B-V3 = WBF of V3ad20 SWA + Lfin4thadms + T13nb SWA + V3synbft SWA (final B-V3, same files as k28test 59.93). fa26_common.coco_metrics (pycocotools); saved files drop dets < 0.005, so values can be 0.1-0.2 below the official evaluator (B-V2 from the same files: test NOMAD 10-50 AP50 55.72 vs 55.6 official)."}
fuse = lambda L, mem: C.fuse_runs([L[k]["dets"] for k in mem])
# (1),(3) test overall + FP by vis
D = {}
for s in ("nomad", "fp"):
    L = {k: json.load(gzip.open(R / f"{F[k]}_{s}.json.gz")) for k in F}
    assert len({L[k]["gt_md5"] for k in L}) == 1
    gt = L["nb"]["gt"]; d3 = fuse(L, V3); d2 = fuse(L, V2)
    out[f"test_{s}_overall"] = {"B-V3": m4(C.coco_metrics(gt, d3)), "B-V2_same_files": m4(C.coco_metrics(gt, d2))}
    if s == "fp":
        out["test_fp_by_vis"] = {f"v{v}": {k: C.coco_metrics(gt, d3, ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)[k] for k in ("AP", "AP50")} for v in (20, 40, 70, 100)}
    else:
        D["test"] = (gt, d3, d2)
# (2) validation NOMAD all heights
VF = {"ad20": "ad20S/eval_nomad_val_swa", "Lms": "Lfin4thadms/eval_nomad_val", "nb": "T13nb/eval_nomad_val_swa", "ft": "ftS/eval_nomad_val_swa"}
LV = {k: json.load(gzip.open(RV / f"{v}.json.gz")) for k, v in VF.items()}
assert len({LV[k]["gt_md5"] for k in LV}) == 1
gv = LV["nb"]["gt"]; dv = fuse(LV, V3)
out["val_nomad_overall"] = {"B-V3": m4(C.coco_metrics(gv, dv)),
                            "check_10_50_AP50": C.coco_metrics(gv, dv, img_ids=T.nomad_ids(gv, (10, 30, 50)))["AP50"]}
out["val_fp_overall"] = "not computed: ForestPersons validation predictions are not saved for all four members"
# (5) paired bootstrap, test, NOMAD AP50, B-V3 - B-V2
gt, d3, d2 = D["test"]
exec(open("_fast.py").read().split("def per_image")[0])
src = open("_fast.py").read(); exec("def per_image" + src.split("def per_image", 1)[1])
res = {}
for name, dists in (("all", (10, 30, 50, 70, 90)), ("70-90", (70, 90)), ("10-50", (10, 30, 50))):
    ids = set(T.nomad_ids(gt, dists))
    G, GC = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if a["image_id"] in ids:
            (GC if a.get("iscrowd") else G)[a["image_id"]].append(a["bbox"])
    P3, P2 = per_image(d3), per_image(d2)
    by_actor = defaultdict(list)
    for im in gt["images"]:
        if im["id"] in ids:
            by_actor[im["actor"]].append(im["id"])
    actors = sorted(by_actor); rng = random.Random(0); x = []
    for b in range(2000):
        sel = [i for a in [rng.choice(actors) for _ in actors] for i in by_actor[a]]
        x.append(ap([P3[i] for i in sel]) - ap([P2[i] for i in sel]))
    x = np.array(x)
    full = C.coco_metrics(gt, d3, img_ids=sorted(ids))["AP50"] - C.coco_metrics(gt, d2, img_ids=sorted(ids))["AP50"]
    res[name] = {"delta_AP50": round(full, 2), "ci95": [round(float(np.quantile(x, .025)), 2), round(float(np.quantile(x, .975)), 2)],
                 "p_le0": round(float((x <= 0).mean()), 4), "resamples": 2000, "seed": 0, "actors": len(actors)}
    print(name, res[name], flush=True)
out["test_bootstrap_BV3_minus_BV2_nomad_AP50"] = res
out["val_bootstrap"] = "not computed: B-V2 twin-pair (Ld4 + Ld4s1) validation predictions are not at hand"
# (6) false alarms on the 100 empty forest images of test actors
TF = {"ad20": "ad20S/tn_dets_swa", "Lms": "Lfin4thadms/tn_dets", "nb": "T13nb/tn_dets_swa", "ft": "ftS/tn_dets_swa"}
TT = {k: json.load(gzip.open(RV / f"{v}.json.gz")) for k, v in TF.items()}
ims = TT["ad20"]["images"]
for k in TT:
    assert [(i["id"], i["file_name"]) for i in TT[k]["images"]] == [(i["id"], i["file_name"]) for i in ims], k
td = C.fuse_runs([TT[k]["dets"] for k in V3])
test_ids = {i["id"] for i in ims if i["role"] == "test"}
ids1050 = {i["id"] for i in ims if i["role"] == "test" and i["distance_m"] in (10, 30, 50)}
fa = {}
for thr in (0.25, 0.5):
    fa[f">={thr}"] = {"all": sum(1 for x in td if x["image_id"] in test_ids and x["score"] >= thr),
                      "10-50": sum(1 for x in td if x["image_id"] in ids1050 and x["score"] >= thr)}
out["false_alarms_test_tn"] = {"n_images": len(test_ids), "n_images_10_50": len(ids1050), "B-V3": fa,
                               "note": "count of fused detections at or above the score on the empty images (test actors, 5 heights each)"}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[2], "w"), indent=1)
