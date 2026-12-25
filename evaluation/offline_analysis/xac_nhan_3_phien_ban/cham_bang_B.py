"""Số cho mọi bảng nhánh B theo MỘT quy tắc. python cham_bang_B.py <thư mục ket_qua_*> <cut> <out.json>
cut = 0.005: bỏ khung ghép có điểm < 0,005 sau WBF (như file B-V2 chính thức); cut = 0: không bỏ.
NOMAD 1920 + lật ngang, FP 1920 không lật. Bootstrap 2000 lượt theo actor, seed 0, AP50 NOMAD."""
import sys as _s; _s.path.insert(0, ".")
import gzip, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import fa26_common as C
import fa26_t5 as T
Y = Path(sys.argv[1]); CUT = float(sys.argv[2]); OUT = sys.argv[3]
def L(p): return json.load(gzip.open(p))
V3 = [("V3ad20", "swa"), ("Lfin4thadms", ""), ("T13nb", "swa"), ("V3synbft", "swa")]
SYS_T = {"B-V1": [("Lp2tnd", "")], "B-V2": [("Ld4v", ""), ("Ld4s1v", "")], "B-V3": V3,
         "B-V3_base": [("Lfin4thad", "")] + V3[1:], "R1_single": [V3[0]]}
SYS_V = {"B-V1": [("Lp2tnd", "")], "B-V2": [("Ld4", ""), ("Ld4s1", "")], "B-V3": V3, "B-V3_base": [("Lfin4thad", "")] + V3[1:], "R1_single": [V3[0]]}
def fuse(lst): return lst[0] if len(lst) == 1 else [d for d in C.fuse_runs(lst) if d["score"] >= CUT]
def m4(gt, d, **k):
    x = C.coco_metrics(gt, d, **k); return {q: x[q] for q in ("AP", "AP50", "AP75", "AR100")}
def m2(gt, d, **k):
    x = C.coco_metrics(gt, d, **k); return {q: x[q] for q in ("AP", "AP50")}
vis = lambda v: (lambda a: a.get("vis") != v)
out = {"rule": f"WBF then drop fused boxes with score < {CUT}" if CUT else "WBF, no cut after fusion",
       "systems": {"B-V3": "V3ad20 SWA + Lfin4thadms + T13nb SWA + V3synbft SWA", "B-V3_base": "Lfin4thad + Lfin4thadms + T13nb SWA + V3synbft SWA",
                   "R1_single": "V3ad20 SWA alone", "B-V2_test": "Ld4v + Ld4s1v", "B-V2_val": "twin pair Ld4 + Ld4s1 (no validation actors in training)"},
       "missing": []}
DT, DV = {}, {}
for part in ("nomad", "fp"):
    for v, mem in SYS_T.items():
        F = [L(Y / f"ket_qua_{r}/test_{r}{s}_{part}.json.gz") for r, s in mem]
        gt = F[0]["gt"]; d = fuse([f["dets"] for f in F]); o = out.setdefault(v, {})
        o[f"test_{part}_overall"] = m4(gt, d)
        if part == "fp":
            o["test_fp_by_vis"] = {f"v{x}": m2(gt, d, ignore=vis(x), skip_empty=True) for x in (20, 40, 70, 100)}
        else:
            ids1050 = T.nomad_ids(gt, (10, 30, 50))
            o["test_nomad_by_distance"] = {f"{x}m": m2(gt, d, img_ids=T.nomad_ids(gt, (x,))) for x in (10, 30, 50, 70, 90)}
            o["test_nomad_by_range"] = {"10-50": m2(gt, d, img_ids=ids1050), "70-90": m2(gt, d, img_ids=T.nomad_ids(gt, (70, 90)))}
            o["test_nomad_by_vis"] = {f"v{x}": m2(gt, d, ignore=vis(x), skip_empty=True) for x in (20, 40, 70, 100)}
            o["test_nomad_10_50_by_vis_AP50"] = {f"v{x}": C.coco_metrics(gt, d, img_ids=ids1050, ignore=vis(x), skip_empty=True)["AP50"] for x in (20, 40, 70, 100)}
            DT[v] = d; GT = gt
        print("test", part, v, o[f"test_{part}_overall"], flush=True)
for part in ("nomad", "fp"):
    for v, mem in SYS_V.items():
        fs = [Y / f"ket_qua_{r}/eval_{part}_val{'_swa' if s else ''}.json.gz" for r, s in mem]
        o = out[v]
        if not all(p.exists() for p in fs):
            o[f"val_{part}_overall"] = "not computed: " + ", ".join(str(p.relative_to(Y)) for p in fs if not p.exists()) + " not saved"
            continue
        F = [L(p) for p in fs]; gt = F[0]["gt"]; d = fuse([f["dets"] for f in F])
        o[f"val_{part}_overall"] = m4(gt, d)
        if part == "nomad":
            ids1050 = T.nomad_ids(gt, (10, 30, 50))
            o["val_nomad_by_range"] = {"10-50": m2(gt, d, img_ids=ids1050), "70-90": m2(gt, d, img_ids=T.nomad_ids(gt, (70, 90)))}
            o["val_nomad_10_50_by_vis_AP50"] = {f"v{x}": C.coco_metrics(gt, d, img_ids=ids1050, ignore=vis(x), skip_empty=True)["AP50"] for x in (20, 40)}
            DV[v] = d; GV = gt
        print("val", part, v, o[f"val_{part}_overall"], flush=True)
exec(open("_fast.py").read())
def boot(gt, D, a, b, dists):
    global ids, G, GC
    ids = set(T.nomad_ids(gt, dists)); G, GC = defaultdict(list), defaultdict(list)
    for x in gt["annotations"]:
        if x["image_id"] in ids: (GC if x.get("iscrowd") else G)[x["image_id"]].append(x["bbox"])
    PA, PB = per_image(D[a]), per_image(D[b]); by = defaultdict(list)
    for im in gt["images"]:
        if im["id"] in ids: by[im["actor"]].append(im["id"])
    act = sorted(by); rng = random.Random(0); xs = []
    for _ in range(2000):
        sel = [i for q in [rng.choice(act) for _ in act] for i in by[q]]
        xs.append(ap([PA[i] for i in sel]) - ap([PB[i] for i in sel]))
    xs = np.array(xs)
    full = C.coco_metrics(gt, D[a], img_ids=sorted(ids))["AP50"] - C.coco_metrics(gt, D[b], img_ids=sorted(ids))["AP50"]
    return {"delta_AP50": round(full, 2), "ci95": [round(float(np.quantile(xs, .025)), 2), round(float(np.quantile(xs, .975)), 2)],
            "p_le0": round(float((xs <= 0).mean()), 4), "resamples": 2000, "seed": 0, "actors": len(act)}
out["bootstrap_nomad_AP50"] = {}
for a, b in (("B-V2", "B-V1"), ("B-V3", "B-V2"), ("B-V3", "B-V1"), ("B-V3_base", "B-V2"), ("B-V3", "B-V3_base")):
    for name, dd in (("10-50", (10, 30, 50)), ("all", (10, 30, 50, 70, 90)), ("70-90", (70, 90))):
        out["bootstrap_nomad_AP50"][f"test {a} - {b} {name}"] = boot(GT, DT, a, b, dd)
        out["bootstrap_nomad_AP50"][f"val {a} - {b} {name}"] = boot(GV, DV, a, b, dd)
        print(a, b, name, out["bootstrap_nomad_AP50"][f"test {a} - {b} {name}"], out["bootstrap_nomad_AP50"][f"val {a} - {b} {name}"], flush=True)
TNF = {"B-V1": [("Lp2tnd", "")], "B-V2": [("Ld4v", ""), ("Ld4s1v", "")], "B-V3": V3, "B-V3_base": [("Lfin4thad", "")] + V3[1:], "R1_single": [V3[0]]}
ref = L(Y / "ket_qua_V3ad20/tn_dets_swa.json.gz")["images"]; key = {i["file_name"]: i["id"] for i in ref}
te = {i["id"] for i in ref if i["role"] == "test"}; te15 = {i["id"] for i in ref if i["role"] == "test" and i["distance_m"] in (10, 30, 50)}
for v, mem in TNF.items():
    F = [L(Y / f"ket_qua_{r}/tn_dets{'_swa' if s else ''}.json.gz") for r, s in mem]
    for f in F:
        idm = {i["id"]: key.get(i["file_name"], -1) for i in f["images"]}
        for d in f["dets"]: d["image_id"] = idm.get(d["image_id"], -1)
    d = fuse([f["dets"] for f in F])
    out[v]["false_alarms_test_tn"] = {"n_images": len(te), "n_images_10_50": len(te15),
        **{f">={t}": {"all": sum(1 for x in d if x["image_id"] in te and x["score"] >= t), "10-50": sum(1 for x in d if x["image_id"] in te15 and x["score"] >= t)} for t in (0.25, 0.5)}}
    print("TN", v, out[v]["false_alarms_test_tn"], flush=True)
json.dump(out, open(OUT, "w"), indent=1)
