"""Chấm lại B-V1, B-V2, B-V3 bằng MỘT script, MỘT quy tắc, từ file dự đoán đã lưu (CPU).
Quy tắc: NOMAD suy luận 1920 + lật ngang (imgsz1920f), FP 1920 không lật (như mọi bảng); hệ nhiều model ghép bằng C.fuse_runs
rồi bỏ khung ghép có điểm < 0,005 (đúng như file B-V2 chính thức 14/11); model đơn đã lưu với điểm >= 0,005.
Chạy: python cham_3_phien_ban.py <thư mục chứa các ket_qua_*> <out.json>
Cần: ket_qua_Lp2tnd, ket_qua_Ld4, ket_qua_Ld4s1, ket_qua_Ld4v, ket_qua_Ld4s1v (test + tn), ket_qua_V3ad20, ket_qua_Lfin4thadms, ket_qua_T13nb, ket_qua_V3synbft."""
import sys as _s; _s.path.insert(0, ".")
import gzip, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import fa26_common as C
import fa26_t5 as T
Y = Path(sys.argv[1]); CUT = 0.005
def L(p): return json.load(gzip.open(p))
# (run, swa) cho từng thành viên
TEST = {"B-V1": [("Lp2tnd", "")], "B-V2": [("Ld4v", ""), ("Ld4s1v", "")],
        "B-V3": [("V3ad20", "swa"), ("Lfin4thadms", ""), ("T13nb", "swa"), ("V3synbft", "swa")]}
VAL = {"B-V1": [("Lp2tnd", "")], "B-V2": [("Ld4", ""), ("Ld4s1", "")],   # B-V2 val = cặp sinh đôi (không học actor val)
       "B-V3": TEST["B-V3"]}
def dets(lst):
    if len(lst) == 1: return lst[0]
    return [d for d in C.fuse_runs(lst) if d["score"] >= CUT]
def tfile(r, s, part): return Y / f"ket_qua_{r}/test_{r}{s}_{part}.json.gz"
def vfile(r, s, part):
    if part == "fp": return Y / f"ket_qua_{r}/eval_fp_val{'_swa' if s else ''}.json.gz"
    return Y / f"ket_qua_{r}/eval_nomad_val{'_swa' if s else ''}.json.gz"
def m(gt, d, **k):
    x = C.coco_metrics(gt, d, **k); return {q: x[q] for q in ("AP", "AP50", "AP75", "AR100")}
out = {"rule": __doc__.split("\n")[1:3], "test": {}, "val": {}, "missing": []}
KEEP = {}
for part in ("nomad", "fp"):
    F = {v: [L(tfile(r, s, part)) for r, s in mem] for v, mem in TEST.items()}
    gts = {f["gt_md5"] for v in F for f in F[v]}
    gt = F["B-V3"][2]["gt"]
    for v in F:
        for f in F[v]:   # nhãn giống nhau dù md5 khác (thứ tự khóa)
            assert len(f["gt"]["annotations"]) == len(gt["annotations"]) and len(f["gt"]["images"]) == len(gt["images"])
        d = dets([f["dets"] for f in F[v]]); o = out["test"].setdefault(v, {})
        o[f"{part}_overall"] = m(gt, d)
        if part == "nomad":
            for name, dd in (("10m", (10,)), ("30m", (30,)), ("50m", (50,)), ("70m", (70,)), ("90m", (90,)), ("10-50", (10, 30, 50)), ("70-90", (70, 90))):
                o[f"nomad_{name}"] = m(gt, d, img_ids=T.nomad_ids(gt, dd))
            for vv in (20, 40, 70, 100):
                o[f"nomad_v{vv}"] = m(gt, d, ignore=lambda a, vv=vv: a.get("vis") != vv, skip_empty=True)
            for vv in (20, 40):
                o[f"nomad_10-50_v{vv}_AP50"] = C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, (10, 30, 50)), ignore=lambda a, vv=vv: a.get("vis") != vv, skip_empty=True)["AP50"]
            KEEP[v] = d
        else:
            for vv in (20, 40, 70, 100):
                o[f"fp_v{vv}"] = m(gt, d, ignore=lambda a, vv=vv: a.get("vis") != vv, skip_empty=True)
        print("test", part, v, o[f"{part}_overall"], flush=True)
    if part == "nomad": GT = gt
VKEEP = {}
for part in ("nomad", "fp"):
    for v, mem in VAL.items():
        fs = [vfile(r, s, part) for r, s in mem]
        if not all(p.exists() for p in fs):
            out["missing"].append(f"val {part} {v}: " + ", ".join(str(p.relative_to(Y)) for p in fs if not p.exists()))
            continue
        F = [L(p) for p in fs]; gt = F[0]["gt"]; d = dets([f["dets"] for f in F]); o = out["val"].setdefault(v, {})
        o[f"{part}_overall"] = m(gt, d)
        if part == "nomad":
            o["nomad_10-50"] = m(gt, d, img_ids=T.nomad_ids(gt, (10, 30, 50)))
            o["nomad_70-90"] = m(gt, d, img_ids=T.nomad_ids(gt, (70, 90)))
            VKEEP[v] = (gt, d)
        print("val", part, v, o[f"{part}_overall"], flush=True)
# bootstrap theo actor, AP50 nhanh như mọi bảng (2000 lượt, seed 0)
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
    xs = np.array(xs); full = C.coco_metrics(gt, D[a], img_ids=sorted(ids))["AP50"] - C.coco_metrics(gt, D[b], img_ids=sorted(ids))["AP50"]
    return {"delta_AP50": round(full, 2), "ci95": [round(float(np.quantile(xs, .025)), 2), round(float(np.quantile(xs, .975)), 2)], "p_le0": round(float((xs <= 0).mean()), 4), "actors": len(act)}
out["bootstrap"] = {}
for a, b in (("B-V2", "B-V1"), ("B-V3", "B-V2"), ("B-V3", "B-V1")):
    for name, dd in (("10-50", (10, 30, 50)), ("70-90", (70, 90)), ("all", (10, 30, 50, 70, 90))):
        out["bootstrap"][f"test {a} - {b} {name}"] = r = boot(GT, KEEP, a, b, dd); print("boot test", a, b, name, r, flush=True)
        if a in VKEEP and b in VKEEP:
            gv = VKEEP["B-V3"][0]
            out["bootstrap"][f"val {a} - {b} {name}"] = r = boot(gv, {k: VKEEP[k][1] for k in VKEEP}, a, b, dd); print("boot val", a, b, name, r, flush=True)
# báo nhầm trên 100 ảnh rừng trống của actor test
TNF = {"B-V1": [Y / "ket_qua_Lp2tnd/tn_dets.json.gz"], "B-V2": [Y / "ket_qua_Ld4v/tn_dets.json.gz", Y / "ket_qua_Ld4s1v/tn_dets.json.gz"],
       "B-V3": [Y / "ket_qua_V3ad20/tn_dets_swa.json.gz", Y / "ket_qua_Lfin4thadms/tn_dets.json.gz", Y / "ket_qua_T13nb/tn_dets_swa.json.gz", Y / "ket_qua_V3synbft/tn_dets_swa.json.gz"]}
ref = L(TNF["B-V3"][0])["images"]; key = {i["file_name"]: i for i in ref}
out["false_alarms"] = {}
for v, fs in TNF.items():
    F = [L(p) for p in fs]
    for f in F:   # đổi id ảnh về cùng một bộ theo tên file
        idm = {i["id"]: key[i["file_name"]]["id"] for i in f["images"] if i["file_name"] in key}
        for d in f["dets"]: d["image_id"] = idm.get(d["image_id"], -1)
    d = dets([f["dets"] for f in F])
    te = {i["id"] for i in ref if i["role"] == "test"}; te15 = {i["id"] for i in ref if i["role"] == "test" and i["distance_m"] in (10, 30, 50)}
    out["false_alarms"][v] = {f">={t}": {"all": sum(1 for x in d if x["image_id"] in te and x["score"] >= t), "10-50": sum(1 for x in d if x["image_id"] in te15 and x["score"] >= t)} for t in (0.25, 0.5)}
    print("TN", v, out["false_alarms"][v], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("missing:", out["missing"])
