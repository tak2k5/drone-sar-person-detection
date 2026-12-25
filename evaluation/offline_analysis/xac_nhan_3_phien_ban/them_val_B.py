"""Thêm số val theo độ cao / mức che vào bang_B_cut.json (cùng quy tắc bỏ khung ghép < 0,005). python them_val_B.py <ket_qua dir> <json>"""
import sys as _s; _s.path.insert(0, ".")
import gzip, json, sys
from pathlib import Path
import fa26_common as C, fa26_t5 as T
Y = Path(sys.argv[1]); P = sys.argv[2]; o = json.load(open(P)); CUT = 0.005
V3 = [("V3ad20", "swa"), ("Lfin4thadms", ""), ("T13nb", "swa"), ("V3synbft", "swa")]
SV = {"B-V1": [("Lp2tnd", "")], "B-V2": [("Ld4", ""), ("Ld4s1", "")], "B-V3": V3, "B-V3_base": [("Lfin4thad", "")] + V3[1:], "R1_single": [V3[0]]}
fuse = lambda l: l[0] if len(l) == 1 else [d for d in C.fuse_runs(l) if d["score"] >= CUT]
m2 = lambda gt, d, **k: {q: C.coco_metrics(gt, d, **k)[q] for q in ("AP", "AP50")}
vis = lambda v: (lambda a: a.get("vis") != v)
for v, mem in SV.items():
    for part in ("nomad", "fp"):
        fs = [Y / f"ket_qua_{r}/eval_{part}_val{'_swa' if s else ''}.json.gz" for r, s in mem]
        if not all(p.exists() for p in fs):
            o[v][f"val_{part}_by_vis"] = "not computed: FP val predictions of the SWA weights are not saved"
            continue
        F = [json.load(gzip.open(p)) for p in fs]; gt = F[0]["gt"]; d = fuse([f["dets"] for f in F])
        o[v][f"val_{part}_by_vis"] = {f"v{x}": m2(gt, d, ignore=vis(x), skip_empty=True) for x in (20, 40, 70, 100)}
        if part == "nomad":
            o[v]["val_nomad_by_distance"] = {f"{x}m": m2(gt, d, img_ids=T.nomad_ids(gt, (x,))) for x in (10, 30, 50, 70, 90)}
        print(v, part, o[v].get("val_nomad_by_distance") if part == "nomad" else "", o[v][f"val_{part}_by_vis"], flush=True)
json.dump(o, open(P, "w"), indent=1)
