"""Test AP (IoU 0.5:0.95) of B-V2 and B-V3 by group, same groups as Fig. 20. Run inside r25b/an: python tinh_f19b.py <r25 dir> <out.json>"""
import sys as _s; _s.path.insert(0, ".")
import gzip, json, sys
from pathlib import Path
import fa26_common as C
import fa26_t5 as T
R = Path(sys.argv[1])
F = {"Lad": "test/ket_qua_Lfin4thad/test_Lfin4thad", "Lms": "test/ket_qua_Lfin4thadms/test_Lfin4thadms",
     "nb": "test/ket_qua_T13nb/test_T13nbswa", "ft": "ft/test_V3synbftswa", "ad20": "v20/test_V3ad20swa",
     "Ld4v": "test/ket_qua_Ld4v/test_Ld4v", "Ld4s1v": "test/ket_qua_Ld4s1v/test_Ld4s1v"}
SYS = {"B-V2": ["Ld4v", "Ld4s1v"], "B-V3": ["ad20", "Lms", "nb", "ft"]}
out = {n: {} for n in SYS}
for s in ("nomad", "fp"):
    L = {k: json.load(gzip.open(R / f"{F[k]}_{s}.json.gz")) for k in F}
    assert len({L[k]["gt_md5"] for k in L}) == 1, s
    gt = L["nb"]["gt"]
    for n, mem in SYS.items():
        d = C.fuse_runs([L[k]["dets"] for k in mem])
        if s == "fp":
            m = C.coco_metrics(gt, d); out[n]["le2m"] = {"AP": m["AP"], "AP50": m["AP50"]}
            continue
        for dd in (10, 30, 50, 70, 90):
            m = C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, (dd,)))
            out[n][f"{dd}m"] = {"AP": m["AP"], "AP50": m["AP50"]}
        m = C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, (10, 30, 50)))
        out[n]["10-50"] = {"AP": m["AP"], "AP50": m["AP50"]}
        m = C.coco_metrics(gt, d); out[n]["nomad_all"] = {"AP": m["AP"], "AP50": m["AP50"]}
        for v in (20, 40, 70, 100):
            m = C.coco_metrics(gt, d, ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)
            out[n][f"v{v}"] = {"AP": m["AP"], "AP50": m["AP50"]}
        print(n, {k: v["AP"] for k, v in out[n].items()}, flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
