import sys as _s; _s.path.insert(0, ".")
import gzip, json, sys
from pathlib import Path
import fa26_common as C, fa26_t5 as T
R = Path(sys.argv[1]) / "r25"; P = sys.argv[2]
F = {"Lms": "test/ket_qua_Lfin4thadms/test_Lfin4thadms", "nb": "test/ket_qua_T13nb/test_T13nbswa", "ft": "ft/test_V3synbftswa", "ad20": "v20/test_V3ad20swa"}
L = {k: json.load(gzip.open(R / f"{F[k]}_nomad.json.gz")) for k in F}
gt = L["nb"]["gt"]; d = C.fuse_runs([L[k]["dets"] for k in ("ad20", "Lms", "nb", "ft")])
o = json.load(open(P))
o["test_nomad_by_range"] = {r: {k: C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, dd))[k] for k in ("AP", "AP50")} for r, dd in (("10-50", (10, 30, 50)), ("70-90", (70, 90)))}
o["test_nomad_by_distance"] = {f"{x}m": {k: C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, (x,)))[k] for k in ("AP", "AP50")} for x in (10, 30, 50, 70, 90)}
json.dump(o, open(P, "w"), indent=1)
print(o["test_nomad_by_range"], o["test_nomad_by_distance"], o["test_nomad_overall"], o["test_fp_overall"])
