"""28/11: 4 run V3 20 epoch theo luật goi_v3_20ep_2511: model đơn (last, SWA), thay từng thành viên cùng công thức, ghép theo thứ tự."""
import json, sys
sys.path.insert(0, ".")
from lib import *
import tn as TNm
BASE = ["Lfin4thad", "Lfin4thadms", "T13nb", "ftS"]
REP = {"ad20": "Lfin4thad", "ms20": "Lfin4thadms", "nb20": "T13nb", "synb20": "ftS"}
out = {"single": {}, "system": {}}
for r in ["Lfin4thad", "Lfin4thadms", "T13nb", "ftS"] + [f"{k}{v}" for k in REP for v in "LS" if (R / f"{k}{v}").exists()]:
    out["single"][r] = TNm.sysm([r]); print("single", r, out["single"][r], flush=True)
out["system"]["base"] = TNm.sysm(BASE); print("base", out["system"]["base"], flush=True)
for k, old in REP.items():
    for v in "SL":
        n = f"{k}{v}"
        if not (R / n).exists():
            continue
        mem = [n if m == old else m for m in BASE]
        out["system"][n] = TNm.sysm(mem); print("swap", n, out["system"][n], flush=True)
json.dump(out, open("../k28.json", "w"), indent=1)
