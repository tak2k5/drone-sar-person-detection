"""26/11: V3synbft theo luật goi_v3synb_2511: hệ V3 thay V3syn SWA bằng V3synbft SWA (và last), val 10-50 + TN 10-30."""
import gzip, json, sys
sys.path.insert(0, ".")
import lib
from lib import *
import tn as TNm
from pathlib import Path
F = Path(__file__).resolve().parent.parent / "runs_ft" / "V3synbft"
for swa in (True, False):
    e = json.load(gzip.open(F / ("eval_nomad_val_swa.json.gz" if swa else "eval_nomad_val.json.gz")))
    assert e["gt_md5"] == E["T13nb"]["gt_md5"] and e["meta"]["infer"] == "imgsz1920f"
    k = "ftS" if swa else "ftL"
    E[k] = e; SWA[k] = swa
    DV[k] = [d for d in e["dets"] if d["image_id"] in ids]
    (R / k).mkdir(exist_ok=True)
    for f in ("tn_dets_swa.json.gz", "tn_dets.json.gz"):
        src = F / f
        (R / k / f).write_bytes(src.read_bytes()) if (swa == ("swa" in f)) else None
    if swa:
        (R / k / "eval_nomad_val_swa.json.gz").write_bytes((F / "eval_nomad_val_swa.json.gz").read_bytes())
    else:
        (R / k / "eval_nomad_val.json.gz").write_bytes((F / "eval_nomad_val.json.gz").read_bytes())
TNm.SWA = SWA
out = {}
for name, mem in {"V3synbft SWA": ["ftS"], "V3synbft last": ["ftL"], "V3syn SWA": ["V3syn"],
                  "V3 (V3syn)": ["Lfin4thad", "Lfin4thadms", "T13nb", "V3syn"],
                  "V3 voi V3synbft SWA": ["Lfin4thad", "Lfin4thadms", "T13nb", "ftS"],
                  "V3 voi V3synbft last": ["Lfin4thad", "Lfin4thadms", "T13nb", "ftL"]}.items():
    out[name] = TNm.sysm(mem)
    print(name, out[name], flush=True)
json.dump(out, open("../ft.json", "w"), indent=1)
