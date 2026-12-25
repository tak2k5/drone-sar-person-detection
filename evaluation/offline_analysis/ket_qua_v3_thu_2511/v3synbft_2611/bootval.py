"""26/11: bootstrap theo actor val (10 actor) cho hiệu: hệ synbft - hệ syncft, và model đơn."""
import gzip, json, random, sys
sys.path.insert(0, ".")
from lib import *
from pathlib import Path
B = Path(__file__).resolve().parent.parent / "runs_ft"
for k, f in (("ftS", "V3synbft"), ("fcS", "V3syncft")):
    e = json.load(gzip.open(B / f / "eval_nomad_val_swa.json.gz"))
    assert e["gt_md5"] == E["T13nb"]["gt_md5"]
    DV[k] = [d for d in e["dets"] if d["image_id"] in ids]
base = ["Lfin4thad", "Lfin4thadms", "T13nb"]
P = {"sb": pack(base + ["ftS"]), "sc": pack(base + ["fcS"]), "s0": pack(base + ["V3syn"]), "b1": pack(["ftS"]), "c1": pack(["fcS"])}
acts = sorted(by_actor); rng = random.Random(0); D = {"sys synb-sync": [], "sys sync-V3cu": [], "don synb-sync": []}
full = {k: ap(list(v.values())) for k, v in P.items()}; print({k: round(v, 2) for k, v in full.items()})
for _ in range(2000):
    sel = [i for a in [rng.choice(acts) for _ in acts] for i in by_actor[a]]
    v = {k: ap([P[k][i] for i in sel]) for k in P}
    D["sys synb-sync"].append(v["sb"] - v["sc"]); D["sys sync-V3cu"].append(v["sc"] - v["s0"]); D["don synb-sync"].append(v["b1"] - v["c1"])
for k, x in D.items():
    x = np.sort(np.array(x)); print(k, "CI", round(float(np.quantile(x, .025)), 2), round(float(np.quantile(x, .975)), 2), "P<=0", round(float((x <= 0).mean()), 3))
