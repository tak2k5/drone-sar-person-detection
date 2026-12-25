import json, gzip, numpy as np, pandas as pd
from collections import defaultdict
SP = "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad"
import glob
for k,d in {"L": f"{SP}/kqL/z/ket_qua_Lp2tnd", "Ld2": f"{SP}/k0909b/ld2/ket_qua_Ld2", "Ld3s1": f"{SP}/k1011/s3/ket_qua_Ld3s1"}.items():
    print(k, sorted(x.split("/")[-1] for x in glob.glob(d+"/*"))[:60])
e=json.load(gzip.open(f"{SP}/kqL/z/ket_qua_Lp2tnd/eval_nomad_val.json.gz"))
print(e.keys()); print({k:(v if not isinstance(v,(list,dict)) else type(v).__name__) for k,v in e.items()})
print(e["gt"]["images"][0]); print(e["gt"]["annotations"][0]); print(e["dets"][0], len(e["dets"]))
print(e.get("meta"))
