import sys; sys.path.insert(0, ".")
import random, json
import numpy as np
from lib import *
PAIRS = {"synb20L-nb20L": (["synb20L"], ["nb20L"]), "synb20S-nb20L": (["synb20S"], ["nb20L"]),
         "sys ad20S-base": (["ad20S", "Lfin4thadms", "T13nb", "ftS"], ["Lfin4thad", "Lfin4thadms", "T13nb", "ftS"]),
         "sys ms20S-base": (["Lfin4thad", "ms20S", "T13nb", "ftS"], ["Lfin4thad", "Lfin4thadms", "T13nb", "ftS"]),
         "sys ad20S+ms20S - ad20S": (["ad20S", "ms20S", "T13nb", "ftS"], ["ad20S", "Lfin4thadms", "T13nb", "ftS"])}
P = {}
for k, (a, b) in PAIRS.items():
    for m in (a, b):
        t = "+".join(m)
        if t not in P: P[t] = pack(m)
actors = sorted(by_actor); rng = random.Random(0); res = {}
for k, (a, b) in PAIRS.items():
    pa, pb = P["+".join(a)], P["+".join(b)]
    d0 = ap([pa[i] for i in IDS]) - ap([pb[i] for i in IDS]); x = []
    for _ in range(2000):
        sel = [i for ac in (rng.choice(actors) for _ in actors) for i in by_actor[ac]]
        x.append(ap([pa[i] for i in sel]) - ap([pb[i] for i in sel]))
    x = np.array(x); res[k] = dict(delta=round(d0, 2), ci95=[round(float(np.quantile(x, .025)), 2), round(float(np.quantile(x, .975)), 2)], p_le0=round(float((x <= 0).mean()), 4), actors=len(actors))
    print(k, res[k], flush=True)
json.dump(res, open("../k28boot.json", "w"), indent=1)
