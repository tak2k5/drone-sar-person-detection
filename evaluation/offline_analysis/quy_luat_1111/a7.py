import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import pickle
e = json.load(gzip.open(f"{RUNS['L']}/test_Lp2tnd_nomad.json.gz"))
print(e.keys()); print({k: (v if not isinstance(v, (list, dict)) else type(v).__name__ + str(len(v))) for k, v in e.items()})
print(e.get("meta")); 
for k in e:
    if isinstance(e[k], dict): print(k, list(e[k].keys())[:20])
    if isinstance(e[k], list) and e[k]: print(k, e[k][0])
