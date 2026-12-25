import sys; sys.path.insert(0, ".")
from evlib import *
P = pickle.load(open("val_parts.pkl", "rb"))
V, vims = P["V"], P["vims"]
k = list(V.keys())
def grp(R, dist, excl=()):
    return [R[i] for i, im in vims.items() if im["distance_m"] in dist and im["actor"] not in excl]
for ex in [(), (61,)]:
    for nm, dist in (("10", (10,)), ("30", (30,))):
        a = ap_parts(grp(V[k[0]], dist, ex)); b = ap_parts(grp(V[k[1]], dist, ex))
        print("excl", ex, nm, round(a, 1), round(b, 1), "d", round(a - b, 1))
