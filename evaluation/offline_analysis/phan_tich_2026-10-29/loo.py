import sys; sys.path.insert(0, ".")
from evlib import *
P = pickle.load(open("val_parts.pkl", "rb"))
V, vims, vactors = P["V"], P["vims"], P["vactors"]
print(list(V.keys()))
k = list(V.keys())
def grp(R, dist, excl=()):
    return [R[i] for i, im in vims.items() if im["distance_m"] in dist and im["actor"] not in excl]
for ex in [(), (61,), (78,), (61, 78)]:
    for nm, dist in (("10-30", (10, 30)), ("all", (10, 30, 50, 70, 90))):
        a = ap_parts(grp(V[k[0]], dist, ex)); b = ap_parts(grp(V[k[1]], dist, ex))
        print("excl", ex, nm, k[0], round(a, 1), k[1], round(b, 1), "d", round(a - b, 1))
