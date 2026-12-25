import sys; sys.path.insert(0, ".")
from evlib import *
from val_load import load_val
from collections import Counter
out = {}
# ---------- TEST ----------
ims, gts, L = load_test()
R = pickle.load(open("test_parts.pkl", "rb"))
actors = sorted({im["actor"] for im in ims.values()})
loc = {a: next(im.get("location") for im in ims.values() if im["actor"] == a) for a in actors}
print("TEST actors", actors)
print("TEST loc", Counter(loc.values()))
def groups(ims):
    g = defaultdict(list)
    for iid, im in ims.items():
        g["all"].append(iid); g[f"{im['distance_m']}m"].append(iid)
        if im["distance_m"] in (10, 30): g["10-30"].append(iid)
        if im["distance_m"] in (10, 30, 50): g["10-50"].append(iid)
    return g
G = groups(ims)
cols = ["all", "10m", "30m", "50m", "70m", "90m", "10-30", "10-50"]
def row(Rk, G):
    return {c: (round(ap_parts([Rk[i] for i in G[c]]), 2), round(max_recall([Rk[i] for i in G[c]]), 1)) for c in cols}
print("\nTEST AP50 (R50) theo nhóm")
for k in R:
    r = row(R[k], G); out[("test", k)] = r
    print(f"{k:16}", " ".join(f"{c}:{v[0]:5.1f}({v[1]:4.1f})" for c, v in r.items()))
# ---------- VAL ----------
V = {}
for k, f in (("S3@1920f", "val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz"), ("joint_v4@1920f", "val_eval_ref_joint_v4_nomad.json.gz")):
    vims, vgts, vpr, meta, bad = load_val(f"{SP}/r4/{f}")
    V[k] = per_image(vims, vgts, vpr)
VG = groups(vims)
vactors = sorted({im["actor"] for im in vims.values()})
vloc = {a: next(im.get("location") for im in vims.values() if im["actor"] == a) for a in vactors}
print("\nVAL loc", vloc)
print("\nVAL AP50 (R50) theo nhóm")
for k in V:
    r = row(V[k], VG); out[("val", k)] = r
    print(f"{k:16}", " ".join(f"{c}:{v[0]:5.1f}({v[1]:4.1f})" for c, v in r.items()))
# paired bootstrap on VAL by actor
def by_actor(Rk, ims, sel):
    d = defaultdict(list)
    for i in sel:
        d[ims[i]["actor"]].append(Rk[i])
    return d
print("\nVAL S3 - v4 (bootstrap theo 10 actor)")
for c in ["all", "10-30", "10-50", "10m", "30m", "50m", "70m", "90m"]:
    A = by_actor(V["S3@1920f"], vims, VG[c]); B = by_actor(V["joint_v4@1920f"], vims, VG[c])
    b = boot_diff(A, B, vactors)
    pa = ap_parts([p for a in vactors for p in A[a]]); pb = ap_parts([p for a in vactors for p in B[a]])
    print(f"  {c:6} S3 {pa:5.1f} v4 {pb:5.1f} d {pa-pb:+5.1f} CI95 {b['ci_d']} P(<=0) {b['p_le0']:.3f}  CI S3 {b['ci_a']} v4 {b['ci_b']}")
print("\nVAL per actor AP50 10-30 / all")
for a in vactors:
    s = [i for i in VG["10-30"] if vims[i]["actor"] == a]; s2 = [i for i in VG["all"] if vims[i]["actor"] == a]
    print(f"  actor {a:3} {vloc[a]:16} 10-30: S3 {ap_parts([V['S3@1920f'][i] for i in s]):5.1f} v4 {ap_parts([V['joint_v4@1920f'][i] for i in s]):5.1f} | all: S3 {ap_parts([V['S3@1920f'][i] for i in s2]):5.1f} v4 {ap_parts([V['joint_v4@1920f'][i] for i in s2]):5.1f}")
print("\nTEST per actor AP50 10-30 / all (S3@1920f, joint_v4@3840, nomad_v4@3840)")
for a in actors:
    s = [i for i in G["10-30"] if ims[i]["actor"] == a]; s2 = [i for i in G["all"] if ims[i]["actor"] == a]
    print(f"  actor {a:3} {loc[a]:16} 10-30: " + " ".join(f"{k.split('@')[0]} {ap_parts([R[k][i] for i in s]):5.1f}" for k in R) +
          " | all: " + " ".join(f"{ap_parts([R[k][i] for i in s2]):5.1f}" for k in R))
# location tables
print("\nTEST theo địa điểm (10-30 m)")
for l in sorted(set(loc.values())):
    s = [i for i in G["10-30"] if ims[i]["location"] == l]
    print(f"  {l:16} n_act {sum(1 for a in actors if loc[a]==l):2} " + " ".join(f"{k.split('@')[0]} {ap_parts([R[k][i] for i in s]):5.1f}" for k in R))
print("\nVAL theo địa điểm (10-30 m)")
for l in sorted(set(vloc.values())):
    s = [i for i in VG["10-30"] if vims[i]["location"] == l]
    print(f"  {l:16} n_act {sum(1 for a in vactors if vloc[a]==l):2} " + " ".join(f"{k.split('@')[0]} {ap_parts([V[k][i] for i in s]):5.1f}" for k in V))
pickle.dump({"V": V, "vims": vims, "vactors": vactors, "vloc": vloc}, open("val_parts.pkl", "wb"))
pickle.dump(out, open("breakdown_out.pkl", "wb"))
