"""Bước D (13/11): luật nhận dan-4 (3 seed), bootstrap actor 5000, điều kiện 5 ở cùng recall với seed đối chứng cùng số."""
import sys, os, json, gzip, random, pickle
sys.path[:0] = ["/mnt/project-files/notes/code_v5", "/mnt/project-files/notes/code_v6"]
os.environ.setdefault("FA26_NOMAD_SPLIT", "v4")
import numpy as np
import fa26_common as C, fa26_t5 as T
from collections import defaultdict
import runpy, io, contextlib
SP = "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad"
sys.argv = ["d1.py"]
with contextlib.redirect_stdout(io.StringIO()):
    A = runpy.run_path(f"{SP}/k1311/an/d1.py")
E, D, gt, img, match, TN, OP, KQ = (A[k] for k in ("E", "D", "gt", "img", "match", "TN", "OP", "KQ"))
CT = ["Ld2", "Ld2s1", "Ld2s2"]; D4 = ["Ld4", "Ld4s1", "Ld4s2"]
SYS = {k: [k] for k in ["L"] + CT + D4 + ["Ld4r", "Ld23", "Ld3s1"]}
SYS.update({"W2a=Ld2+Ld2s1": ["Ld2", "Ld2s1"], "W2x3": CT, "W4a=Ld4+Ld4s1": ["Ld4", "Ld4s1"], "W4b=Ld4+Ld4s2": ["Ld4", "Ld4s2"],
            "W4c=Ld4s1+Ld4s2": ["Ld4s1", "Ld4s2"], "W4x3": D4})
dets = {n: (E[k[0]]["dets"] if len(k) == 1 else C.fuse_runs([E[x]["dets"] for x in k])) for n, k in SYS.items()}
tnd = {n: (TN[k[0]]["dets"] if len(k) == 1 else C.fuse_runs([TN[x]["dets"] for x in k])) for n, k in SYS.items()}
NM = list(dets); ix = {n: k for k, n in enumerate(NM)}


def ap_from(parts):
    S = np.concatenate([p[0] for p in parts]); TPm = np.concatenate([p[1] for p in parts]); n = sum(p[2] for p in parts)
    if n == 0 or len(S) == 0: return 0.0
    o = np.argsort(-S, kind="stable"); tp = np.cumsum(TPm[o]); fp = np.cumsum(1 - TPm[o])
    rec = tp / n; pre = np.maximum.accumulate((tp / np.maximum(tp + fp, 1e-9))[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return 100 * float(np.mean(np.where(idx < len(pre), pre[np.minimum(idx, len(pre) - 1)], 0)))


def ci(d):
    return f"CI95 [{np.percentile(d, 2.5):+.2f}; {np.percentile(d, 97.5):+.2f}] P(≤0) {np.mean(np.asarray(d) <= 0):.4f}"


N = 5000; OUT = {}
for lab, dists, ign in (("10-50 m", (10, 30, 50), None), ("10-50 m, thấy 20+40", (10, 30, 50), lambda a: a.get("vis") not in (20, 40)),
                        ("10-30 m", (10, 30), None), ("70-90 m", (70, 90), None), ("mọi độ cao", (10, 30, 50, 70, 90), None)):
    ids = T.nomad_ids(gt, dists)
    PI = {n: {i: match(d, [i], ign=ign)[:3] for i in ids} for n, d in dets.items()}
    by = defaultdict(list)
    for i in ids: by[img[i]["actor"]].append(i)
    act = sorted(by)
    f = lambda n, s: ap_from([PI[n][i] for a in s for i in by[a]])
    pt = {n: f(n, act) for n in NM}
    print(f"\n== {lab} ({len(act)} actor, {len(ids)} ảnh): " + " | ".join(f"{n} {v:.2f}" for n, v in pt.items()), flush=True)
    rng = random.Random(0); M = np.zeros((N, len(NM)))
    for it in range(N):
        s = [rng.choice(act) for _ in act]
        M[it] = [f(n, s) for n in NM]
    col = lambda n: M[:, ix[n]]
    mC = np.mean([col(n) for n in CT], 0); m4 = np.mean([col(n) for n in D4], 0)
    pC = np.mean([pt[n] for n in CT]); p4 = np.mean([pt[n] for n in D4])
    print(f"  TB đối chứng {pC:.2f} ({', '.join(f'{pt[n]:.2f}' for n in CT)}) | TB dan-4 {p4:.2f} ({', '.join(f'{pt[n]:.2f}' for n in D4)})")
    print(f"  TB dan-4 − TB đối chứng: {p4 - pC:+.2f} {ci(m4 - mC)}")
    for a_, b_ in zip(D4, CT): print(f"     {a_} − {b_}: {pt[a_] - pt[b_]:+.2f} {ci(col(a_) - col(b_))}")
    print(f"  Ld4r − Ld4: {pt['Ld4r'] - pt['Ld4']:+.2f} {ci(col('Ld4r') - col('Ld4'))} | Ld4r − TB đối chứng: {pt['Ld4r'] - pC:+.2f} {ci(col('Ld4r') - mC)}")
    print(f"  TB dan-4 − L: {p4 - pt['L']:+.2f} {ci(m4 - col('L'))} | TB dan-4 − Ld23: {p4 - pt['Ld23']:+.2f} {ci(m4 - col('Ld23'))}")
    for x, y in (("W4a=Ld4+Ld4s1", "W2a=Ld2+Ld2s1"), ("W4a=Ld4+Ld4s1", "L"), ("W4x3", "W4a=Ld4+Ld4s1"), ("W4x3", "W2x3"), ("W4a=Ld4+Ld4s1", "Ld4s1")):
        print(f"  {x} − {y}: {pt[x] - pt[y]:+.2f} {ci(col(x) - col(y))}")
    r2 = np.random.default_rng(2)
    a = r2.integers(0, 3, (N, 3)); b = r2.integers(0, 3, (N, 3))
    c4 = np.stack([col(n) for n in D4], 1); c2 = np.stack([col(n) for n in CT], 1)
    print(f"  TB dan-4 − TB đối chứng, lấy mẫu cả actor và seed: {ci(np.take_along_axis(c4, a, 1).mean(1) - np.take_along_axis(c2, b, 1).mean(1))}")
    print(f"  độ lệch chuẩn giữa seed: dan-4 {np.std([pt[n] for n in D4], ddof=1):.2f}, đối chứng {np.std([pt[n] for n in CT], ddof=1):.2f}")
    if lab in ("10-50 m", "70-90 m"):
        print("  bỏ một actor: TB dan-4 − TB đối chứng | Ld4r − Ld4 | W4a − W2a")
        for a0 in act:
            s = [x for x in act if x != a0]; v = {n: f(n, s) for n in NM}
            print(f"    bỏ actor {a0}: {np.mean([v[n] for n in D4]) - np.mean([v[n] for n in CT]):+.2f} | {v['Ld4r'] - v['Ld4']:+.2f} | {v['W4a=Ld4+Ld4s1'] - v['W2a=Ld2+Ld2s1']:+.2f}")
        print("  theo actor: " + " | ".join(f"{a0}: ĐC {np.mean([f(n, [a0]) for n in CT]):.1f}, dan-4 {np.mean([f(n, [a0]) for n in D4]):.1f}" for a0 in act))
    OUT[lab] = {"pt": pt}

CUR = {}
def curve(n, dists):
    if (n, dists) not in CUR:
        S, TPm, ng, _ = match(dets[n], T.nomad_ids(gt, dists)); o = np.argsort(-S, kind="stable")
        CUR[(n, dists)] = (S[o], np.cumsum(TPm[o]) / ng)
    return CUR[(n, dists)]
def rec_at(n, t, dists):
    s, rec = curve(n, dists); j = np.searchsorted(-s, -t, side="right"); return float(rec[j - 1]) if j > 0 else 0.0
def thr_at(n, r, dists):
    s, rec = curve(n, dists); j = np.searchsorted(rec, r); return None if j >= len(s) else float(s[j])
print("\n== ĐIỀU KIỆN 5: báo nhầm TN, mỗi seed dan-4 đặt ngưỡng để recall val (cùng khoảng) = recall vận hành của seed đối chứng cùng số")
C5 = {}
for lab, dists, ref in (("10-50 m", (10, 30, 50), 31.3), ("70-90 m", (70, 90), 19.3), ("mọi độ cao", (10, 30, 50, 70, 90), None)):
    ims = {i["id"] for i in TN["Ld2"]["images"] if i["distance_m"] in dists}
    fa = lambda n, t: sum(1 for x in tnd[n] if x["score"] >= t and x["image_id"] in ims)
    base = [fa(c, OP[c]) for c in CT]
    print(f"  {lab} ({len(ims)} ảnh TN): đối chứng tại ngưỡng riêng {base} TB {np.mean(base):.1f} (mốc {ref}); recall {[round(100 * rec_at(c, OP[c], dists), 1) for c in CT]}")
    for grp in (D4, ["Ld4r"] * 1, ["Ld23"]):
        pairs = list(zip(grp, CT)) if grp is D4 else [(grp[0], c) for c in CT]
        row = []
        for t, c in pairs:
            r = rec_at(c, OP[c], dists); tt = thr_at(t, r, dists); row.append(None if tt is None else fa(t, tt))
            print(f"    {t:6s} ở recall {100 * r:.1f} của {c}: ngưỡng {tt:.4f}, báo nhầm {row[-1]} (đối chứng {fa(c, OP[c])})")
        print(f"    => TB {np.mean(row):.1f}" + (f" so với mốc {ref}: {'ĐẠT' if np.mean(row) <= ref else 'KHÔNG ĐẠT'}" if ref else ""))
        if grp is D4: C5[lab] = row
    # ma trận dan-4 seed × recall mỗi đối chứng (độ nhạy)
    print("    ma trận (seed dan-4 × recall đối chứng):", {f"{t}@{c}": (lambda tt: None if tt is None else fa(t, tt))(thr_at(t, rec_at(c, OP[c], dists), dists)) for t in D4 for c in CT})
print("\nThước cũ (ngưỡng F2 riêng, mọi độ cao, mốc 50,7):", {n: OP[n] for n in D4}, [sum(1 for x in TN[n]["dets"] if x["score"] >= OP[n]) for n in D4])
pickle.dump({"OUT": OUT, "C5": C5}, open(f"{SP}/k1311/an/d2.pkl", "wb"))
