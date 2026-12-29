"""Đọc kết quả notebook 85 (run Lnop2: YOLO26l dạy đúng công thức B-V1 nhưng không có lưới dò mịn P2).
Quy tắc đọc viết trước trong notebook 85: phần dạy = x - 40,9; phần lưới dò mịn = 52,5 - x; khoảng 95% bốc lại người, 2000 lần."""
import gzip, json, random, sys
from multiprocessing import Pool
import numpy as np, cham83 as H
N85, BV1, CD, RA = sys.argv[1:5]
J = lambda p: json.loads(gzip.open(p).read())
A, B = J(f"{N85}/test_Lnop2_nomad.json.gz"), J(f"{BV1}/test_Lp2tnd_nomad.json.gz")
gt = B["gt"]
k = lambda g: ([(i["id"], i["file_name"], i["distance_m"], i["actor"]) for i in g["images"]], [(a["image_id"], a["bbox"], a["vis"]) for a in g["annotations"]])
assert k(A["gt"]) == k(gt), "đáp án khác nhau"
im = {i["id"]: i for i in gt["images"]}; ten = {i["file_name"]: i["id"] for i in gt["images"]}
Y = [dict(image_id=ten[f], bbox=b[:4], score=b[4]) for f, v in J(CD).items() if f in ten for b in v if b[4] >= H.CUT]
V, W = J(f"{N85}/eval_nomad_val.json.gz"), J(f"{BV1}/eval_nomad_val.json.gz")
KIEU = {"10-50": (10, 30, 50), "10": (10,), "30": (30,), "50": (50,), "70-90": (70, 90), "10-90": (10, 30, 50, 70, 90)}
D = {"chưa dạy": Y, "dạy, không P2": A["dets"], "B-V1": B["dets"]}
def viec(q):
    bo, h, kc, v = q
    g, d = (gt, D[h]) if bo == "test" else ((V if h != "B-V1" else W)["gt"], (V if h != "B-V1" else W)["dets"])
    m = {i["id"]: i for i in g["images"]}; ids = {i for i in m if m[i]["distance_m"] in KIEU[kc]}
    if v: ids &= {a["image_id"] for a in g["annotations"] if a["vis"] == v and not a.get("iscrowd")}
    S, T, I, N = H.khop(g, d, ids, v); act = sorted({m[i]["actor"] for i in m}); vt = {a: j for j, a in enumerate(act)}; na = np.zeros(len(act))
    for i, n in N.items(): na[vt[m[i]["actor"]]] += n
    return q, H.ap(T, np.ones(len(T)), na.sum()), (T, np.array([vt[m[i]["actor"]] for i in I]), na)
def boot(x):
    ten, a, b, c = x; m = len(a[2]); r = random.Random(0); X = []
    for _ in range(H.NB):
        w = np.zeros(m)
        for _ in range(m): w[r.randrange(m)] += 1
        X.append([H.ap(T, w[u], float(w @ na)) if w @ na else np.nan for T, u, na in (a, b, c)])
    X = np.array(X); f = lambda h: [round(float(np.nanquantile(h, q)), 2) for q in (.025, .975)] + [int((h <= 0).sum())]
    return ten, {"dạy": f(X[:, 1] - X[:, 0]), "lưới dò mịn": f(X[:, 2] - X[:, 1]), "cả bậc 1": f(X[:, 2] - X[:, 0])}
if __name__ == "__main__":
    Q = [("test", h, kc, None) for kc in KIEU for h in D] + [("test", h, "10-50", v) for v in H.NHOM for h in D] + [("val", h, kc, None) for kc in KIEU for h in list(D)[1:]]
    with Pool(4) as p:
        R = {q: (s, b) for q, s, b in p.imap_unordered(viec, Q, 1)}
        nh = [("test", kc, None) for kc in KIEU] + [("test", "10-50", v) for v in H.NHOM]
        C = dict(p.map(boot, [((b, kc, v), *[R[(b, h, kc, v)][1] for h in D]) for b, kc, v in nh], 1))
        Cv = dict(p.map(boot, [(("val", kc, None), *[R[("val", h, kc, None)][1] for h in ("dạy, không P2", "dạy, không P2", "B-V1")]) for kc in KIEU], 1))
    out = {}
    for (b, kc, v), c in {**C, **Cv}.items():
        s = {h: round(R[(b, h, kc, v)][0], 2) for h in D if (b, h, kc, v) in R}
        if b == "val": c = {"lưới dò mịn": c["lưới dò mịn"]}
        out[f"{b} {kc} m" + (f" lộ {v}%" if v else "")] = {"AP50": s, "khoảng 95% và số lần <= 0 trong 2000": c}
        print(b, kc, v, s, c, flush=True)
    json.dump(out, open(RA, "w"), ensure_ascii=False, indent=1)
