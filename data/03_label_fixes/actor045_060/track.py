"""Theo dõi 2 cụm (actor / người ngoài) trong từng (actor, độ cao). Dùng cho Actor 45, 60 (train), xuất thống kê để xem trước khi sinh nhãn."""
import json, re, statistics as st, sys
from collections import defaultdict
H = "/mnt/project-files/uploads/hearth/"
ann = json.load(open(H + "ba48dc6e-bc8a-4d3c-9f0a-b05cafcbd468"))
act = {e["id"]: e["labels"] for e in json.load(open(H + "256cbfe0-8b9c-42e3-89f6-dd48fa1ce6d5"))}
def activity(A, d, f):
    for name, rs in act[A][str(d)].items():
        for s, e in rs:
            if int(s) <= f <= int(e): return name
def cen(b): return (b[0] + b[2] / 2, b[1] + b[3] / 2)
def dist(p, q): return ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** .5
def collect(A):
    rows = defaultdict(list); n = 0
    for i, a in enumerate(ann):
        ids = []
        for b in a["annotations"]: n += 1; ids.append(n)
        m = re.match(r"Actor(\d+)_a(\d+)_f(\d+)\.jpg$", a["file_name"])
        if m and int(m.group(1)) == A and int(m.group(2)) in (50, 70, 90):
            rows[int(m.group(2))].append((int(m.group(3)), a["file_name"], [(b["bbox"], int(b["visibility"]), ids[k]) for k, b in enumerate(a["annotations"])]))
    return {d: sorted(v) for d, v in rows.items()}
def track(rs):
    k0 = next(i for i, r in enumerate(rs) if len(r[2]) == 2)
    ref = [cen(b[0]) for b in rs[k0][2]]
    out = {}
    def step(i, ref):
        bs = rs[i][2]; cs = [cen(b[0]) for b in bs]
        if len(bs) == 1:
            j = 0 if dist(cs[0], ref[0]) <= dist(cs[0], ref[1]) else 1
            out[i] = {j: bs[0]}; ref[j] = cs[0]
        elif len(bs) == 2:
            o = (0, 1) if dist(cs[0], ref[0]) + dist(cs[1], ref[1]) <= dist(cs[0], ref[1]) + dist(cs[1], ref[0]) else (1, 0)
            out[i] = {o[0]: bs[0], o[1]: bs[1]}; ref[o[0]], ref[o[1]] = cs[0], cs[1]
        else:   # 3 box trở lên: hai box gần hai cụm nhất là actor/người ngoài, box còn lại là "extra" (sẽ đặt bỏ qua)
            import itertools
            best = min(itertools.permutations(range(len(bs)), 2), key=lambda p: dist(cs[p[0]], ref[0]) + dist(cs[p[1]], ref[1]))
            out[i] = {0: bs[best[0]], 1: bs[best[1]], "extra": [b for k, b in enumerate(bs) if k not in best]}
            ref[0], ref[1] = cs[best[0]], cs[best[1]]
    r = list(ref)
    for i in range(k0, len(rs)): step(i, r)
    r = list(ref)
    for i in range(k0 - 1, -1, -1): step(i, r)
    return out
if __name__ == "__main__":
    for A in (45, 60):
        for d, rs in sorted(collect(A).items()):
            t = track(rs)
            multi = [rs[i][0] for i in t if "extra" in t[i]]
            def pts(j): return [(rs[i][0], t[i][j]) for i in sorted(t) if j in t[i]]
            def xr(j): xs = [b[0][0] for _, b in pts(j)]; return round(max(xs) - min(xs))
            def gap(j):
                w = [b[1] for f, b in pts(j) if activity(A, d, f) == "Walking"]; h = [b[1] for f, b in pts(j) if activity(A, d, f) in ("Hiding", "Hiding (Laying)", "Laying")]
                return round(st.mean(w) - st.mean(h), 1) if w and h else None
            sep = st.median(dist(cen(t[i][0][0]), cen(t[i][1][0])) for i in t if 0 in t[i] and 1 in t[i])
            print(f"A{A} {d}m frames={len(rs)} n0={len(pts(0))} n1={len(pts(1))} multi={multi} xr={[xr(0), xr(1)]} gap={[gap(0), gap(1)]} median_sep={round(sep)}")
