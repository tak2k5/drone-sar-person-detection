"""29/11: chọn ảnh minh họa WBF cho B-V2 (2 model) và B-V3 (4 model), so sánh B-V1/B-V2/B-V3, từ file dự đoán test đã lưu.
Ghi wbf_mau.json: mỗi mẫu có ảnh, khung đáp án, khung từng model, khung ghép, nguồn gốc từng cụm (model nào góp khung nào), vùng cắt,
và chú thích tiếng Anh có số thật. Notebook 57 chỉ đọc file này và vẽ lên ảnh (không cần tính lại).
Chạy: python chon_mau_wbf.py <thư mục ket_qua_*> <out.json>"""
import gzip, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

Y, OUT = Path(sys.argv[1]), sys.argv[2]
THR, IOU_GT, FUSE_IOU, CUT = 0.25, 0.5, 0.55, 0.005
SYS = {"B-V1": [("Lp2tnd", "", "B-V1")],
       "B-V2": [("Ld4v", "", "S0"), ("Ld4s1v", "", "S1")],
       "B-V3": [("V3ad20", "swa", "R1"), ("Lfin4thadms", "", "M2"), ("T13nb", "swa", "M3"), ("V3synbft", "swa", "M4")]}
LONG = {"B-V1": "one YOLO26l-P2", "S0": "fine-tune of B-V1, seed 0", "S1": "fine-tune of B-V1, seed 1",
        "R1": "adapters, 20 epochs, SWA", "M2": "adapters + MixStyle", "M3": "pasted people on HERIDAL backgrounds, SWA",
        "M4": "synthetic-people fine-tune, SWA"}


def L(p):
    return json.load(gzip.open(p))


def xyxy(b):
    return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], float)


def iou(a, b):
    a, b = xyxy(a), xyxy(b)
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def wbf(views):
    """Đúng thuật toán C.fuse_views (fa26_common), thêm nguồn gốc: mỗi cụm nhớ (model, chỉ số khung) đã nhập."""
    items = sorted([(d["score"], v, k, xyxy(d["bbox"])) for v, ds in enumerate(views) for k, d in enumerate(ds)], key=lambda t: -t[0])
    F, S, B, V, M = [], [], [], [], []
    for s, v, k, b in items:
        j = -1
        if F:
            Fa = np.array(F)
            ix = np.clip(np.minimum(b[2], Fa[:, 2]) - np.maximum(b[0], Fa[:, 0]), 0, None)
            iy = np.clip(np.minimum(b[3], Fa[:, 3]) - np.maximum(b[1], Fa[:, 1]), 0, None)
            inter = ix * iy
            io = inter / ((b[2] - b[0]) * (b[3] - b[1]) + (Fa[:, 2] - Fa[:, 0]) * (Fa[:, 3] - Fa[:, 1]) - inter + 1e-12)
            for q in np.argsort(-io, kind="stable"):
                if io[q] < FUSE_IOU:
                    break
                if v not in V[q]:
                    j = int(q)
                    break
        if j < 0:
            S.append(s); B.append(b * s); V.append({v}); M.append([(v, k)]); F.append(b.copy())
        else:
            S[j] += s; B[j] = B[j] + b * s; V[j].add(v); M[j].append((v, k))
            if S[j] > 0:
                F[j] = B[j] / S[j]
    out = []
    for f, s, m in zip(F, S, M):
        sc = s / len(views)
        if sc >= CUT:
            out.append({"bbox": [float(f[0]), float(f[1]), float(f[2] - f[0]), float(f[3] - f[1])], "score": float(sc), "from": m})
    out.sort(key=lambda d: -d["score"])
    return out[:100]


def match(gts, dets, thr=THR):
    """Ghép tham lam theo điểm (như COCO, IoU 0,5) với khung điểm >= thr. Trả {chỉ số gt: chỉ số khung}, tập khung sai."""
    hit, used, fp = {}, set(), set()
    for k in sorted(range(len(dets)), key=lambda k: -dets[k]["score"]):
        d = dets[k]
        if d["score"] < thr:
            continue
        best, bj = IOU_GT, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            u = iou(d["bbox"], g["bbox"])
            if u >= best:
                best, bj = u, j
        if bj >= 0:
            used.add(bj); hit[bj] = k
        else:
            fp.add(k)
    return hit, fp


def crop_for(boxes, W, H):
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
    side = max(x1 - x0, y1 - y0) * 4.0
    side = float(np.clip(side, 0.10 * W, 0.45 * W))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x = float(np.clip(cx - side / 2, 0, max(0, W - side))); y = float(np.clip(cy - side * 0.6 / 2, 0, max(0, H - side * 0.6)))
    return [x, y, side, min(side * 0.6, H)]


def f2(x):
    return f"{x:.2f}"


def rnd(b):
    return [round(float(v), 1) for v in b]


DATA = {}
for part in ("nomad", "fp"):
    R = {}
    for s, mem in SYS.items():
        for r, sw, _ in mem:
            if r not in R:
                R[r] = L(Y / f"ket_qua_{r}/test_{r}{sw}_{part}.json.gz")
    gt = R["Ld4v"]["gt"]
    G = defaultdict(list); CR = defaultdict(list)
    for a in gt["annotations"]:
        (CR if a.get("iscrowd") else G)[a["image_id"]].append(a)
    D = {r: defaultdict(list) for r in R}
    for r in R:
        for d in R[r]["dets"]:
            D[r][d["image_id"]].append(d)
    DATA[part] = (gt, G, CR, D)

rng = random.Random(0)
EX = []


def add(kind, sysname, part, im, focus, caption, extra=None):
    gt, G, CR, D = DATA[part]
    W, H = im["width"], im["height"]
    gts = G[im["id"]]
    boxes = [g["bbox"] for g in gts if g["id"] in focus["gt_ids"]] + focus.get("boxes", [])
    crop = crop_for(boxes, W, H)
    systems = {}
    for s in (["B-V1", "B-V2", "B-V3"] if sysname == "all" else [sysname]):
        mem = SYS[s]
        views = [[d for d in D[r][im["id"]]] for r, _, _ in mem]
        fused = wbf(views) if len(mem) > 1 else [dict(d, **{"from": [(0, k)]}) for k, d in enumerate(views[0])]
        systems[s] = {"members": [{"run": r + (" SWA" if sw else ""), "label": lab,
                                   "dets": [{"bbox": rnd(d["bbox"]), "score": round(d["score"], 4)} for d in v]}
                                  for (r, sw, lab), v in zip(mem, views)],
                      "fused": [{"bbox": rnd(d["bbox"]), "score": round(d["score"], 4), "from": d["from"]} for d in fused]}
    EX.append({"kind": kind, "system": sysname, "source": part, "image": {k: im[k] for k in ("id", "file_name", "width", "height", "source")
                                                                          if k in im},
               "distance_m": im.get("distance_m"), "actor": im.get("actor"), "crop": rnd(crop),
               "gt": [{"bbox": rnd(g["bbox"]), "vis": g.get("vis"), "focus": g["id"] in focus["gt_ids"]} for g in gts],
               "crowd": [rnd(c["bbox"]) for c in CR[im["id"]]], "systems": systems, "thr": THR, "caption": caption, **(extra or {})})


def analyse(part, s, im):
    gt, G, CR, D = DATA[part]
    gts = G[im["id"]]
    mem = SYS[s]
    views = [D[r][im["id"]] for r, _, _ in mem]
    fused = wbf(views)
    mh = [match(gts, v) for v in views]
    fh, ffp = match(gts, fused)
    return gts, views, fused, mh, fh, ffp


def member_scores(gts, j, views):
    """Điểm cao nhất của từng model cho người j (khung IoU >= 0,5), 0 nếu không có."""
    return [max([d["score"] for d in v if iou(d["bbox"], gts[j]["bbox"]) >= IOU_GT] or [0.0]) for v in views]


def pick(cands, n, key):
    """Lấy tối đa n mẫu, trải theo key (độ cao), ngẫu nhiên có seed."""
    by = defaultdict(list)
    for c in cands:
        by[key(c)].append(c)
    out, ks = [], sorted(by, key=lambda k: (k is None, k))
    while len(out) < n and any(by[k] for k in ks):
        for k in ks:
            if by[k] and len(out) < n:
                out.append(by[k].pop(rng.randrange(len(by[k]))))
    return out


def arith(fz, views, names):
    """Điểm từng model trong cụm WBF (0 nếu model đó không có khung trong cụm) và phép tính điểm ghép."""
    sc = [0.0] * len(names)
    for v, k in fz["from"]:
        sc[v] = views[v][k]["score"]
    return sc, "(" + " + ".join(f2(x) for x in sc) + f") / {len(names)} = {f2(sum(sc) / len(names))}"


def near(fused, box):
    best = max(fused, key=lambda f: iou(f["bbox"], box), default=None)
    return best if best is not None and iou(best["bbox"], box) >= FUSE_IOU else None


def isolated(gts, j, crowd):
    """Người j không chồng lên người khác hay vùng bỏ qua: số liệu của từng model chắc chắn thuộc về người này."""
    g = gts[j]["bbox"]
    return all(iou(g, o["bbox"]) < 0.02 for i, o in enumerate(gts) if i != j) and all(iou(g, c["bbox"]) < 0.02 for c in crowd)


def best_at(dets, box):
    """Điểm cao nhất trong các khung có IoU >= 0,5 với box (0 nếu không có)."""
    return max([d["score"] for d in dets if iou(d["bbox"], box) >= IOU_GT] or [0.0])


def person_cluster(fused, box):
    """Cụm WBF khớp người (IoU >= 0,5) có điểm cao nhất."""
    c = [f for f in fused if iou(f["bbox"], box) >= IOU_GT]
    return max(c, key=lambda f: f["score"]) if c else None


def consistent(sc, best):
    """Điểm từng model trong cụm ghép phải đúng là điểm cao nhất của model đó trên người này (hoặc cả hai đều rất nhỏ).
    Nhờ vậy số trong chú thích, khung vẽ ở ô từng model và phép tính điểm ghép là cùng một bộ số."""
    return all(abs(a - b) < 0.005 or (a < 0.05 and b < 0.05) for a, b in zip(sc, best))


NUM = ["no", "one", "two", "three", "four"]


def clear(xs):
    """Không điểm nào sát ngưỡng (lệch dưới 0,005): tránh chú thích kiểu \"0.25 dưới ngưỡng 0.25\" do làm tròn."""
    return all(abs(x - THR) >= 0.005 for x in xs)

for s, nmax in (("B-V3", 5), ("B-V2", 4)):
    k = len(SYS[s])
    names = [lab for _, _, lab in SYS[s]]
    C = defaultdict(list)
    for part in ("nomad", "fp"):
        gt, G, CR, D = DATA[part]
        ims = [im for im in gt["images"] if G[im["id"]]]
        rng.shuffle(ims)
        for im in ims[: 4000 if part == "nomad" else 1500]:
            gts, views, fused, mh, fh, ffp = analyse(part, s, im)
            crowd = CR[im["id"]]
            for j, g in enumerate(gts):
                if not isolated(gts, j, crowd):
                    continue
                best = [best_at(v, g["bbox"]) for v in views]
                nhit = sum(b >= THR for b in best)
                fc = person_cluster(fused, g["bbox"])
                if fc is None:
                    continue
                sc, _ = arith(fc, views, names)
                if not consistent(sc, best) or not clear(sc + [fc["score"]]):
                    continue
                if k > 2 and fc["score"] >= THR and nhit <= (k - 1) // 2:   # 2 model: điểm ghép luôn nằm giữa hai điểm, không "cứu" được
                    C["rescue"].append((part, im, j, fc, views, nhit))
                if fc["score"] < THR and nhit >= 1:
                    C["cost"].append((part, im, j, fc, views, nhit))
                if nhit == k and fc["score"] >= THR:
                    ious = []
                    for v in views:
                        c = [d for d in v if d["score"] >= THR and iou(d["bbox"], g["bbox"]) >= IOU_GT]
                        ious.append(iou(max(c, key=lambda d: d["score"])["bbox"], g["bbox"]))
                    fi = iou(fc["bbox"], g["bbox"])
                    if fi >= np.mean(ious) + 0.06 and fi >= max(ious) - 0.01:
                        C["tighter"].append((part, im, j, ious, fi))
            for m, v in enumerate(views):
                for q, d in enumerate(v):
                    if d["score"] < THR:
                        continue
                    if any(iou(d["bbox"], o["bbox"]) >= 0.05 for o in gts) or any(iou(d["bbox"], c["bbox"]) >= 0.05 for c in crowd):
                        continue   # chỉ lấy khung nằm hẳn trên nền
                    if any(iou(d["bbox"], f["bbox"]) >= 0.3 and f["score"] >= THR for f in fused):
                        continue
                    fz = next((f for f in fused if [m, q] in [list(x) for x in f["from"]]), None)
                    if fz is None:
                        continue
                    sc, _ = arith(fz, views, names)
                    if sum(x >= THR for x in sc) == 1 and clear(sc + [fz["score"]]):   # đúng một model báo nhầm ở chỗ này
                        C["filter"].append((part, im, (m, q, d), fz, views))
    print(s, {kk: len(vv) for kk, vv in C.items()})
    key = lambda c: (c[0], c[1].get("distance_m"))
    for kind in ("rescue", "filter", "tighter", "cost"):
        for c in pick(C[kind], nmax + (1 if kind in ("rescue", "filter") else 0), key):
            part, im = c[0], c[1]
            where = f"{im['distance_m']} m altitude (NOMAD)" if part == "nomad" else "ForestPersons (low altitude)"
            gts = DATA[part][1][im["id"]]
            if kind in ("rescue", "cost"):
                j, fz, views, nhit = c[2], c[3], c[4], c[5]
                sc, ar = arith(fz, views, names)
                own = ", ".join(f"{n} {f2(x)}" for n, x in zip(names, sc))
                head = (f"{s}, {where}, person {gts[j].get('vis')} % visible. Score of each model's box on this person: {own}. "
                        f"{NUM[nhit].capitalize()} of the {k} models reach{'es' if nhit == 1 else ''} the display threshold {THR} alone. ")
                if kind == "rescue":
                    cap = head + (f"WBF puts the overlapping boxes (IoU >= {FUSE_IOU}) in one group, adds their scores and divides by the number of "
                                  f"models: {ar} >= {THR}, so the system keeps the person.")
                else:
                    cap = head + (f"The fused score is {ar} < {THR}, so the system misses the person at this threshold. This is the cost of "
                                  "averaging: the models that miss the person pull the fused score down.")
                add(kind, s, part, im, {"gt_ids": {gts[j]["id"]}}, cap)
            elif kind == "tighter":
                j, ious, fi = c[2], c[3], c[4]
                cap = (f"{s}, {where}. {'Both' if k == 2 else 'All ' + str(k)} models find the person. IoU of each model's box with "
                       "the ground truth: " + ", ".join(f"{n} {f2(x)}" for n, x in zip(names, ious))
                       + f". The fused box is the score-weighted average of the boxes and has IoU {f2(fi)}: averaging the coordinates "
                       "gives a tighter box, which counts at the stricter IoU thresholds of AP (for example AP75).")
                add("tighter", s, part, im, {"gt_ids": {gts[j]["id"]}}, cap)
            else:
                (m, q, d), fz, views = c[2], c[3], c[4]
                sc, ar = arith(fz, views, names)
                oth = ", ".join(f"{n} {f2(x)}" for i, (n, x) in enumerate(zip(names, sc)) if i != m)
                cap = (f"{s}, {where}. Model {names[m]} fires on the background (no person there) with score {f2(d['score'])}. "
                       f"In the same WBF group the other model{'s give' if k > 2 else ' gives'} {oth} (below {THR}), so the fused box scores "
                       f"{ar} < {THR} and the false alarm disappears at this threshold.")
                add("filter", s, part, im, {"gt_ids": set(), "boxes": [d["bbox"]]}, cap)

# so sánh ba phiên bản trên cùng ảnh: người B-V3 thấy mà B-V1 và B-V2 bỏ sót, và chiều ngược lại (để công bằng)
CMP = {"v3_only": [], "v1_only": []}
gt, G, CR, D = DATA["nomad"]
ims = [im for im in gt["images"] if G[im["id"]]]
rng.shuffle(ims)
for im in ims[:4000]:
    gts = G[im["id"]]
    B = {}
    for s in SYS:
        views = [D[r][im["id"]] for r, _, _ in SYS[s]]
        fz = wbf(views) if len(views) > 1 else views[0]
        B[s] = [best_at(fz, g["bbox"]) for g in gts]
    for j in range(len(gts)):
        if not isolated(gts, j, CR[im["id"]]):
            continue
        b1, b2, b3 = B["B-V1"][j], B["B-V2"][j], B["B-V3"][j]
        if not clear([b1, b2, b3]):
            continue
        if b3 >= THR and b2 < THR and b1 < THR:
            CMP["v3_only"].append(("nomad", im, j, (b1, b2, b3)))
        if b1 >= THR and b3 < THR:
            CMP["v1_only"].append(("nomad", im, j, (b1, b2, b3)))
print({kk: len(vv) for kk, vv in CMP.items()})
for kind, n in (("v3_only", 6), ("v1_only", 2)):
    for part, im, j, (b1, b2, b3) in pick(CMP[kind], n, lambda c: c[1].get("distance_m")):
        g = DATA[part][1][im["id"]][j]
        cap = (f"Same image, three versions, {im['distance_m']} m altitude, person {g.get('vis')} % visible. Final score on this person: "
               f"B-V1 {f2(b1)}, B-V2 {f2(b2)}, B-V3 {f2(b3)} (display threshold {THR}). "
               + ("B-V3 detects the person; B-V1 and B-V2 miss it." if kind == "v3_only" else
                  "B-V1 detects the person but B-V3 misses it: the newer version is not better on every person."))
        add(kind, "all", part, im, {"gt_ids": {g["id"]}}, cap)

# B-V1 (một model): ảnh cho phần lật ngang của notebook 57. Mỗi độ cao một người đứng riêng mà B-V1 thấy rõ (điểm đã lưu 0,3 tới 0,9).
TTA = []
for dist in (10, 30, 50, 70, 90):
    c = []
    for im in ims:
        if im.get("distance_m") != dist:
            continue
        gts = G[im["id"]]
        for j, g in enumerate(gts):
            if isolated(gts, j, CR[im["id"]]) and 0.3 <= best_at(D["Lp2tnd"][im["id"]], g["bbox"]) <= 0.9:
                c.append((im, j))
    im, j = c[rng.randrange(len(c))]
    gts = G[im["id"]]
    TTA.append({"source": "nomad", "image": {kk: im[kk] for kk in ("id", "file_name", "width", "height", "source") if kk in im},
                "distance_m": dist, "gt": [{"bbox": rnd(g["bbox"]), "vis": g.get("vis"), "focus": i == j} for i, g in enumerate(gts)]})

json.dump({"thr": THR, "fuse_iou": FUSE_IOU, "cut": CUT, "systems": {s: [lab for _, _, lab in m] for s, m in SYS.items()}, "long": LONG,
           "examples": EX, "tta": TTA}, open(OUT, "w"))
from collections import Counter
print(len(EX), Counter((e["system"], e["kind"]) for e in EX))
print(Counter((e["kind"], e["source"], e["distance_m"]) for e in EX))
