import gzip, json, os, sys, random, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HE = {"B-V1": ["Lp2tnd"], "B-V2": ["Ld4v", "Ld4s1v"], "B-V3": ["V3ad20swa", "Lfin4thadms", "T13nbswa", "V3synbftswa"]}
NHOM = (20, 40, 70, 100)
CUT = 0.005
# Bảng 53 của báo cáo (AP50), dùng để tự kiểm: cách "mọi ảnh" phải ra lại đúng các số này
BANG_53 = {"nomad": {"B-V1": (7.7, 31.0, 55.5, 50.5), "B-V2": (7.9, 33.2, 60.2, 58.8), "B-V3": (10.9, 40.2, 66.2, 61.4)},
           "fp": {"B-V1": (55.3, 80.5, 92.5, 97.7), "B-V2": (57.3, 82.0, 92.4, 98.2), "B-V3": (61.3, 84.9, 96.0, 98.3)}}


def doc(goc, ten):
    """Đọc test_<run>_<nguồn>.json(.gz); Kaggle có thể tự giải nén .gz thành tệp hoặc thư mục cùng tên."""
    for p in sorted(Path(goc).rglob(f"test_{ten}.json*")):
        if p.is_dir():
            continue
        b = p.read_bytes()
        return json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)
    raise FileNotFoundError(f"Không thấy test_{ten}.json(.gz) trong {goc}")


def he_thong(C, goc, he, nguon):
    F = [doc(goc, f"{r}_{nguon}") for r in HE[he]]
    d = F[0]["dets"] if len(F) == 1 else [x for x in C.fuse_runs([f["dets"] for f in F]) if x["score"] >= CUT]
    return F[0]["gt"], d


def viec(t):
    """Một hệ, một nguồn ảnh: 4 nhóm x 2 cách chấm, NOMAD thêm bảng nhóm x khoảng cách."""
    import fa26_common as C
    goc, he, nguon = t
    gt, d = he_thong(C, goc, he, nguon)
    co = defaultdict(set)                                   # ảnh có ít nhất một khung được chấm của nhóm
    for a in gt["annotations"]:
        if not a.get("iscrowd"):
            co[a["vis"]].add(a["image_id"])
    km = {i["id"]: i.get("distance_m") for i in gt["images"]}
    o = []
    for v in NHOM:
        bo = lambda a, v=v: a.get("vis") != v
        r = {"nguon": nguon, "he": he, "nhom": v}
        for cach, ids in (("moi_anh", None), ("anh_co_nhom", co[v])):
            m = C.coco_metrics(gt, d, img_ids=ids, ignore=bo, skip_empty=True)
            r[cach] = {k: m[k] for k in ("AP", "AP50", "AP75", "R50", "n_gt")}
            r[cach]["so_anh"] = len(ids) if ids else len(gt["images"])
        if nguon == "nomad":
            for x in (10, 30, 50, 70, 90):
                m = C.coco_metrics(gt, d, img_ids={i for i in co[v] if km[i] == x}, ignore=bo, skip_empty=True)
                r[f"{x}m"] = {"AP50": m["AP50"], "R50": m["R50"], "n_gt": m["n_gt"]}
        o.append(r)
    return o


def _iou(b, g, crowd=False):
    ix = max(0., min(b[0] + b[2], g[0] + g[2]) - max(b[0], g[0])); iy = max(0., min(b[1] + b[3], g[1] + g[3]) - max(b[1], g[1]))
    i = ix * iy
    return i / (b[2] * b[3] + 1e-12) if crowd else i / (b[2] * b[3] + g[2] * g[3] - i + 1e-12)


def goi(gt, dets, v):
    """Khớp khung theo từng ảnh ở IoU 0,5 (như COCO), chỉ ảnh có nhóm v; dùng cho bootstrap."""
    G = defaultdict(list)
    for a in gt["annotations"]:
        G[a["image_id"]].append((a["bbox"], bool(a.get("iscrowd")), a.get("iscrowd") or a.get("vis") != v))
    ids = {i for i, g in G.items() if any(not x[2] for x in g)}
    D = defaultdict(list)
    for d in dets:
        if d["image_id"] in ids:
            D[d["image_id"]].append(d)
    ra = {}
    for i in ids:
        g, dung, rec = G[i], set(), []
        for d in sorted(D[i], key=lambda d: -d["score"])[:100]:
            tot, tj = .5 - 1e-10, -1
            for bo in (False, True):                        # ưu tiên khung được chấm, sau đó mới tới khung bỏ qua
                for j, (b, cr, ig) in enumerate(g):
                    if ig != bo or (j in dung and not cr):
                        continue
                    u = _iou(d["bbox"], b, cr)
                    if u >= tot:
                        tot, tj = u, j
                if tj >= 0:
                    break
            if tj >= 0:
                dung.add(tj)
                if g[tj][2]:
                    continue
            rec.append((d["score"], tj >= 0))
        ra[i] = (np.array([r[0] for r in rec], float), np.array([r[1] for r in rec], bool), sum(not x[2] for x in g))
    return ra


def ap50(P):
    s = np.concatenate([p[0] for p in P]); t = np.concatenate([p[1] for p in P]); n = sum(p[2] for p in P)
    t = t[np.argsort(-s, kind="mergesort")]; tp = np.cumsum(t); fp = np.cumsum(~t)
    rc = tp / max(n, 1); pr = tp / np.maximum(tp + fp, 1e-12)
    pr = np.maximum.accumulate(pr[::-1])[::-1]
    j = np.searchsorted(rc, np.linspace(0, 1, 101), side="left")
    return float(100 * np.where(j < len(pr), pr[np.minimum(j, len(pr) - 1)], 0).mean())


def bootstrap(t):
    """NOMAD: bốc lại 20 người 2.000 lần, khoảng 95% của từng nhóm và của hiệu 'không bị che' trừ 'lộ phần lớn'."""
    import fa26_common as C
    goc, he = t
    gt, d = he_thong(C, goc, he, "nomad"); ng = {i["id"]: i["actor"] for i in gt["images"]}
    P = {}
    for v in NHOM:
        q = defaultdict(list)
        for i, p in goi(gt, d, v).items():
            q[ng[i]].append(p)
        P[v] = q
    A = sorted({i["actor"] for i in gt["images"]}); rng = random.Random(0); X = []
    for _ in range(2000):
        s = [rng.choice(A) for _ in A]
        X.append([ap50([p for a in s for p in P[v][a]]) for v in NHOM])
    X = np.array(X); kt = lambda x: [round(float(np.quantile(x, .025)), 1), round(float(np.quantile(x, .975)), 1)]
    h = X[:, 3] - X[:, 2]
    return {"he": he, "ap50": {v: round(ap50([p for q in P[v].values() for p in q]), 2) for v in NHOM},
            "ci95": {v: kt(X[:, k]) for k, v in enumerate(NHOM)},
            "hieu_100_tru_70": {"hieu": round(ap50([p for q in P[100].values() for p in q]) - ap50([p for q in P[70].values() for p in q]), 2),
                                "ci95": kt(h), "ti_le_lon_hon_0": round(float((h > 0).mean()), 3)}}


def anh_nhan_tao(t):
    """Hệ B-V3 so với hệ thay thành viên học ảnh nhân tạo bằng thành viên không học (T13nbs1), AP50 theo nhóm, đúng quy tắc."""
    import fa26_common as C
    goc, xs = t
    H = []
    for cuoi in ("V3synbftswa", "T13nbs1swa"):
        F = [doc(goc, f"{r}_nomad") for r in HE["B-V3"][:3] + [cuoi]]
        H.append([x for x in C.fuse_runs([f["dets"] for f in F]) if x["score"] >= CUT])
    gt = F[0]["gt"]; im = {i["id"]: i for i in gt["images"] if i["distance_m"] in xs}
    g = {"annotations": [a for a in gt["annotations"] if a["image_id"] in im]}
    A = sorted({i["actor"] for i in im.values()}); o = {}
    for v in NHOM:
        P = []
        for d in H:
            q = defaultdict(list)
            for i, p in goi(g, d, v).items():
                q[im[i]["actor"]].append(p)
            P.append(q)
        f = lambda s: [ap50([p for a in s for p in q[a]]) for q in P]
        co, khong = f(A); rng = random.Random(0); X = []
        for _ in range(1000):
            y = f([rng.choice(A) for _ in A]); X.append(y[0] - y[1])
        o[v] = {"khong_nhan_tao": round(khong, 2), "co_nhan_tao": round(co, 2), "hieu": round(co - khong, 2),
                "ci95": [round(float(np.quantile(X, .025)), 1), round(float(np.quantile(X, .975)), 1)]}
    return {"khoang_cach": list(xs), "nhom": o}


def chay(goc, ra):
    t0 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as p:
        a = p.map_async(viec, [(goc, h, n) for n in ("fp", "nomad") for h in ("B-V3", "B-V2", "B-V1")], 1)
        b = p.map_async(bootstrap, [(goc, h) for h in HE], 1)
        co = any(not q.is_dir() for q in Path(goc).rglob("test_T13nbs1swa_nomad.json*"))
        c = p.map_async(anh_nhan_tao, [(goc, x) for x in ((70, 90), (10, 30, 50))], 1) if co else None
        bang = [r for x in a.get() for r in x]; bs = b.get(); nt = c.get() if co else None
    lech = []
    for r in bang:
        bc = BANG_53[r["nguon"]][r["he"]][NHOM.index(r["nhom"])]
        if abs(r["moi_anh"]["AP50"] - bc) > 0.06:
            lech.append((r["nguon"], r["he"], r["nhom"], r["moi_anh"]["AP50"], bc))
    kq = {"bang": bang, "bootstrap": bs, "lech_so_voi_bang_53": lech, "cat": CUT, "anh_nhan_tao": nt}
    Path(ra).write_text(json.dumps(kq, ensure_ascii=False, indent=1))
    print("TỰ KIỂM: cách 'mọi ảnh' ra lại đúng Bảng 53" if not lech else f"LỆCH so với Bảng 53: {lech}")
    print(f"{'nguồn':6} {'hệ':5} {'nhóm':>4} | {'khung':>6} | mọi ảnh AP50 | chỉ ảnh có nhóm AP50 (AP) R50 | 10/30/50/70/90 m")
    for r in sorted(bang, key=lambda r: (r["nguon"] != "nomad", r["he"], r["nhom"])):
        m = r["anh_co_nhom"]
        print(f"{r['nguon']:6} {r['he']:5} {r['nhom']:>4} | {m['n_gt']:>6} | {r['moi_anh']['AP50']:>12} | {m['AP50']:>6} ({m['AP']}) {m['R50']} |",
              " ".join(str(r[f"{x}m"]["AP50"]) for x in (10, 30, 50, 70, 90)) if "10m" in r else "")
    for b in bs:
        print(b)
    for x in nt or ["(không có tệp T13nbs1 trong Input: bỏ qua phần so sánh ảnh nhân tạo)"]:
        print(x)
    print(f"{time.time() - t0:.0f} giây")
    return kq
