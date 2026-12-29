"""Phân tích 18,8 điểm: YOLO26l chưa dạy -> B-V1 -> B-V2 -> B-V3, NOMAD test 10-50 m, AP50. Chỉ dùng tệp dự đoán đã lưu, chạy bằng CPU."""
import gzip, itertools, json, os, random, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

CUT = 0.005                         # như báo cáo: bỏ khung có điểm dưới 0,005 sau khi gộp
GOC_YOLO = "YOLO26l chưa dạy"
HE = {"B-V1": ["Lp2tnd"], "B-V2": ["Ld4v", "Ld4s1v"], "B-V3": ["V3ad20swa", "Lfin4thadms", "T13nbswa", "V3synbftswa"]}
TEN_BV3 = {"V3ad20swa": "1 adapter", "Lfin4thadms": "2 adapter + MixStyle", "T13nbswa": "3 nền mới", "V3synbftswa": "4 người nhân tạo"}
THANG = [GOC_YOLO, "B-V1", "B-V2", "B-V3"]
KC = (10, 30, 50)
NHOM = {20: "lộ dưới 1/3", 40: "lộ khoảng nửa", 70: "lộ phần lớn", 100: "không bị che"}
TU_KIEM = {GOC_YOLO: 40.9, "B-V1": 52.5, "B-V2": 55.6, "B-V3": 59.7}     # số đang dùng trong video
NB = 2000
R101 = np.linspace(0, 1, 101)


def doc(goc, ten):
    for p in sorted(Path(goc).rglob(f"{ten}.json*")):       # Kaggle có thể tự giải nén .gz thành tệp hoặc thư mục cùng tên
        if not p.is_dir():
            b = p.read_bytes()
            return json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)
    raise FileNotFoundError(f"Không thấy {ten}.json(.gz) trong {goc}")


def _iou(b, g, crowd):
    ix = max(0., min(b[0] + b[2], g[0] + g[2]) - max(b[0], g[0])); iy = max(0., min(b[1] + b[3], g[1] + g[3]) - max(b[1], g[1]))
    i = ix * iy
    return i / (b[2] * b[3] + (0 if crowd else g[2] * g[3] - i) + 1e-12)


def khop(gt, dets, ids, nhom=None):
    """Khớp khung ở IoU 0,5 theo quy tắc COCO. Trả (điểm, đúng?, ảnh) đã xếp theo điểm, số khung đáp án mỗi ảnh."""
    G, D = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if a["image_id"] in ids:
            cr = bool(a.get("iscrowd")); G[a["image_id"]].append((a["bbox"], cr or (nhom is not None and a["vis"] != nhom)))
    for d in dets:
        if d["image_id"] in ids:
            D[d["image_id"]].append(d)
    S, T, I, N = [], [], [], {}
    for i in ids:
        g, dung = G[i], set(); N[i] = sum(not x[1] for x in g)
        for d in sorted(D[i], key=lambda d: -d["score"])[:100]:
            tot, tj = .5 - 1e-10, -1
            for bo in (False, True):
                for j, (b, ig) in enumerate(g):
                    if ig != bo or (j in dung and not ig):
                        continue
                    u = _iou(d["bbox"], b, ig)
                    if u >= tot:
                        tot, tj = u, j
                if tj >= 0:
                    break
            if tj >= 0:
                dung.add(tj)
                if g[tj][1]:
                    continue
            S.append(d["score"]); T.append(tj >= 0); I.append(i)
    o = np.argsort(-np.array(S), kind="mergesort")
    return np.array(S)[o], np.array(T, bool)[o], np.array(I)[o], N


def ap(T, w, n):
    tp = np.cumsum(w * T); fp = np.cumsum(w * ~T); rc = tp / n
    pr = np.maximum.accumulate((tp / np.maximum(tp + fp, 1e-12))[::-1])[::-1]; j = np.searchsorted(rc, R101 - 1e-12, side="left")
    return 100 * float(np.where(j < len(pr), pr[np.minimum(j, len(pr) - 1)], 0).mean())


def diem(gt, d, ids, nhom=None):
    S, T, I, N = khop(gt, d, ids, nhom)
    return ap(T, np.ones(len(T)), sum(N.values()))


_K = {}                             # dữ liệu dùng chung của các tiến trình con
def nap(goc, chua_day):
    import fa26_common as C
    F = {r: doc(goc, f"test_{r}_nomad") for r in sum(HE.values(), [])}
    gt = F["Lp2tnd"]["gt"]
    assert all(f["gt"] == gt for f in F.values()), "các tệp dự đoán không cùng một đáp án"
    im = {i["id"]: i for i in gt["images"] if i["distance_m"] in KC}
    tr = {r: [d for d in f["dets"] if d["image_id"] in im] for r, f in F.items()}
    gop = lambda L: tr[L[0]] if len(L) == 1 else [d for d in C.fuse_runs([tr[r] for r in L]) if d["score"] >= CUT]
    ten = {i["file_name"]: i["id"] for i in im.values()}
    y = json.loads(gzip.decompress(Path(chua_day).read_bytes()))
    y = [dict(image_id=ten[k], bbox=b[:4], score=b[4]) for k, v in y.items() if k in ten for b in v if b[4] >= CUT]
    _K.update(gt=gt, im=im, gop=gop, y=y)


def he(ten):
    return _K["y"] if ten == GOC_YOLO else _K["gop"](HE.get(ten) or list(ten))


def viec_he(h):
    """Một hệ: điểm chung, theo khoảng cách, theo mức che, và số người tìm được ở cùng mức báo nhầm."""
    gt, im = _K["gt"], _K["im"]; d = he(h); ids = set(im)
    S, T, I, N = khop(gt, d, ids); n = sum(N.values()); o = {"AP50": ap(T, np.ones(len(T)), n), "so_nguoi": n, "so_anh": len(ids)}
    o["khoang_cach"] = {x: diem(gt, d, {i for i in ids if im[i]["distance_m"] == x}) for x in KC}
    co = defaultdict(set)
    for a in gt["annotations"]:
        if a["image_id"] in im and not a.get("iscrowd"):
            co[a["vis"]].add(a["image_id"])
    o["muc_che"] = {v: diem(gt, d, co[v], v) for v in NHOM}
    fp = np.cumsum(~T); o["cung_bao_nham"] = {}
    for k in (50, 100, 250, 500):                           # k khung báo nhầm trên toàn bộ ảnh của bài thi
        c = int(np.searchsorted(fp, k, side="right")); tp = T[:c]; ii = I[:c][tp]
        o["cung_bao_nham"][k] = {"tim_duoc": int(tp.sum()), "theo_khoang_cach": {x: int(sum(im[i]["distance_m"] == x for i in ii)) for x in KC}}
    o["tran"] = 100 * T.sum() / n                            # tỉ lệ người có ít nhất một khung trùng, dù điểm thấp
    act = sorted({v["actor"] for v in im.values()}); vt = {a: q for q, a in enumerate(act)}; na = np.zeros(len(act))
    for i, k in N.items():
        na[vt[im[i]["actor"]]] += k
    o["_boot"] = (T, np.array([vt[im[i]["actor"]] for i in I]), na)
    return h, o


def viec_nhom(L):
    return L, diem(_K["gt"], he(L), set(_K["im"]))


def buoc(R):
    """Khoảng 95% của từng bậc: bốc lại 20 người của bài thi NB lần, mọi hệ dùng chung một lần bốc."""
    B = [R[h].pop("_boot") for h in THANG]; m = len(B[0][2]); rng = random.Random(0); X = []
    for _ in range(NB):
        w = np.zeros(m)
        for _ in range(m):
            w[rng.randrange(m)] += 1
        X.append([ap(T, w[a], float(w @ na)) for T, a, na in B])
    X = np.array(X); o = {}
    for a, b in ((0, 1), (1, 2), (2, 3), (0, 3)):
        h = X[:, b] - X[:, a]
        o[f"{THANG[a]} -> {THANG[b]}"] = {"tang": R[THANG[b]]["AP50"] - R[THANG[a]]["AP50"], "ci95": [float(np.quantile(h, q)) for q in (.025, .975)],
                                         "so_lan_khong_tang": int((h <= 0).sum())}
    return o


def tron(x, k=2):
    return {str(a): tron(b, k) for a, b in x.items()} if isinstance(x, dict) else [tron(b, k) for b in x] if isinstance(x, list) else round(float(x), k) if isinstance(x, (float, np.floating)) else x


def chay(goc, chua_day, ra):
    t0 = time.time(); TV = HE["B-V3"]
    nhom = [("Ld4v",), ("Ld4s1v",)] + [c for k in (1, 2, 3, 4) for c in itertools.combinations(TV, k)]
    with Pool(min(4, os.cpu_count() or 1), nap, (goc, chua_day)) as p:
        a = p.map_async(viec_he, THANG, 1); b = p.map_async(viec_nhom, nhom, 1)
        R = dict(a.get()); G = {tuple(k): v for k, v in b.get()}
    bs = buoc(R)
    don = {TEN_BV3[r]: G[(r,)] for r in TV}
    tb = {k: float(np.mean([v for q, v in G.items() if len(q) == k and q[0] in TV])) for k in (1, 2, 3, 4)}
    bo = {TEN_BV3[r]: G[tuple(TV)] - G[tuple(x for x in TV if x != r)] for r in TV}
    them = {TEN_BV3[r]: float(np.mean([G[tuple(x for x in TV if x in q or x == r)] - G[q] for q in G if q[0] in TV and r not in q])) for r in TV}
    kq = tron({"he": R, "buoc": bs, "B-V2": {"mô hình 1": G[("Ld4v",)], "mô hình 2": G[("Ld4s1v",)], "gộp": R["B-V2"]["AP50"]},
               "B-V3": {"tung_mo_hinh": don, "trung_binh_theo_so_mo_hinh": tb, "mat_neu_bo_mot": bo, "them_trung_binh": them,
                        "moi_cach_ghep": {" + ".join(TEN_BV3[x][0] for x in q): v for q, v in G.items() if q[0] in TV}}})
    lech = {h: (kq["he"][h]["AP50"], s) for h, s in TU_KIEM.items() if abs(kq["he"][h]["AP50"] - s) > 0.06}
    kq["lech_so_voi_video"] = lech; Path(ra).write_text(json.dumps(kq, ensure_ascii=False, indent=1))
    print("TỰ KIỂM: bốn điểm ra lại đúng 40,9 / 52,5 / 55,6 / 59,7" if not lech else f"LỆCH so với video: {lech}")
    print("\n1. TỪNG BẬC (khoảng 95%, bốc lại 20 người 2.000 lần)")
    for k, v in kq["buoc"].items():
        print(f"  {k:28} +{v['tang']:5.2f}   [{v['ci95'][0]:.1f}; {v['ci95'][1]:.1f}]   không tăng {v['so_lan_khong_tang']}/{NB} lần")
    print("\n2. ĐIỂM THEO KHOẢNG CÁCH VÀ MỨC CHE\n  " + " " * 18 + " ".join(f"{x} m".rjust(7) for x in KC) + " | " + " ".join(x.rjust(14) for x in NHOM.values()))
    for h in THANG:
        r = kq["he"][h]; print(f"  {h:18}" + " ".join(f"{v:7.2f}" for v in r["khoang_cach"].values()) + " | " + " ".join(f"{v:14.2f}" for v in r["muc_che"].values()))
    print(f"\n3. CÙNG SỐ LẦN BÁO NHẦM TRÊN {R[THANG[0]]['so_anh']} ẢNH, TÌM ĐƯỢC BAO NHIÊU TRONG {R[THANG[0]]['so_nguoi']} NGƯỜI\n  " + " " * 18 + " ".join(f"nhầm {k}".rjust(9) for k in (50, 100, 250, 500)))
    for h in THANG:
        print(f"  {h:18}" + " ".join(f"{v['tim_duoc']:9d}" for v in kq["he"][h]["cung_bao_nham"].values()))
    print("\n4. B-V2:", kq["B-V2"]); print("\n5. B-V3")
    for k in ("tung_mo_hinh", "trung_binh_theo_so_mo_hinh", "mat_neu_bo_mot", "them_trung_binh"):
        print(f"  {k}: {kq['B-V3'][k]}")
    print(f"\n{time.time() - t0:.0f} giây")
    return kq
