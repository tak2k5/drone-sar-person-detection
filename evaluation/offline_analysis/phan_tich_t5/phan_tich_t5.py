"""Phân tích kết quả T5 và F0 (CPU, Claude chạy): đọc ket_qua_<RUN>.zip của notebook 11, cham_1920.zip của notebook 09 và
test_cuoi.zip của notebook 12; tính AP50 theo độ cao × mức thấy, bootstrap ghép cặp theo actor (NOMAD) hoặc video (FP), và áp
đúng các luật quyết định đã chốt trước trong tài liệu "Hướng đi tiếp theo cho đề tài" (mục "Luật quyết định").

Chạy: python phan_tich_t5.py <thư mục chứa các zip> [--out <thư mục ra>] [--n 2000] [--jobs 4] [--smoke]
Cần fa26_common.py (v5): cùng thư mục, ../code_v5, hoặc đặt FA26_CODE_DIR. Thư viện: numpy, pycocotools.
Ra: phan_tich_t5.md (bảng và kết luận) và phan_tich_t5.json (mọi số).
"""
import argparse, gzip, hashlib, io, json, math, os, re, sys, time, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _d in (os.environ.get("FA26_CODE_DIR"), HERE, HERE.parent / "code_v5"):
    if _d and (Path(_d) / "fa26_common.py").exists():
        sys.path.insert(0, str(_d))
        break
os.environ.setdefault("FA26_NOMAD_SPLIT", "v4")
import numpy as np
import fa26_common as C

MIN_SCORE = 0.005                     # như fa26_t5.save_eval: mọi run được cắt giống nhau trước khi so
RUN_RE = re.compile(r"^(t5(A5|A|B)-([REP])|f0tn|f0tnp)$")
SEL_MD5 = {"A": "4d813bcae83934d671fad5781adf7d6f", "A5": "ce25708de0b8600e2ff734c0a880bd35"}   # fa26_t5.SEL_MD5, A5_MD5
EPOCHS = {"t5": 30, "f0": 6}
VIS = {"tất cả": None, "20+40": (20, 40), "20": (20,), "40": (40,), "70": (70,), "100": (100,)}
NOMAD_ROWS = {"10–30 m": (10, 30), "10 m": (10,), "30 m": (30,), "50 m": (50,), "70 m": (70,), "90 m": (90,),
              "10–50 m": (10, 30, 50), "mọi độ cao": None}
H1_MIN = 2.0                          # R+P hơn R ít nhất 2 AP50
P_MAX = 0.1                           # xác suất hiệu <= 0 dưới 0,1


# ------------------------------------------------------------------------------------------------ đọc file
class Index:
    """Mọi file kết quả trong thư mục vào (trong zip hoặc đã giải nén), theo đường dẫn tính từ thư mục kết quả của notebook
    (ví dụ "ket_qua_t5A-R/eval_nomad_pool.json.gz", "ket_qua_t5A-R/train/results.csv", "cham_1920/tn_dets_joint_v4.json.gz")."""
    TOP = re.compile(r"ket_qua_.+|cham_1920|test_cuoi")

    def __init__(self, root: Path):
        self.src = defaultdict(list)
        for z in sorted(root.rglob("*.zip")):
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if not n.endswith("/") and (k := self._key(Path(n).parts)):
                        self.src[k].append((z, n))
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in (".gz", ".json", ".csv", ".yaml") and (k := self._key(p.relative_to(root).parts)):
                self.src[k].append((p, None))
        for k, v in self.src.items():   # cùng khoá ở nhiều nơi (zip và bản đã giải nén): chỉ nhận khi nội dung trùng nhau
            if len(v) > 1 and len({hashlib.md5(self.raw_of(s)).hexdigest() for s in v}) > 1:
                raise RuntimeError(f"{k} có nhiều bản khác nhau: {[str(s[0]) for s in v]}")

    @classmethod
    def _key(cls, parts) -> str | None:
        i = max((j for j, x in enumerate(parts[:-1]) if cls.TOP.fullmatch(x)), default=None)
        return None if i is None else "/".join(parts[i:])

    @staticmethod
    def raw_of(s) -> bytes:
        p, n = s
        if n is None:
            return p.read_bytes()
        with zipfile.ZipFile(p) as zf:
            return zf.read(n)

    def has(self, key: str) -> bool:
        return key in self.src

    def raw(self, key: str) -> bytes:
        return self.raw_of(self.src[key][0])

    def json(self, key: str):
        b = self.raw(key)
        return json.loads(gzip.decompress(b) if key.endswith(".gz") else b)

    def keys(self, pattern: str) -> list[str]:
        r = re.compile(pattern)
        return sorted(k for k in self.src if r.fullmatch(k))


IDX: Index | None = None


def _norm(dets: list[dict]) -> list[dict]:
    """Cắt như fa26_t5.save_eval (điểm >= 0,005, tối đa 100 mỗi ảnh, làm tròn 5 chữ số): file notebook 09 lưu đủ dự đoán."""
    by = defaultdict(list)
    for d in dets:
        if d["score"] >= MIN_SCORE:
            by[d["image_id"]].append(d)
    out = []
    for i in sorted(by):
        for d in sorted(by[i], key=lambda x: -x["score"])[:100]:
            out.append({"image_id": i, "category_id": C.PERSON_ID, "bbox": d["bbox"], "score": round(float(d["score"]), 5)})
    return out


def _sig(gt: dict) -> dict:
    by = defaultdict(list)
    for a in gt["annotations"]:
        by[a["image_id"]].append((tuple(float(v) for v in a["bbox"]), int(a.get("iscrowd") or 0)))
    fn = {im["id"]: im["file_name"] for im in gt["images"]}
    return {fn[i]: v for i, v in by.items()}


def _same_boxes(a: list, b: list, tol: float = 0.05) -> bool:
    if len(a) != len(b):
        return False
    left = list(b)
    for box, crowd in a:
        j = next((j for j, (bb, cc) in enumerate(left) if cc == crowd and max(abs(x - y) for x, y in zip(box, bb)) <= tol), None)
        if j is None:
            return False
        left.pop(j)
    return True


def align(base_gt: dict, other: dict) -> tuple[list[dict], set]:
    """Dự đoán của other theo id ảnh của base_gt (khớp theo tên file). Dừng nếu nhãn của ảnh chung khác nhau (khác bản nhãn
    hay khác cỡ stage). Trả (dự đoán, tên các ảnh của base_gt mà other không có)."""
    bi = {im["file_name"]: im["id"] for im in base_gt["images"]}
    oi = {im["id"]: im["file_name"] for im in other["gt"]["images"]}
    common = set(bi) & set(oi.values())
    sb, so = _sig(base_gt), _sig(other["gt"])
    bad = [f for f in common if not _same_boxes(sb.get(f, []), so.get(f, []))]
    if bad:
        raise RuntimeError(f"{len(bad)} ảnh chung có nhãn khác nhau (ví dụ {sorted(bad)[:3]}): không so theo cặp được")
    dets = [dict(d, image_id=bi[oi[d["image_id"]]]) for d in other["dets"] if oi.get(d["image_id"]) in bi]
    return _norm(dets), set(bi) - common


# ------------------------------------------------------------------------------------------------ chấm theo ảnh
def sub_gt(gt: dict, vis=None, ids=None) -> dict:
    """GT chỉ gồm ảnh ids (None: mọi ảnh); vis: box có mức thấy ngoài vis thành vùng bỏ qua (như fa26_t5.quick)."""
    ims = [im for im in gt["images"] if ids is None or im["id"] in ids]
    keep = {im["id"] for im in ims}
    g = {"images": ims, "categories": gt.get("categories") or C.CATEGORIES,
         "annotations": [a for a in gt["annotations"] if a["image_id"] in keep]}
    return C._with_ignore(g, None if vis is None else (lambda a: a.get("vis") not in vis))


def _per_image_job(job):
    """Chạy trong tiến trình con: {vis: {id ảnh: (điểm, cờ đúng, số GT)}} của một run trên GT gốc của một nhóm so sánh."""
    base_key, other_key, vis_names = job
    base = IDX.json(base_key)
    other = base if other_key == base_key else IDX.json(other_key)
    dets, missing = align(base["gt"], other)
    out = {}
    for v in vis_names:
        out[v] = C._iou50_per_image(sub_gt(base["gt"], VIS[v]), dets)
    return base_key, other_key, out, sorted(missing)


def _init(root):
    global IDX
    IDX = Index(Path(root))


# ------------------------------------------------------------------------------------------------ bootstrap
def _hist(R: dict, gi: dict, G: int):
    """Đếm đúng và sai theo nhóm × mức điểm (điểm đã làm tròn 5 chữ số), và số GT mỗi nhóm."""
    s, t, g = [np.zeros(0)], [np.zeros(0, bool)], [np.zeros(0, int)]
    ngt = np.zeros(G)
    for i, (sc, m, k) in R.items():
        if i in gi:
            ngt[gi[i]] += k
            s.append(sc), t.append(m), g.append(np.full(len(sc), gi[i]))
    s, t, g = np.concatenate(s), np.concatenate(t), np.concatenate(g)
    u, inv = np.unique(np.rint(s * 1e5).astype(np.int64), return_inverse=True)
    tp, fp = np.zeros((G, len(u))), np.zeros((G, len(u)))
    np.add.at(tp, (g, inv), t.astype(float))
    np.add.at(fp, (g, inv), (~t).astype(float))
    return tp, fp, ngt


def _ap_rows(tp, fp, n) -> np.ndarray:
    """AP50 nội suy 101 điểm (như COCOeval) cho từng hàng; cột là mức điểm tăng dần."""
    ctp, cfp = np.cumsum(tp[:, ::-1], 1), np.cumsum(fp[:, ::-1], 1)
    rc = ctp / np.maximum(n, 1e-12)[:, None]
    pc = ctp / np.maximum(ctp + cfp, np.spacing(1))
    pc = np.maximum.accumulate(pc[:, ::-1], 1)[:, ::-1]
    rs, out = np.linspace(0, 1, 101), np.empty(len(n))
    for j in range(len(n)):
        idx = np.minimum(np.searchsorted(rc[j], rs, side="left"), pc.shape[1])
        out[j] = 100 * np.append(pc[j], 0.0)[idx].mean() if pc.shape[1] else 0.0
    out[n == 0] = np.nan
    return out


def boot(gt_images: list[dict], ids: set, Rs: dict, n: int, seed: int = 0) -> dict:
    """AP50 của nhiều run trên CÙNG bộ ảnh ids, lấy lại theo nhóm (actor/video): mỗi lần mọi run dùng chung một bộ nhóm.
    Điểm chính tính đúng như C._ap50_from; khoảng tin cậy từ n lần lấy lại."""
    groups = defaultdict(list)
    for im in gt_images:
        if im["id"] in ids:
            groups[C.group_key(im)].append(im["id"])
    keys = sorted(groups, key=str)
    gi = {i: k for k, g in enumerate(keys) for i in groups[g]}
    G = len(keys)
    rng = np.random.default_rng(seed)
    W = np.zeros((n, G))
    np.add.at(W, (np.repeat(np.arange(n), G), rng.integers(0, G, (n, G)).ravel()), 1.0)
    out = {"n_groups": G, "n_images": len(gi), "point": {}, "samples": {}, "n_gt": None}
    for name, R in Rs.items():
        parts = [(np.concatenate([R[i][0] for i in groups[g] if i in R] or [np.zeros(0)]),
                  np.concatenate([R[i][1] for i in groups[g] if i in R] or [np.zeros(0, bool)]),
                  sum(R[i][2] for i in groups[g] if i in R)) for g in keys]
        out["point"][name] = C._ap50_from(parts) if G else float("nan")
        out["n_gt"] = int(sum(p[2] for p in parts))
        if not n:
            out["samples"][name] = np.zeros(0)
            continue
        tp, fp, ngt = _hist(R, gi, G)
        smp = []
        for a in range(0, n, 100):
            w = W[a:a + 100]
            smp.append(_ap_rows(w @ tp, w @ fp, w @ ngt))
        out["samples"][name] = np.concatenate(smp) if smp else np.zeros(0)
    return out


def contrast(B: dict, b: str, a: str, extra: tuple = ()) -> dict:
    """Hiệu b - a (hoặc trung bình các hiệu nếu extra = ((b2, a2), ...)): điểm, CI95 theo nhóm, xác suất hiệu <= 0."""
    pairs = ((b, a), *extra)
    pt = np.mean([B["point"][x] - B["point"][y] for x, y in pairs])
    d = np.mean([B["samples"][x] - B["samples"][y] for x, y in pairs], axis=0)
    d = d[~np.isnan(d)]
    if not d.size or math.isnan(pt):
        return {"diff": None, "ci": [None, None], "p_le0": None, "n_groups": B["n_groups"], "n_gt": B["n_gt"]}
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": round(float(pt), 2), "ci": [round(float(lo), 2), round(float(hi), 2)],
            "p_le0": round(float((d <= 0).mean()), 4), "n_groups": B["n_groups"], "n_gt": B["n_gt"]}


def ci_of(B: dict, name: str) -> list:
    s = B["samples"][name]
    s = s[~np.isnan(s)]
    return [round(float(x), 2) for x in np.percentile(s, [2.5, 97.5])] if s.size else [None, None]


# ------------------------------------------------------------------------------------------------ nhóm so sánh
class Family:
    """Các run so theo cặp trên CÙNG một GT gốc (một nơi đo của một run), dự đoán run khác khớp vào theo tên ảnh."""

    def __init__(self, name: str, base_key: str, members: dict, vis_names, rows: dict):
        self.name, self.base_key, self.members, self.vis_names, self.rows = name, base_key, members, list(vis_names), rows
        self.R, self.missing, self._cache = {}, {}, {}
        g = IDX.json(base_key)["gt"]
        self.images = g["images"]
        self.nomad = all(im.get("source") == "nomad" for im in self.images)

    def ids(self, dists=None, actors=None) -> set:
        return {im["id"] for im in self.images if (dists is None or im.get("distance_m") in dists)
                and (actors is None or im.get("actor") in actors)}

    def jobs(self):
        return [((self.base_key, k), v) for k in self.members.values() for v in self.vis_names]

    def take(self, results: dict):
        for run, k in self.members.items():
            out, miss = results[(self.base_key, k)]
            self.R[run] = out
            self.missing[run] = miss
            if miss:
                WARN.append(f"{self.name}: {run} thiếu {len(miss)} ảnh của nơi đo gốc (so trên phần chung)")

    def boot(self, vis: str, row: str, runs=None, n: int = 2000, actors=None) -> dict:
        """Bootstrap mọi run của nhóm một lần cho mỗi lát (cùng seed, cùng bộ nhóm: hiệu giữa hai run bất kỳ vẫn ghép cặp)."""
        key = (vis, row, n, tuple(sorted(actors)) if actors else None)
        if key not in self._cache:
            ids = self.ids(self.rows[row], actors)
            miss = set().union(*[set(m) for m in self.missing.values()])
            if miss:   # ảnh một run thiếu: bỏ khỏi mọi run để vẫn so trên cùng bộ ảnh
                fn = {im["file_name"]: im["id"] for im in self.images}
                ids -= {fn[f] for f in miss}
            self._cache[key] = boot(self.images, ids, {r: self.R[r][vis] for r in self.members}, n)
        B = self._cache[key]
        runs = list(runs or self.members)
        return {**B, "point": {r: B["point"][r] for r in runs}, "samples": {r: B["samples"][r] for r in runs}}


WARN: list[str] = []


def fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def fmt_c(c: dict) -> str:
    if c is None or c.get("diff") is None:
        return "–"
    return f"{fmt(c['diff'])} [{fmt(c['ci'][0])}; {fmt(c['ci'][1])}], P(≤0) {fmt(c['p_le0'], 3)}"


# ------------------------------------------------------------------------------------------------ chính
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--smoke", action="store_true", help="nhận kết quả chạy thử (dữ liệu giả), bỏ kiểm md5 và số epoch")
    A = ap.parse_args()
    t0 = time.time()
    root = Path(A.root)
    out_dir = Path(A.out or root / "phan_tich_t5")
    out_dir.mkdir(parents=True, exist_ok=True)
    _init(root)
    REP = {"made": time.strftime("%Y-%m-%d %H:%M"), "root": str(root), "n_boot": A.n, "runs": {}, "checks": [],
           "tables": {}, "contrasts": {}, "rules": {}, "warnings": WARN}
    MD = ["# Phân tích T5 và F0", "", f"Tạo {REP['made']} từ `{root}`, bootstrap {A.n} lần theo actor (NOMAD) hoặc video (FP).", ""]

    # ---- 1. các run có mặt và kiểm đầu vào
    runs = {}
    for k in IDX.keys(r"ket_qua_[^/]+/ket_qua\.json"):
        r = IDX.json(k)
        name = r.get("run")
        if not name or not RUN_RE.match(name) or k.split("/")[0] != f"ket_qua_{name}":
            continue
        if bool(r.get("smoke")) != A.smoke:
            WARN.append(f"bỏ {name}: smoke={r.get('smoke')} khác chế độ phân tích (--smoke={A.smoke})")
            continue
        runs[name] = r
    print("Run có mặt:", sorted(runs))
    for name, r in sorted(runs.items()):
        m = RUN_RE.match(name)
        info = {"set": m.group(2) or "full", "mode": m.group(3) or ("P" if name == "f0tnp" else "R"),
                "weights_md5": r.get("weights", {}).get("md5"), "n_views_per_epoch": r.get("n_views_per_epoch"),
                "expect": r.get("expect"), "warnings": r.get("warnings"), "total_min": r.get("total_min"),
                "eval_md5": {s: v.get("gt_md5") for s, v in (r.get("eval_sets") or {}).items()}}
        csv = f"ket_qua_{name}/train/results.csv"
        n_ep = len(IDX.raw(csv).decode().strip().splitlines()) - 1 if IDX.has(csv) else None
        info["epochs_done"] = n_ep
        want = EPOCHS["t5" if name.startswith("t5") else "f0"]
        if not A.smoke:
            if n_ep is not None and n_ep != want:
                WARN.append(f"{name}: results.csv có {n_ep} epoch, cần {want}")
            if (r.get("preset") or {}).get("epochs") != want:
                WARN.append(f"{name}: preset epochs {r.get('preset', {}).get('epochs')}, cần {want}")
            if name.startswith("t5"):
                if r.get("selection_md5") != SEL_MD5["A"] or r.get("selection_md5_A5") != SEL_MD5["A5"]:
                    WARN.append(f"{name}: md5 file chọn tập khác bản đã chốt")
        for w in r.get("warnings") or []:
            WARN.append(f"{name} (notebook): {w}")
        REP["runs"][name] = info
    # cùng tập: R, E, P phải giống nhau ở mọi thứ trừ nội dung ảnh tổng hợp
    for K in ("A", "A5", "B"):
        rs = {mo: runs[f"t5{K}-{mo}"] for mo in "REP" if f"t5{K}-{mo}" in runs}
        if len(rs) < 2:
            continue
        for fld in ("n_views_per_epoch", "preset", "q", "img", "eval_sets"):
            vals = {mo: json.dumps(r.get(fld), sort_keys=True) for mo, r in rs.items()}
            if len(set(vals.values())) > 1:
                WARN.append(f"tập {K}: trường {fld} khác nhau giữa {sorted(rs)}")
        reals = {mo: (r.get("expect") or {}).get("real") for mo, r in rs.items()}
        if len(set(reals.values())) > 1:
            WARN.append(f"tập {K}: số ảnh thật khác nhau {reals}")
        if "E" in rs and "P" in rs and (rs["E"].get("expect") or {}).get("copies") != (rs["P"].get("expect") or {}).get("copies"):
            WARN.append(f"tập {K}: số bản tổng hợp của E và P khác nhau")
        REP["checks"].append(f"tập {K}: {sorted(rs)} so cùng cài đặt")

    # ---- 2. nhóm so sánh
    fams = {}

    def ev(run, s):
        return f"ket_qua_{run}/eval_{s}.json.gz"

    for K in ("A", "A5", "B"):
        rs = [f"t5{K}-{mo}" for mo in "REP" if f"t5{K}-{mo}" in runs]
        if not rs:
            continue
        for s in ("nomad_pool", "nomad_val", "fp_val", "fp_pool"):
            if IDX.has(ev(rs[0], s)):
                nomad = s.startswith("nomad")
                fams[f"{K}/{s}"] = Family(f"{K}/{s}", ev(rs[0], s), {r: ev(r, s) for r in rs if IDX.has(ev(r, s))},
                                          VIS if nomad else ("tất cả", "20+40"),
                                          {k: v for k, v in NOMAD_ROWS.items() if v is not None and set(v) <= {10, 30, 50}}
                                          if nomad else {"mọi ảnh": None})
    # tập B lặp lại: run tập A chấm lại trên 56 actor (và video FP) ngoài A và B, cùng GT với run tập B
    rb = [f"t5B-{mo}" for mo in "REP" if f"t5B-{mo}" in runs]
    ra = [f"t5A-{mo}" for mo in "REP" if f"t5A-{mo}" in runs]
    if rb and ra:
        for s in ("nomad_pool", "fp_pool"):
            if IDX.has(ev(rb[0], s)):
                fams[f"AB/{s}"] = Family(f"AB/{s}", ev(rb[0], s), {r: ev(r, s) for r in ra + rb if IDX.has(ev(r, s))},
                                         ("tất cả", "20+40"), {"10–30 m": (10, 30), "50 m": (50,)} if s == "nomad_pool"
                                         else {"mọi ảnh": None})
    # F0: so với joint v4 (file val của notebook 09) trên val NOMAD đủ và FP val đủ
    f0 = [r for r in ("f0tn", "f0tnp") if r in runs]
    if f0:
        mem_n = {r: ev(r, "nomad_val") for r in f0}
        mem_f = {r: ev(r, "fp_val") for r in f0}
        v4n, v4f = "cham_1920/val_eval_ref_joint_v4_nomad.json.gz", "cham_1920/val_eval_full_joint_v4_fp.json.gz"
        if IDX.has(v4n):
            mem_n["joint_v4"] = v4n
        else:
            WARN.append("chưa có cham_1920/val_eval_ref_joint_v4_nomad.json.gz (notebook 09): chưa so F0 + TN với joint v4")
        if IDX.has(v4f):
            mem_f["joint_v4"] = v4f
        else:
            WARN.append("chưa có cham_1920/val_eval_full_joint_v4_fp.json.gz (notebook 09)")
        fams["F0/nomad_val"] = Family("F0/nomad_val", ev(f0[0], "nomad_val"), mem_n, VIS, NOMAD_ROWS)
        fams["F0/fp_val"] = Family("F0/fp_val", ev(f0[0], "fp_val"), mem_f, ("tất cả", "20+40"), {"mọi ảnh": None})
    # test cuối (notebook 12)
    trep = IDX.json("test_cuoi/ket_qua.json") if IDX.has("test_cuoi/ket_qua.json") else None
    if trep is not None and bool(trep.get("smoke")) != A.smoke:
        WARN.append(f"bỏ test_cuoi: smoke={trep.get('smoke')}")
        trep = None
    if trep is not None:
        fin = trep["final"]
        for s in ("nomad", "fp"):
            mem = {k: f"test_cuoi/test_{k}_{s}.json.gz" for k in (fin, "S3", "wbf")}
            mem = {k: v for k, v in mem.items() if IDX.has(v)}
            if fin in mem:
                fams[f"test/{s}"] = Family(f"test/{s}", mem[fin], mem, VIS if s == "nomad" else ("tất cả", "20+40"),
                                           NOMAD_ROWS if s == "nomad" else {"mọi ảnh": None})

    # ---- 3. chấm theo ảnh (song song)
    want = defaultdict(set)   # mỗi cặp (GT gốc, run) chấm một lần với mọi kiểu mức thấy các nhóm cần
    for f in fams.values():
        for pair, v in f.jobs():
            want[pair].add(v)
    jobs = [(b, o, tuple(v for v in VIS if v in vs)) for (b, o), vs in sorted(want.items())]
    print(f"{len(fams)} nhóm so sánh, {len(jobs)} lượt chấm theo ảnh ({A.jobs} tiến trình)")
    res = {}
    with ProcessPoolExecutor(A.jobs, initializer=_init, initargs=(str(root),)) as ex:
        for bk, ok, out, miss in ex.map(_per_image_job, jobs):
            res[(bk, ok)] = (out, miss)
            print(f"  xong {ok} trên GT {bk} ({time.time() - t0:.0f} s)")
    for f in fams.values():
        f.take(res)

    # ---- 4. bảng AP50 (điểm, và CI95 của ô chính)
    for fk, f in fams.items():
        T = {}
        for row in f.rows:
            if not f.ids(f.rows[row]):
                continue
            for v in f.vis_names:
                B = f.boot(v, row, n=A.n if (v in ("tất cả", "20+40") and row in ("10–30 m", "mọi ảnh", "50 m")) else 0)  # CI chỉ ở ô chính
                for r in f.members:
                    T.setdefault(r, {}).setdefault(row, {})[v] = {"AP50": round(B["point"][r], 2), "n_gt": B["n_gt"],
                                                                  "ci": ci_of(B, r) if A.n and B["samples"][r].size else None}
        REP["tables"][fk] = T
    MD += ["## Kiểm đầu vào", ""]
    MD += [f"- Run có mặt: {', '.join(sorted(runs)) or 'không có'}"]
    MD += [f"- {c}" for c in REP["checks"]]

    # ---- 5. hiệu theo cặp và luật
    def C_(fk, b, a, vis="20+40", row="10–30 m", extra=(), actors=None):
        f = fams.get(fk)
        need = {b, a, *[x for p in extra for x in p]}
        if f is None or not need <= set(f.members):
            return None
        return contrast(f.boot(vis, row, runs=sorted(need), n=A.n, actors=actors), b, a, extra)

    CT = REP["contrasts"]
    for K in ("A", "A5", "B"):
        for b, a in (("P", "R"), ("E", "R"), ("P", "E")):
            rb_, ra_ = f"t5{K}-{b}", f"t5{K}-{a}"
            for fk, vis, row in ((f"{K}/nomad_pool", "20+40", "10–30 m"), (f"{K}/nomad_pool", "tất cả", "10–30 m"),
                                 (f"{K}/nomad_pool", "20+40", "50 m"), (f"{K}/nomad_val", "20+40", "10–30 m"),
                                 (f"{K}/nomad_val", "tất cả", "10–30 m"), (f"{K}/fp_val", "20+40", "mọi ảnh"),
                                 (f"{K}/fp_val", "tất cả", "mọi ảnh"), (f"{K}/fp_pool", "20+40", "mọi ảnh")):
                c = C_(fk, rb_, ra_, vis, row)
                if c is not None:
                    CT[f"{rb_} − {ra_} | {fk} | {row} | thấy {vis}"] = c
    for vis in ("20+40", "tất cả"):
        for b in ("P", "E"):
            c = C_("AB/nomad_pool", f"t5B-{b}", "t5B-R", vis)
            if c is not None:
                CT[f"t5B-{b} − t5B-R | AB/nomad_pool | 10–30 m | thấy {vis}"] = c
                CT[f"t5A-{b} − t5A-R | AB/nomad_pool | 10–30 m | thấy {vis}"] = C_("AB/nomad_pool", f"t5A-{b}", "t5A-R", vis)
                CT[f"trung bình A và B ({b} − R) | AB/nomad_pool | 10–30 m | thấy {vis}"] = \
                    C_("AB/nomad_pool", f"t5A-{b}", "t5A-R", vis, extra=((f"t5B-{b}", "t5B-R"),))
    for b, a in (("f0tn", "joint_v4"), ("f0tnp", "f0tn"), ("f0tnp", "joint_v4")):
        for vis, row in (("tất cả", "10–30 m"), ("20+40", "10–30 m"), ("tất cả", "mọi độ cao"), ("20+40", "50 m")):
            c = C_("F0/nomad_val", b, a, vis, row)
            if c is not None:
                CT[f"{b} − {a} | F0/nomad_val | {row} | thấy {vis}"] = c
        c = C_("F0/fp_val", b, a, "tất cả", "mọi ảnh")
        if c is not None:
            CT[f"{b} − {a} | F0/fp_val | mọi ảnh | thấy tất cả"] = c

    RU = REP["rules"]

    def h1(K):
        main = CT.get(f"t5{K}-P − t5{K}-R | {K}/nomad_pool | 10–30 m | thấy 20+40")
        val = CT.get(f"t5{K}-P − t5{K}-R | {K}/nomad_val | 10–30 m | thấy 20+40")
        if main is None or main["diff"] is None:
            return {"pass": None, "why": "chưa đủ run R và P"}
        ok = main["diff"] >= H1_MIN and main["ci"][0] > 0 and (val is not None and val["diff"] is not None and val["diff"] > 0)
        return {"pass": ok, "pool": main, "val": val,
                "why": f"hiệu {fmt(main['diff'])} (cần ≥ {fmt(H1_MIN)}), CI95 [{fmt(main['ci'][0])}; {fmt(main['ci'][1])}] "
                       f"(cần cận dưới > 0), val {fmt(val and val['diff'])} (cần > 0)"}

    RU["H1 tập A (10 %)"] = h1("A")
    RU["H1 tập A5 (5 %)"] = h1("A5")
    a_, a5 = RU["H1 tập A (10 %)"]["pass"], RU["H1 tập A5 (5 %)"]["pass"]
    RU["H1 đề cương (cả 5 % và 10 %)"] = {"pass": None if a_ is None or a5 is None else (a_ and a5),
                                          "why": "đạt khi cả tập A và A5 đạt"}
    for K in ("A", "A5", "B"):
        c = CT.get(f"t5{K}-P − t5{K}-E | {K}/nomad_pool | 10–30 m | thấy 20+40")
        if c is not None and c["diff"] is not None:
            RU[f"Thủ tục hơn xóa ngẫu nhiên, tập {K}"] = {"pass": c["ci"][0] > 0, "c": c,
                                                          "why": f"P − E {fmt_c(c)} (cần cận dưới CI > 0)"}
    cb = CT.get("t5B-P − t5B-R | AB/nomad_pool | 10–30 m | thấy 20+40")
    if cb is not None and cb["diff"] is not None:
        sign_a = (RU["H1 tập A (10 %)"].get("pool") or {}).get("diff")
        mean = CT.get("trung bình A và B (P − R) | AB/nomad_pool | 10–30 m | thấy 20+40")
        RU["Lặp trên tập B"] = {"pass": cb["diff"] > 0 and (sign_a is None or sign_a > 0), "c": cb, "mean_AB": mean,
                                "why": f"B: P − R {fmt_c(cb)} trên {cb['n_groups']} actor (cần > 0, cùng dấu với A); "
                                       f"độ lớn báo (trung bình A và B, cùng actor): {fmt_c(mean)}"}
    # F0 + TN thay joint v4
    TN = tn_compare(runs, A.n)
    REP["tn"] = TN
    c1 = CT.get("f0tn − joint_v4 | F0/nomad_val | 10–30 m | thấy tất cả")
    c2 = CT.get("f0tn − joint_v4 | F0/nomad_val | 10–30 m | thấy 20+40")
    c3 = CT.get("f0tn − joint_v4 | F0/fp_val | mọi ảnh | thấy tất cả")
    if c1 and c2 and c3 and c1["diff"] is not None:
        tn_ok = TN.get("f0tn_vs_joint_v4", {}).get("pass")
        parts = {"P(hiệu ≤ 0) < 0,1 ở 10–30 m": c1["p_le0"] < P_MAX, "thấy 20 + 40 % không tụt quá 1": c2["diff"] >= -1.0,
                 "FP val đủ không tụt quá 0,5": c3["diff"] >= -0.5, "báo nhầm TN không tăng": tn_ok}
        RU["F0 + TN thay joint v4"] = {"pass": all(v is True for v in parts.values()) if None not in parts.values() else None,
                                       "parts": parts, "why": f"10–30 m {fmt_c(c1)}; 20 + 40 % {fmt_c(c2)}; FP val {fmt_c(c3)}; "
                                                              f"TN {TN.get('f0tn_vs_joint_v4', {}).get('why', 'chưa có')}"}
    d1 = CT.get("f0tnp − f0tn | F0/nomad_val | 10–30 m | thấy 20+40")
    d2 = CT.get("f0tnp − f0tn | F0/nomad_val | 10–30 m | thấy tất cả")
    d3 = CT.get("f0tnp − f0tn | F0/fp_val | mọi ảnh | thấy tất cả")
    if d1 and d2 and d3 and d1["diff"] is not None:
        parts = {"P(hiệu ≤ 0) < 0,1 ở 10–30 m, thấy 20 + 40 %": d1["p_le0"] < P_MAX,
                 "tất cả 10–30 m không tụt quá 0,5": d2["diff"] >= -0.5, "FP val đủ không tụt quá 0,5": d3["diff"] >= -0.5}
        RU["F0 + TN + che khuất thay F0 + TN"] = {"pass": all(parts.values()), "parts": parts,
                                                   "why": f"20 + 40 % {fmt_c(d1)}; tất cả {fmt_c(d2)}; FP val {fmt_c(d3)}"}
    # chuỗi chọn model cuối
    final, chain = "joint_v4", ["joint v4 (mặc định)"]
    r1 = RU.get("F0 + TN thay joint v4", {}).get("pass")
    if r1:
        final = "f0tn"
        chain.append("F0 + TN qua luật")
        r2 = RU.get("F0 + TN + che khuất thay F0 + TN", {}).get("pass")
        if r2:
            final = "f0tnp"
            chain.append("F0 + TN + che khuất qua luật")
        elif r2 is None:
            chain.append("F0 + TN + che khuất chưa có hoặc chưa chạy")
        else:
            chain.append("F0 + TN + che khuất không qua")
    elif r1 is None:
        chain.append("F0 + TN chưa đủ dữ liệu để xét")
    else:
        chain.append("F0 + TN không qua: giữ joint v4 (F0 + TN + che khuất chỉ xét sau F0 + TN)")
    RU["Model cuối"] = {"pass": None, "final": final, "why": " → ".join(chain)}

    # ---- 6. ghi báo cáo
    MD += ["", "## Luật quyết định", "", "| Luật | Kết quả | Chi tiết |", "|---|---|---|"]
    for k, v in RU.items():
        res_ = {True: "Đạt", False: "Không đạt", None: "–"}[v.get("pass")] if k != "Model cuối" else f"**{v['final']}**"
        MD.append(f"| {k} | {res_} | {v.get('why', '')} |")
    MD += ["", "## Hiệu theo cặp (AP50, CI95 theo actor hoặc video)", "", "| So sánh | Nơi đo | Lát | Hiệu [CI95], P(≤ 0) | Nhóm |",
           "|---|---|---|---|---|"]
    for k, c in CT.items():
        if c is None:
            continue
        who, fk, row, vis = k.split(" | ")
        MD.append(f"| {who} | {fk} | {row}, {vis} | {fmt_c(c)} | {c['n_groups']} |")
    if TN:
        MD += ["", "## Báo nhầm trên ảnh TN (10–30 m, actor val và test)", ""]
        for k, v in TN.items():
            MD.append(f"- {k}: {v.get('why', v)}")
    for fk, T in REP["tables"].items():
        f = fams[fk]
        MD += ["", f"## Bảng AP50: {fk}", ""]
        for r, rows in T.items():
            MD += [f"**{r}**", "", "| Độ cao | " + " | ".join(f"thấy {v}" for v in f.vis_names) + " |",
                   "|---|" + "---|" * len(f.vis_names)]
            for row, cells in rows.items():
                MD.append(f"| {row} | " + " | ".join(
                    (fmt(cells[v]["AP50"]) + (f" [{fmt(cells[v]['ci'][0])}; {fmt(cells[v]['ci'][1])}]" if cells[v].get("ci")
                                              and cells[v]["ci"][0] is not None else "") + f" ({cells[v]['n_gt']})")
                    if v in cells else "–" for v in f.vis_names) + " |")
            MD.append("")
    if trep is not None:
        MD += ["## Test cuối", "", f"Model cuối {trep['final']}; cách suy luận {json.dumps({s: trep['parts'].get(f'val_{s}', {}).get('infer') for s in ('nomad', 'fp')})}.",
               "Dòng WBF chỉ để tham chiếu (không được chọn).", ""]
    MD += ["", "## Cảnh báo", ""] + ([f"- {w}" for w in WARN] or ["- không có"])
    REP["total_min"] = round((time.time() - t0) / 60, 2)
    C.save_json(REP, out_dir / "phan_tich_t5.json")
    (out_dir / "phan_tich_t5.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
    print("\n".join(MD[:60]))
    print(f"\nĐã ghi {out_dir / 'phan_tich_t5.md'} và phan_tich_t5.json ({REP['total_min']} phút)")


def tn_compare(runs: dict, n: int) -> dict:
    """Báo nhầm mỗi ảnh TN ở 10–30 m tại ngưỡng vận hành của từng model (chọn trên val, recall 0,9), và ở 0,25 và 0,5."""
    files = {r: f"ket_qua_{r}/tn_dets.json.gz" for r in ("f0tn", "f0tnp") if r in runs}
    files = {r: k for r, k in files.items() if IDX.has(k)}
    thr = {r: ((runs[r].get("results") or {}).get("nomad_val") or {}).get("calib", {}).get("thr_op") for r in files}
    if IDX.has("cham_1920/tn_dets_joint_v4.json.gz"):
        files["joint_v4"] = "cham_1920/tn_dets_joint_v4.json.gz"
        v = IDX.json("cham_1920/val_eval_ref_joint_v4_nomad.json.gz") if IDX.has("cham_1920/val_eval_ref_joint_v4_nomad.json.gz") else None
        thr["joint_v4"] = C.calibrate_threshold(v["gt"], v["dets"])["thr_op"] if v else None
    if not files:
        return {}
    D = {r: IDX.json(k) for r, k in files.items()}
    names = None
    for r, d in D.items():
        nm = {im["id"]: im["file_name"] for im in d["images"]}
        cur = sorted(nm.values())
        if names is not None and cur != names:
            WARN.append(f"TN: {r} có bộ ảnh TN khác các run khác")
        names = cur if names is None else names
    base = next(iter(D.values()))["images"]
    keep = [im for im in base if im.get("distance_m") in (10, 30)]
    actors = sorted({im["actor"] for im in keep})
    out = {}

    def fa(r, t):
        nm = {im["id"]: im["file_name"] for im in D[r]["images"]}
        cnt = Counter(nm[d["image_id"]] for d in D[r]["dets"] if d["score"] >= t)
        per_actor = defaultdict(lambda: [0, 0])
        for im in keep:
            per_actor[im["actor"]][0] += cnt.get(im["file_name"], 0)
            per_actor[im["actor"]][1] += 1
        return np.array([per_actor[a][0] for a in actors], float), np.array([per_actor[a][1] for a in actors], float)

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(actors), (n, len(actors))) if actors and n else None
    for r in D:
        row = {}
        for tn, t in (("op", thr.get(r)), ("0.25", 0.25), ("0.5", 0.5)):
            if t is None:
                continue
            f_, m_ = fa(r, t)
            row[tn] = {"thr": t, "fa_per_img": round(float(f_.sum() / max(1, m_.sum())), 3)}
        out[r] = {"why": ", ".join(f"{'ngưỡng vận hành' if k == 'op' else 'ngưỡng'} {fmt(v['thr'], 3)}: "
                                   f"{fmt(v['fa_per_img'], 3)} báo nhầm/ảnh" for k, v in row.items()),
                  "table": row, "n_images": len(keep)}
    for b, a in (("f0tn", "joint_v4"), ("f0tnp", "f0tn")):
        if b in D and a in D and thr.get(b) is not None and thr.get(a) is not None:
            fb, mb = fa(b, thr[b])
            fa_, ma = fa(a, thr[a])
            pb, pa = fb.sum() / mb.sum(), fa_.sum() / ma.sum()
            ci = [None, None]
            if idx is not None:
                d = fb[idx].sum(1) / mb[idx].sum(1) - fa_[idx].sum(1) / ma[idx].sum(1)
                ci = [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]
            out[f"{b}_vs_{a}"] = {"pass": bool(pb <= pa), "diff": round(float(pb - pa), 3), "ci": ci,
                                  "why": f"{b} {fmt(pb, 3)} so với {a} {fmt(pa, 3)} báo nhầm/ảnh, mỗi model ở ngưỡng vận hành "
                                         f"của nó; hiệu {fmt(pb - pa, 3)} [{fmt(ci[0], 3)}; {fmt(ci[1], 3)}] (cần ≤ 0)"}
    return out


if __name__ == "__main__":
    main()
