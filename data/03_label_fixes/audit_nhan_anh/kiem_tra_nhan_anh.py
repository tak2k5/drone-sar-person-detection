# Kiểm tra toàn bộ nhãn của 3 bộ (fp, nomad, joint) và xuất ảnh có vẽ nhãn GT + dự đoán để gửi lại cho Claude xem bằng mắt.
#
# Chạy trên Kaggle bằng CPU, mỗi tài khoản một lần, chỉ dùng notebook/dataset của chính tài khoản đó (mọi thứ giữ Private):
#   Tài khoản 1 (notebook 03-train-yolo26s-fp):  DATASETS = "fp"
#   Tài khoản 2 (notebook yolo-nomad, yolo-joint): DATASETS = "fp,nomad"  (bộ gộp cần cả hai bộ; ảnh FP ở đây là model joint)
#   Add Input: dataset mã nguồn có fa26_common.py v4 (fa26ai71-code); fa26-forestpersons và/hoặc fa26-nomad theo DATASETS
#   NÊN thêm fa26-labels-v4 (nhãn dựng sẵn, script so nó với nhãn tính lại) và fa26-joint nếu tài khoản có; output các notebook train CỦA CHÍNH tài khoản đó
#   (lấy *_preds.json, *_metrics.json, best.pt, ảnh train_batch). Accelerator: None (CPU).
#   Dán cả file này vào một ô (hoặc %run kiem_tra_nhan_anh.py) và chạy. Thiếu bộ nào trong Input thì bộ đó tự bỏ qua.
#   Internet On chỉ cần cho phần tuỳ chọn chạy best.pt trên ảnh train (để cài ultralytics).
#
# Kết quả ở /kaggle/working/fa26_audit/ và các file zip /kaggle/working/fa26_audit_*.zip:
#   bao_cao_nhan.txt         toàn bộ số liệu kiểm tra nhãn (cũng in ra màn hình)
#   1_nomad_test/            ảnh test NOMAD: trường hợp bỏ sót, báo động giả điểm cao, người tí hon/che khuất, ảnh đúng để so
#   2_nomad_train/           ảnh train NOMAD: nghi thiếu nhãn, nhãn nhảy vị trí, mẫu ngẫu nhiên theo địa điểm/độ cao
#   3_fp/                    ảnh test + train ForestPersons
#   4_run_plots/             ảnh train_batch / val_batch / labels.jpg của Ultralytics (kiểm nhãn đúng chỗ trong lúc train)
#   index.csv                mỗi ảnh xuất ra là trường hợp gì (để đối chiếu khi gửi lại)
# Gửi lại cho Claude: bao_cao_nhan.txt + các file zip (zip nào cũng được, nhưng ưu tiên file *_1_nomad_test.zip).
import csv, glob, hashlib, json, math, os, random, re, shutil, sys, tarfile, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------------------------------------------------ cấu hình
DATASETS = os.environ.get("FA26_AUDIT_DATASETS", "fp,nomad")   # "fp", "nomad" hoặc "fp,nomad": bộ cần kiểm ở lần chạy này
OUT = Path(os.environ.get("FA26_AUDIT_OUT", "/kaggle/working/fa26_audit" if Path("/kaggle").exists() else "fa26_audit"))
ROOTS = ["/kaggle/input", "/kaggle/working"]   # nơi dò *_preds.json, *_metrics.json, best.pt, ảnh của run
MODEL_FILTER = os.environ.get("FA26_AUDIT_MODEL", "")   # vd "yolo26m-p2": chỉ lấy file dự đoán của model này ("" = tự chọn)
SEED = 0
N_PANELS = {"nomad": 40, "fp": 24}             # số ảnh chi tiết (ảnh cả khung + phóng to) trên test
N_TRAIN_PANELS = {"nomad": 20, "fp": 8}        # số ảnh chi tiết trên train
N_FILE_CHECK = 200                             # số ảnh mỗi bộ/split mở ra để so kích thước file với nhãn, ảnh đen/trắng
RUN_MODEL_ON_TRAIN = os.environ.get("FA26_AUDIT_TRAIN_PRED", "auto")   # "auto" (khi có best.pt trong Input), "1", "0"
# số ảnh train cho model chạy thử (tìm người thiếu nhãn trong tập train) và cỡ suy luận; CPU chậm nên ít ảnh, ảnh nhỏ hơn
N_TRAIN_PRED = {"gpu": {"nomad": 400, "fp": 200}, "cpu": {"nomad": 60, "fp": 30}}
TRAIN_PRED_IMGSZ = {"gpu": {"nomad": 2688, "fp": 1920}, "cpu": {"nomad": 1920, "fp": 1280}}
try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except Exception:
    HAS_GPU = False
DEV = "gpu" if HAS_GPU else "cpu"
TILE = 380                                     # cỡ một ô phóng to (px)
ZOOM_MULT = {"nomad": 5.0, "fp": 2.5}          # cửa sổ phóng to = hệ số này x cạnh lớn của box (tối thiểu 96 px ảnh stage)
PANEL_W = 1600

os.environ.setdefault("FA26_JOINT_ACCEPT", "1")      # chỉ đọc nhãn, không train: không dừng vì cổng quy ước box
os.environ.setdefault("FA26_ALLOW_JOINT_STALE", "1")  # nhãn bộ gộp lệch JOINT.json thì báo trong báo cáo, không dừng

# ------------------------------------------------------------------------------------------------------------ nạp fa26_common
_hits = sorted(glob.glob("/kaggle/input/**/fa26_common.py", recursive=True))
_code_dir = os.environ.get("FA26_CODE_DIR") or (os.path.dirname(_hits[0]) if _hits else "")
if _code_dir and _code_dir not in sys.path:
    sys.path.insert(0, _code_dir)
import fa26_common as C  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path(os.environ.get("FA26_AUDIT_CACHE", "/tmp/fa26_audit_img"))
CACHE.mkdir(parents=True, exist_ok=True)
_REPORT = []


_T0 = time.time()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)   # flush: log hiện ngay trong tab Logs của Kaggle, kể cả khi chạy Save & Run All
    _REPORT.append(s)


def head(t):
    say("")
    say("=" * 110)
    say(f"{t}   [phút {(time.time() - _T0) / 60:.1f}]")
    say("=" * 110)


def pct(a, b):
    return f"{100 * a / max(1, b):.1f} %"


def q(v, ps=(1, 5, 25, 50, 75, 95, 99)):
    if not len(v):
        return "-"
    return " ".join(f"p{p}={np.percentile(v, p):.1f}" for p in ps)


# ------------------------------------------------------------------------------------------------------------ hình học
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u > 0 else 0.0


def inter(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def ioa(a, b):
    """phần của a nằm trong b"""
    return inter(a, b) / max(1e-9, a[2] * a[3])


def center_dist_h(a, b):
    """khoảng cách tâm a-b, tính theo chiều cao của b"""
    dx = (a[0] + a[2] / 2) - (b[0] + b[2] / 2)
    dy = (a[1] + a[3] / 2) - (b[1] + b[3] / 2)
    return math.hypot(dx, dy) / max(1.0, b[3])


def hk(v):
    """Giá trị dùng làm khoá đếm: danh sách/dict (một số trường nhãn là list) đổi thành tuple/chuỗi."""
    if isinstance(v, list):
        return tuple(hk(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True, ensure_ascii=False)
    return v


def frame_no(fn):
    m = re.search(r"_f(\d+)", fn)
    return int(m.group(1)) if m else None


# ------------------------------------------------------------------------------------------------------------ nạp dữ liệu
def load_sets():
    sets = {}
    want = [d.strip() for d in DATASETS.split(",") if d.strip()]
    for ds in ("fp", "nomad"):
        if ds not in want:
            continue
        try:
            st = C.Staged(ds, splits=())
            st.labels()
            sets[ds] = st
        except Exception as e:
            say(f"KHÔNG NẠP ĐƯỢC {ds} (thiếu dataset trong Input?): {type(e).__name__}: {e} -> bỏ qua bộ này")
    return sets


class Images:
    """Lấy file ảnh của một mục ảnh mà không giải nén cả bộ: thư mục giải nén sẵn của Kaggle, hoặc đọc đúng một file trong tar."""

    def __init__(self, st):
        self.st = st
        self._tars = {}
        self.sahi = set()
        try:
            self.sahi = st.sahi_ids()
        except Exception:
            pass

    def _tar(self, p):
        if p not in self._tars:
            self._tars[p] = tarfile.open(p)
        return self._tars[p]

    def _from_tar(self, tpath, member, dst):
        try:
            tf = self._tar(tpath)
            f = tf.extractfile(member)
            if f is None:
                return None
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(f.read())
            return dst
        except KeyError:
            return None

    def staged(self, im):
        st, fn = self.st, im["file_name"]
        p = st.img_dir / fn
        if p.is_file():
            return p
        dst = CACHE / st.dataset / "staged" / fn
        if dst.is_file():
            return dst
        sq = C.safe_name(im["seq"]) if im.get("seq") is not None else None
        for r in st.roots:
            d = r / "images_tar"
            for c in (d / fn, d / f"{sq}.tar" / fn, d / str(sq) / fn):
                if c.is_file():
                    return c
            t = d / f"{sq}.tar"
            if t.is_file():
                got = self._from_tar(t, fn, dst)
                if got:
                    return got
        return None

    def orig(self, im):
        st, fn = self.st, im["file_name"]
        if im["id"] not in self.sahi:
            return None
        p = st.dir / "images_orig" / fn
        if p.is_file():
            return p
        dst = CACHE / st.dataset / "orig" / fn
        if dst.is_file():
            return dst
        for r in st.roots:
            for c in (r / "images_orig" / fn, r / fn):
                if c.is_file():
                    return c
            t = r / "images_orig.tar"
            if t.is_file():
                got = self._from_tar(t, fn, dst)
                if got:
                    return got
        return None


# ------------------------------------------------------------------------------------------------------------ 1. kiểm tra nhãn
def size_px(a, im, coords):
    """sqrt(diện tích) theo px ảnh đã stage (như bảng 'cỡ người' của metrics)."""
    k = 1.0 if coords == "staged" else im["width"] / max(1, im.get("orig_width") or im["width"])
    if coords == "eval":  # test_eval: width = orig_width; hệ số về ảnh stage theo IMG_SIDE
        k = min(1.0, C.IMG_SIDE / max(im["width"], im["height"]))
    return math.sqrt(max(0.0, a["bbox"][2] * a["bbox"][3])) * k


def audit_split(name, d, coords="staged", is_nomad=False):
    ims = {im["id"]: im for im in d["images"]}
    by_img = defaultdict(list)
    for a in d["annotations"]:
        by_img[a["image_id"]].append(a)
    n_img, n_ann = len(ims), len(d["annotations"])
    real = [a for a in d["annotations"] if not a.get("iscrowd")]
    ign = [a for a in d["annotations"] if a.get("iscrowd")]
    say(f"\n--- {name}: {n_img} ảnh, {n_ann} box ({len(real)} người, {len(ign)} vùng bỏ qua iscrowd)")
    cnt = Counter(len([a for a in by_img.get(i, []) if not a.get("iscrowd")]) for i in ims)
    say(f"  số người mỗi ảnh: {dict(sorted(cnt.items()))}  | ảnh không có người: {cnt.get(0, 0)} ({pct(cnt.get(0, 0), n_img)})")
    say(f"  ảnh có vùng bỏ qua: {len({a['image_id'] for a in ign})}")
    bad_geo, oob, tiny = [], [], Counter()
    sizes, ar, short = [], [], []
    for a in real:
        im = ims.get(a["image_id"])
        if im is None:
            bad_geo.append(("box_không_có_ảnh", a["id"]))
            continue
        x, y, w, h = a["bbox"]
        W, H = im["width"], im["height"]
        if w <= 0 or h <= 0:
            bad_geo.append(("w/h<=0", im["file_name"]))
            continue
        if x < -1 or y < -1 or x + w > W + 1 or y + h > H + 1:
            oob.append(im["file_name"])
        s = size_px(a, im, coords)
        sizes.append(s)
        k = s / max(1e-9, math.sqrt(w * h))
        short.append(min(w, h) * k)
        ar.append(h / w)
        for t in (2, 4, 8, 16):
            if min(w, h) * k < t:
                tiny[f"cạnh ngắn<{t}px"] += 1
    say(f"  box hỏng: {len(bad_geo)} {bad_geo[:3]} | box vượt khung >1px: {len(oob)} {oob[:3]}")
    say(f"  cỡ người sqrt(diện tích), px ảnh stage: {q(sizes)}")
    say(f"  cạnh ngắn px ảnh stage: {q(short)} | {dict(tiny)}")
    say(f"  tỉ lệ cao/rộng: {q(ar)} | >4: {sum(r > 4 for r in ar)}  <0,33 (nằm ngang): {sum(r < 0.33 for r in ar)}")
    sb = Counter()
    for s in sizes:
        sb["<8" if s < 8 else "8-16" if s < 16 else "16-32" if s < 32 else ">=32"] += 1
    say(f"  theo nhóm cỡ của metrics: {dict(sb)}")
    # trùng / lồng nhau trong cùng ảnh
    dup, nest = [], []
    for i, aa in by_img.items():
        aa = [a for a in aa if not a.get("iscrowd")]
        for x in range(len(aa)):
            for y in range(x + 1, len(aa)):
                v = iou(aa[x]["bbox"], aa[y]["bbox"])
                if v >= 0.7:
                    dup.append((ims[i]["file_name"], round(v, 2)))
                elif max(ioa(aa[x]["bbox"], aa[y]["bbox"]), ioa(aa[y]["bbox"], aa[x]["bbox"])) >= 0.9:
                    nest.append(ims[i]["file_name"])
    say(f"  cặp box gần trùng (IoU>=0,7): {len(dup)} {dup[:3]} | box nằm trong box khác (IoA>=0,9): {len(nest)} {nest[:3]}")
    vis = Counter(hk(a.get("vis")) for a in real)
    say(f"  che khuất (vis 4 mức): {dict(sorted(vis.items(), key=lambda t: str(t[0])))}")
    if is_nomad:
        vr = Counter(hk(a.get("vis_raw")) for a in real)
        say(f"  che khuất 10 mức gốc NOMAD (vis_raw): {dict(sorted(vr.items(), key=lambda t: str(t[0])))}")
    else:
        say(f"  tư thế: {dict(Counter(hk(a.get('pose')) for a in real))}")
    fixes = Counter(f for a in d["annotations"] for f in ([a["fix"]] if isinstance(a.get("fix"), str) else a.get("fix") or []))
    if fixes:
        say(f"  box đã bị quy tắc sửa: {dict(fixes)}")
    dims = Counter((im["width"], im["height"], im.get("orig_width"), im.get("orig_height")) for im in ims.values())
    say(f"  kích thước ảnh (w, h, w gốc, h gốc): {dict(dims.most_common(4))}")
    return {"sizes": sizes, "n_img": n_img, "n_box": len(real)}


def audit_nomad(st):
    lab = st.labels()
    head("NOMAD: theo actor (split, địa điểm, số khung, người mỗi khung, cỡ người theo độ cao, che khuất)")
    rows = []
    for s in ("train", "val", "test"):
        d = lab[s]
        by_img = defaultdict(list)
        for a in d["annotations"]:
            by_img[a["image_id"]].append(a)
        per = defaultdict(lambda: {"img": 0, "box": 0, "multi": 0, "ign": 0, "size": defaultdict(list), "vis": [], "loc": None,
                                   "act": Counter(), "zero": 0})
        for im in d["images"]:
            p = per[im.get("actor")]
            p["img"] += 1
            p["loc"] = im.get("location")
            aa = by_img.get(im["id"], [])
            real = [a for a in aa if not a.get("iscrowd")]
            p["box"] += len(real)
            p["multi"] += len(real) > 1
            p["zero"] += len(real) == 0
            p["ign"] += sum(1 for a in aa if a.get("iscrowd"))
            p["act"][im.get("activity")] += 1
            for a in real:
                p["size"][im.get("distance_m")].append(size_px(a, im, "staged"))
                if a.get("vis_raw") is not None:
                    p["vis"].append(int(a["vis_raw"]))
        for actor in sorted(per, key=lambda x: (x is None, x)):
            p = per[actor]
            sz = " ".join(f"{dd}m:{np.median(v):.0f}" for dd, v in sorted(p["size"].items(), key=lambda t: (t[0] is None, t[0])))
            rows.append((s, actor, p["loc"], p["img"], p["box"], p["multi"], p["zero"], p["ign"],
                         round(float(np.median(p["vis"])), 0) if p["vis"] else None, sz))
    say("split actor địa_điểm khung box khung>1người khung0người vùng_bỏ_qua vis_raw_trung_vị | cỡ người trung vị (px stage) theo độ cao")
    for r in rows:
        say("  " + " ".join(str(x) for x in r[:-1]) + " | " + r[-1])

    head("NOMAD: so phân bố train / val / test (lệch phân bố giải thích được val tốt hơn test)")
    for s in ("train", "val", "test"):
        d = lab[s]
        ims = {im["id"]: im for im in d["images"]}
        real = [a for a in d["annotations"] if not a.get("iscrowd")]
        loc = Counter(hk(ims[a["image_id"]].get("location")) for a in real)
        dist = Counter(ims[a["image_id"]].get("distance_m") for a in real)
        vr = Counter(int(a["vis_raw"]) for a in real if a.get("vis_raw") is not None)
        act = Counter(hk(ims[a["image_id"]].get("activity")) for a in real)
        sz = [size_px(a, ims[a["image_id"]], "staged") for a in real]
        n = len(real)
        say(f"  {s}: {n} người, {len({im.get('actor') for im in d['images']})} actor")
        say(f"     địa điểm: " + ", ".join(f"{k} {pct(v, n)}" for k, v in loc.most_common()))
        say(f"     độ cao: " + ", ".join(f"{k}m {pct(v, n)}" for k, v in sorted(dist.items(), key=lambda t: str(t[0]))))
        say(f"     vis_raw<=30: {pct(sum(v for k, v in vr.items() if k <= 30), n)}, 40-60: "
            f"{pct(sum(v for k, v in vr.items() if 40 <= k <= 60), n)}, >=70: {pct(sum(v for k, v in vr.items() if k >= 70), n)}")
        say(f"     hoạt động: " + ", ".join(f"{k} {pct(v, n)}" for k, v in act.most_common()))
        say(f"     cỡ người <8px: {pct(sum(x < 8 for x in sz), n)}, 8-16: {pct(sum(8 <= x < 16 for x in sz), n)}, "
            f"trung vị {np.median(sz) if sz else 0:.1f}")

    head("NOMAD: nhãn nhảy vị trí/cỡ giữa hai khung liền nhau (nghi gán nhầm người, nhầm khung, lệch box)")
    jumps = []
    for s in ("train", "val", "test"):
        d = lab[s]
        by_img = defaultdict(list)
        for a in d["annotations"]:
            if not a.get("iscrowd"):
                by_img[a["image_id"]].append(a)
        seqs = defaultdict(list)
        for im in d["images"]:
            aa = by_img.get(im["id"], [])
            if len(aa) == 1 and frame_no(im["file_name"]) is not None:
                seqs[(im.get("actor"), im.get("distance_m"))].append((frame_no(im["file_name"]), im, aa[0]))
        for key, v in seqs.items():
            v.sort(key=lambda t: t[0])
            for (f0, im0, a0), (f1, im1, a1) in zip(v, v[1:]):
                gap = f1 - f0
                if gap <= 0 or gap > 30:  # khung xa nhau (khác đoạn quay) thì không so
                    continue
                b0, b1 = a0["bbox"], a1["bbox"]
                hmax = max(b0[3], b1[3], 8.0)   # px ảnh stage; tối thiểu 8 px để người tí hon rung nhẹ không bị tính
                dc = math.hypot((b0[0] + b0[2] / 2) - (b1[0] + b1[2] / 2), (b0[1] + b0[3] / 2) - (b1[1] + b1[3] / 2)) / hmax
                rs = max(b0[2] * b0[3], b1[2] * b1[3]) / max(1e-6, min(b0[2] * b0[3], b1[2] * b1[3]))
                if dc > 3 * max(1, gap / 6) or rs > 6:
                    jumps.append({"split": s, "actor": key[0], "dist": key[1], "f0": f0, "f1": f1, "gap": gap,
                                  "jump_h": round(dc, 2), "area_ratio": round(rs, 1), "im0": im0, "im1": im1,
                                  "a0": a0, "a1": a1, "score": dc + math.log(rs)})
    say(f"  số cặp khung nghi vấn: {len(jumps)} (tâm box dời > 3 lần chiều cao (tối thiểu 8 px) mỗi 6 khung, hoặc diện tích đổi > 6 lần)")
    vr = Counter(int(j["a1"].get("vis_raw") or 0) for j in jumps)
    say(f"  theo vis_raw của khung sau: {dict(sorted(vr.items()))}")
    by = Counter((j["split"], j["actor"], j["dist"]) for j in jumps)
    say("  nhiều nhất (split, actor, độ cao): " + str(by.most_common(15)))
    for j in sorted(jumps, key=lambda j: -j["score"])[:15]:
        say(f"    {j['split']} {j['im0']['file_name']} -> f{j['f1']:04d}: dời {j['jump_h']} H, diện tích x{j['area_ratio']}")

    head("NOMAD: chất lượng nhãn và quy ước box (fa26_common.label_quality)")
    try:
        qq = C.label_quality(st)
        C.print_label_quality(qq, "nomad")
        _REPORT.append(json.dumps(qq, ensure_ascii=False, default=str))
    except Exception as e:
        say(f"  label_quality lỗi: {e}")
    say(f"  quy tắc sửa nhãn đã áp dụng: { {s: dict(c) for s, c in st.fix_counts.items()} }")
    if getattr(st, "unused_fixes", None):
        say(f"  sửa tay không khớp ảnh/box nào: {st.unused_fixes[:10]}")
    return jumps


def audit_fp(st):
    lab = st.labels()
    head("ForestPersons: theo video (chỉ in video có điều bất thường) và phân bố split")
    for s in ("train", "val", "test"):
        d = lab[s]
        by_img = defaultdict(list)
        for a in d["annotations"]:
            by_img[a["image_id"]].append(a)
        per = defaultdict(lambda: Counter())
        for im in d["images"]:
            aa = [a for a in by_img.get(im["id"], []) if not a.get("iscrowd")]
            p = per[im.get("seq")]
            p["img"] += 1
            p["box"] += len(aa)
            p["zero"] += len(aa) == 0
            p["ign"] += sum(1 for a in by_img.get(im["id"], []) if a.get("iscrowd"))
            p["vis20"] += sum(1 for a in aa if a.get("vis") == 20)
        odd = [(k, dict(v)) for k, v in per.items() if v["zero"] or v["ign"]]
        say(f"  {s}: {len(per)} video; video có ảnh 0 người hoặc vùng bỏ qua: {len(odd)}")
        for k, v in sorted(odd, key=lambda t: -(t[1].get('zero', 0) + t[1].get('ign', 0)))[:10]:
            say(f"     {k}: {v}")
        ims = {im["id"]: im for im in d["images"]}
        real = [a for a in d["annotations"] if not a.get("iscrowd")]
        place = Counter(hk(ims[a["image_id"]].get("location")) for a in real)
        say(f"     nơi chụp: {dict(place.most_common(8))}")
    head("ForestPersons: chất lượng nhãn và quy ước box (fa26_common.label_quality)")
    try:
        qq = C.label_quality(st)
        C.print_label_quality(qq, "fp")
    except Exception as e:
        say(f"  label_quality lỗi: {e}")
    say(f"  quy tắc sửa nhãn đã áp dụng: { {s: dict(c) for s, c in st.fix_counts.items()} }")


def audit_joint(sets):
    head("JOINT (bộ gộp): kiểm tra khớp với hai bộ nguồn")
    if not all(k in sets for k in ("fp", "nomad")):
        say("  thiếu fp hoặc nomad: bỏ qua")
        return
    try:
        lab = C.joint_labels(sets)
    except Exception as e:
        say(f"  joint_labels lỗi: {e}")
        return
    for s in ("train", "val"):
        n = Counter(im["source"] for im in lab[s]["images"])
        ims = {im["id"]: im for im in lab[s]["images"]}
        boxes = Counter(ims[a["image_id"]]["source"] for a in lab[s]["annotations"] if not a.get("iscrowd"))
        src_n = {k: len(sets[k].coco(s)["images"]) for k in ("fp", "nomad")}
        src_b = {k: sum(1 for a in sets[k].coco(s)["annotations"] if not a.get("iscrowd")) for k in ("fp", "nomad")}
        ok = dict(n) == src_n and dict(boxes) == src_b
        say(f"  {s}: ảnh {dict(n)} (nguồn {src_n}), người {dict(boxes)} (nguồn {src_b}) -> {'KHỚP' if ok else 'LỆCH'}")
        tot = sum(n.values())
        say(f"     FP chiếm {pct(n['fp'], tot)} số ảnh, {pct(boxes['fp'], sum(boxes.values()))} số người")
        tr = sets["nomad"].trainable(s)
        say(f"     NOMAD dùng để học (bỏ ảnh có vùng bỏ qua): {len(tr['images'])}/{src_n['nomad']} ảnh")
    try:
        root = C.find_joint()
        meta = C.load_json(root / "JOINT.json")
        got = {s: C.gt_md5(lab[s]) for s in ("train", "val")}
        want = meta.get("label_md5") or {}
        say(f"  JOINT.json: {root}; md5 nhãn {'KHỚP' if got == want else 'LỆCH (bộ gộp tạo từ nhãn cũ hơn)'} "
            f"(tính lại {[v[:8] for v in got.values()]}, JOINT.json {[v[:8] for v in want.values()]})")
        g = meta.get("box_gate") or {}
        say(f"  cổng quy ước box lúc tạo bộ gộp: {g.get('status')} | FP {g.get('fp_ratio')} | NOMAD theo độ cao "
            f"{g.get('nomad_ratio_by_distance')}")
        say("  (status khác 'visible' nghĩa là NOMAD có thể vẽ box cả người kể cả phần bị che, khác FP chỉ vẽ phần nhìn thấy)")
    except Exception as e:
        say(f"  không đọc được JOINT.json ({type(e).__name__}: {e}); chỉ kiểm tra bằng nhãn tính lại")


class _Lab:
    """Bọc một bộ nhãn dạng dict {split: coco} để dùng các hàm md5 / joint_labels của fa26_common (chỉ cần coco())."""

    def __init__(self, lab):
        self.lab = lab

    def coco(self, s):
        return self.lab[s]


def _ann_key(a):
    return (tuple(round(float(v), 2) for v in a["bbox"]), int(a.get("iscrowd") or 0), str(a.get("vis")), str(a.get("vis_alt")),
            str(a.get("vis_raw")), str(a.get("pose")))


def _diff_split(name, a, b):
    """So một split của nhãn dựng sẵn (a) với nhãn tính lại (b): ảnh thiếu/thừa, box thiếu/thừa/đổi. Trả về True nếu giống."""
    if C.gt_md5(a) == C.gt_md5(b) and len(a["images"]) == len(b["images"]):
        say(f"        {name}: KHỚP ({len(a['images'])} ảnh, {len(a['annotations'])} box, md5 {C.gt_md5(a)[:8]})")
        return True
    ia, ib = {im["id"]: im for im in a["images"]}, {im["id"]: im for im in b["images"]}
    aa, ab = {x["id"]: x for x in a["annotations"]}, {x["id"]: x for x in b["annotations"]}
    only_a, only_b = sorted(aa.keys() - ab.keys()), sorted(ab.keys() - aa.keys())
    changed = [k for k in aa.keys() & ab.keys() if _ann_key(aa[k]) != _ann_key(ab[k]) or aa[k]["image_id"] != ab[k]["image_id"]]
    say(f"        {name}: LỆCH | ảnh dựng sẵn {len(ia)} / tính lại {len(ib)} (chỉ dựng sẵn có {len(ia.keys() - ib.keys())}, chỉ tính lại "
        f"có {len(ib.keys() - ia.keys())}) | box chỉ dựng sẵn có {len(only_a)}, chỉ tính lại có {len(only_b)}, đổi {len(changed)}")
    fn = {**{k: v["file_name"] for k, v in ib.items()}, **{k: v["file_name"] for k, v in ia.items()}}
    for k in only_a[:4]:
        say(f"          chỉ dựng sẵn: box {k} {fn.get(aa[k]['image_id'])} {_ann_key(aa[k])}")
    for k in only_b[:4]:
        say(f"          chỉ tính lại: box {k} {fn.get(ab[k]['image_id'])} {_ann_key(ab[k])}")
    for k in changed[:6]:
        say(f"          đổi: box {k} {fn.get(ab[k]['image_id'])}: dựng sẵn {_ann_key(aa[k])} -> tính lại {_ann_key(ab[k])}")
    return False


def audit_prebuilt(sets):
    """Kiểm tra dataset fa26-labels-v4 (FA26AI71 prebuilt clean labels v4, output notebook 02c): các notebook train đọc nhãn
    từ đây khi khoá khớp, nên đây chính là nhãn model đã học. So từng split với nhãn tính lại từ nhãn gốc bằng code hiện tại,
    với SUMMARY.json, và với md5 nhãn ghi trong metrics.json của các run."""
    import gzip

    head("NHÃN DỰNG SẴN fa26-labels-v4 (FA26AI71 prebuilt clean labels v4): có đúng là nhãn đã học/chấm không")
    found, summ = defaultdict(list), []
    for p in walk_files(r"/fa26_labels_(fp|nomad)\.json(\.gz)?$"):
        found[re.search(r"fa26_labels_(fp|nomad)", p.name).group(1)].append(p)
        if (p.parent / "SUMMARY.json").is_file() and p.parent / "SUMMARY.json" not in summ:
            summ.append(p.parent / "SUMMARY.json")
    if not found:
        say("  không thấy fa26_labels_fp/nomad.json(.gz) trong Input -> chưa kiểm được bộ này. Thêm dataset fa26-labels-v4 vào Input "
            "(ở tài khoản có nó) rồi chạy lại.")
        return
    runs = [r for r in find_runs().values() if r["metrics"]]
    infos = {r["key"]: (r, json.load(open(r["metrics"])).get("info", {})) for r in runs}
    summary = {}
    for p in summ:
        try:
            sd = C.load_json(p)
            say(f"  SUMMARY.json {p}: tạo {sd.get('made')}, code md5 {str(sd.get('code_md5'))[:8]}, sửa tay md5 "
                f"{str(sd.get('label_fixes_md5'))[:8]}")
            summary.update({k: v for k, v in (sd.get("datasets") or {}).items()})
        except Exception as e:
            say(f"  SUMMARY.json {p} đọc lỗi: {type(e).__name__}: {e}")
    cur_code = hashlib.md5(open(C.__file__, "rb").read()).hexdigest()
    cur_fix = C.load_label_fixes()[1]
    say(f"  code hiện tại md5 {cur_code[:8]}, sửa tay hiện tại md5 {str(cur_fix)[:8]}")
    cache_objs = {}
    for ds in ("fp", "nomad"):
        if ds not in sets:
            continue
        st = sets[ds]
        say(f"\n  --- {ds}")
        if not found.get(ds):
            say(f"    không có fa26_labels_{ds}.json(.gz) trong Input")
            continue
        os.environ["FA26_NO_LABEL_CACHE"] = "1"
        try:
            t1 = time.time()
            fresh = C.Staged(ds, splits=())
            flab = fresh.labels()
            say(f"    tính lại nhãn sạch {ds} từ nhãn gốc (không dùng bản dựng sẵn) trong {time.time() - t1:.0f} giây")
        except Exception as e:
            say(f"    tính lại lỗi: {type(e).__name__}: {e}")
            flab = None
        finally:
            os.environ.pop("FA26_NO_LABEL_CACHE", None)
        key_now = getattr(st, "_label_key", None)
        for p in sorted(found[ds]):
            try:
                with (gzip.open if p.name.endswith(".gz") else open)(p, "rt", encoding="utf-8") as f:
                    d = json.load(f)
            except Exception as e:
                say(f"    {p}: ĐỌC LỖI ({type(e).__name__}: {e}) -> file hỏng, notebook train sẽ bỏ qua và tự tính lại")
                continue
            lab = d.get("lab") or {}
            say(f"    {p}: tạo {d.get('made')}, phiên bản {d.get('version')}, phần {d.get('parts')}, sửa tay md5 "
                f"{str(d.get('fixes_md5'))[:8]}, {round(p.stat().st_size / 2**20, 1)} MB")
            say(f"      khoá {'KHỚP dữ liệu + sửa tay + code hiện tại (notebook train dùng bản này)' if d.get('key') == key_now else 'KHÔNG khớp (notebook train với Input như lần này sẽ bỏ qua bản này và tự tính lại)'}")
            if d.get("fixes_md5") != cur_fix:
                say(f"      sửa tay lúc dựng {str(d.get('fixes_md5'))[:8]} khác hiện tại {str(cur_fix)[:8]}")
            if d.get("unused_fixes"):
                say(f"      {len(d['unused_fixes'])} mục sửa tay không khớp ảnh/box nào: {d['unused_fixes'][:3]}")
            miss = [s for s in ("train", "val", "test", "test_eval") if s not in lab]
            if miss:
                say(f"      THIẾU split {miss}")
                continue
            for s in ("train", "val", "test"):
                n_ign = sum(1 for a in lab[s]["annotations"] if a.get("iscrowd"))
                say(f"      {s:<9} {len(lab[s]['images']):>7} ảnh {len(lab[s]['annotations']) - n_ign:>7} người {n_ign:>5} vùng bỏ qua")
            ok = True
            if flab is not None:
                say("      so với nhãn tính lại:")
                for s in ("train", "val", "test", "test_eval"):
                    ok &= _diff_split(s, lab[s], flab[s])
                fa, fb = d.get("fix_counts") or {}, {s: dict(c) for s, c in (fresh.fix_counts or {}).items()}
                if fa != fb:
                    say(f"      số lần áp từng quy tắc sửa nhãn khác nhau: dựng sẵn {fa} | tính lại {fb}")
            L = _Lab(lab)
            tv, te = C.train_labels_md5(L), C.gt_md5(lab["test_eval"])
            say(f"      md5 nhãn train/val {tv[:8]}, md5 nhãn test_eval {te[:8]}")
            sm = summary.get(ds) or {}
            if sm:
                bad = [s for s in ("train", "val", "test") if (sm.get(s) or {}).get("images") != len(lab[s]["images"])]
                say(f"      SUMMARY.json: md5 train/val {str(sm.get('train_val_md5'))[:8]} "
                    f"{'khớp' if sm.get('train_val_md5') == tv else 'LỆCH'}, test_eval {str(sm.get('test_eval_md5'))[:8]} "
                    f"{'khớp' if sm.get('test_eval_md5') == te else 'LỆCH'}" + (f"; số ảnh lệch ở {bad}" if bad else ""))
            for k, (r, info) in sorted(infos.items()):
                if r["ds"] != ds:
                    continue
                g = info.get("gt_md5")
                line = f"      run {k}: chấm trên nhãn test md5 {str(g)[:8]} ({'khớp' if g == te else 'LỆCH'})"
                if r["phase"] == "result":
                    tl = info.get("train_label_md5")
                    line += f", học trên nhãn train/val md5 {str(tl)[:8]} ({'khớp' if tl == tv else 'LỆCH'})"
                say(line)
            if ok and flab is not None:
                say("      => nhãn dựng sẵn GIỐNG HỆT nhãn tính lại từ nhãn gốc: phần kiểm tra nhãn bên dưới áp dụng cho đúng bộ này")
            cache_objs.setdefault(ds, L)
    if len(cache_objs) == 2:
        try:
            jm = C.joint_train_md5(cache_objs)
            for k, (r, info) in sorted(infos.items()):
                if r["phase"] == "joint" and info.get("train_label_md5"):
                    tl = info["train_label_md5"]
                    say(f"  run {k}: học trên nhãn gộp md5 {tl[:8]}; gộp từ nhãn dựng sẵn {jm[:8]} ({'khớp' if tl == jm else 'LỆCH'})")
        except Exception as e:
            say(f"  không tính được md5 nhãn gộp từ nhãn dựng sẵn: {type(e).__name__}: {e}")


def check_files(name, st, src, d, n, rng):
    """Mở thử ảnh: kích thước file có khớp nhãn không, EXIF xoay, ảnh gần như một màu (khung đen/che ống kính)."""
    ims = list(d["images"])
    rng.shuffle(ims)
    ims = ims[:n]
    miss, mism, rot, flat, ok = [], [], [], [], 0
    for im in ims:
        p = src.staged(im)
        if p is None:
            miss.append(im["file_name"])
            continue
        try:
            with Image.open(p) as I:
                exif = I.getexif().get(274, 1) if hasattr(I, "getexif") else 1
                if (I.width, I.height) != (im["width"], im["height"]):
                    mism.append((im["file_name"], (I.width, I.height), (im["width"], im["height"])))
                if exif not in (None, 1):
                    rot.append((im["file_name"], exif))
                g = np.asarray(I.convert("L").resize((96, 54)))
                if g.std() < 4:
                    flat.append((im["file_name"], round(float(g.mean()), 1)))
                ok += 1
        except Exception as e:
            miss.append(f"{im['file_name']} ({e})")
    say(f"  {name}: mở {ok}/{len(ims)} ảnh | không tìm thấy {len(miss)} {miss[:2]} | lệch kích thước {len(mism)} {mism[:2]} | "
        f"EXIF xoay {len(rot)} {rot[:2]} | gần như một màu {len(flat)} {flat[:3]}")


# ------------------------------------------------------------------------------------------------------------ 2. dự đoán
SKIP_DIRS = {"images", "images_tar", "images_orig", "labels", "wandb", ".cache", "__pycache__", "label_review", "crops", "tiles",
             ".git", "fa26_audit"}


def walk_files(pattern):
    """Dò file theo regex tên trong ROOTS, bỏ qua thư mục ảnh của dataset (Kaggle giải nén sẵn hàng chục nghìn ảnh)."""
    rx = re.compile(pattern)
    for root in ROOTS:
        if not Path(root).exists():
            continue
        for d, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.endswith(".tar") and not x.startswith("actor")]
            if len(files) > 3000:
                continue
            for f in files:
                p = Path(d) / f
                if rx.search(p.as_posix()):
                    yield p


def find_runs():
    pat = re.compile(r"(?:^|[^a-z])(fp|nomad)_(.+?)_(result|joint|baseline)(-[^_]*)?_preds\.json$")
    found = {}
    for p in walk_files(r"_preds\.json$"):
        m = pat.search(p.name)
        if not m or (MODEL_FILTER and m.group(2) != MODEL_FILTER):
            continue
        key = p.name[m.start(1): -len("_preds.json")]
        mp = p.with_name(p.name[: -len("_preds.json")] + "_metrics.json")
        if key not in found or (mp.exists() and not found[key]["metrics"]):
            found[key] = {"key": key, "ds": m.group(1), "model": m.group(2), "phase": m.group(3), "preds": p,
                          "metrics": mp if mp.exists() else None}
    return found


def load_run(r):
    met = json.load(open(r["metrics"])) if r["metrics"] else {}
    info = met.get("info", {})
    thr = (info.get("operating_point") or {}).get("thr_op") or (met.get("recall", {}).get("iou50", {}).get("at_thr") or {}).get("thr")
    by = defaultdict(list)
    for d in json.load(open(r["preds"])):
        by[d["image_id"]].append(d)
    for v in by.values():
        v.sort(key=lambda d: -d["score"])
    return {**r, "thr": float(thr) if thr else 0.25, "dets": by, "gt_md5": info.get("gt_md5"), "overall": met.get("overall"),
            "at_thr": (met.get("recall", {}).get("iou50", {}) or {}).get("at_thr")}


def match(gt, run):
    """Ghép kiểu COCO ở IoU 0,5 tại ngưỡng vận hành; phân loại mỗi box GT bị sót và mỗi báo động giả."""
    thr = run["thr"]
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    rec = {}
    for im in gt["images"]:
        aa = by_img.get(im["id"], [])
        gts = [a for a in aa if not a.get("iscrowd")]
        igns = [a for a in aa if a.get("iscrowd")]
        dets = run["dets"].get(im["id"], [])
        hi = [d for d in dets if d["score"] >= thr]
        used = [False] * len(gts)
        det_rows = []
        for d in hi:
            best, bv = -1, 0.5
            for gi, g in enumerate(gts):
                if not used[gi]:
                    v = iou(d["bbox"], g["bbox"])
                    if v >= bv:
                        best, bv = gi, v
            if best >= 0:
                used[best] = True
                det_rows.append({"d": d, "st": "TP", "gi": best, "iou": bv})
                continue
            if any(inter(d["bbox"], ig["bbox"]) / max(1e-9, d["bbox"][2] * d["bbox"][3]) >= 0.5 for ig in igns):
                det_rows.append({"d": d, "st": "IGN"})
                continue
            row = {"d": d, "st": "FP", "rel": "no_gt", "iou": 0.0, "dist_h": None}
            if gts:
                g = max(gts, key=lambda g: iou(d["bbox"], g["bbox"]))
                v = iou(d["bbox"], g["bbox"])
                if v == 0:
                    g = min(gts, key=lambda g: center_dist_h(d["bbox"], g["bbox"]))
                a_g, a_d = ioa(g["bbox"], d["bbox"]), ioa(d["bbox"], g["bbox"])
                rel = ("bao_gt" if a_g >= 0.7 else "trong_gt" if a_d >= 0.7 else "lech" if v > 0 else "xa")
                row.update(rel=rel, iou=v, dist_h=center_dist_h(d["bbox"], g["bbox"]), ratio=(d["bbox"][3] / max(1, g["bbox"][3])),
                           gt=g)
            det_rows.append(row)
        gt_rows = []
        for gi, g in enumerate(gts):
            any_best = max(dets, key=lambda d: iou(d["bbox"], g["bbox"]), default=None)
            bi = iou(any_best["bbox"], g["bbox"]) if any_best else 0.0
            hi_best = max(hi, key=lambda d: iou(d["bbox"], g["bbox"]), default=None)
            hb = iou(hi_best["bbox"], g["bbox"]) if hi_best else 0.0
            if used[gi]:
                kind = "TP"
            elif bi >= 0.5:
                kind = "sot_diem_thap"      # model có thấy, nhưng điểm dưới ngưỡng
            elif hb >= 0.1:
                kind = "sot_lech_box"       # có box trên ngưỡng chồng lên nhưng IoU < 0,5 (lệch quy ước box / vị trí)
            else:
                kind = "sot_khong_thay"
            gt_rows.append({"a": g, "kind": kind, "best_iou_any": bi, "best_score_any": any_best["score"] if any_best else 0.0,
                            "best_iou_hi": hb, "size": size_px(g, im, "eval")})
        rec[im["id"]] = {"im": im, "gts": gt_rows, "dets": det_rows, "igns": igns}
    return rec


def agree(other, im_id, box):
    """model còn lại cũng có box trên ngưỡng của nó ở cùng chỗ (IoU >= 0,5)"""
    if other is None:
        return None
    return any(iou(d["bbox"], box) >= 0.5 for d in other["dets"].get(im_id, []) if d["score"] >= other["thr"])


def summarize_match(ds, rec, run, other):
    head(f"{ds.upper()} test: phân loại lỗi của {run['key']} tại ngưỡng {run['thr']:.3f} (IoU 0,5)")
    gk = Counter(g["kind"] for r in rec.values() for g in r["gts"])
    n_gt = sum(gk.values())
    say(f"  GT {n_gt}: " + ", ".join(f"{k} {v} ({pct(v, n_gt)})" for k, v in gk.most_common()))
    if run.get("at_thr"):
        say(f"  đối chiếu metrics.json: recall {run['at_thr'].get('recall')} %, TP {run['at_thr'].get('n_tp')}, FP {run['at_thr'].get('n_fp')}"
            f" | script này: recall {100 * gk['TP'] / max(1, n_gt):.2f} %, FP "
            f"{sum(1 for r in rec.values() for d in r['dets'] if d['st'] == 'FP')}")
    fps = [d for r in rec.values() for d in r["dets"] if d["st"] == "FP"]
    rk = Counter(d["rel"] for d in fps)
    say(f"  báo động giả {len(fps)}: " + ", ".join(f"{k} {v} ({pct(v, len(fps))})" for k, v in rk.most_common()))
    say("    xa = không chạm GT nào (nghi người thật không có nhãn, hoặc vật giống người); bao_gt = box model to hơn và chứa GT;"
        " trong_gt = box model là một phần của GT; lech = chồng một phần")
    hs = [d for d in fps if d["d"]["score"] >= 0.5]
    say(f"  báo động giả điểm >= 0,5: {len(hs)}; trong đó xa: {sum(d['rel'] == 'xa' for d in hs)}")
    if other is not None:
        for rel in ("xa", "bao_gt", "trong_gt"):
            sub = [(rid, d) for rid, r in rec.items() for d in r["dets"] if d["st"] == "FP" and d["rel"] == rel and d["d"]["score"] >= 0.5]
            ag = sum(1 for rid, d in sub if agree(other, rid, d["d"]["bbox"]))
            say(f"    {rel} điểm >= 0,5: {len(sub)}, model {other['key']} cũng báo ở cùng chỗ: {ag} ({pct(ag, len(sub))})")
    # theo nhóm
    grp = "actor" if ds == "nomad" else "seq"
    tab = defaultdict(Counter)
    for r in rec.values():
        k = (r["im"].get(grp), r["im"].get("distance_m")) if ds == "nomad" else r["im"].get(grp)
        for g in r["gts"]:
            tab[k]["gt"] += 1
            tab[k][g["kind"]] += 1
        for d in r["dets"]:
            if d["st"] == "FP":
                tab[k]["fp"] += 1
                tab[k]["fp_" + d["rel"]] += 1
        tab[k]["img"] += 1
    say(f"  theo {'actor x độ cao' if ds == 'nomad' else 'video'} (20 nhóm recall thấp nhất, có >= 20 GT):")
    rows = [(k, v) for k, v in tab.items() if v["gt"] >= 20]
    rows.sort(key=lambda t: t[1]["TP"] / t[1]["gt"])
    for k, v in rows[:20]:
        say(f"    {k}: recall {pct(v['TP'], v['gt'])} | sót: điểm thấp {v['sot_diem_thap']}, lệch box {v['sot_lech_box']}, "
            f"không thấy {v['sot_khong_thay']} | FP/ảnh {v['fp'] / max(1, v['img']):.2f} (xa {v['fp_xa']}, bao_gt {v['fp_bao_gt']}, "
            f"trong_gt {v['fp_trong_gt']})")
    if ds == "nomad":
        say("  recall theo vis_raw x độ cao (dòng = vis_raw, cột = 10/30/50/70/90 m):")
        cell = defaultdict(Counter)
        for r in rec.values():
            for g in r["gts"]:
                c = cell[(g["a"].get("vis_raw"), r["im"].get("distance_m"))]
                c["n"] += 1
                c["tp"] += g["kind"] == "TP"
        for v in sorted({k[0] for k in cell}, key=lambda x: (x is None, x)):
            say(f"    {str(v):>4}: " + "  ".join(
                f"{cell[(v, dd)]['tp'] / max(1, cell[(v, dd)]['n']) * 100:5.1f}% ({cell[(v, dd)]['n']:>3})" for dd in (10, 30, 50, 70, 90)))
    return tab


# ------------------------------------------------------------------------------------------------------------ 3. vẽ ảnh
def font(sz):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, sz)
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


F_H, F_S, F_T = font(20), font(15), font(13)
COL = {"gt": (0, 230, 0), "ign": (255, 215, 0), "A": (255, 40, 40), "B": (40, 140, 255), "focus": (255, 0, 255)}


def rect(dr, b, col, w=2, pad=3):
    x0, y0, x1, y1 = b[0] - pad, b[1] - pad, b[0] + b[2] + pad, b[1] + b[3] + pad
    dr.rectangle([x0, y0, x1, y1], outline=col, width=w)


def open_rgb(p):
    with Image.open(p) as I:   # không xoay theo EXIF: nhãn và model dùng ảnh như được lưu
        return I.convert("RGB")


def crop_tile(img, k_img, center_box, boxes, side_min, mult=6.0, draw=True, tile=TILE):
    """img: ảnh nguồn; k_img: hệ số toạ độ eval -> ảnh nguồn; center_box (toạ độ eval); boxes [(bbox eval, màu, nhãn)]."""
    cb = [v * k_img for v in center_box]
    s = max(side_min, mult * max(cb[2], cb[3]))
    s = min(s, img.width, img.height)
    cx, cy = cb[0] + cb[2] / 2, cb[1] + cb[3] / 2
    x0 = int(round(min(max(0, cx - s / 2), img.width - s)))
    y0 = int(round(min(max(0, cy - s / 2), img.height - s)))
    s = int(round(s))
    t = img.crop((x0, y0, x0 + s, y0 + s)).resize((tile, tile), Image.LANCZOS)
    f = tile / s
    if draw:
        dr = ImageDraw.Draw(t)
        for b, col, lab in boxes:
            bb = [(b[0] * k_img - x0) * f, (b[1] * k_img - y0) * f, b[2] * k_img * f, b[3] * k_img * f]
            if bb[0] + bb[2] < 0 or bb[1] + bb[3] < 0 or bb[0] > tile or bb[1] > tile:
                continue
            rect(dr, bb, col, w=2, pad=3)
            if lab:  # nhãn model B ghi dưới box, A và GT ghi trên, để không đè nhau
                ty = bb[1] + bb[3] + 4 if col == COL["B"] else bb[1] - 17
                dr.text((max(0, bb[0]), min(tile - 14, max(0, ty))), lab, fill=col, font=F_T)
    return t, s


def overlay_boxes(r, run_a, run_b):
    """[(bbox eval, màu, nhãn)] của GT, vùng bỏ qua, model A, model B (chỉ box trên ngưỡng)"""
    out = [(g["a"]["bbox"], COL["gt"], "") for g in r["gts"]]
    out += [(a["bbox"], COL["ign"], "bỏ qua") for a in r["igns"]]
    im_id = r["im"]["id"]
    k = 1.0 if r.get("coords", "eval") == "eval" else r["im"]["width"] / max(1, r["im"].get("orig_width") or r["im"]["width"])
    for run, c in ((run_b, "B"), (run_a, "A")):   # A vẽ sau, nằm trên B
        if run is None:
            continue
        for d in run["dets"].get(im_id, []):
            if d["score"] < run["thr"]:
                break
            out.append(([v * k for v in d["bbox"]], COL[c], f"{c}{d['score']:.2f}"))
    return out


def draw_panel(path, src, r, foci, title_lines, run_a=None, run_b=None, boxes=None, extra=None, mult=None):
    """Một ảnh: tiêu đề, cả khung (ảnh stage), các ô phóng to (ảnh gốc nếu có) cho mỗi đối tượng đang xét: [thô | có box].
    extra: ô lấy từ ẢNH KHÁC (vd khung liền trước): [(ảnh PIL, hệ số toạ độ -> ảnh, box tâm, [boxes], chú thích)]."""
    im = r["im"]
    sp = src.staged(im)
    if sp is None:
        return False
    mult = mult or ZOOM_MULT.get(src.st.dataset, 5.0)
    big = open_rgb(sp)
    k_st = big.width / max(1, im.get("orig_width") or im["width"]) if r.get("coords", "eval") == "eval" else 1.0
    op = src.orig(im) if r.get("coords", "eval") == "eval" else None
    org = open_rgb(op) if op else None
    boxes = boxes if boxes is not None else overlay_boxes(r, run_a, run_b)
    # cả khung
    fw = PANEL_W
    f = fw / big.width
    full = big.resize((fw, int(round(big.height * f))), Image.LANCZOS)
    dr = ImageDraw.Draw(full)
    for b, col, lab in boxes:
        bb = [v * k_st * f for v in b]
        rect(dr, bb, col, w=2, pad=2)
    for i, (fb, cap) in enumerate(foci):
        bb = [v * k_st * f for v in fb]
        cx, cy = bb[0] + bb[2] / 2, bb[1] + bb[3] / 2
        rr = max(22, 0.8 * max(bb[2], bb[3]))
        dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=COL["focus"], width=3)
        dr.text((cx + rr + 3, cy - rr), str(i + 1), fill=COL["focus"], font=F_H)
    # ô phóng to
    tiles = []
    for i, (fb, cap) in enumerate(foci[:4]):
        if org is not None:   # cửa sổ tối thiểu 96 px ảnh stage, đổi ra px ảnh gốc
            k = org.width / max(1, im.get("orig_width") or org.width)
            img, smin, how = org, 96 * org.width / big.width, "ảnh gốc"
        else:
            img, k, smin, how = big, k_st, 96, "ảnh stage"
        raw, s = crop_tile(img, k, fb, boxes, smin, mult=mult, draw=False)
        ann, _ = crop_tile(img, k, fb, boxes, smin, mult=mult, draw=True)
        tiles.append((raw, ann, f"[{i + 1}] {cap} | {how}, cửa sổ {s}px"))
    for img, k, fb, bx, cap in (extra or [])[: max(0, 4 - len(tiles))]:
        raw, s = crop_tile(img, k, fb, bx, 96, mult=mult, draw=False)
        ann, _ = crop_tile(img, k, fb, bx, 96, mult=mult, draw=True)
        tiles.append((raw, ann, f"[{len(tiles) + 1}] {cap} | cửa sổ {s}px"))
    th = 26 * len(title_lines) + 30
    rows = (len(tiles) + 1) // 2
    H = th + full.height + rows * (TILE + 46) + 10
    can = Image.new("RGB", (PANEL_W, H), (24, 24, 24))
    d2 = ImageDraw.Draw(can)
    for i, t in enumerate(title_lines):
        d2.text((10, 6 + 26 * i), t, fill=(255, 255, 255), font=F_H if i == 0 else F_S)
    d2.text((10, th - 22), "xanh lá = GT; vàng = vùng bỏ qua khi đo; đỏ = model A; xanh dương = model B (chỉ box trên ngưỡng "
            "vận hành); tím = đối tượng đang xét. Mỗi đối tượng: ô trái không vẽ gì, ô phải có box.", fill=(200, 200, 200), font=F_T)
    can.paste(full, (0, th))
    y = th + full.height + 6
    for i, (raw, ann, cap) in enumerate(tiles):
        x = (i % 2) * (2 * TILE + 40)
        yy = y + (i // 2) * (TILE + 46)
        can.paste(raw, (x + 5, yy + 22))
        can.paste(ann, (x + TILE + 15, yy + 22))
        d2.text((x + 5, yy + 2), cap[:110], fill=(255, 255, 0), font=F_T)
    path.parent.mkdir(parents=True, exist_ok=True)
    can.save(path, quality=82)
    return True


def draw_sheet(path, items, title, cols=4, mult=5.0):
    """items: [(src, r, focus_box_eval, caption, boxes)] -> lưới ô phóng to (ảnh gốc nếu có)."""
    tiles = []
    for src, r, fb, cap, boxes in items:
        im = r["im"]
        sp = src.staged(im)
        if sp is None:
            continue
        coords = r.get("coords", "eval")
        op = src.orig(im) if coords == "eval" else None
        if op:
            img = open_rgb(op)
            k = img.width / max(1, im.get("orig_width") or img.width)
            smin = 96 * img.width / max(1, im["width"] if coords == "staged" else C.IMG_SIDE)
        else:
            img = open_rgb(sp)
            k = img.width / max(1, im.get("orig_width") or im["width"]) if coords == "eval" else 1.0
            smin = 96
        t, s = crop_tile(img, k, fb, boxes, smin, mult=mult, draw=True)
        tiles.append((t, f"{cap} | {'gốc' if op else 'stage'} {s}px"))
    if not tiles:
        return False
    rows = (len(tiles) + cols - 1) // cols
    W = cols * (TILE + 10) + 10
    H = 40 + rows * (TILE + 44)
    can = Image.new("RGB", (W, H), (24, 24, 24))
    d = ImageDraw.Draw(can)
    d.text((10, 8), title[:150], fill=(255, 255, 255), font=F_H)
    for i, (t, cap) in enumerate(tiles):
        x, y = 10 + (i % cols) * (TILE + 10), 40 + (i // cols) * (TILE + 44)
        can.paste(t, (x, y))
        lines = [cap[j:j + 52] for j in range(0, min(len(cap), 104), 52)]
        for j, ln in enumerate(lines):
            d.text((x, y + TILE + 2 + 18 * j), ln, fill=(255, 255, 0), font=F_T)
    path.parent.mkdir(parents=True, exist_ok=True)
    can.save(path, quality=82)
    return True


# ------------------------------------------------------------------------------------------------------------ 4. chọn mẫu
def pick(cands, n, used, group, cell, per_group=2, per_cell=1):
    """cands đã xếp ưu tiên giảm dần: [(im_id, ...meta)]; trải đều theo nhóm (actor/video) và ô (actor x độ cao)."""
    out, gcnt, ccnt = [], Counter(), Counter()
    for relax in (0, 1, 2):
        for c in cands:
            if len(out) >= n:
                return out
            iid = c["im"]["id"]
            if iid in used or any(c is o for o in out):
                continue
            g, ce = group(c), cell(c)
            if relax == 0 and (gcnt[g] >= per_group or ccnt[ce] >= per_cell):
                continue
            if relax == 1 and gcnt[g] >= per_group * 2:
                continue
            out.append(c)
            used.add(iid)
            gcnt[g] += 1
            ccnt[ce] += 1
    return out


INDEX = []
RUN_LABEL = "audit"


def meta_line(ds, im):
    if ds == "nomad":
        return (f"actor {im.get('actor')} · {im.get('distance_m')} m · {im.get('location')} · hoạt động {im.get('activity')} · "
                f"split {im.get('split', '?')}")
    return f"video {im.get('seq')} · nơi {im.get('location')} · mùa {im.get('season')} · thời tiết {im.get('weather')}"


def gt_cap(g):
    a = g["a"]
    return f"GT cỡ {g['size']:.0f}px vis {a.get('vis_raw', a.get('vis'))}" + (f" {a.get('pose')}" if a.get("pose") else "")


def jump_panel(fn, ds, st, src, j, title0, run_a=None, run_b=None, preds=None):
    """Nhãn nhảy: khung này (cả khung + phóng to) và khung liền trước (ô phóng to tại cả hai vị trí GT)."""
    im1, im0 = j["im1"], j["im0"]
    aa = [a for a in st.labels()[j["split"]]["annotations"] if a["image_id"] == im1["id"]]
    r = {"im": im1, "coords": "staged", "gts": [{"a": a, "kind": "GT", "size": size_px(a, im1, "staged")} for a in aa if not a.get("iscrowd")],
         "igns": [a for a in aa if a.get("iscrowd")], "dets": []}
    boxes = overlay_boxes(r, run_a, run_b)
    if preds is not None:
        boxes += [(dd["bbox"], COL["A"], f"A{dd['score']:.2f}") for dd in preds.get(im1["id"], []) if dd["score"] >= 0.4]
    orange = (255, 140, 0)
    boxes.append((j["a0"]["bbox"], orange, f"GT f{j['f0']:04d}"))
    foci = [(j["a1"]["bbox"], f"GT khung này f{j['f1']:04d} vis {j['a1'].get('vis_raw', j['a1'].get('vis'))}"),
            (j["a0"]["bbox"], f"chỗ GT ở khung trước f{j['f0']:04d} (cam), trên khung này")]
    extra = []
    p0 = src.staged(im0)
    if p0 is not None:
        img0 = open_rgb(p0)
        b0 = [(j["a0"]["bbox"], orange, f"GT f{j['f0']:04d}"), (j["a1"]["bbox"], COL["gt"], f"GT f{j['f1']:04d}")]
        extra = [(img0, 1.0, j["a0"]["bbox"], b0, f"KHUNG TRƯỚC f{j['f0']:04d}, tại GT của nó (cam) vis {j['a0'].get('vis_raw', j['a0'].get('vis'))}"),
                 (img0, 1.0, j["a1"]["bbox"], b0, f"KHUNG TRƯỚC f{j['f0']:04d}, tại chỗ GT khung sau (xanh lá)")]
    title = [title0, f"{im1['file_name']} | {meta_line(ds, im1)}",
             f"khung trước f{j['f0']:04d} -> khung này f{j['f1']:04d} (cách {j['gap']} khung): tâm box dời {j['jump_h']} lần chiều cao, "
             f"diện tích x{j['area_ratio']}"]
    ok = draw_panel(fn, src, r, foci, title, boxes=boxes, extra=extra)
    if ok:
        INDEX.append({"file": str(fn.relative_to(OUT)), "dataset": ds, "split": j["split"], "category": "nhan_nhay", "image_id": im1["id"],
                      "file_name": im1["file_name"], "group": im1.get("actor", im1.get("seq")), "distance_m": im1.get("distance_m"),
                      "note": f"f{j['f0']} -> f{j['f1']}, dời {j['jump_h']} H, diện tích x{j['area_ratio']}"})
    return ok


def export_test(ds, st, src, rec, run_a, run_b, outdir, n_panels, rng, jumps=None):
    used = set()
    group = (lambda c: c["im"].get("actor")) if ds == "nomad" else (lambda c: c["im"].get("seq"))
    cell = (lambda c: (c["im"].get("actor"), c["im"].get("distance_m"))) if ds == "nomad" else (lambda c: c["im"].get("seq"))
    misses = [{"im": r["im"], "r": r, "g": g} for r in rec.values() for g in r["gts"] if g["kind"] != "TP"]
    fps = [{"im": r["im"], "r": r, "d": d} for r in rec.values() for d in r["dets"] if d["st"] == "FP"]
    tps = [{"im": r["im"], "r": r, "g": g} for r in rec.values() for g in r["gts"] if g["kind"] == "TP"]
    for c in fps:
        c["agree"] = agree(run_b, c["im"]["id"], c["d"]["d"]["bbox"])
    q = {k: max(1, round(n_panels * v)) for k, v in
         {"fp_xa": 0.22, "fp_bao_gt": 0.1, "fp_trong_gt": 0.08, "sot_khong_thay": 0.18, "sot_diem_thap": 0.1,
          "sot_lech_box": 0.08, "tp": 0.08, "nhieu_nguoi": 0.06, "tinh_co": 0.1}.items()}
    plan = []
    # báo động giả xa GT: điểm cao trước, ưu tiên khi model B cũng báo cùng chỗ (nhiều khả năng là người thật không có nhãn)
    c = sorted([x for x in fps if x["d"]["rel"] in ("xa", "no_gt")], key=lambda x: (-(x["agree"] is True), -x["d"]["d"]["score"]))
    plan += [("fp_xa", x) for x in pick(c, q["fp_xa"], used, group, cell)]
    for rel in ("bao_gt", "trong_gt"):
        c = sorted([x for x in fps if x["d"]["rel"] == rel], key=lambda x: -x["d"]["d"]["score"])
        plan += [("fp_" + rel, x) for x in pick(c, q["fp_" + rel], used, group, cell)]
    # bỏ sót: ưu tiên người to và ít bị che (khó giải thích nhất), rồi đến bình thường
    for kind in ("sot_khong_thay", "sot_diem_thap", "sot_lech_box"):
        c = [x for x in misses if x["g"]["kind"] == kind]
        c.sort(key=lambda x: -(x["g"]["size"] * (1 + (x["g"]["a"].get("vis_raw") or x["g"]["a"].get("vis") or 50) / 100)))
        plan += [(kind, x) for x in pick(c, q[kind], used, group, cell)]
    c = tps[:]
    rng.shuffle(c)
    plan += [("tp", x) for x in pick(c, q["tp"], used, group, cell)]
    c = [{"im": r["im"], "r": r} for r in rec.values() if len(r["gts"]) > 1 or r["igns"]]
    rng.shuffle(c)
    plan += [("nhieu_nguoi", x) for x in pick(c, q["nhieu_nguoi"], used, group, cell)]
    c = [{"im": r["im"], "r": r} for r in rec.values()]
    rng.shuffle(c)
    plan += [("tinh_co", x) for x in pick(c, q["tinh_co"], used, group, cell)]
    names = {"fp_xa": "BÁO ĐỘNG GIẢ XA GT (người thật thiếu nhãn? vật giống người?)",
             "fp_bao_gt": "BÁO ĐỘNG GIẢ: box model to hơn, chứa GT (khác quy ước box?)",
             "fp_trong_gt": "BÁO ĐỘNG GIẢ: box model là một phần của GT",
             "sot_khong_thay": "BỎ SÓT: model không có box nào gần GT", "sot_diem_thap": "BỎ SÓT: model có box đúng chỗ nhưng điểm dưới ngưỡng",
             "sot_lech_box": "BỎ SÓT: box model chồng lên GT nhưng IoU < 0,5", "tp": "TÌM ĐÚNG (để so)",
             "nhieu_nguoi": "KHUNG NHIỀU NGƯỜI / CÓ VÙNG BỎ QUA", "tinh_co": "NGẪU NHIÊN"}
    n_ok = 0
    for i, (cat, x) in enumerate(plan):
        r, im = x["r"], x["im"]
        foci = []
        if "d" in x:
            dd = x["d"]
            foci.append((dd["d"]["bbox"], f"model A {dd['d']['score']:.2f}, {dd['rel']}, IoU {dd['iou']:.2f}"
                         + (f", B cũng báo" if x.get("agree") else ", B không báo" if x.get("agree") is False else "")))
            if dd.get("gt") is not None:
                g = next(g for g in r["gts"] if g["a"] is dd["gt"])
                foci.append((dd["gt"]["bbox"], gt_cap(g) + f", {g['kind']}"))
        elif "g" in x:
            g = x["g"]
            foci.append((g["a"]["bbox"], gt_cap(g) + f", {g['kind']}, box gần nhất IoU {g['best_iou_any']:.2f} điểm {g['best_score_any']:.2f}"))
        for g in r["gts"]:
            if len(foci) >= 4:
                break
            if all(g["a"]["bbox"] is not fb for fb, _ in foci):
                foci.append((g["a"]["bbox"], gt_cap(g) + f", {g['kind']}"))
        for dd in r["dets"]:
            if len(foci) >= 4:
                break
            if dd["st"] == "FP" and all(dd["d"]["bbox"] is not fb for fb, _ in foci):
                foci.append((dd["d"]["bbox"], f"model A {dd['d']['score']:.2f}, {dd['rel']}"))
        n_tp = sum(g["kind"] == "TP" for g in r["gts"])
        n_fp = sum(d["st"] == "FP" for d in r["dets"])
        title = [f"[{ds}-test-{i + 1:02d}] {names[cat]}",
                 f"{im['file_name']} | {meta_line(ds, im)}",
                 f"GT {len(r['gts'])} người, {len(r['igns'])} vùng bỏ qua | A = {run_a['key']} (ngưỡng {run_a['thr']:.2f}): TP {n_tp}, "
                 f"FP {n_fp}" + (f" | B = {run_b['key']} (ngưỡng {run_b['thr']:.2f})" if run_b else "")]
        fn = outdir / f"{ds}_test_{i + 1:02d}_{cat}.jpg"
        if draw_panel(fn, src, r, foci, title, run_a, run_b):
            n_ok += 1
            INDEX.append({"file": str(fn.relative_to(OUT)), "dataset": ds, "split": "test", "category": cat,
                          "image_id": im["id"], "file_name": im["file_name"], "group": group(x), "distance_m": im.get("distance_m"),
                          "note": " ; ".join(cap for _, cap in foci)})
    # nhãn nhảy vị trí trong test (mỗi actor x độ cao một ca, nặng nhất trước)
    seen_cell = set()
    for j in sorted([j for j in (jumps or []) if j["split"] == "test"], key=lambda j: -j["score"]):
        if len(seen_cell) >= max(3, n_panels // 10):
            break
        if (j["actor"], j["dist"]) in seen_cell or j["im1"]["id"] in used:
            continue
        seen_cell.add((j["actor"], j["dist"]))
        used.add(j["im1"]["id"])
        k = len(plan) + len(seen_cell)
        if jump_panel(outdir / f"{ds}_test_{k:02d}_nhan_nhay.jpg", ds, st, src, j,
                      f"[{ds}-test-{k:02d}] NHÃN NHẢY VỊ TRÍ/CỠ so với khung liền trước (gán nhầm người? nhầm khung?)", run_a, run_b):
            n_ok += 1
    say(f"  {ds} test: xuất {n_ok} ảnh chi tiết vào {outdir}")

    # lưới phóng to
    def sheet(name, cands, title, mult=5.0, n=16):
        items = []
        for x in cands[:n]:
            r = x["r"]
            if "d" in x:
                fb, cap = x["d"]["d"]["bbox"], f"A {x['d']['d']['score']:.2f} {x['d']['rel']}" + (" B+" if x.get("agree") else "")
            else:
                fb, cap = x["g"]["a"]["bbox"], gt_cap(x["g"]) + " " + x["g"]["kind"]
            im = x["im"]
            pre = f"a{im.get('actor')} {im.get('distance_m')}m " if ds == "nomad" else f"{str(im.get('seq'))[:14]} "
            items.append((src, r, fb, pre + cap, overlay_boxes(r, run_a, run_b)))
        fn = outdir / f"{ds}_luoi_{name}.jpg"
        if draw_sheet(fn, items, title, mult=mult):
            INDEX.append({"file": str(fn.relative_to(OUT)), "dataset": ds, "split": "test", "category": "luoi_" + name,
                          "image_id": "", "file_name": "", "group": "", "distance_m": "", "note": title})

    def spread(cands, n, key):
        """lấy n mẫu trải đều theo key (actor / video), ngẫu nhiên có seed"""
        by = defaultdict(list)
        for x in cands:
            by[key(x)].append(x)
        for v in by.values():
            rng.shuffle(v)
        out, ks = [], sorted(by, key=str)
        while len(out) < n and any(by.values()):
            for k in ks:
                if by[k] and len(out) < n:
                    out.append(by[k].pop())
        return out

    if ds == "nomad":
        for dist in (10, 30, 50, 70, 90):
            c = [x for x in misses if x["im"].get("distance_m") == dist]
            sheet(f"bo_sot_{dist}m", spread(c, 16, group), f"NOMAD test {dist} m: 16 người bị bỏ sót (ngẫu nhiên, trải theo actor)", mult=4.0)
        c = sorted([x for x in fps if x["d"]["rel"] in ("xa", "no_gt")], key=lambda x: -x["d"]["d"]["score"])
        sheet("bao_dong_gia_xa_diem_cao", spread(c[:300], 16, group), "NOMAD test: báo động giả xa GT, điểm cao nhất (B+ = model B cũng báo)", mult=4.0)
        c = sorted([x for x in fps if x["d"]["rel"] in ("bao_gt", "trong_gt", "lech")], key=lambda x: -x["d"]["d"]["score"])
        sheet("bao_dong_gia_chong_gt", spread(c[:300], 16, group), "NOMAD test: báo động giả chồng lên GT (box khác cỡ/lệch)", mult=3.0)
        # quy ước box: GT theo mức che khuất, ở 10-30 m để người đủ to
        items = []
        for lv in ((10, 20), (30, 50), (60, 80), (90, 100)):
            c = [{"im": r["im"], "r": r, "g": g} for r in rec.values() for g in r["gts"]
                 if r["im"].get("distance_m") in (10, 30) and lv[0] <= (g["a"].get("vis_raw") or 0) <= lv[1]]
            items += spread(c, 4, group)
        sheet("quy_uoc_box_theo_che_khuat", items, "NOMAD test 10-30 m: GT theo mức che khuất (hàng: vis_raw 10-20, 30-50, 60-80, 90-100)"
              " — box chỉ phần nhìn thấy hay cả người?", mult=2.5)
    else:
        c = [x for x in misses]
        sheet("bo_sot", spread(c, 16, group), "FP test: 16 người bị bỏ sót (ngẫu nhiên, trải theo video)", mult=2.5)
        c = sorted(fps, key=lambda x: -x["d"]["d"]["score"])
        sheet("bao_dong_gia_diem_cao", spread(c[:200], 16, group), "FP test: báo động giả điểm cao nhất", mult=2.5)
        items = []
        for lv in (20, 40, 70, 100):
            c = [{"im": r["im"], "r": r, "g": g} for r in rec.values() for g in r["gts"] if g["a"].get("vis") == lv]
            items += spread(c, 4, group)
        sheet("quy_uoc_box_theo_che_khuat", items, "FP test: GT theo mức che khuất (hàng: vis 20, 40, 70, 100)", mult=1.6)


def train_predictions(ds, st, src, sample, rng):
    """Chạy best.pt của chính bộ đó trên ảnh train đã chọn. Trả về {im_id: [det toạ độ stage]} hoặc None."""
    want = RUN_MODEL_ON_TRAIN
    if want == "0":
        return None
    gpu = HAS_GPU
    cands = [p for p in walk_files(rf"/{ds}-[^/]*-train-[^/]*/weights/best\.pt$")
             if not MODEL_FILTER or MODEL_FILTER in str(p)]
    if not cands:
        say(f"  {ds}: không thấy {ds}-*-train-*/weights/best.pt trong Input -> bỏ qua chạy model trên ảnh train "
            f"(phần còn lại vẫn chạy đủ)")
        return None
    w = sorted(cands)[-1]
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        import subprocess
        say("  cài ultralytics==8.4.182 (cần Internet On) ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.182"], check=False)
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            say(f"  {ds}: không cài được ultralytics (Internet Off?) -> bỏ qua chạy model trên ảnh train")
            return None
    paths, ims = [], []
    for im in sample:
        p = src.staged(im)
        if p is not None:
            paths.append(p)
            ims.append(im)
    say(f"  {ds}: chạy {w} trên {len(paths)} ảnh train, imgsz {TRAIN_PRED_IMGSZ[DEV][ds]}, {DEV} "
        f"(CPU: khoảng 3-10 giây mỗi ảnh) ...")
    try:
        dets, tm = C.predict_yolo(w, ims, paths, imgsz=TRAIN_PRED_IMGSZ[DEV][ds], batch=4 if gpu else 1, half=gpu, device=0 if gpu else "cpu",
                                  conf=0.2, to_orig=False)
    except Exception as e:
        say(f"  {ds}: chạy model lỗi ({type(e).__name__}: {e}) -> bỏ qua")
        return None
    out = defaultdict(list)
    for d in dets:
        out[d["image_id"]].append(d)
    for v in out.values():
        v.sort(key=lambda d: -d["score"])
    say(f"  xong trong {tm.t:.0f} giây")
    return out


def export_train(ds, st, src, outdir, n_panels, rng, jumps=None):
    lab = st.labels()
    d = lab["train"]
    by_img = defaultdict(list)
    for a in d["annotations"]:
        by_img[a["image_id"]].append(a)
    ims = list(d["images"])
    grp = "actor" if ds == "nomad" else "seq"
    # mẫu trải đều theo nhóm x độ cao
    by = defaultdict(list)
    for im in ims:
        by[(im.get(grp), im.get("distance_m"))].append(im)
    for v in by.values():
        rng.shuffle(v)
    sample, keys = [], sorted(by, key=str)
    n_want = max(N_TRAIN_PRED[DEV][ds], n_panels * 3)   # đủ ảnh để chọn mẫu ngẫu nhiên kể cả khi không chạy model
    while len(sample) < n_want and any(by.values()):
        for k in keys:
            if by[k] and len(sample) < n_want:
                sample.append(by[k].pop())
    preds = train_predictions(ds, st, src, sample, rng)
    recs = {}
    for im in sample:
        aa = by_img.get(im["id"], [])
        gts = [a for a in aa if not a.get("iscrowd")]
        recs[im["id"]] = {"im": im, "coords": "staged", "gts": [{"a": a, "kind": "GT", "size": size_px(a, im, "staged")} for a in gts],
                          "igns": [a for a in aa if a.get("iscrowd")], "dets": []}
    sus = []
    if preds is not None:
        n_hi = 0
        per = defaultdict(Counter)
        for iid, r in recs.items():
            for dd in preds.get(iid, []):
                if dd["score"] < 0.4:
                    break
                n_hi += 1
                gb = [g["a"]["bbox"] for g in r["gts"]]
                ign = any(ioa(dd["bbox"], a["bbox"]) >= 0.5 for a in r["igns"])
                best = max((iou(dd["bbox"], b) for b in gb), default=0.0)
                k = (r["im"].get(grp), r["im"].get("location"))
                per[k]["det"] += 1
                if best < 0.1 and not ign:
                    sus.append({"im": r["im"], "r": r, "d": dd})
                    per[k]["sus"] += 1
            for g in r["gts"]:
                g["kind"] = "tìm thấy" if any(iou(dd["bbox"], g["a"]["bbox"]) >= 0.5 for dd in preds.get(iid, []) if dd["score"] >= 0.4) \
                    else "model sót"
        say(f"  {ds} train: {len(recs)} ảnh, {n_hi} box model điểm >= 0,4; {len(sus)} box không chạm GT nào "
            f"(nghi người thiếu nhãn trong TẬP TRAIN, hoặc vật giống người) = {len(sus) / max(1, len(recs)):.2f} / ảnh")
        rows = sorted(per.items(), key=lambda t: -t[1]["sus"])[:15]
        say("    nhiều nhất (nhóm, địa điểm): " + "; ".join(f"{k}: {v['sus']}/{v['det']}" for k, v in rows))
        sr = Counter(g["kind"] for r in recs.values() for g in r["gts"])
        say(f"    GT train trong mẫu: {dict(sr)} (recall trên train thấp = nhãn train lệch, hoặc model chưa học được)")
    used = set()
    group = lambda c: c["im"].get(grp)  # noqa: E731
    cell = lambda c: (c["im"].get(grp), c["im"].get("distance_m"))  # noqa: E731
    plan = []
    sus.sort(key=lambda x: -x["d"]["score"])
    plan += [("nghi_thieu_nhan", x) for x in pick(sus, int(n_panels * 0.45), used, group, cell)]
    tj = []
    if jumps:
        seen_cell = set()
        for j in sorted([j for j in jumps if j["split"] == "train"], key=lambda j: -j["score"]):
            if len(tj) >= max(2, n_panels // 5):
                break
            if (j["actor"], j["dist"]) in seen_cell or j["im1"]["id"] in used:
                continue
            seen_cell.add((j["actor"], j["dist"]))
            used.add(j["im1"]["id"])
            tj.append(j)
    rest = [{"im": r["im"], "r": r} for r in recs.values()]
    rng.shuffle(rest)
    plan += [("ngau_nhien", x) for x in pick(rest, n_panels - len(plan) - len(tj), used, group, cell)]
    n_ok = 0
    for i, (cat, x) in enumerate(plan):
        r, im = x["r"], x["im"]
        boxes = [(g["a"]["bbox"], COL["gt"], "") for g in r["gts"]] + [(a["bbox"], COL["ign"], "bỏ qua") for a in r["igns"]]
        if preds is not None:
            boxes += [(dd["bbox"], COL["A"], f"A{dd['score']:.2f}") for dd in preds.get(im["id"], []) if dd["score"] >= 0.4]
        foci = []
        if cat == "nghi_thieu_nhan":
            foci.append((x["d"]["bbox"], f"model {x['d']['score']:.2f} không chạm GT"))
        for g in r["gts"]:
            if len(foci) >= 4:
                break
            if all(g["a"]["bbox"] is not fb for fb, _ in foci):
                foci.append((g["a"]["bbox"], gt_cap(g) + (f", {g['kind']}" if preds is not None else "")))
        title = [f"[{ds}-train-{i + 1:02d}] " + {"nghi_thieu_nhan": "TRAIN: model báo người ở chỗ không có nhãn (thiếu nhãn?)",
                                                   "ngau_nhien": "TRAIN: mẫu ngẫu nhiên (xem có người nào không có nhãn)"}[cat],
                 f"{im['file_name']} | {meta_line(ds, im)}",
                 f"GT {len(r['gts'])} người, {len(r['igns'])} vùng bỏ qua" + (" | đỏ = best.pt của bộ này, điểm >= 0,4" if preds is not None else "")]
        fn = outdir / f"{ds}_train_{i + 1:02d}_{cat}.jpg"
        if draw_panel(fn, src, r, foci, title, boxes=boxes):
            n_ok += 1
            INDEX.append({"file": str(fn.relative_to(OUT)), "dataset": ds, "split": "train", "category": cat, "image_id": im["id"],
                          "file_name": im["file_name"], "group": im.get(grp), "distance_m": im.get("distance_m"),
                          "note": " ; ".join(cap for _, cap in foci)})
    for j in tj:
        k = len(plan) + 1 + tj.index(j)
        if jump_panel(outdir / f"{ds}_train_{k:02d}_nhan_nhay.jpg", ds, st, src, j,
                      f"[{ds}-train-{k:02d}] TRAIN: NHÃN NHẢY VỊ TRÍ/CỠ so với khung liền trước", preds=preds):
            n_ok += 1
    say(f"  {ds} train: xuất {n_ok} ảnh chi tiết vào {outdir}")


def copy_run_plots():
    dst = OUT / "4_run_plots"
    n = 0
    rx = r"/[^/]*-train-[^/]*/(train_batch\d+\.jpg|val_batch\d_(labels|pred)\.jpg|labels\.jpg|BoxPR_curve\.png|results\.png)$"
    for p in walk_files(rx):
        q_ = dst / p.parent.name / p.name
        if q_.exists():
            continue
        q_.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, q_)
        n += 1
    say(f"  chép {n} ảnh của Ultralytics (train_batch, val_batch, labels.jpg, PR) vào {dst}")


def zip_dir(d, name):
    z = OUT.parent / f"{name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT))
        for extra in ("bao_cao_nhan.txt", "index.csv"):
            if (OUT / extra).exists():
                zf.write(OUT / extra, extra)
    return z


# ------------------------------------------------------------------------------------------------------------ chạy
def main():
    t0 = time.time()
    rng = random.Random(SEED)
    head(f"KIỂM TRA NHÃN + ẢNH · {time.strftime('%Y-%m-%d %H:%M')} · fa26_common md5 "
         f"{hashlib.md5(open(C.__file__, 'rb').read()).hexdigest()[:8]}")
    global RUN_LABEL
    sets = load_sets()
    if not sets:
        raise RuntimeError(f"Không nạp được bộ nào trong DATASETS = {DATASETS!r}: kiểm tra Add Input (fa26-forestpersons / fa26-nomad "
                           f"và dataset mã nguồn fa26_common.py v4).")
    srcs = {ds: Images(st) for ds, st in sets.items()}

    head("1. KIỂM TRA NHÃN TỪNG SPLIT (nhãn sạch mà model học và được chấm, toạ độ ảnh stage; test_eval là toạ độ ảnh gốc)")
    for ds, st in sets.items():
        lab = st.labels()
        for s in ("train", "val", "test"):
            audit_split(f"{ds} {s}", lab[s], "staged", ds == "nomad")
        audit_split(f"{ds} test_eval", lab["test_eval"], "eval", ds == "nomad")
        raw = lab["test_eval"].get("raw_annotations") or []
        say(f"  {ds} test: nhãn gốc chưa sửa {len(raw)} box -> nhãn sạch {sum(1 for a in lab['test_eval']['annotations'] if not a.get('iscrowd'))} người")
    jumps = audit_nomad(sets["nomad"]) if "nomad" in sets else []
    if "fp" in sets:
        audit_fp(sets["fp"])
    audit_joint(sets)
    audit_prebuilt(sets)

    head("2. MỞ THỬ FILE ẢNH (kích thước file = kích thước trong nhãn? EXIF xoay? khung gần như một màu?)")
    for ds, st in sets.items():
        for s in ("train", "test"):
            check_files(f"{ds} {s}", st, srcs[ds], st.labels()[s], N_FILE_CHECK, rng)

    head("3. DỰ ĐOÁN TRÊN TEST")
    runs = find_runs()
    RUN_LABEL = "_".join(sorted({f"{r['ds']}-{r['phase']}" for r in runs.values() if r["ds"] in sets})) or "khong_preds"
    say(f"  nhãn lần chạy (đặt vào tên file zip): {RUN_LABEL}")
    for k, r in sorted(runs.items()):
        say(f"  thấy {k}: {r['preds']} (metrics: {'có' if r['metrics'] else 'KHÔNG'})")
    for ds in ("nomad", "fp"):
        if ds not in sets:
            continue
        mine = [r for r in runs.values() if r["ds"] == ds]
        a = next((r for r in mine if r["phase"] == "result"), mine[0] if mine else None)
        b = next((r for r in mine if r is not a and r["phase"] == "joint"), None)
        outdir = OUT / ("1_nomad_test" if ds == "nomad" else "3_fp")
        if a is None:
            say(f"  {ds}: không thấy file *_preds.json -> chỉ xuất ảnh train")
        else:
            ra = load_run(a)
            rb = load_run(b) if b else None
            gt = sets[ds].labels()["test_eval"]
            md = sets[ds].label_md5("test_eval")
            for rr in (ra, rb):
                if rr and rr.get("gt_md5") and rr["gt_md5"] != md:
                    say(f"  CẢNH BÁO: {rr['key']} được chấm trên nhãn test md5 {rr['gt_md5'][:8]}, nhãn hiện tại {md[:8]}: "
                        f"số liệu dưới đây dùng nhãn hiện tại")
            rec = match(gt, ra)
            summarize_match(ds, rec, ra, rb)
            if rb:
                recb = match(gt, rb)
                gk = Counter(g["kind"] for r in recb.values() for g in r["gts"])
                both = Counter()
                for iid, r in rec.items():
                    for ga, gb in zip(r["gts"], recb[iid]["gts"]):
                        both[(ga["kind"] == "TP", gb["kind"] == "TP")] += 1
                say(f"  model B {rb['key']}: recall {100 * gk['TP'] / max(1, sum(gk.values())):.2f} % tại ngưỡng {rb['thr']:.3f}; "
                    f"cả hai tìm thấy {both[(True, True)]}, chỉ A {both[(True, False)]}, chỉ B {both[(False, True)]}, "
                    f"cả hai sót {both[(False, False)]}")
            export_test(ds, sets[ds], srcs[ds], rec, ra, rb, outdir, N_PANELS[ds], rng, jumps if ds == "nomad" else None)

    head("4. ẢNH TRAIN")
    for ds in ("nomad", "fp"):
        if ds in sets:
            export_train(ds, sets[ds], srcs[ds], OUT / ("2_nomad_train" if ds == "nomad" else "3_fp"), N_TRAIN_PANELS[ds], rng,
                         jumps if ds == "nomad" else None)
    copy_run_plots()

    (OUT / "bao_cao_nhan.txt").write_text("\n".join(_REPORT), encoding="utf-8")
    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "dataset", "split", "category", "image_id", "file_name", "group", "distance_m", "note"])
        w.writeheader()
        w.writerows(INDEX)
    zips = []
    for sub in ("1_nomad_test", "2_nomad_train", "3_fp", "4_run_plots"):
        if (OUT / sub).exists():
            zips.append(zip_dir(OUT / sub, f"fa26_audit_{RUN_LABEL}_{sub}"))
    say(f"\nXONG sau {(time.time() - t0) / 60:.1f} phút. Gửi cho Claude: {OUT / 'bao_cao_nhan.txt'} (đã có trong mỗi zip) và " +
        ", ".join(f"{z.name} ({z.stat().st_size / 2**20:.1f} MB)" for z in zips))
    (OUT / "bao_cao_nhan.txt").write_text("\n".join(_REPORT), encoding="utf-8")


if __name__ == "__main__" or "ipykernel" in sys.modules:
    main()
