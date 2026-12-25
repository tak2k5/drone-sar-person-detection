# Đọc output của notebook 03 (YOLO v4): in bản tóm tắt, rồi nguyên văn từng file kết quả, và gói các file thành zip.
# Chạy được: (a) ô cuối của chính notebook train, (b) notebook mới có Add Input là output của 3 notebook train,
# (c) trên máy cá nhân sau khi tải output về. Chỉ cần thư viện chuẩn của Python (torch nếu có thì đọc thêm best.pt).
#
# Cách dùng trong notebook: dán cả file vào một ô, sửa ROOTS nếu cần, chạy.
# Cách dùng ở terminal:     python doc_ket_qua_yolo.py <thư mục 1> <thư mục 2> ...
import csv, json, os, re, sys
from pathlib import Path

ROOTS = ["/kaggle/working", "/kaggle/input"]   # thư mục để dò; thêm đường dẫn output đã tải về nếu chạy trên máy
LOAD_PT = True          # đọc epoch và fitness trong best.pt/last.pt (cần torch; lỗi thì tự bỏ qua)
MAX_EPOCH_ROWS = 12     # số dòng tối đa của bảng diễn biến theo epoch
SKIP_DIRS = {"images", "labels", "wandb", ".cache", "__pycache__", "label_review", "crops", "tiles", ".git"}
MAX_FILES_IN_DIR = 3000  # thư mục chứa quá nhiều file (ảnh dataset) thì không dò tiếp
LABEL = ""              # ghi chú thêm cho lần gửi này (tuỳ chọn), ví dụ "lần 2, sau khi train tiếp"
SAVE_TXT = True         # lưu toàn bộ phần in ra thành file .txt (tên file có nhãn) để gửi kèm
FULL = True             # sau phần tóm tắt: in NGUYÊN VĂN mọi file kết quả dạng chữ (trừ *_preds.json, quá lớn)
MAKE_ZIP = True         # gói nguyên các file kết quả (kể cả *_preds.json, biểu đồ; không gồm .pt) thành một file zip

if "ipykernel" not in sys.modules and len(sys.argv) > 1:
    ROOTS = sys.argv[1:]


def walk(roots):
    """Liệt kê file, bỏ thư mục ảnh/nhãn/cache để không dò hết dataset trong /kaggle/input."""
    seen = set()
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for d, dirs, files in os.walk(root, followlinks=False):
            if len(files) > MAX_FILES_IN_DIR:
                dirs[:] = []
                continue
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith("yolo_") and x != "fa26"]
            for f in files:
                p = Path(d) / f
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    yield p


def mb(p):
    try:
        return f"{p.stat().st_size / 2**20:.1f} MB"
    except OSError:
        return "?"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def compact(d, nd=2):
    """dict/list lồng nhau -> chuỗi JSON một dòng, số làm tròn."""
    def r(v):
        if isinstance(v, float):
            return round(v, nd)
        if isinstance(v, dict):
            return {str(k): r(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [r(x) for x in v]
        return v
    return json.dumps(r(d), ensure_ascii=False, separators=(",", ":"))


def load_json(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception as e:
        print(f"   (không đọc được {p.name}: {e})")
        return None


def read_args(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        m = re.match(r"^([A-Za-z_0-9]+):\s*(.*)$", line.rstrip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def read_results_csv(p):
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    rows = [{k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k} for r in rows]
    return [r for r in rows if num(r.get("epoch")) is not None]   # bỏ dòng tiêu đề lặp (nếu nối file)


def col(rows, *names):
    for n in names:
        if rows and n in rows[0]:
            return n
    return None


def print_pt(p):
    if not LOAD_PT:
        return
    try:
        import torch
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ta = ck.get("train_args") or {}
        print(f"   {p.name}: epoch={ck.get('epoch')} best_fitness={fmt(num(ck.get('best_fitness')), 4)} "
              f"date={ck.get('date')} epochs_args={ta.get('epochs')} batch={ta.get('batch')} imgsz={ta.get('imgsz')}")
    except Exception as e:
        print(f"   {p.name}: không đọc được bằng torch ({type(e).__name__}: {str(e)[:80]})")


def src_of(path):
    """Tên nguồn trong /kaggle/input: bản mới của Kaggle là input/notebooks/<user>/<slug>/..., bản cũ là input/<slug>/..."""
    parts = Path(path).parts
    if "input" not in parts:
        return "working"
    rest = parts[parts.index("input") + 1:]
    if len(rest) >= 3 and rest[0] in ("notebooks", "datasets", "models", "competitions"):
        return rest[2]
    return rest[0] if len(rest) > 1 else "working"


def tag_of(path, name=""):
    """Nhãn tự động: [bộ dữ liệu | model | phiên bản | notebook nguồn] đọc từ tên run/file và thư mục Input."""
    s = f"{name or Path(path).name}".lower()
    ds = next((d for d in ("joint", "nomad", "fp") if re.search(rf"(^|[^a-z]){d}([^a-z]|$)", s)), "?")
    m = re.match(r"(fp|nomad)_.*_joint", s)
    if m:
        ds = f"joint→test {m.group(1)}"   # model train trên bộ gộp, đo trên test của từng nguồn
    mdl = (re.search(r"yolo\d+[smlxn](-p2)?", s) or [None])[0] or "?"
    ver = (re.search(r"v\d+", s.split(mdl)[-1] if mdl != "?" else s) or [None])[0] or "?"
    nb = src_of(path)
    return f"[{ds} | {mdl} | {ver} | notebook: {nb}]"


def summarize_run(run_dir, files):
    print("\n" + "=" * 100)
    print(f"### RUN TRAIN {tag_of(run_dir)}")
    print(f"    {run_dir}")
    rc = run_dir / "results.csv"
    rows = read_results_csv(rc)
    c50 = col(rows, "metrics/mAP50(B)")
    c95 = col(rows, "metrics/mAP50-95(B)")
    cp, cr = col(rows, "metrics/precision(B)"), col(rows, "metrics/recall(B)")
    ct = col(rows, "time")
    print(f"-- results.csv: {len(rows)} epoch, cột: {', '.join(rows[0].keys()) if rows else '(rỗng)'}")
    if rows:
        if ct:
            t = num(rows[-1][ct])
            print(f"   thời gian tích luỹ (cột time): {fmt(t / 3600 if t else None, 2)} giờ")
        show = [c for c in (cp, cr, c50, c95) if c]
        loss = [c for c in rows[0] if "loss" in c and any(num(r[c]) for r in rows)]   # bỏ cột loss toàn 0
        lr = [c for c in rows[0] if c.startswith("lr/")][:1]

        def lab(c):
            return (c.replace("metrics/", "").replace("(B)", "").replace("train/", "tr_").replace("val/", "val_")
                    .replace("_loss", "").replace("lr/", "lr_"))

        def line(r, tag):
            return (f"   {tag:<14} epoch {int(num(r['epoch']))}: " + "  ".join(f"{lab(c)}={fmt(num(r[c]), 4)}"
                                                                         for c in show + loss + lr))
        if c50:
            b50 = max(rows, key=lambda r: num(r[c50]) or -1)
            print(line(b50, "best mAP50"))
        if c95:
            b95 = max(rows, key=lambda r: num(r[c95]) or -1)
            print(line(b95, "best mAP50-95"))
        print(line(rows[-1], "epoch cuối"))
        step = max(1, -(-len(rows) // MAX_EPOCH_ROWS))
        pick = rows[::step] + ([rows[-1]] if (len(rows) - 1) % step else [])
        print("   diễn biến: epoch | " + " | ".join(lab(c) for c in show + loss))
        for r in pick:
            print(f"     {int(num(r['epoch'])):>3} | " + " | ".join(fmt(num(r[c]), 4) for c in show + loss))
    a = run_dir / "args.yaml"
    if a.exists():
        args = read_args(a)
        keys = ["model", "data", "epochs", "batch", "imgsz", "device", "workers", "optimizer", "lr0", "lrf", "momentum",
                "weight_decay", "warmup_epochs", "cos_lr", "close_mosaic", "mosaic", "mixup", "copy_paste", "scale",
                "translate", "degrees", "fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v", "patience", "amp", "seed",
                "deterministic", "single_cls", "rect", "multi_scale", "cache", "resume", "name", "save_dir"]
        print("-- args.yaml: " + "  ".join(f"{k}={args[k]}" for k in keys if k in args))
    w = run_dir / "weights"
    if w.is_dir():
        print("-- weights/: " + ", ".join(f"{f.name} ({mb(f)})" for f in sorted(w.iterdir()) if f.is_file()))
        for n in ("best.pt", "last.pt"):
            if (w / n).exists():
                print_pt(w / n)
    for f in sorted(run_dir.glob("fa26_stats_rank*.json")):
        h = load_json(f)
        if h:
            print(f"-- {f.name} (epoch cuối của {len(h)} bản ghi): {compact(h[-1])}")
    for f in sorted(run_dir.glob("fa26_*.json")):
        if not f.name.startswith("fa26_stats_rank"):
            d = load_json(f)
            print(f"-- {f.name}: {compact(d)[:600]}")
    for flag in ("STOPPED_BY_DEADLINE", "TOO_SLOW"):
        if (run_dir / flag).exists():
            print(f"-- CỜ {flag}: {(run_dir / flag).read_text()[:50]!r} (phiên bị dừng giữa chừng, chưa train xong)")
    others = sorted(f.name for f in run_dir.iterdir() if f.is_file()
                    and f.name not in {"results.csv", "args.yaml"} and not f.name.startswith("fa26_"))
    if others:
        print("-- file khác trong run: " + ", ".join(others))


def summarize_metrics(p):
    rep = load_json(p)
    if not rep:
        return None
    key = p.name[:-len("_metrics.json")]
    info = rep.get("info") or {}
    cfg = info.get("config") or {}
    o = rep.get("overall") or {}
    print("\n" + "=" * 100)
    print(f"### ĐÁNH GIÁ TEST {tag_of(p, key)}  key={key}")
    print(f"    {p}")
    print(f"-- info: dataset={info.get('dataset')} model={info.get('model')} phase={info.get('phase')} tag={info.get('tag')} "
          f"ảnh={info.get('n_images')} dự đoán={info.get('n_dets')} ms/ảnh(batch)={fmt(info.get('ms_per_img_batched'), 1)} "
          f"latency bs1={fmt(info.get('latency_bs1_ms'), 1)} ms  lúc={info.get('time')}")
    if cfg:
        print(f"-- config: {compact(cfg)}")
    print(f"-- overall: AP50-95={o.get('AP')} AP50={o.get('AP50')} AP75={o.get('AP75')} AR100={o.get('AR100')} "
          f"R50={o.get('R50')} n_gt={o.get('n_gt')}")
    if rep.get("overall_raw_labels"):
        r = rep["overall_raw_labels"]
        print(f"-- trên nhãn gốc chưa sửa: AP50-95={r.get('AP')} AP50={r.get('AP50')} n_gt={r.get('n_gt')}")
    for k, lbl in (("by_vis", "theo che khuất"), ("by_vis_alt", "che khuất (vis_alt)"), ("by_vis_raw", "10 mức gốc NOMAD"),
                   ("by_pose", "theo tư thế"), ("by_distance", "theo độ cao (m)"), ("by_size", "theo cỡ người (px)"),
                   ("by_activity", "theo hoạt động"), ("by_location", "theo địa điểm")):
        d = rep.get(k)
        if d:
            print(f"-- AP50/AP/n_gt {lbl}: " + compact({x: [m.get("AP50"), m.get("AP"), m.get("n_gt")] for x, m in d.items()}))
    if rep.get("by_distance_vis"):
        print("-- AP50 độ cao x che khuất: " + compact({d: {L: m.get("AP50") for L, m in per.items()}
                                                         for d, per in rep["by_distance_vis"].items()}))
    for iou, d in (rep.get("recall") or {}).items():
        base = {k: v for k, v in d.items() if k != "at_thr"}
        print(f"-- recall {iou}: {compact(base)}")
        if d.get("at_thr"):
            print(f"   tại ngưỡng vận hành: {compact(d['at_thr'])}")
    c = rep.get("recall_cells")
    if c:
        print(f"-- recall tại ngưỡng {c.get('thr')} (IoU {c.get('iou')}): overall={compact(c.get('overall'))}")
        for k in ("by_vis", "by_pose", "by_distance", "by_size"):
            if c.get(k):
                print(f"   {k}: " + compact({x: [v.get("recall"), v.get("n_gt")] for x, v in c[k].items()}))
    op = info.get("operating_point")
    if op:
        print(f"-- ngưỡng chọn trên VAL: thr_op={op.get('thr_op')} rule={op.get('rule')} thr_f2={op.get('thr_f2')} "
              f"val_max_recall={op.get('val_max_recall')} val_n_img={op.get('val_n_img')} cỡ suy luận={op.get('infer')}")
        print(f"   val tại thr_op: {compact(op.get('val_at_op'))}")
        if op.get("val_select"):
            print("   chọn cỡ suy luận trên val: " + compact({k: {x: v.get(x) for x in ("AP50", "R50", "AP", "sec")}
                                                                for k, v in op["val_select"].items()}))
    if rep.get("bootstrap"):
        print(f"-- bootstrap CI: {compact(rep['bootstrap'])}")
    dc = info.get("det_check") or {}
    if dc:
        print(f"-- kiểm tra dự đoán: near_dup_rate={dc.get('near_dup_rate')} inside_rate={dc.get('inside_rate')} "
              f"(điểm >= {dc.get('conf')})")
    print(f"-- md5: gt={str(info.get('gt_md5'))[:8]} train_label={str(info.get('train_label_md5'))[:8]}")
    r50 = (rep.get("recall") or {}).get("iou50") or {}
    at = r50.get("at_thr") or {}
    return {"key": key, "AP50": o.get("AP50"), "AP": o.get("AP"), "R50": o.get("R50"), "R@P90": r50.get("R@P90"),
            "P@R90": r50.get("P@R90"), "LAMR": r50.get("LAMR"), "thr": at.get("thr"), "op_R": at.get("recall"),
            "op_P": at.get("precision"), "op_FPPI": at.get("fppi"), "imgsz": cfg.get("imgsz_infer") or str((info.get("operating_point") or {}).get("infer") or "-").replace("imgsz", ""),
            "ms": None if info.get("ms_per_img_batched") is None else round(info["ms_per_img_batched"], 1)}


import contextlib, io, time
_buf = io.StringIO()


class _Tee(io.TextIOBase):
    def write(self, x):
        _orig.write(x)
        _buf.write(x)
        return len(x)


_orig = sys.stdout
sys.stdout = _Tee()
files = list(walk(ROOTS))
_found = sorted({tag_of(f.parent) for f in files if f.name == "results.csv" and f.parent.name != "weights"})
print("#" * 100)
print(f"# KẾT QUẢ YOLO · {time.strftime('%Y-%m-%d %H:%M')} · run tìm thấy: {', '.join(_found) or 'không có'}"
      + (f" · ghi chú: {LABEL}" if LABEL else ""))
print("#" * 100)
print("Thư mục dò:", [r for r in ROOTS if Path(r).exists()], "| số file:", len(files))
# Kiểm kê: mỗi nguồn (notebook/dataset trong Input, hoặc /kaggle/working) có những file kết quả nào
_inv = {}
for f in files:
    src = src_of(f)
    _inv.setdefault(src, []).append(f)
_KEEP = ("results.csv", "args.yaml", "_plan.json", "_metrics.json", "_preds.json", "hw_summary.json", ".pt", ".ipynb",
         ".log", "STOPPED_BY_DEADLINE")
print("-- KIỂM KÊ theo nguồn (chỉ file kết quả):")
for src, fs in sorted(_inv.items()):
    keep = [f for f in fs if f.name.endswith(_KEEP)]
    n = {k: sum(f.name.endswith(k) for f in keep) for k in ("results.csv", "_metrics.json", "_preds.json", ".pt")}
    print(f"   [{src}] {len(fs)} file; results.csv={n['results.csv']} metrics={n['_metrics.json']} "
          f"preds={n['_preds.json']} .pt={n['.pt']}")
    for f in sorted(keep)[:40]:
        print(f"      {f} ({mb(f)})")
runs = sorted({f.parent for f in files if f.name == "results.csv"})
runs = [r for r in runs if not (r.name == "weights" and r.parent in runs)]   # bản chép trong weights/ trùng run cha
for r in runs:
    summarize_run(r, files)

for f in sorted(x for x in files if x.name.endswith("_plan.json")):
    print(f"\n-- PLAN {f}: {compact(load_json(f))[:800]}")
for f in sorted(x for x in files if x.name == "hw_summary.json"):
    print(f"-- PHẦN CỨNG {f}: {compact(load_json(f))}")

def summarize_preds(p, thr=None):
    """Thống kê nhanh *_preds.json (box thô trên test): số box, phân bố điểm, ảnh có nhiều box điểm cao nhất.
    Bản thân file mới dùng được để rà nhãn (so với nhãn test), nên khi cần sửa dataset hãy gửi nguyên file."""
    d = load_json(p)
    if not isinstance(d, list):
        return
    sc = sorted((x.get("score", 0) for x in d), reverse=True)
    ims = {x.get("image_id") for x in d}
    t = thr if thr is not None else 0.25
    hi = {}
    for x in d:
        if x.get("score", 0) >= t:
            hi[x.get("image_id")] = hi.get(x.get("image_id"), 0) + 1
    q = lambda f: round(sc[min(len(sc) - 1, int(f * len(sc)))], 3) if sc else None
    print(f"-- PREDS {tag_of(p, p.name)} {p.name} ({mb(p)}): {len(d)} box trên {len(ims)} ảnh, điểm max/p50/p90 của "
          f"top: {q(0)}/{q(0.5)}/{q(0.9)}; box điểm >= {t}: {sum(hi.values())} trên {len(hi)} ảnh; "
          f"ảnh nhiều box nhất: {sorted(hi.items(), key=lambda kv: -kv[1])[:5]}")


table = [t for t in (summarize_metrics(f) for f in sorted(x for x in files if x.name.endswith("_metrics.json"))) if t]
if table:
    print("\n" + "=" * 100 + "\nBẢNG SO SÁNH TEST (IoU 0,5; op_* = tại ngưỡng vận hành chọn trên val)")
    cols = list(table[0])
    w = {c: max(len(c), *(len(fmt(t[c], 2)) for t in table)) for c in cols}
    print(" | ".join(c.ljust(w[c]) for c in cols))
    for t in table:
        print(" | ".join(fmt(t[c], 2).ljust(w[c]) for c in cols))

_thr = {t["key"]: t["thr"] for t in table}
for f in sorted(x for x in files if x.name.endswith("_preds.json")):
    summarize_preds(f, _thr.get(f.name[:-len("_preds.json")]))

if not runs and not table:
    print("\nKhông thấy results.csv hay *_metrics.json. Cây thư mục (2 cấp đầu) để kiểm tra:")
    for r in ROOTS:
        for d, dirs, fs in os.walk(r):
            depth = len(Path(d).relative_to(r).parts)
            if depth >= 2:
                dirs[:] = []
            print("  " * depth + f"{Path(d).name}/  ({len(fs)} file)")
else:
    print("\nFile ảnh/biểu đồ có trong output (chỉ liệt kê tên):",
          sorted({f.name for f in files if f.suffix in (".png", ".jpg") and ("results" in f.parts or f.parent in runs)})[:40])

_FULL_KEYS = ("results.csv", "args.yaml", "_plan.json", "_metrics.json", "hw_summary.json")
_full = sorted(f for f in files if f.name.endswith(_FULL_KEYS) or (f.name.startswith("fa26_") and f.suffix == ".json"))
_full = [f for f in _full if not (f.parent.name == "weights" and (f.parent.parent / f.name).exists())]
if FULL and _full:
    print("\n" + "#" * 100 + "\n# NGUYÊN VĂN CÁC FILE KẾT QUẢ\n" + "#" * 100)
    for f in _full:
        print("\n" + "=" * 100)
        print(f"### FILE {tag_of(f.parent) if f.name in ('results.csv', 'args.yaml') or f.name.startswith('fa26_') else tag_of(f)}"
              f"  {f.name} ({mb(f)})\n    {f}")
        print("-" * 100)
        try:
            txt = f.read_text(encoding="utf-8")
            if f.suffix == ".json":
                txt = json.dumps(json.loads(txt), ensure_ascii=False, indent=1)
            print(txt.rstrip())
        except Exception as e:
            print(f"(không đọc được: {e})")


def _arc(f):
    """Đường dẫn trong zip: <tên notebook>/<đường dẫn bên trong output của notebook>."""
    parts = f.parts
    if "input" in parts:
        rest = list(parts[parts.index("input") + 1:])
        rest = rest[3:] if len(rest) >= 3 and rest[0] in ("notebooks", "datasets") else rest[1:]
        return str(Path(src_of(f), *rest))
    if "working" in parts:
        return str(Path("working", *parts[parts.index("working") + 1:]))
    return f.name


_zip = None
if MAKE_ZIP:
    import zipfile
    _zfiles = [f for f in files if f.suffix != ".pt" and (f.name.endswith(_FULL_KEYS + ("_preds.json",))
               or (f.name.startswith("fa26_") and f.suffix == ".json")
               or (f.suffix in (".png", ".jpg") and ("results" in f.parts or f.parent in runs)))]
    _zfiles = [f for f in _zfiles if not f.name.startswith("ket_qua_yolo_")]
    if _zfiles:
        _ds0 = "_".join(sorted({t.split("|")[0].strip("[ ") for t in _found})) or "none"
        _zip = Path("/kaggle/working" if Path("/kaggle/working").exists() else ".") / \
            f"ket_qua_yolo_{_ds0}_{time.strftime('%Y%m%d_%H%M')}.zip"
        with zipfile.ZipFile(_zip, "w", zipfile.ZIP_DEFLATED) as z:
            for f in _zfiles:
                z.write(f, _arc(f))
        print(f"\nĐã gói {len(_zfiles)} file vào {_zip} ({mb(_zip)}): tải file zip này về và gửi cho Claude.")

sys.stdout = _orig
if SAVE_TXT:
    _ds = "_".join(sorted({t.split("|")[0].strip("[ ") for t in _found})) or "none"
    _out = Path("/kaggle/working" if Path("/kaggle/working").exists() else ".") / \
        f"ket_qua_yolo_{_ds}_{time.strftime('%Y%m%d_%H%M')}.txt"
    try:
        _out.write_text(_buf.getvalue(), encoding="utf-8")
        print(f"\nĐã lưu: {_out}")
    except OSError as e:
        print(f"\nKhông lưu được file txt: {e}")
