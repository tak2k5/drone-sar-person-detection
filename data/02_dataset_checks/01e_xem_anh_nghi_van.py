# 01e · Xem bằng mắt hai nhóm ảnh nghi vấn còn lại (CPU, vài phút). Dán vào một notebook Kaggle mới.
# Input: fa26ai71-code + fa26-forestpersons + fa26-nomad. Chỉ đọc ảnh cần xem trong images_tar, không giải nén cả bộ.
# Ra (/kaggle/working):
#   fp_empty_*.jpg          20 ảnh FP không có box nào (01b: CẦN XEM image_without_annotations, 7 ảnh ở test).
#                           Có người trong ảnh -> thêm mục {"source": "fp", "file": ..., "action": "exclude_image", "why": ...}.
#   nomad_blackout_scan.csv độ sáng mọi khung của các video metadata.json ghi "Blackout" (actor 13, 14, 44, 45, 56, 60, 61).
#   nomad_blackout_*.jpg    các khung tối nhất của từng video đó, box nhãn vẽ màu xanh.
#   fixes_de_xuat.json      mục exclude_image đề xuất cho khung gần như đen mà vẫn có box (rỗng = không có gì phải sửa).
import glob, hashlib, io, json, os, sys, tarfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
_hits = sorted(glob.glob("/kaggle/input/**/fa26_common.py", recursive=True))
assert len({hashlib.md5(open(h, "rb").read()).hexdigest() for h in _hits}) == 1, f"cần đúng một bản fa26_common.py: {_hits}"
sys.path.insert(0, os.path.dirname(_hits[0]))
import fa26_common as C
IN = os.environ.get("FA26_INPUT", "/kaggle/input")
OUT = Path(C.WORK_DIR)
# metadata.json NOMAD, mục notes: (actor, độ cao) có "Blackout" (actor 10 chỉ hỏng video tham chiếu, không thuộc 5 độ cao)
BLACKOUT = [(13, 90), (14, 90), (44, 30), (45, 90), (56, 10), (56, 70), (60, 70), (61, 90)]
DARK_MEAN, FLAT_STD = 25, 8   # khung "gần như đen": độ sáng trung bình < 25/255 hoặc gần như một màu (độ lệch < 8)


def reader(st, seqs) -> dict:
    """Tên file ảnh -> hàm đọc bytes, chỉ cho các video/actor trong seqs. images_tar/<seq>.tar có thể là file .tar hoặc
    thư mục Kaggle đã giải nén sẵn."""
    R = {}

    def add_tar(p):
        t = tarfile.open(p)
        for m in t.getmembers():
            if m.isfile():
                R[Path(m.name).name] = lambda t=t, m=m: t.extractfile(m).read()
    for r in st.roots:
        for seq in seqs:
            for p in (r / "images_tar" / f"{seq}.tar", r / "images_tar" / seq):
                if p.is_file():
                    add_tar(p)
                elif p.is_dir():
                    for x in p.rglob("*"):
                        if x.suffix.lower() in (".jpg", ".jpeg", ".png"):
                            R[x.name] = x.read_bytes
                        elif x.suffix == ".tar":
                            add_tar(x)
    return R


def load(R, im):
    return Image.open(io.BytesIO(R[Path(im["file_name"]).name]())).convert("RGB")


def sheet(tiles, path, cols=2, w=960):
    """Ghép (ảnh, chú thích) thành một ảnh lưới."""
    th = [t.resize((w, int(w * t.height / t.width))) for t, _ in tiles]
    h = max(t.height for t in th) + 22
    rows = (len(th) + cols - 1) // cols
    S = Image.new("RGB", (cols * w, rows * h), "white")
    d = ImageDraw.Draw(S)
    for k, (t, (_, cap)) in enumerate(zip(th, tiles)):
        x, y = (k % cols) * w, (k // cols) * h
        S.paste(t, (x, y))
        d.text((x + 6, y + t.height + 4), cap, fill=(0, 0, 0))
    S.save(path, quality=85)
    print("  đã ghi", path.name)


# ---- 1. ForestPersons: ảnh không có box nào (đang giữ làm ảnh âm)
st = C.Staged("fp", C.find_staged("fp", IN), splits=())
empty = []
for s in ("train", "val", "test"):
    d = st.coco(s)
    has = {a["image_id"] for a in d["annotations"]}
    empty += [(s, im) for im in d["images"] if im["id"] not in has]
print(f"FP: {len(empty)} ảnh không có box nào (01b báo 20: 13 train, 7 test)")
R = reader(st, {C.safe_name(im["seq"]) for _, im in empty})
tiles = []
for s, im in empty:
    if Path(im["file_name"]).name not in R:
        print("  KHÔNG thấy ảnh", im["file_name"])
        continue
    tiles.append((load(R, im), f"{s}  {im['file_name']}"))
for k in range(0, len(tiles), 4):
    sheet(tiles[k:k + 4], OUT / f"fp_empty_{k // 4 + 1}.jpg")

# ---- 2. NOMAD: khung trong các video có "Blackout"
st = C.Staged("nomad", C.find_staged("nomad", IN), splits=())
want = {(a, d) for a, d in BLACKOUT}
ims, boxes = [], {}
for s in ("train", "val", "test"):
    d = st.coco(s)
    pick = {im["id"]: (s, im) for im in d["images"] if (im["actor"], im["distance_m"]) in want}
    ims += pick.values()
    for a in d["annotations"]:
        if a["image_id"] in pick:
            boxes.setdefault(a["image_id"], []).append(a)
R = reader(st, {f"actor{a:03d}" for a, _ in BLACKOUT})
rows, fixes = [], []
for s, im in ims:
    if Path(im["file_name"]).name not in R:
        print("  KHÔNG thấy ảnh", im["file_name"])
        continue
    g = np.asarray(load(R, im).convert("L").reduce(4), dtype=np.float32)
    bs = boxes.get(im["id"], [])
    r = {"split": s, "file": im["file_name"], "actor": im["actor"], "distance_m": im["distance_m"], "mean": round(float(g.mean()), 1),
         "std": round(float(g.std()), 1), "n_box": sum(not a["iscrowd"] for a in bs), "n_ignore": sum(bool(a["iscrowd"]) for a in bs)}
    r["dark"] = r["mean"] < DARK_MEAN or r["std"] < FLAT_STD
    rows.append(r)
    if r["dark"] and r["n_box"]:
        fixes.append({"source": "nomad", "file": im["file_name"], "action": "exclude_image",
                      "why": f"khung gần như đen (Blackout trong metadata.json; sáng {r['mean']}, lệch {r['std']}) mà vẫn có box"})
import pandas as pd
T = pd.DataFrame(rows)
T.to_csv(OUT / "nomad_blackout_scan.csv", index=False)
print("\nNOMAD, video có Blackout: độ sáng thấp nhất, số khung gần như đen / tổng khung:")
print(T.groupby(["actor", "distance_m"]).agg(khung=("file", "size"), sang_min=("mean", "min"), lech_min=("std", "min"),
                                             gan_nhu_den=("dark", "sum")).to_string())
by_id = {im["file_name"]: (s, im) for s, im in ims}
for (a, dist), g in T.groupby(["actor", "distance_m"]):
    tiles = []
    for f in g.sort_values("mean").file[:6]:
        s, im = by_id[f]
        t = load(R, im)
        dr = ImageDraw.Draw(t)
        for b in boxes.get(im["id"], []):
            x, y, w, h = b["bbox"]
            dr.rectangle([x - 10, y - 10, x + w + 10, y + h + 10], outline=(255, 255, 0) if b["iscrowd"] else (0, 255, 0), width=3)
        r = g[g.file == f].iloc[0]
        tiles.append((t, f"{Path(f).name}  sáng {r['mean']}  lệch {r['std']}  box {r['n_box']}"))
    sheet(tiles, OUT / f"nomad_blackout_a{a:03d}_{dist}m.jpg", cols=3, w=640)
json.dump(fixes, open(OUT / "fixes_de_xuat.json", "w"), ensure_ascii=False, indent=1)
print(f"\n{len(fixes)} khung gần như đen mà vẫn có box (fixes_de_xuat.json). 0 = Blackout không lọt vào nhãn, không phải sửa.")
print("XONG: gửi các file .jpg và nomad_blackout_scan.csv, fixes_de_xuat.json")
