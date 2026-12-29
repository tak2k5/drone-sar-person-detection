# Bộ ảnh thật chung của nhóm (không dùng cho B-V1 đến B-V3): khám tập test trên Kaggle (dán vào một ô notebook Kaggle đã Add Input "real-dataset-test", không cần GPU).
# In báo cáo và ghi /kaggle/working/kham_test.zip (metadata nhỏ + báo cáo, không có ảnh) để gửi Claude.
import glob, json, os, zipfile, hashlib, collections
from pathlib import Path
import pandas as pd
from PIL import Image

roots = [Path(p).parent.parent for p in glob.glob("/kaggle/input/**/metadata/images.csv", recursive=True)]
print("Thư mục SAR_main tìm thấy:", roots)
R = roots[0]
out, rep = Path("/kaggle/working/kham_test"), []
out.mkdir(parents=True, exist_ok=True)
def say(*a):
    s = " ".join(str(x) for x in a); print(s); rep.append(s)

say("== Cây thư mục (tới 4 cấp, số file mỗi thư mục)")
for d, sub, fs in os.walk(R):
    lv = Path(d).relative_to(R).parts
    if len(lv) <= 4:
        say("  " * len(lv) + (Path(d).name or str(R)) + "/", len(fs), "file", sorted(fs)[:3])
for f in ("README.txt", "export_info.json", "metadata/build_info.json", "data.yaml"):
    if (R / f).exists():
        say(f"== {f}"); say((R / f).read_text(encoding="utf-8", errors="replace")[:4000])

im = pd.read_csv(R / "metadata/images.csv", encoding="utf-8-sig")
an = pd.read_csv(R / "metadata/annotations.csv", encoding="utf-8-sig", dtype={"visibility_raw": str})
say("== images.csv", im.shape, list(im.columns)); say(im.head(3).to_string())
say("== annotations.csv", an.shape, list(an.columns)); say(an.head(3).to_string())
say("== Số ảnh theo split x dataset"); say(pd.crosstab(im.split, im.dataset, margins=True).to_string())
say("== Số bbox theo split x dataset"); say(pd.crosstab(an.split, an.dataset, margins=True).to_string())
say("== Cỡ ảnh theo images.csv (dataset, width, height)"); say(im.groupby(["dataset", "width", "height"]).size().to_string())
t = an[an.split == "test"]
for c in ("distance_label", "visibility_4", "visibility", "status"):
    if c in t:
        say(f"== bbox test theo {c} x dataset"); say(pd.crosstab(t[c].fillna("NA"), t.dataset).to_string())
say("== Cỡ bbox test (px ảnh gốc): mô tả w, h theo dataset"); say(t.groupby("dataset")[["bbox_w", "bbox_h"]].describe().round(1).T.to_string())

im["file"] = im.dataset + "/" + im.image_path.str.replace(r"^images/", "", regex=True)
tl = [l.strip()[len("./images/"):] for l in (R / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
te = im[im.split == "test"]
say("== test.txt:", len(tl), "dòng, trùng:", len(tl) - len(set(tl)), "| khớp images.csv:", set(tl) == set(te.file),
    "| thiếu trong csv:", len(set(tl) - set(te.file)), "| thiếu trong txt:", len(set(te.file) - set(tl)))
miss_i = [f for f in te.file if not (R / "images" / f).exists()]
miss_l = [f for f in te.file if not (R / "labels" / Path(f).with_suffix(".txt")).exists()]
say("== Thiếu file ảnh:", len(miss_i), miss_i[:3], "| thiếu nhãn:", len(miss_l), miss_l[:3])
say("== Ảnh test không có bbox:", int((~te.image_id.isin(t.image_id)).sum()))

# cỡ ảnh thật trên đĩa so với csv (mẫu tới 400 ảnh, rải đều theo dataset)
smp = pd.concat([g.iloc[:: max(1, len(g) // 200)] for _, g in te.groupby("dataset")])
real, bad = collections.Counter(), []
for r in smp.itertuples():
    p = R / "images" / r.file
    if p.exists():
        w, h = Image.open(p).size
        real[(r.dataset, w, h)] += 1
        if (w, h) != (int(r.width), int(r.height)):
            bad.append((r.file, (w, h), (int(r.width), int(r.height))))
say("== Cỡ ảnh thật trên đĩa (mẫu", len(smp), "ảnh):", dict(real)); say("   khác csv:", len(bad), bad[:3])

# nhãn YOLO test so với annotations.csv
dev, nlab = [], 0
A = t.set_index("image_id")
for r in te.itertuples():
    p = R / "labels" / Path(r.file).with_suffix(".txt")
    if not p.exists():
        continue
    rows = [l.split() for l in p.read_text().splitlines() if l.strip()]
    nlab += len(rows)
    g = A.loc[[r.image_id]] if r.image_id in A.index else A.iloc[:0]
    if len(rows) != len(g):
        dev.append((r.file, len(rows), len(g)))
say("== Nhãn YOLO test:", nlab, "dòng; bbox csv test:", len(t), "| ảnh lệch số box:", len(dev), dev[:3])

# actor / video (để lọc phạm vi và chống rò rỉ)
say("== Ví dụ đường dẫn mỗi dataset:"); say(im.groupby("dataset").file.apply(lambda s: list(s.iloc[:3])).to_string())
say("== md5 metadata:", {f: hashlib.md5((R / "metadata" / f).read_bytes()).hexdigest()[:8] for f in ("images.csv", "annotations.csv")})

(out / "bao_cao.txt").write_text("\n".join(rep), encoding="utf-8")
with zipfile.ZipFile("/kaggle/working/kham_test.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(out / "bao_cao.txt", "bao_cao.txt")
    for f in ("metadata/images.csv", "metadata/annotations.csv", "metadata/build_info.json", "test.txt", "data.yaml",
              "export_info.json", "README.txt", "label_index.csv"):
        if (R / f).exists():
            z.write(R / f, f)
print("\nXONG: tải /kaggle/working/kham_test.zip (tab Output, hoặc bảng Files bên phải) gửi Claude.",
      round(os.path.getsize("/kaggle/working/kham_test.zip") / 2**20, 1), "MB")
