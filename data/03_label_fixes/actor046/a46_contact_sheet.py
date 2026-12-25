# Ô kiểm tra Actor 46: vẽ box actor (xanh) và người ngoài (đỏ) để Kiet xác nhận bằng mắt.
# Chạy trong notebook Kaggle CPU với Input = fa26-nomad (không cần dataset khác). Kết quả: 3 file a46_check_*.jpg trong /kaggle/working.
import glob, io, json, tarfile
from pathlib import Path
from PIL import Image, ImageDraw

SEL = json.loads(r"""{"Actor046/Actor046_a50/Actor046_a50_f1060.jpg": {"act": "Walking", "actor": [2806.0, 646.0, 36.0, 59.0], "avis": 90, "other": [1361.0, 2942.0, 77.0, 64.0], "ovis": 100}, "Actor046/Actor046_a50/Actor046_a50_f0446.jpg": {"act": "Hiding", "actor": [2780.0, 610.0, 23.0, 57.0], "avis": 40, "other": [1355.0, 2969.0, 67.0, 44.0], "ovis": 90}, "Actor046/Actor046_a50/Actor046_a50_f0995.jpg": {"act": "Hiding (Laying)", "actor": [2795.0, 671.0, 31.0, 22.0], "avis": 40, "other": [1363.0, 2943.0, 63.0, 63.0], "ovis": 100}, "Actor046/Actor046_a70/Actor046_a70_f0780.jpg": {"act": "Walking", "actor": [3066.0, 780.0, 20.0, 46.0], "avis": 100, "other": [1960.0, 2228.0, 36.0, 32.0], "ovis": 80}, "Actor046/Actor046_a70/Actor046_a70_f0336.jpg": {"act": "Hiding", "actor": [2986.0, 623.0, 6.0, 39.0], "avis": 10, "other": [2007.0, 2255.0, 12.0, 5.0], "ovis": 10}, "Actor046/Actor046_a70/Actor046_a70_f0944.jpg": {"act": "Hiding (Laying)", "actor": [3007.0, 793.0, 11.0, 21.0], "avis": 40, "other": [1969.0, 2233.0, 26.0, 31.0], "ovis": 50}, "Actor046/Actor046_a90/Actor046_a90_f0664.jpg": {"act": "Walking", "actor": [2732.0, 628.0, 17.0, 35.0], "avis": 80, "other": [2068.0, 1800.0, 19.0, 11.0], "ovis": 20}, "Actor046/Actor046_a90/Actor046_a90_f0345.jpg": {"act": "Hiding", "actor": [2699.0, 501.0, 10.0, 35.0], "avis": 30, "other": [2062.0, 1788.0, 19.0, 12.0], "ovis": 20}, "Actor046/Actor046_a90/Actor046_a90_f1235.jpg": {"act": "Hiding (Laying)", "actor": [2739.0, 652.0, 12.0, 11.0], "avis": 20, "other": [2092.0, 1800.0, 13.0, 5.0], "ovis": 10}}""")
S = 1920 / 5472   # toạ độ trong SEL là ảnh gốc 5472 px; ảnh đã stage có cạnh dài 1920
# Đường dẫn Kiet cung cấp: .../fa26-nomad-a035-067/fa26-nomad-a035-067/images_tar/actor046 (thư mục hoặc file .tar)
ROOT = Path("/kaggle/input/datasets/tnganhkit/fa26-nomad/fa26-nomad-a035-067/fa26-nomad-a035-067/images_tar/actor046")
print("ROOT là", "thư mục" if ROOT.is_dir() else "file" if ROOT.exists() else "KHÔNG TỒN TẠI")
READ = {}
if ROOT.is_dir():
    print("nội dung đầu:", [x.name for x in list(ROOT.iterdir())[:5]])
    for x in ROOT.rglob("*"):
        if x.suffix.lower() in (".jpg", ".jpeg", ".png"):
            READ[x.name] = x.read_bytes
        elif x.suffix == ".tar":
            t = tarfile.open(x)
            for m in t.getmembers():
                if m.isfile():
                    READ[Path(m.name).name] = (lambda t=t, m=m: t.extractfile(m).read())
elif ROOT.exists():
    t = tarfile.open(ROOT)
    for m in t.getmembers():
        if m.isfile():
            READ[Path(m.name).name] = (lambda t=t, m=m: t.extractfile(m).read())
print("số ảnh tìm thấy:", len(READ))
assert READ, "Không đọc được ảnh Actor046, gửi lại dòng in ở trên"

def crop(im, b, half=60, zoom=4):
    cx, cy = (b[0] + b[2] / 2) * S, (b[1] + b[3] / 2) * S
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    return im.crop(box).resize((2 * half * zoom, 2 * half * zoom), Image.NEAREST)

for d in (50, 70, 90):
    rows = []
    for fn, v in SEL.items():
        if f"_a{d}_" not in fn:
            continue
        im = Image.open(io.BytesIO(READ[Path(fn).name]())).convert("RGB")
        full = im.copy(); dr = ImageDraw.Draw(full)
        for key, col in (("actor", (0, 255, 0)), ("other", (255, 0, 0))):
            b = v[key]
            dr.rectangle([b[0] * S - 12, b[1] * S - 12, (b[0] + b[2]) * S + 12, (b[1] + b[3]) * S + 12], outline=col, width=3)
        full = full.resize((640, int(640 * im.height / im.width)))
        row = Image.new("RGB", (640 + 2 * 480 + 20, 504), "white"); row.paste(full, (0, 0))
        row.paste(crop(im, v["actor"]), (650, 0)); row.paste(crop(im, v["other"]), (1140, 0))
        dr = ImageDraw.Draw(row)
        dr.text((8, 486), f"{Path(fn).name} {v['act']}  ACTOR(xanh) vis={v['avis']}   OTHER(do) vis={v['ovis']}", fill=(0, 0, 0))
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height
    sheet.save(f"/kaggle/working/a46_check_{d}m.jpg", quality=80)
    print("đã ghi", f"a46_check_{d}m.jpg")
