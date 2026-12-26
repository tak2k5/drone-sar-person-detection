# So sánh cùng một khung NOMAD ở dataset nhánh B và ở team real dataset, used by the baselines (Kaggle, Input: fa26-nomad + real-dataset-test; không cần GPU).
# Ảnh test của team real dataset chỉ có actor 86-100, nên mặc định lấy một khung test; đổi NAME nếu muốn.
import glob, os, tarfile
import numpy as np
from PIL import Image, JpegImagePlugin
NAMES = ["Actor086_a10_f0001.jpg", "Actor090_a50_f0001.jpg", "Actor100_a90_f0001.jpg"]

def q_est(im):
    """Ước lượng chất lượng JPEG (thang libjpeg) từ bảng lượng tử độ sáng."""
    q = getattr(im, "quantization", None)
    if not q:
        return None
    std = np.array([16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,
                    24,35,55,64,81,104,113,92,49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99], float)
    t = np.array(q[0], float)
    s = np.median(t * 100 / std)
    return round(100 - s / 2 if s <= 100 else 5000 / s, 1)

for name in NAMES:
    fs = sorted(set(glob.glob(f"/kaggle/input/**/{name}", recursive=True)))
    # ảnh NOMAD của Kiet nằm trong images_tar/<seq>.tar (fa26-nomad*): lấy khung cùng tên ra /kaggle/working/so_sanh/
    seq, actor = name.rsplit("_f", 1)[0], name.split("_")[0]
    for t in sorted(glob.glob("/kaggle/input/**/images_tar/*.tar", recursive=True)):
        if os.path.isfile(t) and os.path.basename(t)[:-4] in (seq, actor):
            with tarfile.open(t) as tf:
                for m in tf:
                    if m.isfile() and m.name.endswith(name):
                        dst = f"/kaggle/working/so_sanh/kiet_{name}"
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        with tf.extractfile(m) as a, open(dst, "wb") as b:
                            b.write(a.read())
                        fs.append(dst)
                        print("  lấy từ", t, "->", m.name)
                        break
    if len(fs) < 2:
        print("  Không thấy bản của Kiet. Input đang có:", sorted({p.split("/")[-1] for p in glob.glob("/kaggle/input/*/*") + glob.glob("/kaggle/input/datasets/*/*")}))
        print("  tar NOMAD tìm thấy (10 cái đầu):", sorted(glob.glob("/kaggle/input/**/images_tar/*.tar", recursive=True))[:10])
    print("==", name, len(fs), "file")
    arr = {}
    for f in fs:
        im = Image.open(f)
        sub = JpegImagePlugin.get_sampling(im) if im.format == "JPEG" else None
        a = np.asarray(im.convert("L"), float)
        lap = (a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]).var()
        arr[f] = np.asarray(im.convert("RGB"), float)
        print(f"  {f}\n    {os.path.getsize(f) / 1024:.0f} kB | {im.size} | chất lượng JPEG ~{q_est(im)} | "
              f"subsampling {({0: '4:4:4', 1: '4:2:2', 2: '4:2:0'}).get(sub, sub)} | progressive {bool(im.info.get('progressive'))} | "
              f"độ nét (var Laplacian) {lap:.0f}")
    if len(arr) == 2:
        a, b = arr.values()
        if a.shape == b.shape:
            mse = ((a - b) ** 2).mean()
            print(f"  PSNR giữa hai bản: {10 * np.log10(255 ** 2 / max(mse, 1e-9)):.1f} dB (>40 dB: gần như cùng ảnh, chỉ khác nén)")
