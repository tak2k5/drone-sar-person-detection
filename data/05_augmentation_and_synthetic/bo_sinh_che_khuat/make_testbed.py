"""Dựng ảnh thử 1920 x 1080 cho bộ sinh từ các lưới kiểm nhãn cũ (chỉ ảnh TRAIN): khung ảnh đầy đủ ở đầu lưới (1600 px, có vẽ
box) được phóng về 1920, xoá nét vẽ bằng inpaint, rồi dán lại ô cắt sạch (ô trái, không vẽ gì) đúng chỗ của nó.
Nhãn lấy từ nhãn sạch (NOMAD: toạ độ gốc 5472 đổi về 1920; FP: toạ độ 1920).
Chạy: python make_testbed.py <thư mục lưới fa26_audit> <nomad_lab.pkl> <fp_lab.pkl> <thư mục ra>"""
import csv, json, pickle, sys
from pathlib import Path

import cv2
import numpy as np

FRAME = (108, 1008, 0, 1600)    # y0, y1, x0, x1 của khung ảnh trong lưới
CROP = 380


def overlay_mask(bgr):
    """Điểm ảnh của nét vẽ (xanh lá, tím, đỏ, xanh dương thuần, vàng) -> mặt nạ để inpaint."""
    b, g, r = [bgr[..., i].astype(int) for i in range(3)]
    m = ((g > 180) & (r < 90) & (b < 90)) | ((r > 180) & (b > 180) & (g < 90)) | ((r > 200) & (g < 60) & (b < 60)) \
        | ((b > 200) & (r < 60) & (g < 120)) | ((r > 200) & (g > 200) & (b < 60))
    return cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8))


def find_window(frame_g, crop_g):
    """Tìm cửa sổ vuông (x, y, s) trong khung 1920 khớp nhất với ô cắt sạch: dò thô ở 1/4 rồi dò tinh."""
    best = (-2, None)
    small = cv2.resize(frame_g, (480, 270), interpolation=cv2.INTER_AREA)
    for s in list(range(96, 1081, 8)):
        t = cv2.resize(crop_g, (max(8, s // 4), max(8, s // 4)), interpolation=cv2.INTER_AREA)
        if t.shape[0] > small.shape[0] or t.shape[1] > small.shape[1]:
            continue
        r = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
        _, v, _, loc = cv2.minMaxLoc(r)
        if v > best[0]:
            best = (v, (loc[0] * 4, loc[1] * 4, s))
    v0, (x, y, s) = best
    best = (-2, None)
    for ss in range(max(64, s - 12), min(1080, s + 12) + 1, 2):
        t = cv2.resize(crop_g, (ss, ss), interpolation=cv2.INTER_AREA)
        x0, y0 = max(0, x - 24), max(0, y - 24)
        x1, y1 = min(1920, x + ss + 24), min(1080, y + ss + 24)
        reg = frame_g[y0:y1, x0:x1]
        if reg.shape[0] < ss or reg.shape[1] < ss:
            continue
        r = cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED)
        _, v, _, loc = cv2.minMaxLoc(r)
        if v > best[0]:
            best = (v, (x0 + loc[0], y0 + loc[1], ss))
    return best


def main(audit_dir, nomad_pkl, fp_pkl, out_dir):
    audit_dir, out = Path(audit_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    N = pickle.load(open(nomad_pkl, "rb"))["clean"]["train"]
    F = pickle.load(open(fp_pkl, "rb"))["clean"]["train"]
    labs = {}
    for src, d, k in (("nomad", N, 1920 / 5472), ("fp", F, 1.0)):
        by = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            labs[im["file_name"]] = (src, im, [{**a, "bbox": [v * k for v in a["bbox"]]} for a in by.get(im["id"], [])])
    rows = [r for r in csv.DictReader(open(audit_dir / "index.csv", encoding="utf-8")) if r["split"] == "train"]
    man = []
    for r in rows:
        p = audit_dir / r["file"]
        if not p.exists() or r["file_name"] not in labs:
            print("bỏ", r["file"], "(không có ảnh hoặc nhãn)")
            continue
        src, im, anns = labs[r["file_name"]]
        pan = cv2.imread(str(p))
        y0, y1, x0, x1 = FRAME
        fr = cv2.resize(pan[y0:y1, x0:x1], (1920, 1080), interpolation=cv2.INTER_CUBIC)
        fr = cv2.inpaint(fr, cv2.resize(overlay_mask(pan[y0:y1, x0:x1]), (1920, 1080), interpolation=cv2.INTER_NEAREST),
                         5, cv2.INPAINT_TELEA)
        n_rows = (pan.shape[0] - 1036 + 46) // 426
        pasted = []
        for k in range(2 * max(0, n_rows)):
            cy, cx = 1036 + 426 * (k // 2), 5 + 800 * (k % 2)
            crop = pan[cy:cy + CROP, cx:cx + CROP]
            if crop.shape[:2] != (CROP, CROP) or crop.std() < 3:
                continue
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            v, (wx, wy, s) = find_window(g, cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
            if v < 0.6:
                print(f"  {r['file']} ô {k}: khớp kém ({v:.2f}), không dán")
                continue
            fr[wy:wy + s, wx:wx + s] = cv2.resize(crop, (s, s), interpolation=cv2.INTER_CUBIC)
            pasted.append({"k": k, "ncc": round(v, 3), "xywh": [wx, wy, s, s]})
        name = Path(r["file"]).stem + ".jpg"
        cv2.imwrite(str(out / name), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        man.append({"file": name, "source": src, "orig_file_name": r["file_name"], "distance_m": im.get("distance_m"),
                    "location": im.get("location"), "actor": im.get("actor"), "seq": im.get("seq"), "pasted": pasted,
                    "anns": [{k2: a.get(k2) for k2 in ("id", "bbox", "iscrowd", "vis", "vis_raw", "pose")} for a in anns]})
        print(f"{name}: {src} {im.get('distance_m')} m, {len(anns)} box, dán {len(pasted)} ô "
              f"(ncc {[p_['ncc'] for p_ in pasted]})")
    json.dump(man, open(out / "testbed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:5])
