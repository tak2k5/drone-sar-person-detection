#!/usr/bin/env python3
"""Chạy model phát hiện người trên video drone hoặc thư mục khung ảnh, xuất video/ảnh có khung + đo tốc độ.

Tiền xử lý giống lúc chấm điểm trong báo cáo: đưa khung về cạnh dài 1920 (INTER_AREA, giữ tỉ lệ), suy luận cả khung
ở imgsz 1920, KHÔNG cắt ô (tiling/SAHI chưa được thầy duyệt). Nhiều file .pt = ghép kiểu WBF như hệ B-V3
(cùng thuật toán fuse_views của fa26_common: IoU 0,55, trọng số bằng nhau; box chỉ một model thấy bị hạ điểm).

Vì người ở 30–90 m chỉ cao 10–25 px, mỗi khung có thêm dải "phóng to" ở dưới: cắt quanh các box điểm cao nhất
và phóng to để người xem thấy được (chỉ để hiển thị, model vẫn chạy trên khung đầy đủ).

Ví dụ:
  python chay_demo.py --weights best.pt --nguon video.mp4 --out ket_qua --buoc 2
  python chay_demo.py --weights m1.pt m2.pt m3.pt m4.pt --nguon demo_khung/khung --out ket_qua_v3
  python chay_demo.py --weights best.pt --nguon video.mp4 --out ket_qua --lat   # thêm ảnh lật (chậm gấp đôi)
Đầu ra: video_demo.mp4 hoặc anh_demo/*.jpg, phat_hien.csv (từng box), toc_do.json (ms/khung, FPS, thiết bị).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

DUOI_ANH = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def doi_canh(fr: np.ndarray, canh: int) -> tuple[np.ndarray, float]:
    h, w = fr.shape[:2]
    if canh <= 0 or max(h, w) <= canh:
        return fr, 1.0
    s = canh / max(h, w)
    return cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def _iou(b, B):
    x0, y0 = np.maximum(b[0], B[:, 0]), np.maximum(b[1], B[:, 1])
    x1, y1 = np.minimum(b[2], B[:, 2]), np.minimum(b[3], B[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / np.maximum((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter, 1e-9)


def fuse_views(views, iou_thr=0.55, top=100):
    """Bản sao fuse_views của fa26_common (WBF, Solovyev và cộng sự 2021), trọng số bằng nhau."""
    items = []
    for v, (xy, sc) in enumerate(views):
        items += [(float(s), v, np.asarray(b, np.float64)) for b, s in zip(xy, sc)]
    items.sort(key=lambda t: -t[0])
    F, S, B, V = np.zeros((0, 4)), [], [], []
    for s, v, b in items:
        j = -1
        if len(F):
            io = _iou(b, F)
            for k in np.argsort(-io, kind="stable"):
                if io[k] < iou_thr:
                    break
                if v not in V[k]:
                    j = int(k)
                    break
        if j < 0:
            S.append(s), B.append(b * s), V.append({v})
            F = np.vstack([F, b[None]])
        else:
            S[j] += s
            B[j] = B[j] + b * s
            V[j].add(v)
            F[j] = B[j] / S[j]
    sc = np.asarray(S) / len(views)
    o = np.argsort(-sc, kind="stable")[:top]
    return F[o], sc[o]


class BoPhatHien:
    def __init__(self, weights, imgsz, device, lat, conf_trong):
        from ultralytics import YOLO
        import torch
        self.models = [YOLO(str(w)) for w in weights]
        self.imgsz, self.lat, self.conf = imgsz, lat, conf_trong
        self.device = device if device else (0 if torch.cuda.is_available() else "cpu")
        self.half = self.device != "cpu"
        self.ten_thiet_bi = torch.cuda.get_device_name(0) if self.device != "cpu" else "CPU"

    def _mot(self, m, fr):
        kw = {"half": True} if self.half else {}
        r = m.predict(fr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False, max_det=300, **kw)[0]
        b = r.boxes
        keep = (b.cls.cpu().numpy() == 0)  # lớp person
        return b.xyxy.cpu().numpy()[keep], b.conf.cpu().numpy()[keep]

    def __call__(self, fr):
        views = []
        for m in self.models:
            views.append(self._mot(m, fr))
            if self.lat:
                xy, sc = self._mot(m, fr[:, ::-1].copy())
                w = fr.shape[1]
                xy = xy.copy()
                xy[:, [0, 2]] = w - xy[:, [2, 0]]
                views.append((xy, sc))
        if len(views) == 1:
            return views[0]
        return fuse_views(views)


def ve(fr, xy, sc, nguong, ms, n_khung_nhan, so_phong=6):
    out = fr.copy()
    giu = sc >= nguong
    xy, sc = xy[giu], sc[giu]
    for b, s in zip(xy, sc):
        x0, y0, x1, y1 = map(int, b)
        mau = (0, 255, 255) if s >= 0.5 else (0, 165, 255)
        cv2.rectangle(out, (x0, y0), (x1, y1), mau, 2)
        cv2.putText(out, f"{s:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mau, 1, cv2.LINE_AA)
    h, w = out.shape[:2]
    # dải phóng to các box điểm cao nhất (chỉ để xem)
    o = 200
    dai = np.zeros((o, w, 3), np.uint8)
    for n, (b, s) in enumerate(list(zip(xy, sc))[:min(so_phong, w // o)]):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        r = max(24, 1.6 * max(b[2] - b[0], b[3] - b[1]))
        x0, y0 = int(max(0, cx - r)), int(max(0, cy - r))
        x1, y1 = int(min(w, cx + r)), int(min(h, cy + r))
        cat = fr[y0:y1, x0:x1]
        if cat.size == 0:
            continue
        cat = cv2.resize(cat, (o, o), interpolation=cv2.INTER_CUBIC)
        bx0, by0 = int((b[0] - x0) * o / (x1 - x0)), int((b[1] - y0) * o / (y1 - y0))
        bx1, by1 = int((b[2] - x0) * o / (x1 - x0)), int((b[3] - y0) * o / (y1 - y0))
        cv2.rectangle(cat, (bx0, by0), (bx1, by1), (0, 255, 255), 1)
        cv2.putText(cat, f"{s:.2f} {int(b[3] - b[1])}px", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        dai[:, n * o:(n + 1) * o] = cat
    chu = f"nguoi: {len(sc)}  | {ms:.0f} ms/khung ({1000 / max(ms, 1e-6):.1f} FPS) | {n_khung_nhan}"
    cv2.rectangle(out, (0, 0), (min(w, 16 + 11 * len(chu)), 34), (0, 0, 0), -1)
    cv2.putText(out, chu, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([out, dai]), xy, sc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True, type=Path)
    ap.add_argument("--nguon", required=True, type=Path, help="video hoặc thư mục ảnh")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, default=1920, help="kích thước suy luận (báo cáo nhánh B dùng 1920)")
    ap.add_argument("--canh-dai", type=int, default=1920, help="đưa khung về cạnh dài này trước khi suy luận")
    ap.add_argument("--nguong", type=float, default=0.25, help="ngưỡng điểm để VẼ box (cố định trước khi demo)")
    ap.add_argument("--conf-trong", type=float, default=0.05, help="ngưỡng trong của model trước khi ghép")
    ap.add_argument("--buoc", type=int, default=1, help="video: chạy 1 trên mỗi N khung (video ra fps/N)")
    ap.add_argument("--toi-da", type=int, default=0, help="video: dừng sau N khung đã chạy (0 = hết video)")
    ap.add_argument("--lat", action="store_true", help="thêm lượt ảnh lật ngang rồi ghép (chậm gấp đôi)")
    ap.add_argument("--device", default=None, help="0, 1, cpu... (mặc định GPU nếu có)")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    det = BoPhatHien(a.weights, a.imgsz, a.device, a.lat, a.conf_trong)
    rows, times = [], []

    def xu_ly(fr, ten):
        nho, _ = doi_canh(fr, a.canh_dai)
        t0 = time.perf_counter()
        xy, sc = det(nho)
        ms = (time.perf_counter() - t0) * 1000
        times.append(ms)
        anh, xy_v, sc_v = ve(nho, xy, sc, a.nguong, ms, ten)
        for b, s in zip(xy_v, sc_v):
            rows.append([ten, *[round(float(x), 1) for x in b], round(float(s), 4), round(float(b[3] - b[1]), 1)])
        return anh

    if a.nguon.is_dir():
        anh_ds = sorted(p for p in a.nguon.iterdir() if p.suffix.lower() in DUOI_ANH)
        (a.out / "anh_demo").mkdir(exist_ok=True)
        for p in anh_ds:
            fr = cv2.imread(str(p))
            if fr is None:
                continue
            cv2.imwrite(str(a.out / "anh_demo" / (p.stem + ".jpg")), xu_ly(fr, p.name), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Đã lưu {len(anh_ds)} ảnh vào {a.out / 'anh_demo'}")
    else:
        cap = cv2.VideoCapture(str(a.nguon))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        wr, i, n = None, 0, 0
        while True:
            if i % a.buoc:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, fr = cap.read()
            if not ok:
                break
            anh = xu_ly(fr, f"khung {i} ({i / fps:.1f}s)")
            if wr is None:
                wr = cv2.VideoWriter(str(a.out / "video_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / a.buoc, (anh.shape[1], anh.shape[0]))
            wr.write(anh)
            i, n = i + 1, n + 1
            if n % 50 == 0:
                print(f"  {n} khung, {np.mean(times[-50:]):.0f} ms/khung")
            if a.toi_da and n >= a.toi_da:
                break
        cap.release()
        if wr:
            wr.release()
        print(f"Đã lưu {a.out / 'video_demo.mp4'} ({n} khung)")

    with open(a.out / "phat_hien.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["khung", "x0", "y0", "x1", "y1", "diem", "cao_px"])
        w.writerows(rows)
    t = np.array(times[1:] if len(times) > 1 else times)  # bỏ khung đầu (khởi động GPU)
    tom = {"thiet_bi": det.ten_thiet_bi, "so_model": len(a.weights), "lat": a.lat, "imgsz": a.imgsz,
           "so_khung": len(times), "ms_trung_binh": round(float(t.mean()), 1) if len(t) else None,
           "ms_p90": round(float(np.percentile(t, 90)), 1) if len(t) else None,
           "fps": round(1000 / float(t.mean()), 2) if len(t) else None,
           "nguong_ve": a.nguong, "weights": [str(w) for w in a.weights]}
    json.dump(tom, open(a.out / "toc_do.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Tốc độ:", tom)


if __name__ == "__main__":
    main()
