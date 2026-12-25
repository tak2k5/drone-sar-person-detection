#!/usr/bin/env python3
"""Trích khung hình từ video drone để làm demo, phủ đủ ngữ cảnh (độ cao, cảnh nền, ánh sáng) và đúng định dạng lúc train.

Cách chọn (chạy hoàn toàn tự động, chỉ cần OpenCV + numpy):
  1. Lấy ứng viên mỗi --buoc-giay giây (mặc định 0,5 s).
  2. Bỏ khung nhoè (drone quay/rung) và khung quá tối/cháy sáng.
  3. Bỏ khung gần như trùng khung trước (drone đứng yên).
  4. Chia khung thành nhóm: theo độ cao nếu có file .SRT của DJI hoặc file độ cao tự ghi (--do-cao),
     không có thì theo đoạn thời gian của chuyến bay.
  5. Trong mỗi nhóm chọn các khung KHÁC NHAU NHẤT về màu và bố cục (farthest point sampling), nên cảnh rừng/đồng/
     đường/bóng râm đều có mặt, không bị 20 khung giống nhau.
  6. Lưu khung ở cạnh dài 1920 px, giữ nguyên tỉ lệ (giống ảnh train: NOMAD 5472x3078 và ForestPersons đều đưa về
     1920x1080, model suy luận ở imgsz 1920). KHÔNG cắt nhỏ (crop 960 chỉ dùng khi train để vừa GPU).

Đầu ra trong --out:
  khung/*.jpg              khung đã chọn (cạnh dài 1920, JPEG q95)
  khung_goc/*.png          (nếu --giu-goc) cùng khung ở độ phân giải gốc
  khung_da_chon.csv        thông tin từng khung + cột trống để ghi tay (có người?, che khuất, bối cảnh, ánh sáng)
  bang_tom_tat.jpg         ảnh lưới thu nhỏ tất cả khung đã chọn để xem nhanh độ phủ
  thong_tin_video.json     độ phân giải, fps, thời lượng, cảnh báo

Ví dụ:
  python trich_khung.py video1.mp4 video2.mp4 --out demo_khung --so-khung 60
  python trich_khung.py DJI_0012.MP4 --out demo_khung            # tự đọc DJI_0012.SRT nếu có
  python trich_khung.py bay.mp4 --do-cao do_cao.csv --out demo   # do_cao.csv: bat_dau_s,ket_thuc_s,do_cao_m
  python trich_khung.py bay.mp4 --tat-ca --buoc-giay 1 --out deu # lấy đều 1 khung/giây (chỉ lọc nhoè), không chọn lọc
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

CANH_TRAIN = 1920
# Nhóm độ cao (m) -> tên nhóm. Mốc gần các độ cao của NOMAD (10/30/50/70/90 m); 10–50 m là vùng chính của đề tài.
MOC_DO_CAO = [(0, 15, "~10m"), (15, 25, "~20m"), (25, 35, "~30m"), (35, 45, "~40m"), (45, 60, "~50m"),
              (60, 80, "~70m"), (80, 1e9, "~90m+")]


# ----------------------------------------------------------------------------------------------- độ cao (SRT / CSV)
def _giay(t: str) -> float:
    h, m, s = t.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def doc_srt(p: Path) -> list[tuple[float, float, float]]:
    """Đọc phụ đề DJI: trả [(bắt đầu s, kết thúc s, độ cao m)]. Hỗ trợ 'rel_alt: 30.1', 'altitude: 30.1', 'H 30.0m'."""
    txt = p.read_text(encoding="utf-8", errors="ignore")
    out = []
    for blk in re.split(r"\n\s*\n", txt):
        m = re.search(r"(\d+:\d+:\d+[,.]\d+)\s*-->\s*(\d+:\d+:\d+[,.]\d+)", blk)
        if not m:
            continue
        a = (re.search(r"rel_alt\s*[:=]\s*(-?[\d.]+)", blk) or re.search(r"\bH\s+(-?[\d.]+)\s*m", blk)
             or re.search(r"altitude\s*[:=]\s*(-?[\d.]+)", blk))
        if a:
            out.append((_giay(m.group(1)), _giay(m.group(2)), float(a.group(1))))
    return out


def doc_csv_do_cao(p: Path) -> list[tuple[float, float, float]]:
    out = []
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            if not r or not re.match(r"^\s*-?[\d.]+\s*$", r[0]):
                continue  # bỏ dòng tiêu đề
            out.append((float(r[0]), float(r[1]), float(r[2])))
    return out


def do_cao_luc(bang, t: float):
    for a, b, h in bang:
        if a <= t < b:
            return h
    return None


def nhom_do_cao(h) -> str:
    if h is None:
        return "khong_ro"
    for a, b, ten in MOC_DO_CAO:
        if a <= h < b:
            return ten
    return "khong_ro"


# ----------------------------------------------------------------------------------------------- đặc trưng khung
def dac_trung(frame: np.ndarray) -> dict:
    """Đặc trưng rẻ trên ảnh thu nhỏ. Độ nét đo ở chiều rộng 640 để so được giữa video 1080p và 4K."""
    h, w = frame.shape[:2]
    nho = cv2.resize(frame, (640, max(1, round(640 * h / w))), interpolation=cv2.INTER_AREA)
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    net = float(cv2.Laplacian(xam, cv2.CV_64F).var())
    sang = float(xam.mean())
    hsv = cv2.cvtColor(nho, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    hist = hist / max(hist.sum(), 1)
    bo_cuc = cv2.resize(xam, (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    bo_cuc = (bo_cuc - bo_cuc.mean()) / (bo_cuc.std() + 1e-6)
    # màu (128 chiều, tổng 1) và bố cục (144 chiều, chuẩn hoá) cân bằng xấp xỉ bằng hệ số
    vec = np.concatenate([np.sqrt(hist) * 2.0, bo_cuc / 12.0]).astype(np.float32)
    thu_nho = cv2.resize(frame, (320, max(1, round(320 * h / w))), interpolation=cv2.INTER_AREA)
    return {"net": net, "sang": sang, "vec": vec, "thu_nho": thu_nho}


def farthest_point(vecs: np.ndarray, k: int, bat_dau: int) -> list[int]:
    if k >= len(vecs):
        return list(range(len(vecs)))
    chon = [bat_dau]
    d = np.linalg.norm(vecs - vecs[bat_dau], axis=1)
    while len(chon) < k:
        j = int(np.argmax(d))
        chon.append(j)
        d = np.minimum(d, np.linalg.norm(vecs - vecs[j], axis=1))
    return chon


def chia_chi_tieu(sizes: dict[str, int], tong: int) -> dict[str, int]:
    """Chia đều số khung cho các nhóm (nhóm nhỏ lấy hết, phần dư chia cho nhóm còn lại)."""
    con = {g: n for g, n in sizes.items() if n > 0}
    out = {g: 0 for g in sizes}
    tong = min(tong, sum(con.values()))
    while tong > 0 and con:
        moi = max(1, tong // len(con))
        for g in sorted(con, key=lambda g: con[g]):
            lay = min(moi, con[g], tong)
            out[g] += lay
            con[g] -= lay
            tong -= lay
            if tong == 0:
                break
        con = {g: n for g, n in con.items() if n > 0}
    return out


def doi_canh(frame: np.ndarray, canh: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if canh <= 0 or max(h, w) <= canh:
        return frame  # không phóng to: phóng to làm người mờ mà không thêm chi tiết
    s = canh / max(h, w)
    return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------------------------- chính
def quet_video(path: Path, buoc_giay: float, bang_cao, tu: float = 0.0, den: float = 0.0) -> tuple[list[dict], dict]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Không mở được video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    buoc = max(1, round(buoc_giay * fps))
    tin = {"video": str(path), "rong": w, "cao": h, "fps": round(fps, 3), "so_khung": n,
           "thoi_luong_s": round(n / fps, 1) if n else None, "buoc_khung": buoc, "canh_bao": []}
    if max(w, h) < CANH_TRAIN:
        tin["canh_bao"].append(
            f"Video {w}x{h} nhỏ hơn 1920: khung lưu giữ nguyên cỡ. Khi suy luận ở imgsz 1920, Ultralytics tự phóng "
            f"khung lên x{CANH_TRAIN / max(w, h):.1f} nên cỡ người (px) tương đương video 1920, nhưng ảnh mờ hơn (ít "
            f"chi tiết hơn). Nếu được, dùng file gốc từ máy quay/drone, không dùng bản đã gửi qua Zalo/Messenger.")
    if abs(w / h - 16 / 9) > 0.02:
        tin["canh_bao"].append(f"Tỉ lệ khung {w}:{h} khác 16:9 của ảnh train; vẫn giữ nguyên tỉ lệ, không kéo méo.")
    ung_vien, i = [], 0
    while True:
        t = i / fps
        if den and t > den:
            break
        if i % buoc == 0 and t >= tu:
            ok, fr = cap.read()
            if not ok:
                break
            d = dac_trung(fr)
            d.update(video=path, frame=i, t=t, cao_m=do_cao_luc(bang_cao, t) if bang_cao else None)
            ung_vien.append(d)
        else:
            if not cap.grab():
                break
        i += 1
    cap.release()
    if not n:
        tin["so_khung"], tin["thoi_luong_s"] = i, round(i / fps, 1)
    return ung_vien, tin


def loc(ung_vien: list[dict], nguong_nhoe: float, nguong_trung: float, giu_moi: float) -> tuple[list[dict], dict]:
    if not ung_vien:
        return [], {}
    med = float(np.median([u["net"] for u in ung_vien]))
    giu, dem = [], {"nhoe": 0, "toi_chay": 0, "trung": 0}
    for u in ung_vien:
        if u["net"] < nguong_nhoe * med:
            dem["nhoe"] += 1
            continue
        if not 20 <= u["sang"] <= 235:
            dem["toi_chay"] += 1
            continue
        if (giu and giu[-1]["video"] == u["video"] and np.linalg.norm(u["vec"] - giu[-1]["vec"]) < nguong_trung
                and not (giu_moi and u["t"] - giu[-1]["t_slot"] >= giu_moi)):
            # drone đứng yên nhưng người vẫn đi lại: --giu-moi-giay giữ lại ít nhất 1 khung mỗi N giây
            # gần như trùng khung trước: giữ khung nét hơn
            dem["trung"] += 1
            if u["net"] > giu[-1]["net"]:
                u["t_slot"] = giu[-1]["t_slot"]
                giu[-1] = u
            continue
        u["t_slot"] = u["t"]
        giu.append(u)
    dem["do_net_trung_vi"] = round(med, 1)
    return giu, dem


def nhom_khung(khung: list[dict], so_doan: int) -> None:
    co_cao = any(k["cao_m"] is not None for k in khung)
    for k in khung:
        if co_cao:
            k["nhom"] = nhom_do_cao(k["cao_m"])
        else:  # theo đoạn thời gian của từng video
            vid = [x for x in khung if x["video"] == k["video"]]
            t0, t1 = vid[0]["t"], vid[-1]["t"] + 1e-6
            k["nhom"] = f"{k['video'].stem}_doan{1 + int(so_doan * (k['t'] - t0) / (t1 - t0)):02d}"


def luu(chon: list[dict], out: Path, canh: int, giu_goc: bool) -> None:
    (out / "khung").mkdir(parents=True, exist_ok=True)
    if giu_goc:
        (out / "khung_goc").mkdir(parents=True, exist_ok=True)
    theo_video: dict[Path, list[dict]] = {}
    for k in chon:
        theo_video.setdefault(k["video"], []).append(k)
    for vid, ds in theo_video.items():
        can = {k["frame"]: k for k in ds}
        cap = cv2.VideoCapture(str(vid))
        i, cuoi = 0, max(can)
        while i <= cuoi:  # đọc tuần tự: chính xác từng khung (set POS_FRAMES có thể lệch với H.264/H.265)
            if i in can:
                ok, fr = cap.read()
                if not ok:
                    break
                k = can[i]
                mm, ss = divmod(k["t"], 60)
                ten = f"{vid.stem}_t{int(mm):02d}m{ss:04.1f}s_f{i:06d}"
                if k["cao_m"] is not None:
                    ten += f"_h{k['cao_m']:.0f}m"
                ra = doi_canh(fr, canh)
                cv2.imwrite(str(out / "khung" / f"{ten}.jpg"), ra, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if giu_goc:
                    cv2.imwrite(str(out / "khung_goc" / f"{ten}.png"), fr)
                k.update(file=f"khung/{ten}.jpg", rong_ra=ra.shape[1], cao_ra=ra.shape[0],
                         rong_goc=fr.shape[1], cao_goc=fr.shape[0])
            elif not cap.grab():
                break
            i += 1
        cap.release()


def bang_tom_tat(chon: list[dict], p: Path, cot: int = 6) -> None:
    if not chon:
        return
    o_w, o_h = 320, 180 + 24
    hang = math.ceil(len(chon) / cot)
    tam = np.full((hang * o_h, cot * o_w, 3), 255, np.uint8)
    for n, k in enumerate(chon):
        r, c = divmod(n, cot)
        tn = k["thu_nho"]
        tn = cv2.resize(tn, (320, 180), interpolation=cv2.INTER_AREA) if tn.shape[:2] != (180, 320) else tn
        tam[r * o_h:r * o_h + 180, c * o_w:(c + 1) * o_w] = tn
        nhan = f"#{n + 1} {k['t']:.1f}s {k['nhom']}"
        cv2.putText(tam, nhan[:40], (c * o_w + 4, r * o_h + 198), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                    cv2.LINE_AA)
    cv2.imwrite(str(p), tam, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--so-khung", type=int, default=60, help="tổng số khung muốn chọn (mặc định 60)")
    ap.add_argument("--buoc-giay", type=float, default=0.5, help="khoảng cách giữa 2 ứng viên (giây)")
    ap.add_argument("--canh-dai", type=int, default=CANH_TRAIN, help="cạnh dài ảnh ra (0 = giữ gốc). Mặc định 1920")
    ap.add_argument("--do-cao", type=Path, help="CSV độ cao tự ghi: bat_dau_s,ket_thuc_s,do_cao_m (1 video)")
    ap.add_argument("--so-doan", type=int, default=6, help="số đoạn thời gian/video khi không có độ cao")
    ap.add_argument("--nguong-nhoe", type=float, default=0.35, help="bỏ khung có độ nét < x * trung vị")
    ap.add_argument("--nguong-trung", type=float, default=0.25, help="khoảng cách đặc trưng coi là trùng")
    ap.add_argument("--tu", type=float, default=0.0, help="chỉ lấy từ giây này (bỏ đoạn cất cánh...)")
    ap.add_argument("--den", type=float, default=0.0, help="chỉ lấy đến giây này (0 = hết video)")
    ap.add_argument("--giu-moi-giay", type=float, default=2.0,
                    help="dù khung giống khung trước vẫn giữ ít nhất 1 khung mỗi N giây (0 = tắt)")
    ap.add_argument("--tat-ca", action="store_true", help="lưu mọi khung qua bộ lọc nhoè (không chọn đa dạng)")
    ap.add_argument("--giu-goc", action="store_true", help="lưu thêm khung ở độ phân giải gốc (PNG)")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    tat_ca, thong_tin = [], []
    for v in a.video:
        bang = None
        if a.do_cao:
            bang = doc_csv_do_cao(a.do_cao)
        else:
            for duoi in (".SRT", ".srt"):
                if v.with_suffix(duoi).exists():
                    bang = doc_srt(v.with_suffix(duoi))
                    break
        uv, tin = quet_video(v, a.buoc_giay, bang, a.tu, a.den)
        tin["nguon_do_cao"] = ("csv" if a.do_cao else "srt") if bang else "khong_co"
        tin["so_ung_vien"] = len(uv)
        thong_tin.append(tin)
        tat_ca += uv
        print(f"[{v.name}] {tin['rong']}x{tin['cao']} {tin['fps']} fps {tin['thoi_luong_s']} s, "
              f"{len(uv)} ứng viên, độ cao: {tin['nguon_do_cao']}")
        for c in tin["canh_bao"]:
            print("  CẢNH BÁO:", c)

    giu, dem = loc(tat_ca, a.nguong_nhoe, a.nguong_trung, a.giu_moi_giay)
    print(f"Lọc: bỏ {dem.get('nhoe', 0)} nhoè, {dem.get('toi_chay', 0)} tối/cháy sáng, {dem.get('trung', 0)} trùng; "
          f"còn {len(giu)}")
    nhom_khung(giu, a.so_doan)

    if a.tat_ca:
        chon = giu
    else:
        nhom: dict[str, list[dict]] = {}
        for k in giu:
            nhom.setdefault(k["nhom"], []).append(k)
        chi = chia_chi_tieu({g: len(ds) for g, ds in nhom.items()}, a.so_khung)
        chon = []
        for g, ds in nhom.items():
            if not chi[g]:
                continue
            V = np.stack([k["vec"] for k in ds])
            idx = farthest_point(V, chi[g], int(np.argmax([k["net"] for k in ds])))
            chon += [ds[j] for j in idx]
        chon.sort(key=lambda k: (str(k["video"]), k["frame"]))

    luu(chon, a.out, a.canh_dai, a.giu_goc)
    with open(a.out / "khung_da_chon.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["stt", "file", "video", "khung", "giay", "do_cao_m", "nhom", "do_net", "do_sang",
                     "rong_goc", "cao_goc", "rong_ra", "cao_ra",
                     "co_nguoi(c/k)", "so_nguoi", "che_khuat(khong/mot_phan/nang)",
                     "boi_canh(rung/tan_cay/dong_co/duong/nuoc/khac)", "anh_sang(nang/ram/chieu)",
                     "tu_the(dung/ngoi/nam)", "ghi_chu"])
        for n, k in enumerate(chon, 1):
            wr.writerow([n, k.get("file", ""), k["video"].name, k["frame"], round(k["t"], 2),
                         "" if k["cao_m"] is None else round(k["cao_m"], 1), k["nhom"], round(k["net"], 1),
                         round(k["sang"], 1), k.get("rong_goc", ""), k.get("cao_goc", ""), k.get("rong_ra", ""),
                         k.get("cao_ra", ""), "", "", "", "", "", "", ""])
    bang_tom_tat(chon, a.out / "bang_tom_tat.jpg")
    dem_nhom: dict[str, int] = {}
    for k in chon:
        dem_nhom[k["nhom"]] = dem_nhom.get(k["nhom"], 0) + 1
    json.dump({"video": thong_tin, "loc": dem, "so_khung_chon": len(chon), "theo_nhom": dem_nhom,
               "tham_so": {k: str(v) for k, v in vars(a).items()}},
              open(a.out / "thong_tin_video.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Đã lưu {len(chon)} khung vào {a.out / 'khung'}; theo nhóm: {dem_nhom}")
    print(f"Xem nhanh: {a.out / 'bang_tom_tat.jpg'}; ghi tay ngữ cảnh vào {a.out / 'khung_da_chon.csv'}")


if __name__ == "__main__":
    main()
