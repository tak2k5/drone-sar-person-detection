"""Chạy bộ sinh (P và E, cùng seed) trên ảnh thử, vẽ lưới [gốc | P | E] quanh từng người và ghi thống kê.
Chạy: python run_test.py <thư mục ảnh thử> <thư mục ra> [số bản sao mỗi ảnh]"""
import json, sys, time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fa26_occ as O  # noqa: E402

CELL = 300


def crop_cell(img_bgr, b_ref, boxes, color, label=None):
    """Ô vuông quanh box b_ref (cạnh 4 lần cạnh lớn, ít nhất 96 px), vẽ các box (x, y, w, h) màu color."""
    H, W = img_bgr.shape[:2]
    x, y, w, h = b_ref
    side = int(min(max(96, 4 * max(w, h)), H, W))
    x0 = int(min(max(0, x + w / 2 - side / 2), W - side))
    y0 = int(min(max(0, y + h / 2 - side / 2), H - side))
    c = cv2.resize(img_bgr[y0:y0 + side, x0:x0 + side], (CELL, CELL), interpolation=cv2.INTER_NEAREST if side < CELL else cv2.INTER_AREA)
    f = CELL / side
    for bb in boxes:
        bx, by, bw, bh = bb
        cv2.rectangle(c, (int((bx - x0) * f), int((by - y0) * f)), (int((bx + bw - x0) * f), int((by + bh - y0) * f)), color, 1)
    if label:
        cv2.putText(c, label, (4, CELL - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(c, label, (4, CELL - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return c


def main(tb_dir, out_dir, copies=1):
    tb, out = Path(tb_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man = json.load(open(tb / "testbed.json", encoding="utf-8"))
    rows, stats, times = [], [], {"P": [], "E": []}
    for i, m in enumerate(man):
        bgr = cv2.imread(str(tb / m["file"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        anns = [{**a, "iscrowd": a.get("iscrowd") or 0} for a in m["anns"]]
        for c in range(int(copies)):
            res = {}
            for mode in ("P", "E"):
                t = time.time()
                like = None if mode == "P" else (res["P"][2] if res["P"] else {"persons": []})   # occ-2: E ghép cặp với P
                res[mode] = O.synth(rgb, anns, source=m["source"], mode=mode, seed=(0, i, c), like=like)
                times[mode].append(time.time() - t)
            if res["P"] is None and res["E"] is None:
                print(f"{m['file']}: không người nào che được")
                continue
            for mode in ("P", "E"):
                if res[mode] is None:
                    continue
                img2, new, info = res[mode]
                for a0, a1 in zip(anns, new):
                    if a1.get("occ"):
                        stats.append({"file": m["file"], "copy": c, "mode": mode, "source": m["source"], "dist": m["distance_m"],
                                      "vis_raw_old": O.vis_raw_of(a0), "vis_raw_new": a1["vis_raw"], "vis_new": a1["vis"],
                                      "occ": a1["occ"], "area_ratio": round(a1["bbox"][2] * a1["bbox"][3] / (a0["bbox"][2] * a0["bbox"][3]), 3),
                                      "side_old": round(max(a0["bbox"][2:]), 1)})
                stats.append({"file": m["file"], "copy": c, "mode": mode, "info": info})
                if mode == "P" and c == 0:
                    small = cv2.resize(cv2.cvtColor(img2, cv2.COLOR_RGB2BGR), (960, 540), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(out / f"full_{Path(m['file']).stem}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            for j, a in enumerate(anns):
                if a.get("iscrowd"):
                    continue
                cells = [crop_cell(bgr, a["bbox"], [a["bbox"]], (0, 255, 255), f"goc vis {O.vis_raw_of(a)} {m['distance_m']}m")]
                for mode in ("P", "E"):
                    if res[mode] is None:
                        cells.append(np.zeros((CELL, CELL, 3), np.uint8))
                        continue
                    img2, new, info = res[mode]
                    b = new[j]
                    pr = next((p for p in info["persons"] if p["id"] == a.get("id")), {})
                    lab = f"{mode} vis {b.get('vis_raw')} che {b.get('occ', 0):.2f}"
                    if mode == "P" and pr:
                        lab += f" {pr.get('family', '')[:6]} {pr.get('tex', '')}"
                    cells.append(crop_cell(cv2.cvtColor(img2, cv2.COLOR_RGB2BGR), a["bbox"], [b["bbox"]], (0, 255, 0), lab))
                rows.append(np.hstack(cells))
    per = 6
    for k in range(0, len(rows), per):
        sheet = np.vstack(rows[k:k + per])
        cv2.imwrite(str(out / f"luoi_{k // per + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(stats, open(out / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    occ = [s for s in stats if "occ" in s]
    for mode in ("P", "E"):
        S = [s for s in occ if s["mode"] == mode]
        if not S:
            continue
        print(f"[{mode}] {len(S)} người bị che | thời gian trung bình {np.mean(times[mode]):.2f} s/ảnh | phần box bị che: "
              f"trung vị {np.median([s['occ'] for s in S]):.2f} (min {min(s['occ'] for s in S):.2f}, max {max(s['occ'] for s in S):.2f})")
        print(f"     mức thấy mới: {dict(Counter(s['vis_new'] for s in S))} | box mới / box cũ: trung vị "
              f"{np.median([s['area_ratio'] for s in S]):.2f}")
    fam = Counter((p.get("family"), p.get("tex"), p.get("ok")) for s in stats if "info" in s and s["mode"] == "P" for p in s["info"]["persons"])
    print("họ vật che, nguồn vân, thành công:", dict(fam))
    dis = Counter((s["mode"], p["ok"]) for s in stats if "info" in s for p in s["info"]["distractors"])
    print("vật che nền:", dict(dis))


if __name__ == "__main__":
    main(*sys.argv[1:3], *(sys.argv[3:4] or [1]))
