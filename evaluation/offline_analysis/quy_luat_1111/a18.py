import pandas as pd, numpy as np, cv2, json, os, glob
M = pd.read_csv("z1/muc_luc.csv.gz", low_memory=False)
F = M[M.cat == "crop_bao_nham_val"].copy()
F["actor"] = F.file_name.str.extract(r"Actor(\d+)")[0].astype(int); F["dist"] = F.file_name.str.extract(r"_a(\d+)_")[0].astype(int)
have = {p.split("khung_nomad_val/")[1] for p in glob.glob("z1/khung_nomad_val/**/*.jpg", recursive=True)}
F["have"] = F.file_name.isin(have)
tiles = []
for (a, d, minscore) in [(83, 50, 0.6), (61, 30, 0.55), (78, 30, 0.55), (78, 70, 0.5), (78, 90, 0.5), (19, 10, 0.6), (76, 30, 0.6), (76, 90, 0.5), (69, 70, 0.4), (83, 70, 0.4), (61, 10, 0.3), (61, 70, 0.3)]:
    g = F[(F.actor == a) & (F.dist == d) & F.have].sort_values("score", ascending=False)
    if not len(g): print("no frame", a, d); continue
    r = g.iloc[0]; x, y, w, h = json.loads(r.bbox)
    im = cv2.imread("z1/khung_nomad_val/" + r.file_name)
    S = 160; cx, cy = int(x + w / 2), int(y + h / 2)
    x0, y0 = max(0, min(1920 - S, cx - S // 2)), max(0, min(1080 - S, cy - S // 2))
    c = im[y0:y0 + S, x0:x0 + S].copy(); c = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    bx, by = int((x - x0) * 3), int((y - y0) * 3)
    cv2.rectangle(c, (bx - 6, by - 6), (bx + int(w * 3) + 6, by + int(h * 3) + 6), (0, 0, 255), 1)
    cv2.rectangle(c, (0, 0), (c.shape[1], 16), (0, 0, 0), -1); cv2.putText(c, f"A{a} {d}m {r.score:.2f} n={len(F[(F.actor==a)&(F.dist==d)])} {os.path.basename(r.file_name)[-9:-4]}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(c)
ncol = 4; h, w = tiles[0].shape[:2]; nrow = (len(tiles) + ncol - 1) // ncol
S_ = np.zeros((nrow * h, ncol * w, 3), np.uint8)
for i, t in enumerate(tiles): S_[(i // ncol) * h:(i // ncol + 1) * h, (i % ncol) * w:(i % ncol + 1) * w] = t
cv2.imwrite("sheets/fa_native.jpg", S_, [cv2.IMWRITE_JPEG_QUALITY, 92]); print(S_.shape)
