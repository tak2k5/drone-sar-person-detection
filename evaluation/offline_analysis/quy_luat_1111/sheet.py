import pandas as pd, numpy as np, cv2, json, sys
def sheet(rows, root, out, ncol=10, scale=2, label=lambda r: "", draw_box=True, title=None):
    tiles = []
    for _, r in rows.iterrows():
        a = cv2.imread(f"{root}/{r['crop']}")
        if a is None: continue
        a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if draw_box and isinstance(r.get("bbox_in_crop"), str):
            x, y, w, h = [v * scale for v in json.loads(r["bbox_in_crop"])]
            # chỉ đánh dấu 4 góc để không che người
            for (px, py, dx, dy) in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
                cv2.line(a, (int(px), int(py)), (int(px + 6 * dx), int(py)), (0, 255, 255), 1); cv2.line(a, (int(px), int(py)), (int(px), int(py + 6 * dy)), (0, 255, 255), 1)
        t = label(r)
        cv2.rectangle(a, (0, 0), (a.shape[1], 13), (0, 0, 0), -1); cv2.putText(a, t, (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(a)
    if not tiles: print("no tiles", out); return
    h, w = tiles[0].shape[:2]
    nrow = (len(tiles) + ncol - 1) // ncol
    S = np.zeros((nrow * h, ncol * w, 3), np.uint8)
    for i, t in enumerate(tiles):
        S[(i // ncol) * h:(i // ncol + 1) * h, (i % ncol) * w:(i % ncol + 1) * w] = t
    cv2.imwrite(out, S, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out, S.shape)
