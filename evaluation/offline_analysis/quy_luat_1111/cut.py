import cv2, numpy as np
def extract_cutout(comp, bg, bbox, thr=22, pad=3):
    """Người đã dán (có mask) trong ảnh ghép: lấy lại bằng hiệu với ảnh nền. Trả về (bgr, alpha float 0..1, box trong ô cắt) hoặc None."""
    H, W = comp.shape[:2]
    x, y, w, h = bbox
    X0, Y0 = int(max(0, np.floor(x - pad))), int(max(0, np.floor(y - pad)))
    X1, Y1 = int(min(W, np.ceil(x + w + pad))), int(min(H, np.ceil(y + h + pad)))
    if X1 - X0 < 4 or Y1 - Y0 < 4:
        return None
    c = comp[Y0:Y1, X0:X1]; b = bg[Y0:Y1, X0:X1]
    d = cv2.GaussianBlur(cv2.absdiff(c, b), (3, 3), 0).max(axis=2)
    m = (d > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, cnt, -1, 1, -1)          # lấp lỗ bên trong
    ys, xs = np.nonzero(m)
    bx, by, bw, bh = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    frac = m.sum() / float(max(1.0, w * h))
    if frac < 0.2 or frac > 0.97 or bw < 0.6 * w or bh < 0.6 * h:
        return None
    a = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.6)
    return c.copy(), a, [float(bx), float(by), float(bw), float(bh)], float(frac)
