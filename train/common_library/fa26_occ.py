"""fa26_occ.py: bộ sinh che khuất theo thủ tục (R+P) và đối chứng xoá ngẫu nhiên kiểu Cutout (R+E) cho thí nghiệm T5.

Nguyên tắc (tài liệu "Hướng đi tiếp theo cho đề tài", mục "Bộ sinh che khuất theo thủ tục"):
- Chỉ dán lên ảnh thật đã stage (cỡ 1920), không thêm người. Box là phần người còn nhìn thấy, đúng quy ước NOMAD và FP.
- Hình dạng vật che sinh bằng thuật toán: tán lá là nhiễu fBm ngưỡng hoá (có lỗ hở giữa lá, mép răng cưa), cành là nét
  vẽ ngẫu nhiên thon dần, thân cây là dải gần thẳng đứng mép gợn (chỉ cho FP: ảnh chụp ngang dưới tán rừng).
- Vân lấy từ chính cảnh đó: tán lá là đúng một vùng cây khác trong cùng ảnh, cắt theo hình mặt nạ (cùng ánh sáng, độ nét,
  nén JPEG; ưu tiên cùng độ cao trong ảnh, tức cùng khoảng cách); không có thì lấy ở ảnh TN của cùng actor và độ cao;
  vẫn không có thì tô vân lá tổng hợp từ màu cây của ảnh. Cành và thân cây tô bằng màu tối lấy từ cùng ảnh.
- Phần box bị che c đo trên chính mặt nạ. Mức thấy mới = mức thấy gốc × (1 - c), làm tròn về bậc 10 như nhãn NOMAD.
  Không bao giờ xuống dưới 20: pipeline train bỏ mọi ảnh có vùng bỏ qua, nên bộ sinh không tạo vùng bỏ qua.
  Người có cạnh dưới MIN_SIDE px hoặc đang thấy dưới 40 % thì để nguyên.
- Box mới = khung bao phần box còn thấy, sau khi bỏ các đốm nhỏ lọt qua kẽ lá (người gán nhãn không kéo box tới đó).
- Dán thêm vật che lên nền không có người, để model không học lối tắt "có vật che là có người".
- R+E dùng cùng dòng ngẫu nhiên chung (cùng người, cùng mức che mục tiêu, cùng số vật che nền), chỉ khác vật che:
  hình chữ nhật trong box tô nhiễu đều (Random Erasing), nhãn cập nhật cùng luật. Nhờ vậy hai nhóm khác nhau đúng ở
  phần "theo thủ tục và vân thật".
Không phụ thuộc gì ngoài numpy và OpenCV. Ảnh vào và ra là mảng H x W x 3 uint8 thứ tự RGB.
"""
import math

import cv2
import numpy as np

VERSION = "occ-4"   # occ-4 (15/11): nhãn có "pmask" (mặt nạ người dán, dan-5) thì tính mức thấy theo điểm ảnh người; không có thì như occ-3
VIS_MAIN = {10: 20, 20: 20, 30: 20, 40: 40, 50: 40, 60: 40, 70: 70, 80: 70, 90: 70, 100: 100}   # như NOMAD_VIS_MAIN

CFG = {
    "min_side": 12, "min_area": 300,     # px ở ảnh 1920: người nhỏ hơn thì không che (nhãn sau khi che không còn tin được)
    "min_vis": 40,                       # chỉ che người đang thấy >= 40 %
    "vis_floor": 20,                     # sau khi che vẫn thấy >= 20 % (không tạo vùng bỏ qua)
    "f_range": (0.2, 0.8),               # phần diện tích box bị che (mục tiêu), rút đều trong khoảng, chặn trên theo vis_floor
    "p_person": {"nomad": 1.0, "fp": 0.7},   # xác suất che mỗi người đủ điều kiện (ảnh nào cũng che ít nhất một người)
    "families": {"nomad": {"clump": 0.65, "clump_branch": 0.35},
                 "fp": {"clump": 0.40, "clump_branch": 0.25, "trunk": 0.35}},
    "distract": (1, 2),                  # số vật che dán lên nền mỗi ảnh (ít nhất, nhiều nhất)
    "win": 3.0,                          # cửa sổ làm việc: thêm win x cạnh lớn của box về mỗi phía
    "ds": 4,                             # bước thu nhỏ của bản đồ điểm cây khi tìm vùng lấy vân
    "veg_min": 0.30,                     # điểm cây trung bình tối thiểu dưới mặt nạ của vùng lấy vân
    "nonveg_max": 0.10,                  # occ-2: tỉ lệ ô không phải cây tối đa dưới mặt nạ của vùng lấy vân (occ-1: 0,20)
    "tries": 6,                          # số lần thử lại một vật che (giảm dần mức che) trước khi bỏ người đó
    "keep_frac": 0.03,                   # đốm còn thấy nhỏ hơn tỉ lệ này của box thì không tính vào box mới
    "min_vis_px": 0,                     # occ-4, chỉ với pmask: số điểm ảnh người còn thấy tối thiểu (0 = không xét)
}


# ----------------------------------------------------------------------------------------------- tiện ích chung
def _rng(seed, extra=()):
    return np.random.default_rng([int(v) for v in tuple(seed) + tuple(extra)])


def vis_raw_of(a):
    v = a.get("vis_raw") if a.get("vis_raw") is not None else a.get("vis")
    return int(v) if v is not None else 100


def eligible(a, cfg=CFG):
    x, y, w, h = a["bbox"]
    return (not a.get("iscrowd") and min(w, h) >= cfg["min_side"] and w * h >= cfg["min_area"]
            and vis_raw_of(a) >= cfg["min_vis"])


def _ibox(b, W, H):
    """Box xywh (float) -> toạ độ nguyên x0, y0, x1, y1 kẹp trong ảnh."""
    x0, y0 = max(0, int(math.floor(b[0]))), max(0, int(math.floor(b[1])))
    x1, y1 = min(W, int(math.ceil(b[0] + b[2]))), min(H, int(math.ceil(b[1] + b[3])))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def _window(b, W, H, k, full_height=False):
    s = max(b[2], b[3])
    x0, x1 = max(0, int(math.floor(b[0] - k * s))), min(W, int(math.ceil(b[0] + b[2] + k * s)))
    if full_height:
        return x0, 0, x1, H
    return x0, max(0, int(math.floor(b[1] - k * s))), x1, min(H, int(math.ceil(b[1] + b[3] + k * s)))


def _fbm(H, W, cell, rng, octaves=3, persist=0.5, aspect=1.0):
    """Nhiễu fBm (cộng các tầng nhiễu giá trị phóng bậc ba), trung bình 0, lệch chuẩn 1. aspect > 1: kéo dài theo chiều dọc."""
    out = np.zeros((H, W), np.float32)
    amp = 1.0
    for _ in range(octaves):
        cx, cy = max(1.0, cell), max(1.0, cell * aspect)
        gh, gw = int(math.ceil(H / cy)) + 3, int(math.ceil(W / cx)) + 3
        g = rng.standard_normal((gh, gw)).astype(np.float32)
        up = cv2.resize(g, (int(math.ceil(gw * cx)), int(math.ceil(gh * cy))), interpolation=cv2.INTER_CUBIC)
        oy, ox = int(rng.integers(0, up.shape[0] - H + 1)), int(rng.integers(0, up.shape[1] - W + 1))
        out += amp * up[oy:oy + H, ox:ox + W]
        amp *= persist
        cell /= 2
    out -= out.mean()
    return out / (out.std() + 1e-6)


def _fbm1d(n, cell, rng, octaves=3):
    return _fbm(n, 1, cell, rng, octaves=octaves, aspect=1.0)[:, 0] if n > 1 else np.zeros(n, np.float32)


def _feather_sigma(b):
    return float(np.clip(0.012 * math.sqrt(b[2] * b[3]) + 0.35, 0.4, 1.3))


def _alpha(mask, sigma):
    m = mask.astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), sigma) if sigma > 0 else m


def _lum(img):
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


# ----------------------------------------------------------------------------------------------- bối cảnh một ảnh
class Scene:
    """Mọi thứ tính một lần cho một ảnh: bản đồ điểm cây (thu nhỏ ds lần), bản đồ cấm (người), màu tối cho cành và thân."""

    def __init__(self, img, anns, cfg=CFG, tex_pool=(), source="nomad"):
        self.img, self.cfg, self.source = img, cfg, source
        self.H, self.W = img.shape[:2]
        ds = cfg["ds"]
        self.veg, self.det = veg_map(img, ds)
        self.nonveg = (self.veg < 0.2).astype(np.float32)          # ô không phải cây: vùng lấy vân phải gần như không có
        Lf = _lum(img.astype(np.float32))
        self.lum = cv2.resize(Lf[:self.veg.shape[0] * ds, :self.veg.shape[1] * ds], self.veg.shape[::-1],
                              interpolation=cv2.INTER_AREA).astype(np.float32)
        self.avoid = np.zeros_like(self.veg)
        for a in anns:   # mọi box, kể cả vùng bỏ qua, nới thêm một phần tư cạnh lớn
            x, y, w, h = a["bbox"]
            m = 0.25 * max(w, h) + 4
            x0, y0 = int(max(0, (x - m) // ds)), int(max(0, (y - m) // ds))
            x1, y1 = int(math.ceil((x + w + m) / ds)), int(math.ceil((y + h + m) / ds))
            self.avoid[y0:y1, x0:x1] = 1.0
        self.pool = [(t, veg_map(t, ds)[0]) for t in tex_pool]
        L = _lum(img.astype(np.float32))
        mx, mn = img.max(2).astype(np.float32), img.min(2).astype(np.float32)
        sat = (mx - mn) / (mx + 1e-3)
        lo, hi = np.percentile(L, 15), np.percentile(L, 45)
        sel = (L >= lo) & (L <= hi) & (sat < 0.45) & (_exg(img.astype(np.float32)) < 0.03)   # tối, không phải lá
        px = img[sel] if sel.sum() > 100 else img.reshape(-1, 3)
        dark = np.median(px, 0).astype(np.float32)                # màu vỏ cây: điểm tối vừa, ít bão hoà, không phải lá
        ld = float(dark @ np.array([0.299, 0.587, 0.114], np.float32))
        self.dark = dark * (45.0 / ld) if ld < 45 else dark            # bóng đen thuần không phải màu vỏ cây


def _exg(imgf):
    s = imgf.sum(2) + 1e-3
    return (2 * imgf[..., 1] - imgf[..., 0] - imgf[..., 2]) / s


def veg_map(img, ds=4):
    """Hai bản đồ 0..1 cho từng ô ds x ds px.
    veg: 'tán cây' = đủ xanh (ExG) và nhiều chi tiết (lệch chuẩn độ sáng 5 x 5 px ở cỡ thật). Cỏ phẳng xanh nhưng ít chi tiết
    nên điểm thấp; tán lá có bóng tối giữa các lá nên điểm cao.
    det: chỉ cần nhiều chi tiết và không cháy sáng (bụi cây bạc màu, đá, cành khô), dùng khi cảnh không có vùng cây đủ tốt."""
    f = img.astype(np.float32)
    L = _lum(f)
    mu = cv2.blur(L, (5, 5))
    sd = np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - mu * mu, 0))
    exg = _exg(f)
    h, w = img.shape[0] // ds, img.shape[1] // ds

    def small(a):
        return cv2.resize(a[:h * ds, :w * ds], (w, h), interpolation=cv2.INTER_AREA)

    gb = (f[..., 1] - f[..., 2]) / (f.sum(2) + 1e-3)
    exg_s, sd_s, L_s, gb_s = small(exg), small(sd), small(L), small(gb)
    detail = np.clip((sd_s - 5.0) / 12.0, 0, 1) * np.clip((225 - L_s) / 40, 0, 1)   # chi tiết, không cháy sáng
    # occ-2: lá xanh lục hơn xanh lam rõ rệt; mái tôn, mặt nước xanh ngọc có ExG cao nhưng G gần bằng B (ảnh thật 30/10)
    veg = np.clip((exg_s - 0.02) / 0.10, 0, 1) * np.clip((gb_s - 0.01) / 0.04, 0, 1) * detail
    det = detail
    return veg.astype(np.float32), det.astype(np.float32)


# ----------------------------------------------------------------------------------------------- hình dạng vật che
def _edge_penalty(H, W, win, scene):
    """Hạ điểm sát mép cửa sổ (trừ mép trùng mép ảnh) để vật che không bị cắt thẳng ở mép cửa sổ."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    big = np.float32(1e6)
    d = np.full((H, W), big, np.float32)
    x0, y0, x1, y1 = win
    if x0 > 0:
        d = np.minimum(d, xx)
    if x1 < scene.W:
        d = np.minimum(d, W - 1 - xx)
    if y0 > 0:
        d = np.minimum(d, yy)
    if y1 < scene.H:
        d = np.minimum(d, H - 1 - yy)
    band = 0.12 * min(H, W) + 1
    return 8.0 * np.clip(1 - d / band, 0, 1)


def clump_field(H, W, b, rng, cap, from_below=False):
    """Trường thực cho tán lá trong cửa sổ H x W; b = box người (toạ độ cửa sổ). Ngưỡng hoá -> mặt nạ.
    Tán lá đi vào box từ một hướng ngẫu nhiên, là một khối hữu hạn quanh điểm neo ngoài mép box."""
    bx, by, bw, bh = b
    cx, cy = bx + bw / 2, by + bh / 2
    s, S = math.sqrt(bw * bh), max(bw, bh)
    th = rng.uniform(0, 2 * math.pi) if not from_below or rng.random() < 0.4 else rng.uniform(0.15 * math.pi, 0.85 * math.pi)
    ux, uy = math.cos(th), math.sin(th)                       # uy > 0: điểm neo ở dưới box (trục y hướng xuống)
    ext = 0.5 * (abs(ux) * bw + abs(uy) * bh) + 1e-3
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    proj = ((xx - cx) * ux + (yy - cy) * uy) / ext            # 0 ở tâm box, 1 ở mép box phía điểm neo
    d0 = rng.uniform(0.9, 1.5)
    ax, ay = cx + ux * ext * d0, cy + uy * ext * d0
    sig = rng.uniform(0.6, 1.1) * min(S, cap)
    rad = ((xx - ax) ** 2 + (yy - ay) ** 2) / (2 * sig * sig)
    coarse = _fbm(H, W, rng.uniform(0.35, 0.7) * s, rng, octaves=3)
    fine = _fbm(H, W, max(1.2, rng.uniform(0.05, 0.11) * s), rng, octaves=2)
    k = rng.uniform(0.4, 1.4)
    return coarse + rng.uniform(0.25, 0.6) * fine + k * np.clip(proj, -3, 1.5) - 2.0 * rad


def trunk_field(H, W, b, rng):
    """Trường thực cho thân cây: dải gần thẳng đứng qua box, hơi nghiêng, thon dần lên trên, mép gồ ghề nhẹ.
    F = -|dx| / g(y): ngưỡng t cho dải có nửa bề rộng -t x g(y) quanh tâm (g > 0, không bao giờ thắt về 0).
    Trả về (F, dx, g)."""
    bx, by, bw, bh = b
    xc = bx + bw * rng.uniform(0.1, 0.9)
    tilt = math.tan(rng.normal(0, 0.05))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ymid = by + bh / 2
    wob = _fbm1d(H, max(8.0, 2.0 * bh), rng, octaves=2)                    # tâm cong rất nhẹ
    rough = _fbm1d(H, max(2.0, 0.08 * bh), rng, octaves=2)                 # mép gồ ghề
    dx = xx - (xc + (yy - ymid) * tilt + 0.02 * bw * wob[:, None])
    taper = 1 + 0.25 * (np.arange(H, dtype=np.float32) - ymid) / max(H, 1)  # dưới to, trên nhỏ
    g = np.clip(taper * (1 + 0.04 * rough), 0.5, 1.6)
    return -np.abs(dx) / g[:, None], dx, g


def branch_mask(H, W, b, rng):
    """1 đến 3 cành cắt ngang gần box, thon dần, có nhánh con. Trả về mặt nạ 0..1."""
    bx, by, bw, bh = b
    cx, cy = bx + bw / 2, by + bh / 2
    s, S = math.sqrt(bw * bh), max(bw, bh)
    m = np.zeros((H, W), np.uint8)

    def stroke(p, ang, L, t0, nseg, depth):
        seg = L / nseg
        for i in range(nseg):
            ang += rng.normal(0, 0.12)
            q = p + seg * np.array([math.cos(ang), math.sin(ang)])
            t = max(1, int(round(t0 * (1 - 0.55 * i / nseg))))
            cv2.line(m, tuple(int(v) for v in np.round(p * 16)), tuple(int(v) for v in np.round(q * 16)), 255, t,
                     cv2.LINE_AA, 4)
            if depth == 0 and rng.random() < 0.2:
                stroke(q.copy(), ang + rng.choice([-1, 1]) * rng.uniform(0.4, 0.9), L * rng.uniform(0.25, 0.5),
                       max(1.0, t0 * 0.6), 5, 1)
            p = q

    for _ in range(int(rng.integers(1, 4))):
        th = rng.uniform(0, 2 * math.pi)
        R = S * rng.uniform(0.7, 1.3)
        p = np.array([cx + R * math.cos(th), cy + R * math.sin(th)])
        stroke(p, th + math.pi + rng.normal(0, 0.35), S * rng.uniform(1.2, 2.2), max(1.0, s * rng.uniform(0.03, 0.06)),
               10, 0)
    return m.astype(np.float32) / 255.0


def _threshold_for(F, b, f, extra=None):
    """Ngưỡng t sao cho phần box bị che (F > t, hợp với mặt nạ extra nếu có) bằng f."""
    bx, by, bw, bh = (int(round(v)) for v in b)
    Fb = F[by:by + max(1, bh), bx:bx + max(1, bw)]
    if extra is None:
        return float(np.quantile(Fb, 1 - f))
    E = extra[by:by + max(1, bh), bx:bx + max(1, bw)] > 0.5
    cb = E.mean()
    if cb >= f:
        return float("inf")
    rest = Fb[~E]
    return float(np.quantile(rest, 1 - (f - cb) / (1 - cb))) if rest.size else float("inf")


# ----------------------------------------------------------------------------------------------- vân của vật che
def _texture_from_scene(scene, mask, win, rng, lum_target=None):
    """Vân tán lá: vùng cây khác trong cùng ảnh (hoặc ảnh TN), cắt đúng hình mặt nạ. Trả về (vân H x W x 3 float, info)."""
    ds = scene.cfg["ds"]
    x0, y0, x1, y1 = win
    ys, xs = np.nonzero(mask > 0.02)
    if len(ys) == 0:
        return None, {"tex": "none"}
    my0, my1, mx0, mx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = mask[my0:my1, mx0:mx1]
    th_, tw_ = max(1, int(math.ceil(sub.shape[0] / ds))), max(1, int(math.ceil(sub.shape[1] / ds)))
    templ = cv2.resize(sub, (tw_, th_), interpolation=cv2.INTER_AREA).astype(np.float32)
    tsum = float(templ.sum()) + 1e-6
    ty_full = (y0 + my0) / scene.H

    vmin = scene.cfg["veg_min"]

    def search(veg, avoid, lum=None, nonveg=None):
        """Vị trí đặt mặt nạ: điểm (cây hoặc chi tiết) trung bình dưới mặt nạ >= vmin, không chạm người; trong các vị trí đạt,
        ưu tiên cùng độ cao trong ảnh (cùng khoảng cách) và độ sáng gần vùng quanh người. Trả về (điểm, y, x) hoặc None."""
        if veg.shape[0] < th_ or veg.shape[1] < tw_:
            return None
        score = cv2.matchTemplate(veg, templ, cv2.TM_CCORR) / tsum
        ok = score >= vmin
        if avoid is not None:
            ok &= cv2.matchTemplate(avoid, templ, cv2.TM_CCORR) <= 0.25
        if nonveg is not None:   # dưới mặt nạ gần như toàn cây: không cắt cả mảng nền lẫn thân cây, lối đi
            ok &= cv2.matchTemplate(nonveg, templ, cv2.TM_CCORR) / tsum <= scene.cfg["nonveg_max"]
        if not ok.any():
            return None
        yy = np.arange(score.shape[0], dtype=np.float32)[:, None] / max(1, veg.shape[0])   # độ cao trong ảnh, 0..1
        adj = score - 1.0 * np.abs(yy - ty_full) + rng.uniform(0, 0.03, score.shape).astype(np.float32)
        if lum is not None and lum_target is not None:
            adj -= 0.3 * np.abs(cv2.matchTemplate(lum, templ, cv2.TM_CCORR) / tsum - lum_target[0]) / 64.0
            adj -= 0.3 * np.abs(cv2.matchTemplate(scene.det, templ, cv2.TM_CCORR) / tsum - lum_target[1])   # cùng độ nét
        adj = np.where(ok, adj, -np.inf)
        flat = np.argsort(adj.ravel())[::-1][:min(5, int(ok.sum()))]
        pick = flat[int(rng.integers(0, len(flat)))]
        sy, sx = np.unravel_index(pick, adj.shape)
        return float(score[sy, sx]), int(sy) * ds, int(sx) * ds

    cands = [(search(scene.veg, scene.avoid, scene.lum, scene.nonveg), scene.img, "same")]
    cands += [(search(v, None), t, "tn") for t, v in scene.pool]   # ảnh TN cùng actor, độ cao: không có người, không cần cấm
    good = [c for c in cands if c[0] is not None]
    if not good and scene.source == "fp":
        # rừng FP không có vùng xanh đủ tốt (bụi bạc màu, cành khô, đá): lấy vùng nhiều chi tiết của cùng ảnh.
        # NOMAD không dùng bước này: vùng nhiều chi tiết ở đó thường là mái, xe, sỏi, dán vào trông như cắt ghép.
        r = search(scene.det, scene.avoid, scene.lum)
        if r is not None:
            good = [(r, scene.img, "scene")]
    if not good:
        return None, {"tex": "none"}
    best, src, tag = good[0]   # ưu tiên cây cùng ảnh, rồi cây ở ảnh TN, cuối cùng mới tới vùng nhiều chi tiết
    info = {"tex": tag}
    sc, sy, sx = best
    h, w = my1 - my0, mx1 - mx0
    sy, sx = min(sy, src.shape[0] - h), min(sx, src.shape[1] - w)
    tex = np.zeros(mask.shape + (3,), np.float32)
    tex[my0:my1, mx0:mx1] = src[sy:sy + h, sx:sx + w].astype(np.float32)
    info.update({"veg": round(sc, 3), "src_xy": [int(sx), int(sy)]})
    return tex, info


def _texture_bark(scene, shape, rng, u=None):
    """Vân vỏ cây / cành: màu tối của ảnh, khe nứt dọc tối và gờ sáng, loang màu, tròn dần ra hai mép, một phía sáng hơn
    (u = toạ độ ngang trong dải, -1..1)."""
    H, W = shape
    base = scene.dark * rng.uniform(0.8, 1.25)
    fiss = 0.6 * _fbm(H, W, rng.uniform(1.0, 2.2), rng, octaves=2, aspect=12.0) \
        + 0.8 * _fbm(H, W, rng.uniform(3.0, 6.0), rng, octaves=2, aspect=8.0)   # khe nứt dọc, mảnh và thô
    blot = _fbm(H, W, rng.uniform(8.0, 20.0), rng, octaves=2, aspect=3.0)     # loang màu
    shade = np.ones((H, W), np.float32)
    if u is not None:
        uu = np.clip(u, -1, 1)
        shade = 0.45 + 0.55 * np.sqrt(np.maximum(0, 1 - uu * uu)) + rng.uniform(-0.25, 0.25) * uu
    v = shade * (1 + 0.35 * np.clip(fiss, -1.6, 1.0) + 0.12 * blot)
    tint = 1 + rng.normal(0, 0.05, 3)                                          # lệch màu nhẹ giữa các cây
    tex = base[None, None] * tint[None, None] * v[..., None] + rng.normal(0, 2.5, (H, W, 3))
    return cv2.GaussianBlur(np.clip(tex, 0, 255).astype(np.float32), (0, 0), 0.5)


def _ring_lum(scene, win, b_win):
    """(độ sáng trung bình, độ chi tiết trung bình) của cửa sổ quanh người, trừ chính box người."""
    x0, y0, x1, y1 = win
    L = _lum(scene.img[y0:y1, x0:x1].astype(np.float32))
    ring = np.ones(L.shape, bool)
    bx, by, bw, bh = (int(round(v)) for v in b_win)
    ring[max(0, by):by + bh, max(0, bx):bx + bw] = False
    ds = scene.cfg["ds"]
    det = scene.det[y0 // ds:max(y0 // ds + 1, y1 // ds), x0 // ds:max(x0 // ds + 1, x1 // ds)]
    return (float(L[ring].mean()) if ring.any() else float(L.mean())), float(det.mean())


def _gain(scene, tex, mask, win, b_win):
    """Kéo độ sáng vân về gần độ sáng quanh người (một nửa chênh lệch, kẹp 0,75..1,33): bớt lộ vết dán nắng vào bóng râm."""
    x0, y0, x1, y1 = win
    reg = scene.img[y0:y1, x0:x1].astype(np.float32)
    ring = np.ones(mask.shape, bool)
    bx, by, bw, bh = (int(round(v)) for v in b_win)
    ring[max(0, by):by + bh, max(0, bx):bx + bw] = False
    m = mask > 0.5
    if m.sum() < 4 or ring.sum() < 4:
        return tex
    lt, ls = _lum(reg)[ring].mean(), _lum(tex)[m].mean()
    g = float(np.clip(math.sqrt(max(lt, 1) / max(ls, 1)), 0.75, 1.33))
    return np.clip(tex * g, 0, 255)


# ----------------------------------------------------------------------------------------------- một vật che
def make_occluder(scene, b, f, family, mode, rng):
    """Vật che cho box b (toạ độ ảnh) với mức che mục tiêu f.
    Trả về (cửa sổ x0, y0, x1, y1, mặt nạ nhị phân, alpha, vân, info) theo toạ độ cửa sổ, hoặc None."""
    cfg = scene.cfg
    if mode == "E":   # đối chứng: hình chữ nhật trong box, tô nhiễu đều
        A = b[2] * b[3] * f
        w = h = None
        for _ in range(30):
            r = math.exp(rng.uniform(math.log(0.3), math.log(3.3)))
            w, h = math.sqrt(A / r), math.sqrt(A * r)
            if w <= b[2] and h <= b[3]:
                break
        else:
            w = min(b[2], max(1.0, A / b[3]))
            h = min(b[3], A / w)
        x, y = b[0] + rng.uniform(0, b[2] - w), b[1] + rng.uniform(0, b[3] - h)
        win = _ibox((x, y, w, h), scene.W, scene.H)
        H, W = win[3] - win[1], win[2] - win[0]
        mask = np.ones((H, W), np.float32)
        tex = rng.integers(0, 256, (H, W, 3)).astype(np.float32)
        return win, mask, mask, tex, {"family": "erase"}
    win = _window(b, scene.W, scene.H, cfg["win"], full_height=(family == "trunk"))
    x0, y0, x1, y1 = win
    H, W = y1 - y0, x1 - x0
    bw_ = (b[0] - x0, b[1] - y0, b[2], b[3])
    sig = _feather_sigma(b)
    info = {"family": family}
    if family == "trunk":
        F, dx, g = trunk_field(H, W, bw_, rng)
        t = _threshold_for(F, bw_, f)
        if not math.isfinite(t):
            return None
        mask = (F > t).astype(np.float32)
        u = dx / np.maximum(-t * g, 1.0)[:, None]                 # -1..1 ngang qua thân cây
        tex = _texture_bark(scene, (H, W), rng, u)
        alpha = _alpha(mask, sig)
        info["tex"] = "bark"
    else:
        F = clump_field(H, W, bw_, rng, 0.25 * min(scene.H, scene.W), from_below=scene.source == "fp") \
            - _edge_penalty(H, W, win, scene)
        br = branch_mask(H, W, bw_, rng) if family == "clump_branch" else None
        t = _threshold_for(F, bw_, f, extra=br)
        clump = (F > t).astype(np.float32) if math.isfinite(t) else np.zeros((H, W), np.float32)
        mask = np.maximum(clump, (br > 0.5).astype(np.float32)) if br is not None else clump
        if mask.sum() < 1:
            return None
        tex = np.zeros((H, W, 3), np.float32)
        if clump.sum() >= 1:
            tex, ti = _texture_from_scene(scene, clump, win, rng, _ring_lum(scene, win, bw_))
            info.update(ti)
            if tex is None:
                return None
            tex = _gain(scene, tex, clump, win, bw_)
        alpha = _alpha(clump, sig)
        if br is not None:   # cành: mặt nạ khử răng cưa của chính nét vẽ làm alpha (làm mờ thêm thì cành mảnh biến mất)
            only_br = (br > 0.02) & (clump < 0.5)
            tex[only_br] = _texture_bark(scene, (H, W), rng)[only_br]
            alpha = np.maximum(alpha, br)
    return win, mask, np.clip(alpha, 0, 1), tex, info


# ----------------------------------------------------------------------------------------------- nhãn sau khi che
def _relabel_pmask(a, occ, cfg):
    """occ-4: người có mặt nạ thật (a["pmask"] = (X, Y, mặt nạ bool h x w) theo toạ độ ảnh, như người dán của dan-5).
    Phần bị che = số điểm ảnh NGƯỜI bị che / số điểm ảnh người (occ-3 dùng phần diện tích BOX bị che: người chỉ chiếm 40–70 % box nên
    box bị che 80 % có thể là người bị che hết, mà nhãn vẫn ghi thấy 20 %). Box mới = box các điểm ảnh người còn thấy.
    Trả về (nhãn mới hoặc None nếu không đổi, vi phạm hoặc None)."""
    H, W = occ.shape
    X, Y, pm = a["pmask"]
    h, w = pm.shape
    x0, y0, x1, y1 = max(0, X), max(0, Y), min(W, X + w), min(H, Y + h)
    pm = pm[y0 - Y:y1 - Y, x0 - X:x1 - X]
    n_p = int(pm.sum())
    if n_p == 0:
        return None, None
    oc = occ[y0:y1, x0:x1] & pm
    c = float(oc.sum()) / n_p
    if c < 0.005:
        return None, None
    vis_px = pm & ~oc
    n_v = int(vis_px.sum())
    vr = vis_raw_of(a)
    v_new = vr * (1 - c)
    if n_v > 0:
        n, lab, st, _ = cv2.connectedComponentsWithStats(vis_px.astype(np.uint8), connectivity=8)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(2, cfg["keep_frac"] * n_p)] or \
            [1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))]
        xs0 = min(st[i, cv2.CC_STAT_LEFT] for i in keep)
        ys0 = min(st[i, cv2.CC_STAT_TOP] for i in keep)
        xs1 = max(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] for i in keep)
        ys1 = max(st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] for i in keep)
        nb = [float(x0 + xs0), float(y0 + ys0), float(xs1 - xs0), float(ys1 - ys0)]
    else:
        nb = [float(x0), float(y0), 0.0, 0.0]
    why = ("hết phần thấy" if n_v == 0 else "thấy quá ít" if v_new < cfg["vis_floor"] - 1e-6 or min(nb[2], nb[3]) < 3
           or n_v < cfg.get("min_vis_px", 0) else None)
    if why:
        return None, {"id": a.get("id"), "why": why, "covered": round(c, 3), "vis_new": round(v_new, 1), "vis_px": n_v}
    raw = int(min(100, max(10, math.floor(v_new / 10 + 0.5) * 10)))
    b = dict(a)
    b.update({"bbox": nb, "area": float(nb[2] * nb[3]), "vis_raw": raw, "vis": VIS_MAIN[raw], "vis_alt": VIS_MAIN[raw],
              "occ": round(c, 3), "vis_cont": round(v_new, 1), "vis_px": n_v})
    return b, None


def relabel(anns, occ, cfg=CFG):
    """Nhãn mới từ mặt nạ che toàn ảnh occ (bool H x W). Trả về (nhãn mới, danh sách vi phạm vis_floor)."""
    H, W = occ.shape
    out, bad = [], []
    for a in anns:
        b = dict(a)
        if a.get("iscrowd"):
            out.append(b)
            continue
        if a.get("pmask") is not None:   # occ-4
            nb_, bad_ = _relabel_pmask(a, occ, cfg)
            if bad_:
                bad.append(bad_)
                continue
            out.append(nb_ if nb_ is not None else b)
            continue
        x0, y0, x1, y1 = _ibox(a["bbox"], W, H)
        reg = occ[y0:y1, x0:x1]
        c = float(reg.mean()) if reg.size else 0.0
        if c < 0.005:
            out.append(b)
            continue
        vr = vis_raw_of(a)
        v_new = vr * (1 - c)
        vis_ok = np.logical_not(reg).astype(np.uint8)
        k = max(1, int(round(0.06 * min(reg.shape))))
        if k > 1:
            vis_ok = cv2.morphologyEx(vis_ok, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(vis_ok, connectivity=8)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(2, cfg["keep_frac"] * reg.size)]
        if not keep:
            bad.append({"id": a.get("id"), "why": "hết phần thấy", "covered": round(c, 3)})
            continue
        xs0 = min(st[i, cv2.CC_STAT_LEFT] for i in keep)
        ys0 = min(st[i, cv2.CC_STAT_TOP] for i in keep)
        xs1 = max(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] for i in keep)
        ys1 = max(st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] for i in keep)
        nb = [float(x0 + xs0), float(y0 + ys0), float(xs1 - xs0), float(ys1 - ys0)]
        # giữ phần lẻ của box gốc ở các cạnh không đổi (box gốc có toạ độ lẻ)
        ox, oy, ow, oh = a["bbox"]
        if xs0 == 0:
            nb[2] += nb[0] - ox; nb[0] = ox
        if ys0 == 0:
            nb[3] += nb[1] - oy; nb[1] = oy
        if xs1 == reg.shape[1]:
            nb[2] = ox + ow - nb[0]
        if ys1 == reg.shape[0]:
            nb[3] = oy + oh - nb[1]
        if v_new < cfg["vis_floor"] - 1e-6 or min(nb[2], nb[3]) < 3:
            bad.append({"id": a.get("id"), "why": "thấy quá ít", "covered": round(c, 3), "vis_new": round(v_new, 1)})
        raw = int(min(100, max(10, math.floor(v_new / 10 + 0.5) * 10)))
        b.update({"bbox": [float(v) for v in nb], "area": float(nb[2] * nb[3]), "vis_raw": raw,
                  "vis": VIS_MAIN[raw], "vis_alt": VIS_MAIN[raw], "occ": round(c, 3), "vis_cont": round(v_new, 1)})
        out.append(b)
    return out, bad


# ----------------------------------------------------------------------------------------------- một ảnh tổng hợp
def synth(img, anns, *, source, mode, seed, cfg=CFG, tex_pool=(), like=None):
    """Một bản tổng hợp của ảnh img (H x W x 3 uint8 RGB) với nhãn anns (bbox xywh theo toạ độ img).
    source: "nomad" | "fp". mode: "P" (che khuất theo thủ tục) | "E" (xoá ngẫu nhiên, đối chứng).
    seed: bộ số nguyên, ví dụ (seed chung, id ảnh, số thứ tự bản sao): P và E cùng seed thì cùng người, cùng mức che mục tiêu.
    like (occ-2, chỉ cho E): info của bản P cùng seed. E chỉ che đúng những người P đã che được, với đúng phần box P đã che,
    và chỉ dán vật che nền ở những lượt P dán được. P không che được ai (cảnh không có cây, ví dụ bãi biển) thì E cũng không.
    Trả về (ảnh mới, nhãn mới, info) hoặc None nếu không che được người nào."""
    assert mode in ("P", "E") and source in cfg["families"]
    if any(a.get("iscrowd") for a in anns):
        return None   # ảnh có vùng bỏ qua không được dùng để train
    rs, rm = _rng(seed), _rng(seed, (ord(mode),))
    H, W = img.shape[:2]
    fams = cfg["families"][source]
    names, probs = list(fams), np.array(list(fams.values()), float)
    # --- phần chung của P và E: người nào bị che, mức che mục tiêu, vật che nền
    elig = [i for i, a in enumerate(anns) if eligible(a, cfg)]
    rs.shuffle(elig)
    plan = []
    for i in elig:
        vr = vis_raw_of(anns[i])
        fmax = min(cfg["f_range"][1], 1 - cfg["vis_floor"] / vr)
        take = rs.random() < cfg["p_person"][source]
        f = rs.uniform(cfg["f_range"][0], fmax) if fmax > cfg["f_range"][0] else None
        fam = names[int(rs.choice(len(names), p=probs / probs.sum()))]
        if f is not None and take:
            plan.append((i, f, fam))
    if not plan:
        firsts = [(i, vis_raw_of(anns[i])) for i in elig]
        firsts = [(i, vr) for i, vr in firsts if min(cfg["f_range"][1], 1 - cfg["vis_floor"] / vr) > cfg["f_range"][0]]
        if not firsts:
            return None
        i, vr = firsts[0]
        plan = [(i, rs.uniform(cfg["f_range"][0], min(cfg["f_range"][1], 1 - cfg["vis_floor"] / vr)),
                 names[int(rs.choice(len(names), p=probs / probs.sum()))])]
    n_d = int(rs.integers(cfg["distract"][0], cfg["distract"][1] + 1))
    dplan = []
    sizes = [anns[i]["bbox"][2:] for i in elig] or [a["bbox"][2:] for a in anns if not a.get("iscrowd")]
    for _ in range(n_d):
        if not sizes:
            break
        w, h = sizes[int(rs.integers(0, len(sizes)))]
        dplan.append(((float(rs.uniform(0, max(1, W - w))), float(rs.uniform(0, max(1, H - h))), w, h),
                      float(rs.uniform(*cfg["f_range"])), names[int(rs.choice(len(names), p=probs / probs.sum()))],
                      [(float(rs.uniform(0, max(1, W - w))), float(rs.uniform(0, max(1, H - h)))) for _ in range(cfg["tries"])]))
    if like is not None and mode == "E":   # occ-2: E ghép cặp với đúng bản P cùng seed
        done = {p["i"]: p for p in like.get("persons", ()) if p.get("ok") and p.get("occ_real")}
        if not done:
            return None
        # occ-3: gồm cả người bị vật che của người khác che lây (P ghi họ là "lay"), che đúng phần P đã che, không nâng lên
        plan = [(i, min(done[i]["occ_real"], 1 - cfg["vis_floor"] / vis_raw_of(anns[i])), fam)
                for i, _, fam in plan if i in done]
        plan += [(i, min(p["occ_real"], 1 - cfg["vis_floor"] / vis_raw_of(anns[i])), "erase")
                 for i, p in sorted(done.items()) if i not in {q[0] for q in plan}]
        dok = [d.get("ok") for d in like.get("distractors", ())]
        dplan = [d for k, d in enumerate(dplan) if k < len(dok) and dok[k]]
    # --- phần riêng: vẽ vật che
    scene = Scene(img, anns, cfg, tex_pool, source)
    out = img.astype(np.float32)
    occ = np.zeros((H, W), bool)
    info = {"version": VERSION, "mode": mode, "source": source, "persons": [], "distractors": []}

    def commit(win, mask, alpha, tex):
        x0, y0, x1, y1 = win
        a3 = alpha[..., None]
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a3) + tex * a3
        occ[y0:y1, x0:x1] |= mask > 0.5

    for i, f, fam in plan:
        a = anns[i]
        rec = {"id": a.get("id"), "i": i, "f_target": round(f, 3), "family": fam if mode == "P" else "erase", "ok": False}
        for k in range(cfg["tries"]):
            ff = f * (0.85 ** k) if like is not None and mode == "E" else max(cfg["f_range"][0] * 0.75, f * (0.85 ** k))
            r = make_occluder(scene, a["bbox"], ff, fam, mode, rm)
            if r is None:
                continue
            win, mask, alpha, tex, oi = r
            x0, y0, x1, y1 = win
            trial = occ.copy()
            trial[y0:y1, x0:x1] |= mask > 0.5
            _, bad = relabel(anns, trial, cfg)
            if bad:
                continue
            commit(win, mask, alpha, tex)
            rec.update({"ok": True, "try": k, "f_used": round(ff, 3), **{kk: vv for kk, vv in oi.items() if kk != "family"}})
            break
        info["persons"].append(rec)
    if not any(p["ok"] for p in info["persons"]):
        return None
    gt_boxes = [_ibox(a["bbox"], W, H) for a in anns]
    for pb, f, fam, spots in dplan:
        rec = {"size": [round(pb[2], 1), round(pb[3], 1)], "family": fam if mode == "P" else "erase", "ok": False}
        for k, (x, y) in enumerate(spots):
            b = (x, y, pb[2], pb[3])
            r = make_occluder(scene, b, f, fam, mode, rm)
            if r is None:
                continue
            win, mask, alpha, tex = r[:4]
            x0, y0, x1, y1 = win
            m = mask > 0.5
            touch = False
            for gx0, gy0, gx1, gy1 in gt_boxes:   # vật che nền không được chạm box người nào (nới 2 px)
                ix0, iy0 = max(x0, gx0 - 2), max(y0, gy0 - 2)
                ix1, iy1 = min(x1, gx1 + 2), min(y1, gy1 + 2)
                if ix0 < ix1 and iy0 < iy1 and m[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0].any():
                    touch = True
                    break
            if touch or (occ[y0:y1, x0:x1] & m).sum() > 0.05 * max(1, m.sum()):
                continue
            commit(win, mask, alpha, tex)
            rec.update({"ok": True, "try": k, "xy": [round(x, 1), round(y, 1)]})
            break
        info["distractors"].append(rec)
    new, bad = relabel(anns, occ, cfg)
    assert not bad, bad
    for p in info["persons"]:
        p["occ_real"] = new[p["i"]].get("occ") if p["ok"] else None   # phần box bị che thật, để E ghép cặp (occ-2)
    if mode == "P":   # occ-3: người không nằm trong kế hoạch nhưng bị vật che của người khác che lây (thân cây FP hay gặp)
        mine = {p["i"] for p in info["persons"] if p["ok"]}
        for i, (a, b) in enumerate(zip(anns, new)):
            if i not in mine and b.get("occ"):
                info["persons"].append({"id": a.get("id"), "i": i, "f_target": None, "family": "lay", "ok": True,
                                        "occ_real": b["occ"]})
    info["n_occluded"] = sum(1 for b0, b1 in zip(anns, new) if b1.get("occ"))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), new, info
