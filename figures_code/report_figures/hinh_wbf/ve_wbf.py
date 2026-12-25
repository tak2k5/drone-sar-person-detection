"""Vẽ một mẫu WBF (từ wbf_mau.json) lên ảnh thật. Dùng trong notebook 57; chạy thử được với ảnh giả.
draw(ex, img, out_png, meta) với img là mảng RGB (cao, rộng, 3) của file ảnh đã stage (có thể nhỏ hơn ảnh gốc: tự đổi toạ độ)."""
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

GT_C = "#2fbf4a"
MEM_C = ["#1f6fd1", "#e07b00", "#8e44ad", "#c0392b"]
FUSED_C = "#d81b60"
TITLE = {"rescue": "WBF keeps a person most single models miss", "filter": "WBF removes a single-model false alarm",
         "tighter": "WBF gives a tighter box", "cost": "The cost of averaging: a person some models see is dropped",
         "v3_only": "Same image, three versions: B-V3 finds a person the earlier versions miss",
         "v1_only": "Same image, three versions: a person B-V1 finds and B-V3 misses",
         "tta": "WBF inside every version: normal and flipped image of one model"}
LOW = 0.05   # khung có điểm từ 0,05 tới dưới ngưỡng hiển thị: vẽ nét chấm (bằng chứng yếu mà WBF vẫn cộng vào)


def _box(ax, b, s, color, lw=1.6, ls="-", label=None, fs=7):
    x, y, w, h = b
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=lw, ls=ls))
    if label:
        ax.text(x, y - 2, label, color="white", fontsize=fs, va="bottom", ha="left",
                bbox=dict(boxstyle="square,pad=0.12", fc=color, ec="none", alpha=0.9), clip_on=True)


def _crop_panel(ax, img, crop, sx, title):
    x, y, w, h = [v * sx for v in crop]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=8.5, loc="left")
    return (x0, y0, x1, y1)


def _inside(b, win, sx):
    x, y, w, h = [v * sx for v in b]
    x0, y0, x1, y1 = win
    return x + w > x0 and x < x1 and y + h > y0 and y < y1


def _gt(ax, ex, win, sx):
    for g in ex["gt"]:
        if _inside(g["bbox"], win, sx):
            _box(ax, [v * sx for v in g["bbox"]], None, GT_C, lw=2.2 if g["focus"] else 1.2, ls="--")


def _dets(ax, dets, win, sx, color, thr, tag=lambda d: f"{d['score']:.2f}"):
    for d in sorted(dets, key=lambda d: d["score"]):
        if d["score"] < LOW or not _inside(d["bbox"], win, sx):
            continue
        hi = d["score"] >= thr
        _box(ax, [v * sx for v in d["bbox"]], d["score"], color, lw=1.8 if hi else 0.9, ls="-" if hi else ":",
             label=tag(d) if hi or d["score"] >= 0.1 else None, fs=7 if hi else 6)


def _context(ax, img, ex, sx):
    ax.imshow(img)
    x, y, w, h = [v * sx for v in ex["crop"]]
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#ffd400", lw=2))
    ax.set_xticks([]); ax.set_yticks([])
    where = f"NOMAD, {ex['distance_m']} m" if ex["source"] == "nomad" else "ForestPersons"
    ax.set_title(f"Whole frame ({where}); yellow = zoomed area", fontsize=8.5, loc="left")


def draw(ex, img, out_png, meta):
    sx = img.shape[1] / float(ex["image"]["width"])
    thr = ex["thr"]
    long = meta.get("long", {})
    if ex["system"] == "all":
        panels = [("B-V1", None), ("B-V2", None), ("B-V3", None)]
        rows, cols = 1, 4
    else:
        k = len(ex["systems"][ex["system"]]["members"])
        panels = [(ex["system"], i) for i in range(k)] + [(ex["system"], "fused")]
        rows, cols = (2, 3) if k == 4 else (1, 4)
    fh = rows * 2.45 + 1.2   # cao vừa khít ô ảnh (tỉ lệ 0,6) + tiêu đề + chú thích, không để khoảng trắng thừa
    fig = plt.figure(figsize=(cols * 3.6, fh))
    gs = fig.add_gridspec(rows, cols, left=0.01, right=0.99, top=1 - 0.45 / fh, bottom=0.78 / fh, wspace=0.04, hspace=0.16)
    ax = fig.add_subplot(gs[0, 0])
    _context(ax, img, ex, sx)
    for n, (s, which) in enumerate(panels, start=1):
        ax = fig.add_subplot(gs[n // cols, n % cols])
        sys_ = ex["systems"][s]
        if which is None:   # so sánh ba phiên bản: khung cuối của từng phiên bản
            k = len(sys_["members"])
            win = _crop_panel(ax, img, ex["crop"], sx, f"{s}" + (" (one model)" if k == 1 else f" (WBF of {k} models)"))
            _gt(ax, ex, win, sx)
            _dets(ax, sys_["fused"], win, sx, FUSED_C if k > 1 else MEM_C[0], thr)
        elif which == "fused":
            k = len(sys_["members"])
            win = _crop_panel(ax, img, ex["crop"], sx, f"{s}: WBF of the {k} models (score = sum / {k})")
            _gt(ax, ex, win, sx)
            _dets(ax, sys_["fused"], win, sx, FUSED_C, thr, tag=lambda d: f"{d['score']:.2f} ({len(d['from'])}/{k})")
        else:
            m = sys_["members"][which]
            win = _crop_panel(ax, img, ex["crop"], sx, f"{m['label']}: {long.get(m['label'], m['run'])}")
            _gt(ax, ex, win, sx)
            _dets(ax, m["dets"], win, sx, MEM_C[which % len(MEM_C)], thr)
    for n in range(len(panels) + 1, rows * cols):
        fig.add_subplot(gs[n // cols, n % cols]).axis("off")
    fig.suptitle(ex.get("title") or TITLE.get(ex["kind"], ex["kind"]), x=0.01, ha="left", fontsize=11, fontweight="bold")
    leg = (f"Green dashed: ground truth (thick = the person discussed). Solid box: score >= {thr} (shown). Dotted box: score "
           f"{LOW}-{thr} (below the display threshold, still added by WBF). Fused labels: score (models in the cluster / all models).")
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(ex["caption"], 190) + textwrap.wrap(leg, 190)), fontsize=7.6, va="bottom", ha="left")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def draw_tta(name, img, gt_boxes, views, fused, out_png, thr, caption):
    """B-V1: một model, ảnh thường và ảnh lật ngang ghép bằng cùng WBF (fuse_views). Toạ độ đều theo file ảnh."""
    import numpy as np
    xs = [b[0] for b in gt_boxes] + [b[0] + b[2] for b in gt_boxes]
    ys = [b[1] for b in gt_boxes] + [b[1] + b[3] for b in gt_boxes]
    H, W = img.shape[:2]
    side = float(np.clip((max(xs) - min(xs) + max(ys) - min(ys)) * 2.5, 0.12 * W, 0.45 * W))
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    crop = [float(np.clip(cx - side / 2, 0, W - side)), float(np.clip(cy - side * 0.3, 0, H - side * 0.6)), side, side * 0.6]
    ex = {"crop": crop, "image": {"width": W}, "gt": [{"bbox": b, "focus": True} for b in gt_boxes], "source": "nomad", "distance_m": name}
    fh = 2.45 + 1.05
    fig = plt.figure(figsize=(4 * 3.6, fh))
    gs = fig.add_gridspec(1, 4, left=0.01, right=0.99, top=1 - 0.45 / fh, bottom=0.62 / fh, wspace=0.04)
    _context(fig.add_subplot(gs[0, 0]), img, ex, 1.0)
    for n, (t, dets, c) in enumerate([("Normal image", views[0], MEM_C[0]), ("Flipped image (boxes mapped back)", views[1], MEM_C[1]),
                                      ("WBF of the two views = B-V1 output", fused, FUSED_C)], start=1):
        ax = fig.add_subplot(gs[0, n])
        win = _crop_panel(ax, img, crop, 1.0, t)
        _gt(ax, ex, win, 1.0)
        _dets(ax, dets, win, 1.0, c, thr, tag=(lambda d: f"{d['score']:.2f} ({len(d.get('from', [0]))}/2)") if n == 3 else
              (lambda d: f"{d['score']:.2f}"))
    fig.suptitle(TITLE["tta"], x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(caption, 190)), fontsize=7.6, va="bottom", ha="left")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png
