"""Sơ đồ cơ chế WBF (không cần ảnh thật). Số trong hình là ví dụ minh hoạ, tính đúng theo cách C.fuse_runs làm."""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse

MEM_C = ["#1f6fd1", "#e07b00", "#8e44ad", "#c0392b"]
FUSED_C, GT_C = "#d81b60", "#2fbf4a"
# người A: 3/4 model thấy; điểm B: chỉ model 4 thấy (báo nhầm)
A = [(0, [30, 22, 16, 34], .62), (1, [32, 24, 15, 31], .48), (2, [28, 20, 18, 37], .30)]
B = [(3, [70, 40, 14, 14], .40)]


def scene(ax, title):
    ax.set_xlim(0, 100); ax.set_ylim(70, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#e9efe4"); ax.set_title(title, fontsize=9, loc="left")
    ax.add_patch(Ellipse((38, 30), 7, 7, color="#555")); ax.add_patch(Rectangle((35, 33), 6, 18, color="#555"))
    ax.add_patch(Rectangle((31, 22), 14, 31, fill=False, ec=GT_C, lw=1.4, ls="--"))


def box(ax, b, c, lab, lw=1.6, ls="-", at="top"):
    ax.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec=c, lw=lw, ls=ls))
    if not lab:
        return
    x, y, va = {"top": (b[0], b[1] - 1, "bottom"), "bot": (b[0], b[1] + b[3] + 1, "top"), "right": (b[0] + b[2] + 1, b[1] + b[3] / 2, "center")}[at]
    ax.text(x, y, lab, color="white", fontsize=7, va=va, bbox=dict(boxstyle="square,pad=0.12", fc=c, ec="none"))


def fuse(dets):
    w = sum(s for _, _, s in dets)
    xy = [sum(b[0] * s for _, b, s in dets) / w, sum(b[1] * s for _, b, s in dets) / w,
          sum((b[0] + b[2]) * s for _, b, s in dets) / w, sum((b[1] + b[3]) * s for _, b, s in dets) / w]
    return [xy[0], xy[1], xy[2] - xy[0], xy[3] - xy[1]], w


fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
scene(axs[0], "1. Each model predicts boxes")
for (m, b, s), at in zip(A + B, ["top", "bot", "right", "top"]):
    box(axs[0], b, MEM_C[m], f"M{m+1} {s:.2f}", at=at)
scene(axs[1], "2. Group boxes that overlap (IoU >= 0.55),\n   at most one box per model in a group")
for (m, b, s), at in zip(A, ["top", "bot", "right"]):
    box(axs[1], b, MEM_C[m], f"M{m+1}", lw=1.2, at=at)
axs[1].add_patch(Ellipse((38, 38), 30, 46, fill=False, ec="#333", lw=1.2, ls=":"))
axs[1].text(54, 14, "group 1: M1, M2, M3", fontsize=8)
box(axs[1], B[0][1], MEM_C[3], "M4", lw=1.2)
axs[1].add_patch(Ellipse((77, 47), 22, 22, fill=False, ec="#333", lw=1.2, ls=":"))
axs[1].text(64, 64, "group 2: M4 only", fontsize=8)
fa, wa = fuse(A); fb, wb = fuse(B)
scene(axs[2], "3. Fused box = score-weighted average\n   of the boxes in the group")
box(axs[2], fa, FUSED_C, "fused", lw=2.2)
axs[2].text(52, 30, "x1 = (0.62*30 + 0.48*32\n      + 0.30*28)\n    / (0.62+0.48+0.30)\n   = %.1f\n(same for y1, x2, y2)" % fa[0], fontsize=7, family="monospace")
scene(axs[3], "4. Fused score = sum of scores / number of models")
box(axs[3], fa, FUSED_C, f"{wa/4:.2f} (3/4)", lw=2.2)
box(axs[3], fb, FUSED_C, f"{wb/4:.2f} (1/4)", lw=0.9, ls=":")
axs[3].text(2, 6, f"group 1: (0.62+0.48+0.30+0)/4 = {wa/4:.2f}\ngroup 2: (0+0+0+0.40)/4 = {wb/4:.2f}", fontsize=7, family="monospace")
axs[3].text(2, 67, "Display threshold 0.25: the person is kept,\nthe single-model false alarm is removed.", fontsize=7)
fig.suptitle("How WBF combines boxes (used in all three versions)", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.02, "Green dashed: ground truth. Inside each model (B-V1, B-V2, B-V3), WBF combines the normal and the horizontally flipped "
         "image (N = 2 views). Between models, B-V2 uses N = 2 models and B-V3 uses N = 4 models. After fusing, boxes with score < 0.005 "
         "are dropped. Numbers are an illustrative example, computed with the same rules as the code.", fontsize=7.6, wrap=True)
fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.13, wspace=0.05)
fig.savefig(sys.argv[1], dpi=200)
print(sys.argv[1], fa, wa / 4, wb / 4)
