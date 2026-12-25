"""Figures of branch B for the report (results of 28/11: l vs m size, synthetic data by altitude and visibility, V3synbche).
Chay: python ve_hinh.py   (doc data/*.json, ghi hinh/*.png, 300 dpi). Chi can matplotlib + numpy.
Moi so trong hinh lay thang tu file json/csv trong data/, khong go tay."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "data"); O = os.path.join(H, "hinh"); os.makedirs(O, exist_ok=True)
J = lambda f: json.load(open(os.path.join(D, f)))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold"})
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
C_A, C_B, C_NEU, C_EST = "#2f6db5", "#c2571a", "#4b5563", "#9ca3af"


def save(fig, name):
    fig.savefig(os.path.join(O, name), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("ghi", name)


def g(js, grp, m):
    d = js["groups"][grp][m]
    return d["delta"], d["ci95"][0], d["ci95"][1]


def forest(ax, rows, title, xlabel):
    """rows: (label, d, lo, hi, color). Diem + CI, duong 0; CI khong chua 0 thi to dam."""
    y = np.arange(len(rows))[::-1]
    for yi, (lab, d, lo, hi, c) in zip(y, rows):
        sig = lo > 0 or hi < 0
        ax.plot([lo, hi], [yi, yi], color=c, lw=2.2 if sig else 1.4, alpha=1 if sig else .55, solid_capstyle="round")
        ax.plot(d, yi, "o", color=c, ms=6 if sig else 5, mfc=c if sig else "white", mew=1.5)
        ax.text(hi, yi + .22, f"{d:+.2f}", fontsize=7.5, color=INK, ha="right")
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_title(title, loc="left"); ax.set_xlabel(xlabel); ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_ylim(-.6, len(rows) - .4)


# ---------- Hinh 5: l tru m ----------
tb = J("k28testB.json")
alts = ["10m", "30m", "50m", "70-90m"]
fig, ax = plt.subplots(figsize=(7.6, 3))
for i, a_ in enumerate(alts):
    d = tb[a_]; ax.plot([i, i], d["ci95"], color=C_B, lw=1.8); ax.plot(i, d["d"], "o", color=C_B, ms=6)
    ax.text(i + .07, d["d"], f"{d['d']:+.1f}", fontsize=8, va="center")
xs = len(alts) + .6
extra = [("10–50 m\ntest B", tb["10-50m"]["d"], *tb["10-50m"]["ci95"], C_B),
         ("10–50 m\nval B", *g(J("l40_vs_m40_valB.json"), "nomad_10-50m", "AP50"), C_NEU)]
for k, (lab, d, lo, hi, c) in enumerate(extra):
    xx = xs + k
    ax.plot([xx, xx], [lo, hi], color=c, lw=1.8); ax.plot(xx, d, "D", color=c, ms=6)
    ax.text(xx + .07, d, f"{d:+.1f}", fontsize=8, va="center")
ax.axvline(len(alts) - .2, color=GRID, lw=1)
ax.axhline(0, color=INK, lw=.8)
ax.set_xticks(list(range(len(alts))) + [xs + k for k in range(len(extra))])
ax.set_xticklabels(["10 m", "30 m", "50 m", "70–90 m"] + [e[0] for e in extra], fontsize=8)
ax.set_ylabel("Δ NOMAD AP50 (l − m)"); ax.grid(axis="y", color=GRID, lw=.6)
ax.set_title("Same config, same data, only the size differs: l-P2 minus m-P2 (95 % CI)", loc="left")
ax.text(1.5, -0.2, "by altitude, test of branch B", ha="center", fontsize=7.5, color=MUTED,
        transform=ax.get_xaxis_transform())
save(fig, "hinh5_l_tru_m.png")

# ---------- Hinh 7: synthetic theo muc thay x do cao (test) ----------
vt = J("k28vat.json")
pairs = [("V3syn-T13nb", "Whole synthetic renders (15–70 m), 8 epochs from COCO\n(V3syn − T13nb)"),
         ("V3-V3_khong_syn_4", "Synthetic member (people pasted at 50–90 m) in the\n4-model system (V3 − V3 with T13nbs1)")]
ALT = ["10m", "30m", "50m", "70m", "90m"]; VIS = ["v20", "v40", "v70", "v100"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2))
for ax, (pk, t) in zip(axs, pairs):
    M = np.array([[vt["pairs"][pk][f"{a_}|{v}"]["d"] for v in VIS] for a_ in ALT])
    im = ax.imshow(M, cmap="RdBu", vmin=-8, vmax=8, aspect="auto")
    for i, a_ in enumerate(ALT):
        for j, v in enumerate(VIS):
            c = vt["pairs"][pk][f"{a_}|{v}"]; sig = c["ci"][0] > 0 or c["ci"][1] < 0
            ax.text(j, i, f"{c['d']:+.1f}" + ("*" if sig else ""), ha="center", va="center", fontsize=8,
                    fontweight="bold" if sig else "normal", color="white" if abs(c["d"]) > 5 else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(["20 %", "40 %", "70 %", "100 %"]); ax.set_xlabel("visible part of the person")
    ax.set_yticks(range(5)); ax.set_yticklabels([a_.replace("m", " m") for a_ in ALT]); ax.set_title(t, loc="left", fontsize=9)
    for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=axs, fraction=.025, pad=.02); cb.set_label("Δ AP50 (test)")
fig.suptitle("Where synthetic data helps on the test set: the sign follows altitude, not occlusion (* = 95 % CI excludes 0)",
             x=.01, ha="left", fontsize=10, fontweight="bold", y=1.05)
save(fig, "hinh7_synthetic_vis_do_cao.png")

# ---------- Hinh 8: V3synbche, luat A ----------
cv, ct = J("k28che.json")["A_boot"]["10-50m"], J("k28chetest.json")["A_boot"]["10-50m"]
keys = [("v20+40", "20–40 % visible\n(main cell)"), ("v100", "100 % visible"), ("occ-v100", "occluded − visible\n(occlusion-specific)")]
fig, ax = plt.subplots(figsize=(7.2, 3))
for k, (src, c, lab_) in enumerate([(cv, C_NEU, "validation (10 actors)"), (ct, C_B, "test, opened once (20 actors)")]):
    for i, (kk, _) in enumerate(keys):
        d = src[kk]; xx = i + (k - .5) * .25
        ax.plot([xx, xx], d["ci"], color=c, lw=1.8); ax.plot(xx, d["d"], "o", color=c, ms=6, label=lab_ if i == 0 else None)
        ax.text(xx + .05, d["d"], f"{d['d']:+.2f}", fontsize=7.5, va="center")
ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels([t for _, t in keys], fontsize=8)
ax.set_ylabel("Δ AP50, NOMAD 10–50 m"); ax.grid(axis="y", color=GRID, lw=.6)
ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax.set_title("Heavily occluded synthetic people (86.6 % vs 7.8 %): V3synbche − V3synbft (95 % CI)", loc="left")
save(fig, "hinh8_v3synbche.png")

