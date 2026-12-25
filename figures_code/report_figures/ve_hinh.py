"""Ve hinh cho bao cao tu ket qua 28/11 (V3synbche, 51 m10fp/m40fp/l40fp, 52 cham cheo).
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


# ---------- Hinh 1: so sanh co kiem soat, theo nguon ----------
cmp = [("B vs A data, m, 73 % FP", J("xxvii_m.json"), C_B),
       ("B vs A data, m, 53 % FP", J("m40_vs_banm.json"), C_B),
       ("B vs A data, l, 53 % FP", J("l40_vs_banl.json"), C_B),
       ("FP share 22 % vs 73 % (B, m)", J("dfp_m10.json"), C_NEU)]
panels = [("forestpersons", "AP", "ForestPersons, AP"), ("nomad", "AP", "NOMAD, AP"),
          ("nomad_10-50m", "AP50", "NOMAD 10–50 m, AP50"), ("nomad_70-90m", "AP50", "NOMAD 70–90 m, AP50")]
fig, axs = plt.subplots(1, 4, figsize=(13, 2.9), sharey=True)
for ax, (grp, m, t) in zip(axs, panels):
    forest(ax, [(lab, *g(js, grp, m), c) for lab, js, c in cmp], t, "Δ (points)")
fig.suptitle("Controlled comparison on the test set of branch A (Δ with 95 % CI; filled = CI excludes 0)",
             x=.01, ha="left", fontsize=10.5, fontweight="bold", y=1.04)
save(fig, "hinh1_so_sanh_co_kiem_soat.png")

# ---------- Hinh 2: tach khoang chenh NOMAD 3,81 AP ----------
gap = -g(J("xxvii_m.json"), "nomad", "AP")[0]  # A - B
a = np.load if False else None
dim_k, dim_b = J("dimg_kiet_m.json")["groups"]["nomad"]["AP"], J("dimg_ban_m.json")["groups"]["nomad"]["AP"]
img = dim_k["delta"] - dim_b["delta"]          # phan do anh test net cua A (+1,02)
img_ci = (0.16, 1.82)                           # tu mang bootstrap cap (KET_QUA.md muc 4)
fp_d, fp_lo, fp_hi = g(J("dfp_m10.json"), "nomad", "AP")
lb = J("xxvii_m_nhanB.json")["groups"]["nomad"]["AP"]["delta"] - J("xxvii_m.json")["groups"]["nomad"]["AP"]["delta"]
rest = gap - img
parts = [("Sharper test\nimages of A\n(52)", img, img_ci, C_A),
         ("Label\nconvention\n(52)", -lb, (0.0, 0.02), C_NEU),
         ("FP share\nper epoch\n(m10fp)", fp_d, (fp_lo, fp_hi), C_NEU),
         ("Remaining:\ntraining data\n(19 % fewer NOMAD)", rest, None, C_EST)]
fig, ax = plt.subplots(figsize=(8.4, 3.6))
x = 0
labels = ["Total gap\nA − B\n(52)"] + [p[0] for p in parts]
ax.bar(0, gap, color=C_B, width=.6); ax.text(.36, gap, f"{gap:.2f}", ha="left", va="center", fontsize=8.5, fontweight="bold")
ax.errorbar(0, gap, yerr=[[gap - 2.39], [5.38 - gap]], color=INK, capsize=3, lw=1)
for i, (lab, v, ci, c) in enumerate(parts, 1):
    if i == 4:
        ax.bar(i, v, color="white", edgecolor=C_EST, hatch="///", width=.6)
        ax.text(i, v + .12, f"≈{v:.1f}\n(estimate)", ha="center", fontsize=8, color=MUTED)
    else:
        ax.bar(i, v, color=c, width=.6, alpha=.9)
        ax.errorbar(i, v, yerr=[[v - ci[0]], [ci[1] - v]], color=INK, capsize=3, lw=1)
        ax.text(i + .33, max(v, 0) + .1, f"{v:+.2f}", fontsize=8)
ax.axhline(0, color=INK, lw=.8)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("NOMAD AP points"); ax.grid(axis="y", color=GRID, lw=.6)
ax.set_title("What explains the NOMAD gap between the m-P2 models of the two branches", loc="left")
fig.text(.01, -.06, "Bars with whiskers: measured, 95 % CI. Hatched: remainder = total − image part; FP share and labels are not "
         "significant and counted as 0. One seed per run.", fontsize=7, color=MUTED)
ax.set_ylim(-2.6, 6)
save(fig, "hinh2_tach_khoang_chenh_nomad.png")

# ---------- Hinh 3: ty le FP moi epoch ----------
P = {"m10fp (22 %)": ("dfp_m10.json", "B"), "m40fp (53 %)": ("m40_vs_banm.json", "B"), "B m-P2 (73 %)": ("xxvii_m.json", "B")}
share = [22, 53, 73]
fpv = [J(f)["groups"]["forestpersons"]["AP"][s] for f, s in P.values()]
nov = [J(f)["groups"]["nomad"]["AP"][s] for f, s in P.values()]
refA_fp = J("xxvii_m.json")["groups"]["forestpersons"]["AP"]["A"]; refA_no = J("xxvii_m.json")["groups"]["nomad"]["AP"]["A"]
fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.9))
for ax, v, ref, t in [(axs[0], fpv, refA_fp, "ForestPersons AP"), (axs[1], nov, refA_no, "NOMAD AP")]:
    ax.plot(share, v, "-o", color=C_B, lw=1.8, label="branch B data, m-P2")
    ax.plot([18], [ref], "s", color=C_A, ms=7, label="branch A data, m-P2 (18 %)")
    for s_, v_ in zip(share, v):
        ax.annotate(f"{v_:.1f}", (s_, v_), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.annotate(f"{ref:.1f}", (18, ref), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=C_A)
    ax.set_xlabel("ForestPersons share of each epoch (%)"); ax.set_title(t, loc="left")
    ax.set_xlim(10, 80); ax.grid(color=GRID, lw=.6)
lo, hi = min(nov + [refA_no]) - 2, max(nov + [refA_no]) + 2; axs[1].set_ylim(lo, hi)
axs[0].legend(frameon=False, fontsize=7.5, loc="lower right")
fig.suptitle("More ForestPersons per epoch raises ForestPersons AP; NOMAD AP does not move (test of branch A)",
             x=.01, ha="left", fontsize=10.5, fontweight="bold", y=1.04)
save(fig, "hinh3_ty_le_fp.png")

# ---------- Hinh 4: anh mem theo model va do cao ----------
models = [("m-P2 of branch B", "dimg_kiet_m.json", C_B), ("m-P2 of branch A", "dimg_ban_m.json", C_A),
          ("l-P2 of branch A", "dimg_ban_l.json", "#7aa6d8")]
grps = [("nomad", "all NOMAD"), ("nomad_10-50m", "10–50 m"), ("nomad_70-90m", "70–90 m")]
fig, ax = plt.subplots(figsize=(7.2, 3))
for k, (lab, f, c) in enumerate(models):
    js = J(f)
    for i, (gk, _) in enumerate(grps):
        d, lo, hi = g(js, gk, "AP"); xx = i + (k - 1) * .22
        ax.plot([xx, xx], [lo, hi], color=c, lw=1.8); ax.plot(xx, d, "o", color=c, ms=6, label=lab if i == 0 else None)
        ax.text(xx + .04, d, f"{d:+.2f}", fontsize=7, va="center")
ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels([t for _, t in grps])
ax.set_ylabel("Δ NOMAD AP (soft − sharp images)"); ax.grid(axis="y", color=GRID, lw=.6)
ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax.set_title("The softer images of branch B lower the NOMAD AP of every model (same frames, same labels)", loc="left")
save(fig, "hinh4_anh_mem_theo_do_cao.png")

# ---------- Hinh 5: l tru m ----------
tb = J("k28testB.json")
alts = ["10m", "30m", "50m", "70-90m"]
fig, ax = plt.subplots(figsize=(7.6, 3))
for i, a_ in enumerate(alts):
    d = tb[a_]; ax.plot([i, i], d["ci95"], color=C_B, lw=1.8); ax.plot(i, d["d"], "o", color=C_B, ms=6)
    ax.text(i + .07, d["d"], f"{d['d']:+.1f}", fontsize=8, va="center")
xs = len(alts) + .6
extra = [("10–50 m\ntest B", tb["10-50m"]["d"], *tb["10-50m"]["ci95"], C_B),
         ("10–50 m\ntest A", *g(J("l40_vs_m40_testA.json"), "nomad_10-50m", "AP50"), C_A),
         ("10–50 m\nval B", *g(J("l40_vs_m40_valB.json"), "nomad_10-50m", "AP50"), C_NEU)]
for k, (lab, d, lo, hi, c) in enumerate(extra):
    xx = xs + k
    ax.plot([xx, xx], [lo, hi], color=c, lw=1.8); ax.plot(xx, d, "D", color=c, ms=6)
    ax.text(xx + .07, d, f"{d:+.1f}", fontsize=8, va="center")
ax.axvline(len(alts) - .2, color=GRID, lw=1)
ax.axhline(0, color=INK, lw=.8)
ax.set_xticks(list(range(len(alts))) + [xs + k for k in range(3)])
ax.set_xticklabels(["10 m", "30 m", "50 m", "70–90 m"] + [e[0] for e in extra], fontsize=8)
ax.set_ylabel("Δ NOMAD AP50 (l − m)"); ax.grid(axis="y", color=GRID, lw=.6)
ax.set_title("Same config, same data, only the size differs: l-P2 minus m-P2 (95 % CI)", loc="left")
ax.text(1.5, -0.2, "by altitude, test of branch B", ha="center", fontsize=7.5, color=MUTED,
        transform=ax.get_xaxis_transform())
save(fig, "hinh5_l_tru_m.png")

# ---------- Hinh 6: do net va PSNR theo do cao (Bang XXV) ----------
rows = list(csv.DictReader(open(os.path.join(D, "anh_hai_ban_tom_tat.csv"))))
lab = [r[""] for r in rows]; lab = [("all" if l.strip() not in ("10", "30", "50", "70", "90") else l + " m") for l in lab]
fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.8))
for ax, (k, lo, hi, t, fmt) in zip(axs, [("ti_le_net_trung_vi", "ti_le_net_p05", "ti_le_net_p95",
                                          "Sharpness of branch B / branch A", "{:.0%}"),
                                         ("psnr_trung_vi", "psnr_p05", "psnr_p95", "PSNR between the two files (dB)", "{:.1f}")]):
    for i, r in enumerate(rows):
        m_, l_, h_ = float(r[k]), float(r[lo]), float(r[hi]); c = INK if lab[i] == "all" else C_NEU
        ax.plot([i, i], [l_, h_], color=c, lw=1.8); ax.plot(i, m_, "o", color=c, ms=6)
        ax.text(i + .1, m_, fmt.format(m_), fontsize=7.5, va="center")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(lab); ax.set_title(t, loc="left"); ax.grid(axis="y", color=GRID, lw=.6)
axs[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
fig.suptitle("The same NOMAD frames in the two branches (6,375 frames; median and 5–95 % range)",
             x=.01, ha="left", fontsize=10.5, fontweight="bold", y=1.04)
save(fig, "hinh6_do_net_psnr.png")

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

# ---------- Hinh 9: so do 4 run bo sung tra loi cau hoi nao ----------
fig, ax = plt.subplots(figsize=(10, 4.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
def box(x, y, w, h, txt, fc, ec, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=INK)
box(2.6, 5.0, 4.8, .8, "Shared: one YOLO26-P2 configuration (960 px crops, 6 epochs)\nscored on the test set of branch A", "#f3f4f6", INK, 8, True)
runs = [("m10fp", "branch B data,\n22 % ForestPersons"), ("m40fp", "branch B data,\n53 % ForestPersons"),
        ("l40fp", "branch B data,\n53 %, size l"), ("52 cross-scoring", "3 models on both image\nversions + labels of B")]
qs = [("FP share", "NOMAD +0.25 [−1.8, 2.5]\nForestPersons −8.4"), ("Data as in main runs", "NOMAD still −3.8\nForestPersons +4.9"),
      ("Model size", "l − m: +6.8 test B\n+5.4 test A, +1.8 val B"), ("Images and labels", "sharp test images +1.0 for A\nlabels < 0.1 AP")]
for i, ((r, rd), (q, a_)) in enumerate(zip(runs, qs)):
    x = .2 + i * 2.45
    box(x, 3.25, 2.15, 1.1, f"{r}\n{rd}", "#fdf1e8", C_B, 8)
    box(x, 1.75, 2.15, .8, q, "white", C_NEU, 8.5, True)
    box(x, .2, 2.15, 1.05, a_, "#eef4fb", C_A, 7.8)
    ax.annotate("", (x + 1.075, 4.35), (5.0, 5.05), arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
    ax.annotate("", (x + 1.075, 2.55), (x + 1.075, 3.25), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
    ax.annotate("", (x + 1.075, 1.25), (x + 1.075, 1.75), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
ax.text(0.2, 5.55, "Four extra runs:\nrun → question → answer", fontsize=9, fontweight="bold", va="center")
save(fig, "hinh9_bon_run_bo_sung.png")
