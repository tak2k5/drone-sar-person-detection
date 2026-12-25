import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import pickle
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
V = pd.read_pickle("code/V.pkl"); out = pickle.load(open("code/val_match.pkl", "rb"))
def budget(V, gs50, dr50, gs10, name, dmask):
    v = V[dmask]; ids = list(v.index); imgs = set(v.image_id)
    g = np.array([gs50[i] for i in ids]); fp = np.array([s for (i, s, tp, ig, mx, bb) in dr50 if not tp and not ig and i in imgs])
    fp_near = np.array([s for (i, s, tp, ig, mx, bb) in dr50 if not tp and not ig and i in imgs and mx >= 0.1])   # FP do lệch box quanh người thật
    fp_far = np.array([s for (i, s, tp, ig, mx, bb) in dr50 if not tp and not ig and i in imgs and mx < 0.1])
    base = ap_from(g, fp)
    cat = np.where(v.size1920 <= 6, "1 cỡ <= 6 px", np.where(v.vis_raw <= 20, "2 thấy 10-20 %", np.where(v.vis_raw <= 40, "3 thấy 30-40 %", "4 thấy >= 50 %")))
    miss = np.isnan(g) | (g < 0.15)
    print(f"\n== {name}: AP50 {base:.1f} | {len(ids)} người, sót ở ngưỡng 0,15: {miss.mean()*100:.0f} % | FP: {len(fp)} (quanh người thật {len(fp_near)}, chỗ khác {len(fp_far)})")
    t = pd.DataFrame({"cat": cat, "miss": miss}); s = t.groupby("cat").miss.agg(["size", "sum", "mean"]); s["share_of_miss"] = (s["sum"] / miss.sum()).round(2); print(s.round(2).to_string())
    # phản thực tế
    def ap_if(gg, ff): return ap_from(gg, ff)
    res = {"gốc": base}
    res["bỏ FP ở chỗ không có người (vật tĩnh)"] = ap_if(g, fp_near)
    g2 = g.copy(); g10 = np.array([gs10[i] for i in ids]); m = np.isnan(g2) & ~np.isnan(g10); g2[m] = g10[m]
    res["sửa hết lệch box (IoU 0,1 tính đúng)"] = ap_if(g2, np.array([s for (i, s, tp, ig, mx, bb) in dr50 if not tp and not ig and i in imgs and mx < 0.1]))
    for c in sorted(set(cat)):
        g3 = g.copy(); mm = (cat == c); g3[mm] = np.where(np.isnan(g3[mm]) | (g3[mm] < 0.9), 0.9, g3[mm]); res[f"phát hiện hết nhóm '{c[2:]}' (điểm 0,9)"] = ap_if(g3, fp)
    for k, val in res.items(): print(f"   {k:55s} {val:5.1f}  ({val-base:+.1f})")
for k in ("L", "Ld3s1"):
    gs50, dr50 = out[(k, 0.5)]; gs10, _ = out[(k, 0.1)]
    budget(V, gs50, dr50, gs10, f"{k} val 10-50 m", V.dist <= 50)
gs50, dr50 = out[("L", 0.5)]; gs10, _ = out[("L", 0.1)]
for d in (10, 30, 50): budget(V, gs50, dr50, gs10, f"L val {d} m", V.dist == d)
