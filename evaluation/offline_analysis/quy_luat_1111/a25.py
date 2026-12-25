import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from lib import *
import pickle
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
T = pd.read_pickle("code/T.pkl")
e = json.load(gzip.open(f"{RUNS['L']}/test_Lp2tnd_nomad.json.gz")); gt = e["gt"]
gs50, dr50 = match(gt, e["dets"], 0.5)
IMG = {im["id"]: im for im in gt["images"]}
T["fileid"] = T.file.str.replace("nomad/", "", n=1)
fid = {im["file_name"]: im["id"] for im in gt["images"]}
T["img"] = T.fileid.map(fid)
def run(mask, name):
    v = T[mask]; imgs = set(v.img)
    g = v.s_L_50.values.astype(float)
    fp_all = [(s, mx) for (i, s, tp, ig, mx, bb) in dr50 if not tp and not ig and i in imgs]
    fp = np.array([s for s, mx in fp_all]); fp_near = np.array([s for s, mx in fp_all if mx >= 0.1])
    base = ap_from(g, fp)
    cat = np.where(v.size1920 <= 6, "1 cỡ <= 6 px", np.where(v.vis_raw <= 20, "2 thấy 10-20 %", np.where(v.vis_raw <= 40, "3 thấy 30-40 %", "4 thấy >= 50 %")))
    miss = np.isnan(g) | (g < 0.15)
    print(f"\n== {name}: AP50 {base:.1f} | {len(v)} người, sót ở ngưỡng 0,15: {miss.mean()*100:.0f} % | FP {len(fp)} (quanh người thật {len(fp_near)})")
    t = pd.DataFrame({"cat": cat, "miss": miss}); s = t.groupby("cat").miss.agg(["size", "sum", "mean"]); s["share_of_miss"] = (s["sum"] / miss.sum()).round(2); print(s.round(2).to_string())
    print(f"   bỏ FP ở chỗ không có người: {ap_from(g, fp_near):.1f} ({ap_from(g, fp_near)-base:+.1f})")
    for c in sorted(set(cat)):
        g3 = g.copy(); mm = (cat == c); g3[mm] = np.where(np.isnan(g3[mm]) | (g3[mm] < 0.9), 0.9, g3[mm]); a = ap_from(g3, fp); print(f"   phát hiện hết nhóm '{c[2:]}': {a:.1f} ({a-base:+.1f})")
run(T.dist <= 50, "L TEST 10-50 m")
for d in (10, 30, 50): run(T.dist == d, f"L TEST {d} m")
