"""Kiểm chứng cho tài liệu "Hướng đi tiếp theo" (29/10):
1) Người thấy 20 % hỏng vì box lệch (định vị) hay vì không nhận ra: AP50 / AP25 / AP10 / trúng tâm theo mức thấy và độ cao.
2) Trần lợi ích của việc bỏ báo nhầm nền, tách theo mức thấy.
3) Độ nhạy của val: độ lệch chuẩn bootstrap của hiệu hai model (NOMAD theo actor, FP theo video), suy ra mức chênh nhỏ nhất đo được.
"""
import sys, json, pickle, gzip
sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/an6")
sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/an5")
from match import *  # noqa
from val_load import load_val
from collections import defaultdict
import numpy as np

OUT = {}
R4 = f"{SP}/r4"
va = load_val(f"{R4}/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
vb = load_val(f"{R4}/val_eval_ref_joint_v4_nomad.json.gz")
vims, vgts = va[0], va[1]
VAL = {"S3": va[2], "joint_v4": vb[2], "WBF": pickle.load(open(f"{SP}/an5/val_wbf.pkl", "rb"))}
tims, tgts, _ = load_test()
TEST = {"S3": load_preds(f"{R4}/results/nomad_yolo26m-p2_joint-v5s3z/nomad_yolo26m-p2_joint-v5s3z_preds.json"),
        "joint_v4@3840": load_preds("/mnt/project-files/nomad_yolo26m-p2_joint-v4-m_preds.json")}

CRIT = {"AP50": sim_iou(0.5), "AP25": sim_iou(0.25), "AP10": sim_iou(0.1), "APc": sim_center()}
SUB = {"all": None, "v20": lambda a: a.get("vis") == 20, "v40": lambda a: a.get("vis") == 40,
       "v70": lambda a: a.get("vis") == 70, "v100": lambda a: a.get("vis") == 100,
       "raw10": lambda a: a.get("vis_raw") == 10, "raw20": lambda a: a.get("vis_raw") == 20, "raw30": lambda a: a.get("vis_raw") == 30,
       "v20+40": lambda a: a.get("vis") in (20, 40), "v40+": lambda a: (a.get("vis") or 0) >= 40}


def sel(ims, dists):
    return {i: im for i, im in ims.items() if im["distance_m"] in dists}


# kiểm tra: AP50 qua per_image_sim phải khớp evlib.per_image
s1030 = sel(vims, (10, 30))
chk_a = ap_parts(list(per_image(s1030, vgts, VAL["S3"]).values()))
chk_b = ap_parts(list(per_image_sim(s1030, vgts, VAL["S3"], sim_iou(0.5)).values()))
print(f"kiểm tra khớp AP50 val S3 10–30 m: evlib {chk_a:.2f} | match.py {chk_b:.2f}")
assert abs(chk_a - chk_b) < 1e-6

# 1) bảng theo tiêu chí × nhóm
PARTS = {}  # (set, model, dists, crit, sub) -> {iid: part}
def table(setname, ims, gts, preds_by_model, dists_list, subs, crits):
    rows = []
    for dists in dists_list:
        S = sel(ims, dists)
        for m, P in preds_by_model.items():
            for c in crits:
                for sname in subs:
                    R = per_image_sim(S, gts, P, CRIT[c], keep_gt=SUB[sname])
                    PARTS[(setname, m, dists, c, sname)] = R
                    n = sum(p[3] for p in R.values())
                    ap = ap_parts(list(R.values()))
                    rmax = max_recall(list(R.values()))
                    r01 = recall_at_fppi(list(R.values()), len(S), 0.1)
                    rows.append(dict(set=setname, model=m, dist="-".join(map(str, dists)), crit=c, sub=sname, n=n,
                                     ap=round(ap, 1), rmax=round(rmax, 1), r_fppi01=round(r01, 1)))
    return rows

subs_main = ["all", "v20", "v40", "v70", "v100", "raw10", "raw20", "raw30", "v40+"]
rows = table("val", vims, vgts, VAL, [(10, 30), (10,), (30,), (50,)], subs_main, list(CRIT))
rows += table("test", tims, tgts, TEST, [(10, 30), (10,), (30,), (50,)], subs_main, list(CRIT))
OUT["table"] = rows

def show(setname, dist, model):
    print(f"\n[{setname}] {model} {dist} m  (AP; recall tối đa trong ngoặc)")
    print(f"{'nhóm':8}{'n':>6} " + " ".join(f"{c:>13}" for c in CRIT))
    for sname in subs_main:
        rr = {r["crit"]: r for r in rows if r["set"] == setname and r["model"] == model and r["dist"] == dist and r["sub"] == sname}
        if not rr:
            continue
        n = next(iter(rr.values()))["n"]
        print(f"{sname:8}{n:6d} " + " ".join(f"{rr[c]['ap']:6.1f} ({rr[c]['rmax']:4.1f})" for c in CRIT))

for st, models in (("val", VAL), ("test", TEST)):
    for m in models:
        for dist in ("10-30", "10", "30", "50"):
            show(st, dist, m)

# 2) trần lợi ích khi bỏ hết báo nhầm nền, theo mức thấy (AP50, 10–30 m)
print("\n== Bỏ hết báo nhầm nền (box không chạm người nào ở IoU 0,1), AP50 10–30 m")
orc = []
for st, ims, gts, models in (("val", vims, vgts, VAL), ("test", tims, tgts, TEST)):
    S = sel(ims, (10, 30))
    for m, P in models.items():
        Pn = no_bg(S, gts, P)
        line = []
        for sname in ("all", "v20", "v40", "v70", "v100", "v40+"):
            a = ap_parts(list(per_image(S, gts, P, keep_gt=SUB[sname]).values()))
            b = ap_parts(list(per_image(S, gts, Pn, keep_gt=SUB[sname]).values()))
            orc.append(dict(set=st, model=m, sub=sname, base=round(a, 1), no_bg=round(b, 1), gain=round(b - a, 1)))
            line.append(f"{sname} {a:.1f}→{b:.1f} (+{b - a:.1f})")
        print(f"{st:5} {m:14} " + " | ".join(line))
OUT["oracle_nobg"] = orc

# 3) độ nhạy: sd bootstrap theo actor của hiệu hai model trên val NOMAD 10–30 m
print("\n== Val NOMAD 10–30 m: hiệu hai model, bootstrap theo actor (B=1000)")
pw = []
acts = sorted({im["actor"] for im in s1030.values()})
def by_actor(R):
    d = defaultdict(list)
    for i, im in s1030.items():
        d[im["actor"]].append(R[i])
    return d
for c, sname in (("AP50", "all"), ("AP50", "v20"), ("AP50", "v40"), ("AP50", "v20+40"), ("AP50", "v40+"), ("APc", "v20+40"), ("APc", "all")):
    if ("val", "S3", (10, 30), c, sname) not in PARTS:
        for m, P in VAL.items():
            PARTS[("val", m, (10, 30), c, sname)] = per_image_sim(s1030, vgts, P, CRIT[c], keep_gt=SUB[sname])
    for A, B in (("S3", "joint_v4"), ("WBF", "S3"), ("WBF", "joint_v4")):
        r = boot_diff(by_actor(PARTS[("val", A, (10, 30), c, sname)]), by_actor(PARTS[("val", B, (10, 30), c, sname)]), acts, B=1000)
        d = ap_parts(list(PARTS[("val", A, (10, 30), c, sname)].values())) - ap_parts(list(PARTS[("val", B, (10, 30), c, sname)].values()))
        pw.append(dict(set="nomad_val", crit=c, sub=sname, pair=f"{A}-{B}", diff=round(d, 1), sd=round(r["sd_d"], 2),
                       ci=r["ci_d"], p_le0=r["p_le0"], mde80=round(2.8 * r["sd_d"], 1)))
        print(f"{c:5} {sname:7} {A}-{B:9} hiệu {d:+5.1f}  sd {r['sd_d']:.2f}  CI95 {r['ci_d']}  P(≤0) {r['p_le0']:.3f}  MDE80 ≈ {2.8 * r['sd_d']:.1f}")

# 4) FP val (tập con 1 000 ảnh, 57 video): gắn mức thấy từ nhãn sạch, bootstrap theo video
L = pickle.load(open(f"{SP}/k/lab/fp_lab.pkl", "rb"))["clean"]["val"]
fn2 = {im["file_name"]: im for im in L["images"]}
lab = defaultdict(list)
for a in L["annotations"]:
    lab[a["image_id"]].append(a)
def load_fp(path):
    d = json.load(gzip.open(path))
    ims = {im["id"]: im for im in d["gt"]["images"]}
    gts = defaultdict(list); bad = 0
    for a in d["gt"]["annotations"]:
        im = ims[a["image_id"]]; li = fn2[im["file_name"].split("fp/", 1)[1]]
        best, bd = None, 1e9
        for b in lab[li["id"]]:
            dd = sum(abs(x - y) for x, y in zip(a["bbox"], b["bbox"]))
            if dd < bd: best, bd = b, dd
        if best is None or bd > 1.0:
            bad += 1; a = {**a, "vis": None}
        else:
            a = {**a, "vis": best.get("vis")}
        gts[a["image_id"]].append(a)
    pr = defaultdict(list)
    for x in d["dets"]:
        pr[x["image_id"]].append(x)
    return ims, gts, pr, bad
fa = load_fp(f"{R4}/val_eval_joint-yolo26m-p2-train-v5s3z_fp.json.gz")
fb = load_fp(f"{R4}/val_eval_ref_joint_v4_fp.json.gz")
fims, fgts = fa[0], fa[1]
print(f"\n== FP val tập con: {len(fims)} ảnh, box không gắn được mức thấy: {fa[3]} / {fb[3]}")
cnt = defaultdict(int)
for g in fgts.values():
    for a in g:
        if not a["iscrowd"]: cnt[a["vis"]] += 1
print("số người theo mức thấy:", dict(cnt))
seqs = sorted({im["seq"] for im in fims.values()})
def by_seq(R):
    d = defaultdict(list)
    for i, im in fims.items():
        d[im["seq"]].append(R[i])
    return d
for sname in ("all", "v20", "v40", "v20+40", "v70", "v100"):
    RA = per_image(fims, fgts, fa[2], keep_gt=SUB[sname]); RB = per_image(fims, fgts, fb[2], keep_gt=SUB[sname])
    r = boot_diff(by_seq(RA), by_seq(RB), seqs, B=1000)
    a, b = ap_parts(list(RA.values())), ap_parts(list(RB.values()))
    n = sum(p[3] for p in RA.values())
    pw.append(dict(set="fp_val_1000", crit="AP50", sub=sname, pair="S3-joint_v4", n=n, a=round(a, 1), b=round(b, 1), diff=round(a - b, 1),
                   sd=round(r["sd_d"], 2), ci=r["ci_d"], p_le0=r["p_le0"], mde80=round(2.8 * r["sd_d"], 1)))
    print(f"AP50 {sname:7} n {n:5d}  S3 {a:5.1f}  joint_v4 {b:5.1f}  hiệu {a - b:+5.1f}  sd {r['sd_d']:.2f}  CI95 {r['ci_d']}  MDE80 ≈ {2.8 * r['sd_d']:.1f}")
OUT["power"] = pw
json.dump(OUT, open("/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/an6/verify_out.json", "w"), ensure_ascii=False, indent=1)
print("\nđã ghi verify_out.json")
