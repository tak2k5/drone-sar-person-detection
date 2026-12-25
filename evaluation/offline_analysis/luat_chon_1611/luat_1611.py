"""Áp luật chọn 16/11 (ghi trước khi có số) cho các công thức mới so với 3 seed đối chứng, trên val NOMAD 10–50 m.

Dùng:  python3 luat_1611.py --ctrl Ld4=DIR Ld4s1=DIR Ld4s2=DIR --recipe Ld5 Ld5=DIR Ld5s1=DIR Ld5s2=DIR \
           --recipe Ld4ad ... --recipe Ld5ad ... [--pair Ld5ad Ld5] [--n 5000]
DIR là thư mục ket_qua_<RUN> đã giải nén (eval_nomad_val.json.gz, eval_fp_val.json.gz, tn_dets.json.gz, ket_qua.json).
Thứ tự trong --ctrl và trong mỗi --recipe là seed 0, 1, 2.

Luật (Kiet chốt 15/11 và 16/11):
  1. TB 3 seed > TB 3 seed đối chứng, bootstrap theo actor val, P(≤0) qua ngưỡng Holm lùi dần 0,1/(k−i+1) với k = số công thức.
  2. Mỗi seed > seed đối chứng cùng số.
  3. AP50 10–50 m của người thấy 20 % và 40 %: TB không thấp hơn TB đối chứng.
  4. FP val AP50: TB không thấp hơn TB đối chứng quá 0,5.
  5. Báo nhầm trên ảnh TN 10–50 m, mỗi seed đặt ngưỡng để recall val 10–50 m bằng recall vận hành của seed đối chứng cùng số:
     TB không cao hơn TB báo nhầm của đối chứng tại ngưỡng riêng.
  Nhiều công thức qua: lấy công thức tăng nhiều nhất. Không công thức nào qua: hệ cuối giữ nguyên.
Cách tính AP, khớp box, bootstrap (random.Random(0), 5000 lần) giữ đúng như bước D ngày 13/11 (d2.py) để số so được với nhau."""
import argparse, gzip, json, os, random, sys
from collections import defaultdict

sys.path[:0] = ["/mnt/project-files/notes/code_v5", "/mnt/project-files/notes/code_v6"]
os.environ.setdefault("FA26_NOMAD_SPLIT", "v4")
import numpy as np
import fa26_common as C, fa26_t5 as T

ap_ = argparse.ArgumentParser()
ap_.add_argument("--ctrl", nargs=3, required=True)
ap_.add_argument("--recipe", nargs="+", action="append", required=True, help="TÊN R=DIR Rs1=DIR Rs2=DIR (thiếu seed: chỉ là xem trước)")
ap_.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"), help="chỉ báo cáo: A − B theo từng seed")
ap_.add_argument("--n", type=int, default=5000)
ap_.add_argument("--alpha", type=float, default=0.1)
ap_.add_argument("--k", type=int, default=None, help="số công thức của luật (Holm); mặc định = số --recipe")
A = ap_.parse_args()


def kv(s):
    k, v = s.split("=", 1)
    return k, v


CT = [kv(x) for x in A.ctrl]
REC = {r[0]: [kv(x) for x in r[1:]] for r in A.recipe}
PREVIEW = [r[0] for r in A.recipe if len(r) != 4]
assert all(len(r) >= 3 for r in A.recipe), "mỗi công thức cần ít nhất 2 seed"
if PREVIEW:
    print(f"XEM TRƯỚC, KHÔNG PHẢI KẾT LUẬN: {PREVIEW} chưa đủ 3 seed (so với các seed đối chứng cùng số; TB đối chứng vẫn là 3 seed)")
D = dict(CT)
for v in REC.values():
    D.update(dict(v))
CTN = [k for k, _ in CT]
RN = {name: [k for k, _ in v] for name, v in REC.items()}
RUNS = list(D)

E = {k: T.load_eval(f"{v}/eval_nomad_val.json.gz") for k, v in D.items()}
F = {k: T.load_eval(f"{v}/eval_fp_val.json.gz") for k, v in D.items()}
KQ = {k: json.load(open(f"{v}/ket_qua.json")) for k, v in D.items()}
TN = {k: json.load(gzip.open(f"{v}/tn_dets.json.gz")) for k, v in D.items()}
OP = {k: KQ[k]["results"]["nomad_val"]["calib"]["thr_op"] for k in RUNS}
gt = E[CTN[0]]["gt"]
img = {im["id"]: im for im in gt["images"]}
gts = defaultdict(list)
for a in gt["annotations"]:
    gts[a["image_id"]].append(a)

# ---------------------------------------------------------------- kiểm tính nhất quán trước khi so
print("== KIỂM ĐẦU VÀO")
md = {k: (E[k]["meta"].get("infer"), C.gt_md5(E[k]["gt"])[:8]) for k in RUNS}
assert len(set(md.values())) == 1, f"khác cách suy luận hoặc khác GT val: {md}"
assert len({C.gt_md5(F[k]["gt"])[:8] for k in RUNS}) == 1, "khác GT FP val"
tn_key = {k: json.dumps(sorted((i["id"], i["file_name"]) for i in TN[k]["images"])) for k in RUNS}
assert len(set(tn_key.values())) == 1 and len({TN[k]["infer"] for k in RUNS}) == 1, "ảnh TN hoặc cách suy luận TN khác nhau"
print("  suy luận và GT val giống nhau ở mọi run:", md[RUNS[0]], "| ảnh TN:", len(TN[RUNS[0]]["images"]))
BAD = []
for k in RUNS:
    q = KQ[k]
    seed_want = (CTN.index(k) if k in CTN else next(v.index(k) for v in RN.values() if k in v))
    row = {"seed": q.get("seed"), "lượt/epoch": q.get("n_views_per_epoch"), "epoch cuối": q["weights"].get("epoch"),
           "epochs": q["weights"].get("epochs"), "phút": q.get("total_min"), "cảnh báo": q.get("warnings"),
           "smoke": q.get("smoke")}
    rk = q.get("t5_ranks")
    if rk is not None:
        row["GPU tự kiểm"] = [(r["rank"], r.get("views"), r.get("mod_params"), r.get("nwd"), list((r.get("dan_pool") or {}).values()))
                              for r in rk]
    if q.get("seed") != seed_want:
        BAD.append(f"{k}: seed {q.get('seed')}, vị trí trong dòng lệnh là seed {seed_want}")
    if q.get("smoke"):
        BAD.append(f"{k}: kết quả chạy thử (smoke), không phải run thật")
    # số epoch đã train: đếm dòng của train/results.csv (weights.epoch = -1 chỉ nói checkpoint đã được gọt, không nói đủ epoch)
    csv_p = os.path.join(D[k], "train", "results.csv")
    n_done = None
    if os.path.exists(csv_p):
        with open(csv_p, encoding="utf-8") as fh:
            n_done = sum(1 for ln in fh.read().splitlines()[1:] if ln.strip())
    row["epoch đã train"] = n_done
    if n_done is None:
        BAD.append(f"{k}: không có train/results.csv nên không kiểm được số epoch đã train")
    elif row["epochs"] is not None and n_done < int(row["epochs"]):
        BAD.append(f"{k}: mới train {n_done}/{row['epochs']} epoch")
    if q.get("warnings"):
        BAD.append(f"{k}: có cảnh báo {q['warnings']}")
    if rk is not None and k not in CTN and sorted(max(r["rank"], 0) for r in rk) != [0, 1]:
        BAD.append(f"{k}: tự kiểm không đủ 2 GPU: {[r['rank'] for r in rk]}")
    print(f"  {k:8s}", row)
for name, ks in RN.items():   # ba seed của một công thức phải cùng công thức
    sig = {json.dumps([KQ[k].get("n_views_per_epoch"), [(s.get("version"), s.get("repeat")) for s in (KQ[k].get("dan") or {}).get("sources", [])],
                       sorted({json.dumps(r.get("mod"), sort_keys=True) for r in (KQ[k].get("t5_ranks") or [])})]) for k in ks}
    if len(sig) != 1:
        BAD.append(f"công thức {name}: ba seed không cùng cấu hình {sig}")
print("  ĐIỂM CẦN XEM TRƯỚC KHI TIN KẾT QUẢ:" if BAD else "  không có điểm lệch nào.", *BAD, sep="\n    ")


# ---------------------------------------------------------------- khớp box và AP (như an1.py / d2.py)
def iou_mat(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]; bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:3] * a[:, 3:4] + (b[:, 2] * b[:, 3])[None] - inter + 1e-9)


def by_img(dets):
    r = defaultdict(list)
    for d in dets:
        r[d["image_id"]].append(d)
    return r


def match(r, ids, thr=0.5, ign=None):
    """Khớp tham lam kiểu COCO (r = by_img(dets)). Trả điểm, đúng/sai của từng dự đoán và số GT được tính."""
    S, TP, n_gt = [], [], 0
    for i in ids:
        g = gts.get(i, []); d = sorted(r.get(i, []), key=lambda x: -x["score"])[:100]
        gi = np.array([bool(a.get("iscrowd")) or bool(ign and ign(a)) for a in g], bool)
        n_gt += int((~gi).sum())
        if not d:
            continue
        M = iou_mat([x["bbox"] for x in d], [a["bbox"] for a in g]) if g else np.zeros((len(d), 0))
        if g and gi.any():
            db = np.asarray([x["bbox"] for x in d], float); gb = np.asarray([a["bbox"] for a in g], float)[gi]
            iw = np.clip(np.minimum(db[:, None, 0] + db[:, None, 2], gb[None, :, 0] + gb[None, :, 2]) - np.maximum(db[:, None, 0], gb[None, :, 0]), 0, None)
            ih = np.clip(np.minimum(db[:, None, 1] + db[:, None, 3], gb[None, :, 1] + gb[None, :, 3]) - np.maximum(db[:, None, 1], gb[None, :, 1]), 0, None)
            M[:, gi] = iw * ih / (db[:, 2:3] * db[:, 3:4] + 1e-9)
        used = np.zeros(len(g), bool)
        for k, x in enumerate(d):
            j, b = -1, thr
            for t in np.argsort(-M[k]) if len(g) else []:
                if M[k, t] < b: break
                if used[t] and not gi[t]: continue
                if j >= 0 and not gi[j] and gi[t]: break
                j, b = t, M[k, t]
            if j >= 0:
                if gi[j]: continue
                used[j] = True; S.append(x["score"]); TP.append(1)
            else:
                S.append(x["score"]); TP.append(0)
    return np.array(S), np.array(TP), n_gt


def ap_from(parts):
    S = np.concatenate([p[0] for p in parts]); TPm = np.concatenate([p[1] for p in parts]); n = sum(p[2] for p in parts)
    if n == 0 or len(S) == 0: return 0.0
    o = np.argsort(-S, kind="stable"); tp = np.cumsum(TPm[o]); fp = np.cumsum(1 - TPm[o])
    rec = tp / n; pre = np.maximum.accumulate((tp / np.maximum(tp + fp, 1e-9))[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return 100 * float(np.mean(np.where(idx < len(pre), pre[np.minimum(idx, len(pre) - 1)], 0)))


def ci(d):
    return f"CI95 [{np.percentile(d, 2.5):+.2f}; {np.percentile(d, 97.5):+.2f}] P(≤0) {np.mean(np.asarray(d) <= 0):.4f}"


BI = {k: by_img(E[k]["dets"]) for k in RUNS}
ix = {n: k for k, n in enumerate(RUNS)}
RES = {name: {} for name in RN}
BOOT = {}
for lab, dists, ign in (("10-50 m", (10, 30, 50), None), ("10-50 m, thấy 20+40", (10, 30, 50), lambda a: a.get("vis") not in (20, 40)),
                        ("10-30 m", (10, 30), None), ("70-90 m", (70, 90), None)):
    ids = T.nomad_ids(gt, dists)
    PI = {n: {i: match(BI[n], [i], ign=ign) for i in ids} for n in RUNS}
    by = defaultdict(list)
    for i in ids: by[img[i]["actor"]].append(i)
    act = sorted(by)
    f = lambda n, s: ap_from([PI[n][i] for a in s for i in by[a]])
    pt = {n: f(n, act) for n in RUNS}
    rng = random.Random(0); M = np.zeros((A.n, len(RUNS)))
    for it in range(A.n):
        s = [rng.choice(act) for _ in act]
        M[it] = [f(n, s) for n in RUNS]
    col = lambda n: M[:, ix[n]]
    mC = np.mean([col(n) for n in CTN], 0); pC = float(np.mean([pt[n] for n in CTN]))
    print(f"\n== {lab} ({len(act)} actor, {len(ids)} ảnh). Đối chứng TB {pC:.2f} ({', '.join(f'{pt[n]:.2f}' for n in CTN)})")
    if lab == "10-50 m":
        print("   so với AP50_10_50m trong ket_qua.json:", {n: (round(pt[n], 2), KQ[n]["results"]["nomad_val"].get("AP50_10_50m")) for n in RUNS})
    for name, ks in RN.items():
        mR = np.mean([col(n) for n in ks], 0); pR = float(np.mean([pt[n] for n in ks]))
        seeds = [(a_, b_, pt[a_] - pt[b_], float(np.mean(col(a_) - col(b_) <= 0))) for a_, b_ in zip(ks, CTN)]
        print(f"  {name}: TB {pR:.2f} ({', '.join(f'{pt[n]:.2f}' for n in ks)}) | TB − TB đối chứng {pR - pC:+.2f} {ci(mR - mC)}"
              f" | lệch chuẩn giữa seed {np.std([pt[n] for n in ks], ddof=1):.2f}")
        for a_, b_, d_, p_ in seeds:
            print(f"       {a_} − {b_}: {d_:+.2f} P(≤0) {p_:.4f}")
        RES[name][lab] = {"mean": pR, "ctrl": pC, "gain": pR - pC, "p": float(np.mean(mR - mC <= 0)), "seed_diff": [x[2] for x in seeds]}
        if lab == "10-50 m":
            # Độ nhạy: file kết quả chỉ giữ dự đoán có điểm >= 0,005 (T.MIN_SCORE) nên AP từ file thấp hơn số in trong run 0,2–0,4
            # điểm, và mức thấp hơn khác nhau giữa các công thức (Ld2: 0,39; Ld4: 0,27). Luật dùng số từ file (như bước C, D);
            # dòng này cho biết kết luận về dấu có đổi không nếu dùng số trong run.
            kq = lambda n: KQ[n]["results"]["nomad_val"].get("AP50_10_50m")
            if all(kq(n) is not None for n in [*ks, *CTN]):
                g2 = float(np.mean([kq(n) for n in ks]) - np.mean([kq(n) for n in CTN])); s2 = [kq(a_) - kq(b_) for a_, b_ in zip(ks, CTN)]
                flip = (g2 > 0) != (pR - pC > 0) or any((x > 0) != (y[2] > 0) for x, y in zip(s2, seeds))
                print(f"       độ nhạy (số in trong run, mọi dự đoán): TB {g2:+.2f}; từng seed {', '.join(f'{x:+.2f}' for x in s2)}"
                      + (" | KHÁC DẤU với số từ file: ghi rõ khi báo cáo" if flip else " | cùng dấu với số từ file"))
                RES[name]["in_run"] = {"gain": g2, "seed_diff": s2, "flip": bool(flip)}
            loo = []
            for a0 in act:
                s = [x for x in act if x != a0]
                loo.append((a0, np.mean([f(n, s) for n in ks]) - np.mean([f(n, s) for n in CTN])))
            print("       bỏ một actor:", " | ".join(f"{a0}: {v:+.2f}" for a0, v in loo))
            print("       theo actor (đối chứng → công thức):", " | ".join(
                f"{a0}: {np.mean([f(n, [a0]) for n in CTN]):.1f} → {np.mean([f(n, [a0]) for n in ks]):.1f}" for a0 in act))
    if lab == "10-50 m":
        for a_, b_ in A.pair:   # chỉ báo cáo, không dùng để chọn
            ka, kb = RN[a_], RN[b_]
            d_ = np.mean([col(n) for n in ka], 0) - np.mean([col(n) for n in kb], 0)
            print(f"  [chỉ báo cáo] {a_} − {b_}: TB {np.mean([pt[n] for n in ka]) - np.mean([pt[n] for n in kb]):+.2f} {ci(d_)} | theo seed "
                  + ", ".join(f"{pt[x] - pt[y]:+.2f}" for x, y in zip(ka, kb)))
        BOOT = {"pt": pt}

# ---------------------------------------------------------------- điều kiện 4: FP val
FPV = {k: KQ[k]["results"]["fp_val"]["AP50"] for k in RUNS}
fC = float(np.mean([FPV[k] for k in CTN]))
print(f"\n== FP val AP50: đối chứng TB {fC:.2f} ({[FPV[k] for k in CTN]})")
for name, ks in RN.items():
    RES[name]["fp"] = float(np.mean([FPV[k] for k in ks]))
    print(f"  {name}: TB {RES[name]['fp']:.2f} ({[FPV[k] for k in ks]}) | lệch {RES[name]['fp'] - fC:+.2f}")

# ---------------------------------------------------------------- điều kiện 5: báo nhầm TN 10–50 m ở cùng recall
DISTS = (10, 30, 50)
CUR = {}


def curve(n):
    if n not in CUR:
        S, TPm, ng = match(BI[n], T.nomad_ids(gt, DISTS)); o = np.argsort(-S, kind="stable")
        CUR[n] = (S[o], np.cumsum(TPm[o]) / ng)
    return CUR[n]


def rec_at(n, t):
    s, rec = curve(n); j = np.searchsorted(-s, -t, side="right"); return float(rec[j - 1]) if j > 0 else 0.0


def thr_at(n, r):
    s, rec = curve(n); j = np.searchsorted(rec, r); return None if j >= len(s) else float(s[j])


tn_ids = {i["id"] for i in TN[CTN[0]]["images"] if i["distance_m"] in DISTS}
fa = lambda n, t: sum(1 for x in TN[n]["dets"] if x["score"] >= t and x["image_id"] in tn_ids)
base = [fa(c, OP[c]) for c in CTN]
ref5 = float(np.mean(base))
print(f"\n== ĐIỀU KIỆN 5, ảnh TN 10–50 m ({len(tn_ids)} ảnh): đối chứng tại ngưỡng riêng {base}, TB {ref5:.1f}; recall val 10–50 m "
      f"{[round(100 * rec_at(c, OP[c]), 1) for c in CTN]}")
for name, ks in RN.items():
    row = []
    for t_, c in zip(ks, CTN):
        r = rec_at(c, OP[c]); tt = thr_at(t_, r)
        row.append(None if tt is None else fa(t_, tt))
        print(f"  {t_:8s} ở recall {100 * r:.1f} của {c}: ngưỡng {tt if tt is None else round(tt, 4)}, báo nhầm {row[-1]} (đối chứng {fa(c, OP[c])})"
              f" | tại ngưỡng riêng {OP[t_]:.4f}: {fa(t_, OP[t_])}")
    RES[name]["c5"] = None if any(x is None for x in row) else float(np.mean(row))
    print(f"  => {name}: TB {RES[name]['c5']} so với {ref5:.1f}")

# ---------------------------------------------------------------- kết luận theo luật
print("\n" + "=" * 100 + "\nKẾT LUẬN THEO LUẬT (ghi trước khi có số)")
k = A.k or len(RN)
assert k >= len(RN)
order = sorted(RN, key=lambda n: RES[n]["10-50 m"]["p"])
holm, alive = {}, True
for i, name in enumerate(order, 1):
    thr = A.alpha / (k - i + 1)
    ok = alive and RES[name]["10-50 m"]["gain"] > 0 and RES[name]["10-50 m"]["p"] < thr
    holm[name] = (thr, ok)
    alive = alive and ok   # lùi dần: một công thức trượt thì các công thức sau cũng trượt
PASS = []
for name in RN:
    r = RES[name]; m = r["10-50 m"]; v = r["10-50 m, thấy 20+40"]
    c = {"1 (TB cao hơn, P qua Holm)": holm[name][1], "2 (mỗi seed hơn seed cùng số)": all(d > 0 for d in m["seed_diff"]),
         "3 (thấy 20+40 không thấp hơn)": v["mean"] >= v["ctrl"] - 1e-9, "4 (FP val không giảm quá 0,5)": r["fp"] >= fC - 0.5,
         "5 (báo nhầm TN không cao hơn)": r["c5"] is not None and r["c5"] <= ref5}
    print(f"\n  {name}: tăng {m['gain']:+.2f} (TB {m['mean']:.2f} so với {m['ctrl']:.2f}), P {m['p']:.4f}, ngưỡng Holm {holm[name][0]:.4f} "
          f"(thứ {order.index(name) + 1}/{k}); từng seed {', '.join(f'{d:+.2f}' for d in m['seed_diff'])}; thấy 20+40 {v['mean']:.2f} so với "
          f"{v['ctrl']:.2f}; FP val {r['fp']:.2f} so với {fC:.2f}; báo nhầm TN {r['c5']} so với {ref5:.1f}")
    for kk, vv in c.items():
        print(f"      điều kiện {kk}: {'ĐẠT' if vv else 'KHÔNG ĐẠT'}")
    if all(c.values()):
        PASS.append(name)
print()
if PASS:
    win = max(PASS, key=lambda n: RES[n]["10-50 m"]["gain"])
    print(f"  QUA LUẬT: {PASS}. Công thức được chọn (tăng nhiều nhất): {win}")
else:
    win = None
    print("  KHÔNG công thức nào qua đủ 5 điều kiện: hệ cuối giữ nguyên, các công thức vào báo cáo như ablation.")

# ---------------------------------------------------------------- ngưỡng vận hành của cặp sinh đôi (seed 0 + seed 1, không học val)
print("\n== NGƯỠNG CỦA CẶP SINH ĐÔI trên val (cho notebook chấm cuối; chỉ dùng của công thức được chọn)")
gf = F[CTN[0]]["gt"]
TWIN = {}
for name, ks in [("đối chứng", CTN), *RN.items()]:
    for a_, b_ in ((0, 1), (0, 2), (1, 2)):
        if b_ >= len(ks):
            continue
        mem = [ks[a_], ks[b_]]
        dn = C.fuse_runs([E[m]["dets"] for m in mem]); cn = C.calibrate_threshold(gt, dn, target_recall=0.9)
        dfp = C.fuse_runs([F[m]["dets"] for m in mem]); cf = C.calibrate_threshold(gf, dfp, target_recall=0.9)
        bn = by_img(dn); ids = T.nomad_ids(gt, DISTS)
        TWIN.setdefault(name, []).append({"members": mem, "nomad": cn["thr_op"], "fp": cf["thr_op"], "rule_nomad": cn["rule"],
                                          "rule_fp": cf["rule"]})
        print(f"  {name} {mem}: NOMAD thr_op {cn['thr_op']:.5f} ({cn['rule']}) | FP thr_op {cf['thr_op']:.5f} | cặp ghép AP50 10–50 m "
              f"{ap_from([match(bn, [i]) for i in ids]):.2f}")
        if name not in ("đối chứng", win):
            break   # công thức không được chọn: chỉ in cặp chính để tham khảo
json.dump({"RES": RES, "holm": {n: list(v) for n, v in holm.items()}, "pass": PASS, "win": win, "ref5": ref5, "fp_ctrl": fC,
           "pt": BOOT.get("pt"), "bad": BAD, "twin": TWIN}, open("luat_1611_ket_qua.json", "w"), ensure_ascii=False, indent=1)
print("\nđã ghi luat_1611_ket_qua.json")
