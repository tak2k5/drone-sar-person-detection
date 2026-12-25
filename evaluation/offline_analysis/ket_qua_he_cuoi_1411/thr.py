"""Ngưỡng vận hành: lấy từ cặp không-v trên val, áp cho cặp v trên test. Đo độ lệch (mô tả, sau test)."""
import sys, os, json, gzip
sys.path[:0] = ["/mnt/project-files/notes/code_v5", "/mnt/project-files/notes/code_v6"]
os.environ.setdefault("FA26_NOMAD_SPLIT", "v4")
import fa26_common as C, fa26_t5 as T
SP = "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad"; W = f"{SP}/k1411/w/he_cuoi"
RD = {"Ld4": f"{SP}/k1311/ld4/ket_qua_Ld4", "Ld4s1": f"{SP}/k1311/ld4s1/ket_qua_Ld4s1", "Ld2": f"{SP}/k0909b/ld2/ket_qua_Ld2", "Ld2s1": f"{SP}/k1011/s2/ket_qua_Ld2s1",
      "L": f"{SP}/kqL/z/ket_qua_Lp2tnd"}
def ld(p): return T.load_eval(p)
def f2(z): r, p = z["recall"], z["precision"]; return round(5 * p * r / max(1e-9, 4 * p + r), 2)
def at(gt, dets, thr):
    z = C._at_thr(C._match_arrays(gt, dets, 0.5), thr); z = {k: z[k] for k in ("recall", "precision", "fppi")}; z["F2"] = f2(z); return z
def opt(gt, dets):
    c = C.calibrate_threshold(gt, dets, target_recall=0.9); return c["thr_op"], c["rule"], c["val_at_op"]
OP = {"HE": {"nomad": 0.11342, "fp": 0.61011}, "D2": {"nomad": 0.11922, "fp": 0.61304}}
VAL = {}
for s in ("nomad", "fp"):
    V = {k: ld(f"{RD[k]}/eval_{s}_val.json.gz") for k in RD}
    print(s, "infer val", {k: V[k].get("infer") or V[k].get("meta", {}).get("infer") for k in V})
    gv = V["Ld4"]["gt"]
    VAL[s] = {"HE": (gv, C.fuse_runs([V["Ld4"]["dets"], V["Ld4s1"]["dets"]])), "D2": (gv, C.fuse_runs([V["Ld2"]["dets"], V["Ld2s1"]["dets"]])), "L": (V["L"]["gt"], V["L"]["dets"])}
TE = {}
for s in ("nomad", "fp"):
    h = ld(f"{W}/test_wbf_HE_CUOI_{s}.json.gz"); d = ld(f"{W}/test_wbf_DAN2_CAP_{s}.json.gz"); l = ld(f"{RD['L']}/test_Lp2tnd_{s}.json.gz")
    TE[s] = {"HE": (h["gt"], h["dets"]), "D2": (d["gt"], d["dets"]), "L": (l["gt"], l["dets"])}
for s in ("nomad", "fp"):
    print(f"\n===== {s.upper()} (quy tắc: {'F2 max' if s == 'nomad' else 'ngưỡng cao nhất còn recall >= 90 %'})")
    for k, lab in (("HE", "Hệ cuối: val = cặp không-v Ld4+Ld4s1, test = cặp v Ld4v+Ld4s1v"), ("D2", "Cặp dan-2: val = Ld2+Ld2s1, test = Ld2v+Ld2s1v"), ("L", "Model L (cùng model trên val và test)")):
        gv, dv = VAL[s][k]; gt_, dt = TE[s][k]
        tv, rule_v, _ = opt(gv, dv)
        thr = OP[k][s] if k in OP else tv
        tt, rule_t, zt = opt(gt_, dt)
        zv = at(gv, dv, thr); ztt = at(gt_, dt, thr); zo = at(gt_, dt, tt)
        print(f"  {lab}\n    ngưỡng dùng {thr} (val tự tính lại: {tv}, {rule_v})\n    val tại ngưỡng: {zv}\n    test tại ngưỡng: {ztt}\n    ngưỡng tối ưu nếu chọn trên test: {tt} ({rule_t}) -> {zo}")
# TN: 100 ảnh actor test, model không-v và v ở cùng ngưỡng
TNv = {k: json.load(gzip.open(f"{RD[k]}/tn_dets.json.gz")) for k in ("Ld4", "Ld4s1", "Ld2", "Ld2s1")}
ims = TNv["Ld4"]["images"]; tid = {i["id"] for i in ims if i.get("role") == "test"}
if not tid: tid = {i["id"] for i in ims if i["actor"] > 85}
tnf = {"HE không-v": (C.fuse_runs([TNv["Ld4"]["dets"], TNv["Ld4s1"]["dets"]]), 0.11342), "HE v": (json.load(gzip.open(f"{W}/tn_dets_HE_CUOI.json.gz"))["dets"], 0.11342),
       "D2 không-v": (C.fuse_runs([TNv["Ld2"]["dets"], TNv["Ld2s1"]["dets"]]), 0.11922), "D2 v": (json.load(gzip.open(f"{W}/tn_dets_DAN2_CAP.json.gz"))["dets"], 0.11922)}
print(f"\n===== Báo nhầm trên {len(tid)} ảnh TN actor test (cả hai bản đều chưa học các ảnh này)")
for k, (dd, t) in tnf.items():
    print(f"  {k}: tại {t}: {sum(1 for x in dd if x['image_id'] in tid and x['score'] >= t)} | tại 0,25: {sum(1 for x in dd if x['image_id'] in tid and x['score'] >= 0.25)} | tại 0,5: {sum(1 for x in dd if x['image_id'] in tid and x['score'] >= 0.5)}")
