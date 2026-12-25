"""Ngưỡng vận hành của các cặp dan-4 sinh đôi (không học val) trên val NOMAD và FP val, dùng cho cặp tham khảo ở notebook 24."""
import sys, os, json, gzip, io, contextlib, runpy
sys.path[:0] = ["/mnt/project-files/notes/code_v5", "/mnt/project-files/notes/code_v6"]
os.environ.setdefault("FA26_NOMAD_SPLIT", "v4")
import fa26_common as C, fa26_t5 as T
SP = "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad"
sys.argv = ["d1.py"]
with contextlib.redirect_stdout(io.StringIO()):
    A = runpy.run_path(f"{SP}/k1311/an/d1.py")
E, D, gt, TN = A["E"], A["D"], A["gt"], A["TN"]
F = {k: T.load_eval(f"{D[k]}/eval_fp_val.json.gz") for k in ("Ld4", "Ld4s1", "Ld4s2", "Ld2", "Ld2s1")}
gf = F["Ld4"]["gt"]; assert len({e["gt_md5"] for e in F.values()}) == 1
for name, mem in (("W2a", ["Ld2", "Ld2s1"]), ("W4a", ["Ld4", "Ld4s1"]), ("W4b", ["Ld4", "Ld4s2"]), ("W4c", ["Ld4s1", "Ld4s2"]), ("W4x3", ["Ld4", "Ld4s1", "Ld4s2"])):
    dn = C.fuse_runs([E[m]["dets"] for m in mem]); cn = C.calibrate_threshold(gt, dn, target_recall=0.9)
    dfp = C.fuse_runs([F[m]["dets"] for m in mem]); cf = C.calibrate_threshold(gf, dfp, target_recall=0.9)
    tn = C.fuse_runs([TN[m]["dets"] for m in mem]); t = cn["thr_op"]
    fa = {lab: sum(1 for x in tn if x["score"] >= t and x["image_id"] in {i["id"] for i in TN["Ld2"]["images"] if i["distance_m"] in ds}) for lab, ds in (("all", (10,30,50,70,90)), ("10-50", (10,30,50)), ("70-90", (70,90)))}
    print(f"{name} {mem}: NOMAD thr_op {t:.5f} ({cn['rule']}) | FP thr_op {cf['thr_op']:.5f} ({cf['rule']}) FP AP50 {C.coco_metrics(gf, dfp)['AP50']} | TN {fa}")
