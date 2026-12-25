"""Bước C (12/11): nạp mọi run, kiểm tính nhất quán, AP theo phạm vi, TN, FP val. Lưu khớp từng ảnh để bootstrap."""
import sys, os, json, gzip, pickle
sys.path[:0] = ["/mnt/project-files/notes/code_v5", "/mnt/project-files/notes/code_v6"]
os.environ.setdefault("FA26_NOMAD_SPLIT", "v4")
import numpy as np
import fa26_common as C, fa26_t5 as T
from collections import defaultdict
import runpy
SP = "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad"
sys.argv = ["an1.py", "none"]
A = runpy.run_path(f"{SP}/an1.py")
E, D, gt, gts, img, match, iou_mat, by_img, IDS, co = (A[k] for k in ("E", "D", "gt", "gts", "img", "match", "iou_mat", "by_img", "IDS", "co"))
NEW = {"Ld2s2": f"{SP}/k1211/ld2s2/ket_qua_Ld2s2", "Ld23": f"{SP}/k1211/ld23/ket_qua_Ld23",
       "Ld3s2": f"{SP}/k1211/ld3s2/ket_qua_Ld3s2", "Ld3r": f"{SP}/k1211/ld3r/ket_qua_Ld3r",
       "Ld4": f"{SP}/k1311/ld4/ket_qua_Ld4", "Ld4s1": f"{SP}/k1311/ld4s1/ket_qua_Ld4s1",
       "Ld4s2": f"{SP}/k1311/ld4s2/ket_qua_Ld4s2", "Ld4r": f"{SP}/k1311/ld4r/ket_qua_Ld4r"}
D = dict(D); D.update(NEW)
for k, v in NEW.items():
    E[k] = T.load_eval(f"{v}/eval_nomad_val.json.gz")
RUNS = ["L", "Ld2", "Ld2s1", "Ld2s2", "Ld3", "Ld3s1", "Ld3s2", "Ld23", "Ld3r", "Ldro", "Ld4", "Ld4s1", "Ld4s2", "Ld4r"]
md = {k: (E[k]["meta"].get("infer"), C.gt_md5(E[k]["gt"])[:8], len(E[k]["dets"])) for k in RUNS}
print("infer, gt md5, số box:", md)
assert len({v[:2] for v in md.values()}) == 1, "khác cấu hình chấm hoặc GT"
KQ = {k: json.load(open(f"{D[k]}/ket_qua.json")) for k in RUNS}
TN = {k: json.load(gzip.open(f"{D[k]}/tn_dets.json.gz")) for k in RUNS}
OP = {k: KQ[k]["results"]["nomad_val"]["calib"]["thr_op"] for k in RUNS}
print("TN infer:", {k: TN[k]["infer"] for k in RUNS}, "| ảnh TN giống nhau:", len({json.dumps(sorted((i["id"], i["file_name"]) for i in TN[k]["images"])) for k in RUNS}) == 1)
print("ngưỡng vận hành:", {k: round(v, 4) for k, v in OP.items()})
print("seed, epochs, lr0, dan, phút:", {k: (KQ[k].get("seed"), KQ[k]["preset"].get("epochs"), KQ[k]["preset"].get("train_kw", {}).get("lr0"),
      [(s.get("version"), s.get("repeat", s.get("rep"))) for s in (KQ[k].get("dan") or {}).get("sources", [])], KQ[k].get("total_min")) for k in RUNS})
print("trọng số:", {k: (KQ[k]["weights"]["file"], KQ[k]["weights"].get("epoch"), KQ[k]["weights"]["md5"][:8]) for k in RUNS})
print("cảnh báo:", {k: KQ[k].get("warnings") for k in RUNS})
print("FP val AP50:", {k: KQ[k]["results"]["fp_val"]["AP50"] for k in RUNS}, {k: KQ[k]["results"]["fp_val"]["infer"] for k in RUNS})

if __name__ == "__main__" or True:
    print("\nAP50 val NOMAD (1920 + lật):")
    hdr = ("10-50", "10-30", "10", "30", "50", "70", "90", "all")
    IDS = dict(IDS); IDS["70"] = T.nomad_ids(gt, (70,)); IDS["90"] = T.nomad_ids(gt, (90,))
    TAB = {}
    for k in RUNS:
        d = E[k]["dets"]
        TAB[k] = {s: co(d, IDS[s]) for s in hdr}
        TAB[k]["v2040"] = co(d, IDS["10-50"], (20, 40)); TAB[k]["v20"] = co(d, IDS["10-50"], (20,)); TAB[k]["v40"] = co(d, IDS["10-50"], (40,))
        TAB[k]["v70"] = co(d, IDS["10-50"], (70,)); TAB[k]["v100"] = co(d, IDS["10-50"], (100,))
        print(f"  {k:6s}", " ".join(f"{s}={TAB[k][s]:.2f}" for s in hdr), "| 10-50 m theo mức thấy:", " ".join(f"{s}={TAB[k][s]:.2f}" for s in ("v2040", "v20", "v40", "v70", "v100")),
              "| ket_qua.json:", KQ[k]["results"]["nomad_val"].get("AP50_10_50m"), flush=True)
    ims = TN["Ld2"]["images"]
    rng_ = {"all": (10, 30, 50, 70, 90), "10-50": (10, 30, 50), "70-90": (70, 90), "10": (10,), "30": (30,), "50": (50,), "70": (70,), "90": (90,)}
    print("\nBáo nhầm TN tại ngưỡng vận hành riêng (150 ảnh):")
    FA = {}
    for k in RUNS:
        FA[k] = {s: sum(1 for x in TN[k]["dets"] if x["score"] >= OP[k] and x["image_id"] in {i["id"] for i in ims if i["distance_m"] in ds}) for s, ds in rng_.items()}
        FA[k]["val"] = sum(1 for x in TN[k]["dets"] if x["score"] >= OP[k] and x["image_id"] in {i["id"] for i in ims if i.get("role") == "val"})
        print(f"  {k:6s} thr {OP[k]:.3f}", FA[k], "| ở 0,15:", sum(1 for x in TN[k]["dets"] if x["score"] >= 0.15), "| ở 0,25:", sum(1 for x in TN[k]["dets"] if x["score"] >= 0.25))
    pickle.dump({"TAB": TAB, "FA": FA, "OP": OP}, open(f"{SP}/k1311/an/d1.pkl", "wb"))
