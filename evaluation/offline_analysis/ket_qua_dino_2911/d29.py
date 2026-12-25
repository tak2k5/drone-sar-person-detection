"""29/11: so 7 run DINO (dino-2, goi_dino_2811) với run YOLO cùng công thức, và hệ V1/V2/V3, trên CÙNG tập ảnh.
argv: thư mục DINO (chứa ket_qua_D*), thư mục YOLO (chứa ket_qua_<run>), số lượt bootstrap. Ghi d29.json cạnh script."""
import gzip, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import fa26_common as C
import fa26_t5 as T

DD, YD, NB = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
HERE = Path(__file__).resolve().parent
L = lambda p: json.load(gzip.open(p))
# ---- DINO: tag theo cell 8 (một trọng số duy nhất)
DTAG = {"DLp2tnd": "", "DLd4": "", "DLd4s1": "", "DT13nb": "swa", "DV3ad20": "swa", "DV3ms20": "", "DV3synb": "swa"}
# ---- YOLO: (thư mục, swa?)
YR = {"Lp2tnd": ("Lp2tnd", 0), "Ld4": ("Ld4", 0), "Ld4s1": ("Ld4s1", 0), "Ld4v": ("Ld4v", 0), "Ld4s1v": ("Ld4s1v", 0),
      "T13nbS": ("T13nb", 1), "V3ad20S": ("V3ad20", 1), "V3ms20L": ("V3ms20", 0), "V3ms20S": ("V3ms20", 1),
      "Lfin4thadms": ("Lfin4thadms", 0), "V3synbftS": ("V3synbft", 1), "V3synb20S": ("V3synb20", 1), "Lfin4thad": ("Lfin4thad", 0)}
# bản không lật ảnh (imgsz1920, chỉ có cho last.pt)
YNF = {"Ld4": "Ld4", "Ld4s1": "Ld4s1", "V3ms20L": "V3ms20", "Lfin4thadms": "Lfin4thadms", "Lfin4thad": "Lfin4thad"}

V, TN, TE = {}, {}, {}
for r, t in DTAG.items():
    d = DD / f"ket_qua_{r}"; sfx = "_swa" if t else ""
    V[r] = L(d / f"eval_nomad_val{sfx}.json.gz"); TN[r] = L(d / f"tn_dets{sfx}.json.gz")
    TE[r] = {s: L(d / f"test_{r}{t}_{s}.json.gz") for s in ("nomad", "fp")}
    assert V[r]["meta"]["infer"] == "imgsz1920" and V[r]["meta"]["dino"]["version"] == "dino-2", r
for r, (dn, s) in YR.items():
    d = YD / f"ket_qua_{dn}"; sfx = "_swa" if s else ""
    V[r] = L(d / f"eval_nomad_val{sfx}.json.gz"); TN[r] = L(d / f"tn_dets{sfx}.json.gz")
    ts = [d / f"test_{dn}{'swa' if s else ''}_{x}.json.gz" for x in ("nomad", "fp")]
    if ts[0].exists():
        TE[r] = {x: L(p) for x, p in zip(("nomad", "fp"), ts)}
for r, dn in YNF.items():
    V[r + "_nf"] = L(YD / f"ket_qua_{dn}/eval_nomad_val_imgsz1920.json.gz"); TN[r + "_nf"] = None
INFER = {r: V[r]["meta"]["infer"] for r in V}
print("infer", INFER, flush=True)

GV = V["Ld4"]["gt"]      # gt val đầy đủ (mọi độ cao); DINO chỉ có 10-50 m, cùng id, cùng nhãn (đã kiểm)
VIDS = sorted({i["id"] for i in V["DLd4"]["gt"]["images"]})
for r in DTAG:
    assert sorted(i["id"] for i in V[r]["gt"]["images"]) == VIDS, r
assert sorted(T.nomad_ids(GV, (10, 30, 50))) == VIDS


def subgt(gt, ids):
    ids = set(ids)
    return {"images": [i for i in gt["images"] if i["id"] in ids], "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
            "categories": gt["categories"]}


GV1050 = subgt(GV, VIDS)
VS = set(VIDS)
DV = {r: [d for d in V[r]["dets"] if d["image_id"] in VS] for r in V}
tn_imgs = {i["id"]: i for i in TN["DLd4"]["images"]}
for r in TN:
    if TN[r] is not None:
        assert {i["id"] for i in TN[r]["images"]} == set(tn_imgs), r
TN1030 = {i for i, im in tn_imgs.items() if im["distance_m"] in (10, 30)}


def fuse(lst):
    return lst[0] if len(lst) == 1 else C.fuse_runs(lst)


def metr(gt, d, ids):
    o = {"10-50": C.coco_metrics(gt, d, img_ids=ids)["AP50"]}
    for dd in (10, 30, 50):
        si = set(ids)
        o[f"{dd}m"] = C.coco_metrics(gt, d, img_ids=[i for i in T.nomad_ids(gt, (dd,)) if i in si])["AP50"]
    for v in (20, 40):
        o[f"v{v}"] = C.coco_metrics(gt, d, img_ids=ids, ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)["AP50"]
    m = C.coco_metrics(gt, d, img_ids=ids)
    o["AP50-95"], o["R50"] = m["AP"], m["R50"]
    return {k: round(v, 2) for k, v in o.items()}


def val_sys(mem):
    d = fuse([DV[m] for m in mem])
    o = metr(GV1050, d, VIDS)
    if all(TN[m] is not None for m in mem):
        thr = C.calibrate_threshold(GV1050, d, target_recall=0.9)["thr_op"]
        td = fuse([TN[m]["dets"] for m in mem])
        fa = [x for x in td if x["image_id"] in TN1030 and x["score"] >= thr]
        o.update(thr=round(thr, 4), tn_det=len(fa), tn_img=len({x["image_id"] for x in fa}), tn_n=len(TN1030))
    return o, d


out = {"infer": INFER, "val_single": {}, "val_sys": {}, "test_sys": {}, "boot": {}}
for r in V:
    out["val_single"][r], _ = val_sys([r]); print("val", r, out["val_single"][r], flush=True)

SYS = {"DINO-V1": ["DLp2tnd"], "YOLO-V1": ["Lp2tnd"],
       "DINO-V2": ["DLd4", "DLd4s1"], "YOLO-V2(Ld4+Ld4s1)": ["Ld4", "Ld4s1"], "YOLO-V2(v, chính thức)": ["Ld4v", "Ld4s1v"],
       "DINO-V3": ["DV3ad20", "DV3ms20", "DT13nb", "DV3synb"], "YOLO-V3": ["V3ad20S", "Lfin4thadms", "T13nbS", "V3synbftS"],
       "YOLO-V3 cùng công thức DINO": ["V3ad20S", "V3ms20L", "T13nbS", "V3synb20S"],
       "YOLO-V3 + DINO-V3 (8 model)": ["V3ad20S", "Lfin4thadms", "T13nbS", "V3synbftS", "DV3ad20", "DV3ms20", "DT13nb", "DV3synb"]}
VD = {}
for n, mem in SYS.items():
    out["val_sys"][n], VD[n] = val_sys(mem); print("valsys", n, out["val_sys"][n], flush=True)

# ---- test: giao các tập ảnh DINO đã chấm (cell 8 lưu gt con); YOLO chấm lại đúng các ảnh đó
TPAIR = {"V1": ("DINO-V1", "YOLO-V1"), "V2": ("DINO-V2", "YOLO-V2(v, chính thức)"), "V3": ("DINO-V3", "YOLO-V3"),
         "V3 cùng công thức": ("DINO-V3", "YOLO-V3 cùng công thức DINO")}
GT = {s: TE["Ld4v"][s]["gt"] for s in ("nomad", "fp")}
for s in ("nomad", "fp"):
    for r in TE:
        assert TE[r][s]["meta"]["infer"] in ("imgsz1920", "imgsz1920f")
TD = {}
for k, (dn, yn) in TPAIR.items():
    ids = {s: set.intersection(*[{i["id"] for i in TE[m][s]["gt"]["images"]} for m in SYS[dn]]) for s in ("nomad", "fp")}
    ids["nomad"] &= set(T.nomad_ids(GT["nomad"], (10, 30, 50)))
    res = {"n_nomad": len(ids["nomad"]), "n_fp": len(ids["fp"]), "n_nomad_full": len(T.nomad_ids(GT["nomad"], (10, 30, 50))), "n_fp_full": len(GT["fp"]["images"])}
    for n in (dn, yn):
        dn_ = fuse([[d for d in TE[m]["nomad"]["dets"] if d["image_id"] in ids["nomad"]] for m in SYS[n]])
        df_ = fuse([[d for d in TE[m]["fp"]["dets"] if d["image_id"] in ids["fp"]] for m in SYS[n]])
        gn = subgt(GT["nomad"], ids["nomad"])
        res[n] = metr(gn, dn_, sorted(ids["nomad"]))
        res[n]["FP"] = round(C.coco_metrics(subgt(GT["fp"], ids["fp"]), df_)["AP50"], 2)
        TD[(k, n)] = (gn, dn_)
    out["test_sys"][k] = res; print("test", k, res, flush=True)

# ---- bootstrap theo diễn viên (AP50 nhanh theo ảnh, như boot25/k28test)
exec(open(HERE / "_fast.py").read())


def boot(gt, dA, dB, nb):
    global ids, G, GC
    ids = {i["id"] for i in gt["images"]}
    G, GC = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        (GC if a.get("iscrowd") else G)[a["image_id"]].append(a["bbox"])
    A, B = per_image(dA), per_image(dB)
    by = defaultdict(list)
    for im in gt["images"]:
        by[im["actor"]].append(im["id"])
    act = sorted(by); rng = random.Random(0); x = []
    for _ in range(nb):
        sel = [i for a in [rng.choice(act) for _ in act] for i in by[a]]
        x.append(ap([A[i] for i in sel]) - ap([B[i] for i in sel]))
    x = np.array(x)
    return {"diff_fast": round(ap(list(A.values())) - ap(list(B.values())), 2), "ci95": [round(float(np.quantile(x, .025)), 2), round(float(np.quantile(x, .975)), 2)],
            "p_le0": round(float((x <= 0).mean()), 4), "actors": len(act), "n": nb}


for k, (dn, yn) in TPAIR.items():
    gn = TD[(k, dn)][0]
    out["boot"][f"test {k}: {dn} - {yn}"] = boot(gn, TD[(k, dn)][1], TD[(k, yn)][1], NB)
    print(k, out["boot"][f"test {k}: {dn} - {yn}"], flush=True)
for dn, yn in (("DINO-V1", "YOLO-V1"), ("DINO-V2", "YOLO-V2(Ld4+Ld4s1)"), ("DINO-V3", "YOLO-V3"), ("YOLO-V3 + DINO-V3 (8 model)", "YOLO-V3")):
    out["boot"][f"val: {dn} - {yn}"] = boot(GV1050, VD[dn], VD[yn], NB); print(dn, yn, out["boot"][f"val: {dn} - {yn}"], flush=True)
json.dump(out, open(HERE / "d29.json", "w"), indent=1, ensure_ascii=False)
print("D29_DONE")
