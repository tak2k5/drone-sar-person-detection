"""25/11: đọc kết quả V3syn, V3vd theo luật README goi_v3_thu_2411 (val NOMAD 10-50 m, 1920 lật), ghép hệ trên val."""
import gzip, json, sys
from pathlib import Path
import fa26_common as C
import fa26_t5 as T

R = Path(sys.argv[1])
P = {"V3syn": R / "syn/ket_qua_V3syn", "V3vd": R / "vd/ket_qua_V3vd", "T13nb": R / "old/ket_qua_T13nb",
     "T13nbs1": R / "old/ket_qua_T13nbs1", "Lad": R / "old/ket_qua_Lfin4thad", "Lms": R / "old/ket_qua_Lfin4thadms"}


def ev(run, swa):
    f = P[run] / ("eval_nomad_val_swa.json.gz" if swa else "eval_nomad_val.json.gz")
    return json.load(gzip.open(f))


def tn(run, swa):
    f = P[run] / ("tn_dets_swa.json.gz" if swa else "tn_dets.json.gz")
    return json.load(gzip.open(f))


E = {(r, s): ev(r, s) for r in P for s in (False, True) if (P[r] / ("eval_nomad_val_swa.json.gz" if s else "eval_nomad_val.json.gz")).exists()}
gt = E[("T13nb", True)]["gt"]
for k, e in E.items():
    assert e["gt_md5"] == E[("T13nb", True)]["gt_md5"], k
    assert e["meta"]["infer"] == "imgsz1920f", (k, e["meta"]["infer"])
ids = T.nomad_ids(gt, (10, 30, 50))
ids_d = {d: T.nomad_ids(gt, (d,)) for d in (10, 30, 50, 70, 90)}
ids79 = T.nomad_ids(gt, (70, 90))


def m(dets):
    o = {"10-50": C.coco_metrics(gt, dets, img_ids=ids)["AP50"]}
    for d, ii in ids_d.items():
        o[f"{d}m"] = C.coco_metrics(gt, dets, img_ids=ii)["AP50"]
    o["70-90"] = C.coco_metrics(gt, dets, img_ids=ids79)["AP50"]
    for v in (20, 40, 70, 100):
        o[f"v{v}"] = C.coco_metrics(gt, dets, img_ids=ids, ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)["AP50"]
    return o


def tn10_30(dets_val, tnd):
    thr = C.calibrate_threshold(gt, dets_val, target_recall=0.9)["thr_op"]
    ims = [i for i in tnd["images"] if i["distance_m"] in (10, 30)]
    keep = {i["id"] for i in ims}
    n = sum(1 for d in tnd["dets"] if d["image_id"] in keep and d["score"] >= thr)
    return round(thr, 5), n, len(ims)


out = {}
print("== đơn (val 10-50 m, 1920 lật)")
for k, e in sorted(E.items()):
    r = m(e["dets"])
    t = tn10_30(e["dets"], tn(*k))
    out[f"{k[0]}{'_swa' if k[1] else ''}"] = {**r, "tn10_30": t}
    print(f"{k[0]:8s} {'swa ' if k[1] else 'last'} " + " ".join(f"{a} {b:5.2f}" for a, b in r.items()) + f" | TN10-30 thr {t[0]} FA {t[1]}/{t[2]}")


def fuse(members):
    return C.fuse_runs([E[x]["dets"] for x in members])


def fuse_tn(members):
    tns = [tn(*x) for x in members]
    return {"images": tns[0]["images"], "dets": C.fuse_runs([t["dets"] for t in tns])}


base3 = [("Lad", False), ("Lms", False), ("T13nb", True)]
v3a = base3 + [("T13nbs1", True)]
combos = {
    "base3": base3,
    "base3+V3syn": base3 + [("V3syn", True)],
    "base3+V3vd": base3 + [("V3vd", True)],
    "base3+V3syn+V3vd": base3 + [("V3syn", True), ("V3vd", True)],
    "V3a(4)": v3a,
    "V3a: nbs1->V3syn": base3 + [("V3syn", True)],
    "V3a: nb->V3syn": [("Lad", False), ("Lms", False), ("V3syn", True), ("T13nbs1", True)],
    "V3a: nb->V3vd": [("Lad", False), ("Lms", False), ("V3vd", True), ("T13nbs1", True)],
    "V3a+V3vd(5)": v3a + [("V3vd", True)],
    "V3a+V3syn(5)": v3a + [("V3syn", True)],
    "Lad+Lms+V3vd": [("Lad", False), ("Lms", False), ("V3vd", True)],
    "Lad+Lms+V3syn": [("Lad", False), ("Lms", False), ("V3syn", True)],
    "T13nb+V3vd": [("T13nb", True), ("V3vd", True)],
    "T13nb+V3syn": [("T13nb", True), ("V3syn", True)],
    "V3syn+V3vd": [("V3syn", True), ("V3vd", True)],
}
print("== hệ ghép (WBF, C.fuse_runs)")
for name, mem in combos.items():
    d = fuse(mem)
    r = m(d)
    t = tn10_30(d, fuse_tn(mem))
    out[name] = {**r, "tn10_30": t, "members": [f"{a}{'_swa' if b else ''}" for a, b in mem]}
    print(f"{name:20s} " + " ".join(f"{a} {b:5.2f}" for a, b in r.items()) + f" | TN10-30 FA {t[1]}/{t[2]}")
json.dump(out, open(R / "an25.json", "w"), indent=1, ensure_ascii=False)
