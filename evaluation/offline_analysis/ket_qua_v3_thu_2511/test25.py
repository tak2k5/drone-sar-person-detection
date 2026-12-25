"""25/11: chấm test MỘT lần cho hệ V3 Kiet chọn (dự đoán niêm phong), kèm V3-a và V2 để đối chiếu.
python3 test25.py <r25 dir> <chon: 4|5>"""
import gzip, json, random, sys
from collections import defaultdict
from pathlib import Path
import fa26_common as C
import fa26_t5 as T

R, CHON = Path(sys.argv[1]), sys.argv[2]
F = {"Lad": "test/ket_qua_Lfin4thad/test_Lfin4thad", "Lms": "test/ket_qua_Lfin4thadms/test_Lfin4thadms",
     "nb": "test/ket_qua_T13nb/test_T13nbswa", "nbs1": "test/ket_qua_T13nbs1/test_T13nbs1swa",
     "syn": "syn/ket_qua_V3syn/test_V3synswa", "Ld4v": "test/ket_qua_Ld4v/test_Ld4v", "Ld4s1v": "test/ket_qua_Ld4s1v/test_Ld4s1v"}
SYS = {"V2 (Ld4v+Ld4s1v)": ["Ld4v", "Ld4s1v"], "V3-a (4, không synthetic)": ["Lad", "Lms", "nb", "nbs1"]}
CHOSEN = {"4": ("V3 chọn: Lad+Lms+nb+syn (4)", ["Lad", "Lms", "nb", "syn"]),
          "5": ("V3 chọn: V3-a+syn (5)", ["Lad", "Lms", "nb", "nbs1", "syn"])}[CHON]
SYS[CHOSEN[0]] = CHOSEN[1]


def load(k, s):
    return json.load(gzip.open(R / f"{F[k]}_{s}.json.gz"))


out = {}
for s in ("nomad", "fp"):
    L = {k: load(k, s) for k in {m for v in SYS.values() for m in v}}
    md5 = {L[k]["gt_md5"] for k in L}
    assert len(md5) == 1, (s, md5)
    gt = next(iter(L.values()))["gt"]
    for name, mem in SYS.items():
        d = C.fuse_runs([L[k]["dets"] for k in mem]) if len(mem) > 1 else L[mem[0]]["dets"]
        if s == "nomad":
            ids = T.nomad_ids(gt, (10, 30, 50))
            r = {"10-50": C.coco_metrics(gt, d, img_ids=ids)["AP50"]}
            for dd in (10, 30, 50, 70, 90):
                r[f"{dd}m"] = C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, (dd,)))["AP50"]
            r["70-90"] = C.coco_metrics(gt, d, img_ids=T.nomad_ids(gt, (70, 90)))["AP50"]
            for v in (20, 40):
                r[f"v{v}"] = C.coco_metrics(gt, d, img_ids=ids, ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)["AP50"]
            out.setdefault(name, {}).update(r)
            out[name]["_d"] = d
        else:
            out.setdefault(name, {})["FP"] = C.coco_metrics(gt, d)["AP50"]
    if s == "nomad":
        GT = gt
for name, r in out.items():
    print(f"{name:32s} " + " ".join(f"{k} {v:5.2f}" for k, v in r.items() if not k.startswith("_")))

# bootstrap theo actor (ảnh 10-50 m), có lặp: mỗi bản sao ảnh mang id mới
ids = set(T.nomad_ids(GT, (10, 30, 50)))
ims = [i for i in GT["images"] if i["id"] in ids]
by_actor = defaultdict(list)
for i in ims:
    by_actor[i["actor"]].append(i["id"])
anns = defaultdict(list)
for a in GT["annotations"]:
    if a["image_id"] in ids:
        anns[a["image_id"]].append(a)
im_by = {i["id"]: i for i in ims}
A, B = CHOSEN[0], "V2 (Ld4v+Ld4s1v)"
dets = {n: defaultdict(list) for n in (A, B, "V3-a (4, không synthetic)")}
for n in dets:
    for d in out[n]["_d"]:
        if d["image_id"] in ids:
            dets[n][d["image_id"]].append(d)
rng = random.Random(0)
actors = sorted(by_actor)
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 300
diffs = {"vs V2": [], "vs V3-a": []}
for b in range(NB):
    pick = [rng.choice(actors) for _ in actors]
    g = {"images": [], "annotations": [], "categories": GT["categories"]}
    dd = {n: [] for n in dets}
    nid = aid = 0
    for ac in pick:
        for iid in by_actor[ac]:
            nid += 1
            g["images"].append({**im_by[iid], "id": nid})
            for a in anns[iid]:
                aid += 1
                g["annotations"].append({**a, "id": aid, "image_id": nid})
            for n in dets:
                dd[n] += [{**x, "image_id": nid} for x in dets[n][iid]]
    ap = {n: C.coco_metrics(g, dd[n])["AP50"] for n in dets}
    diffs["vs V2"].append(ap[A] - ap[B])
    diffs["vs V3-a"].append(ap[A] - ap["V3-a (4, không synthetic)"])
res = {}
for k, v in diffs.items():
    v = sorted(v)
    res[k] = {"ci95": [round(v[int(0.025 * len(v))], 2), round(v[int(0.975 * len(v)) - 1], 2)],
              "p_le0": round(sum(x <= 0 for x in v) / len(v), 4), "n": len(v)}
print("bootstrap actor:", res)
json.dump({"chon": CHOSEN, "scores": {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in out.items()},
           "bootstrap": res}, open(R / f"test25_{CHON}.json", "w"), indent=1, ensure_ascii=False)
