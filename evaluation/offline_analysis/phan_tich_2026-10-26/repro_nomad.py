"""Tái lập nhãn sạch NOMAD từ nhãn gốc (annotations.json của tác giả) bằng đúng code Kaggle (fa26_common e573f838),
không cần ảnh: kích thước lấy theo file nhãn (mọi ảnh 5472x3078, đã kiểm ở stage). Ghi raw + clean ra lab/."""
import json, sys, pickle
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import fa26_common_kaggle as C

UP = Path("/mnt/project-files/uploads/hearth")
ann = json.load(open(UP / "ba48dc6e-bc8a-4d3c-9f0a-b05cafcbd468"))
meta_path = UP / "be079d47-e8c8-4011-bbef-3be21446610e"

d = C._d2_to_coco(ann)
# như nomad_collect: file_name = đường dẫn tương đối dưới images/
for im in d["images"]:
    a, dist, _ = C.nomad_parse(im["file_name"])
    im["src_rel"] = f"images/Actor{a:03d}/Actor{a:03d}_a{dist}/{im['file_name']}"
    im["file_name"] = im["src_rel"][len("images/"):]
merged = {"images": d["images"], "annotations": [{**a, "src_cat_name": None} for a in d["annotations"]]}
for im in merged["images"]:
    actor, dist, tn = C.nomad_parse(im["file_name"])
    im.update(actor=actor, distance_m=dist, tn=tn, seq=f"actor{actor:03d}")
to_pct, how = C.nomad_vis_mapper(merged["annotations"], None)
print("vis:", how)
for a in merged["annotations"]:
    p = to_pct(a)
    a["vis_pct"] = p if p in C.NOMAD_VIS_MAIN else None
am = C.nomad_actor_meta({"annotations/metadata.json": str(meta_path)})
for im in merged["images"]:
    im.update(am.get(im["actor"], {}))
all_actors = sorted({im["actor"] for im in merged["images"]})
split = C.nomad_actor_split(all_actors, 0)
actor_split = {a: s for s in ("train", "val", "test") for a in split[s]}
print({s: split[s] for s in ("val", "test")})

raw = {s: {"images": [], "annotations": [], "categories": C.CATEGORIES} for s in ("train", "val", "test")}
where = {}
for im in merged["images"]:
    s = actor_split[im["actor"]]
    nw, nh = C.new_size(int(im["width"]), int(im["height"]), 1920)
    raw[s]["images"].append({"id": im["id"], "file_name": im["file_name"], "width": nw, "height": nh,
                             "orig_width": int(im["width"]), "orig_height": int(im["height"]), "source": "nomad",
                             "seq": im["seq"], "split": s, "distance_m": im["distance_m"], "actor": im["actor"],
                             "tn": bool(im["tn"]), "location": im.get("location"), "weather": im.get("weather"),
                             "season": im.get("season")})
    where[im["id"]] = s
for a in merged["annotations"]:
    s = where[a["image_id"]]
    p = a["vis_pct"]
    raw[s]["annotations"].append({"id": a["id"], "image_id": a["image_id"], "category_id": C.PERSON_ID,
                                  "bbox": list(a["bbox"]), "area": None, "iscrowd": 1 if a.get("iscrowd") else 0,
                                  "vis": C.NOMAD_VIS_MAIN.get(p), "vis_alt": C.NOMAD_VIS_ALT.get(p), "vis_raw": p,
                                  "pose": None, "src_id": a["id"], "fix": []})
import copy
raw_keep = copy.deepcopy(raw)
fixes, fmd5, _ = C.load_label_fixes(str(HERE / "lab" / "fa26_label_fixes.json"))
keep = {(f["file"], f["src_id"]) for f in fixes if f.get("source") == "nomad" and f["action"] == "keep"}
clean, log, cnt = C.clean_labels(raw, source="nomad", single_actor=True, keep=keep)
unused = C.apply_label_fixes(clean, fixes, source="nomad", log=log, cnt=cnt)
print("fixes md5", fmd5[:8], "unused", len(unused))
C.validate_labels(clean, source="nomad", single_actor=True)
ev = C.to_eval(clean["test"])
print("test_eval gt_md5", C.gt_md5(ev)[:8])
for s in clean:
    n_ign = sum(1 for a in clean[s]["annotations"] if a["iscrowd"])
    print(s, len(clean[s]["images"]), len(clean[s]["annotations"]), "ign", n_ign, dict(cnt[s]))
pickle.dump({"raw": raw_keep, "clean": clean, "log": log, "cnt": cnt}, open(HERE / "lab" / "nomad_lab.pkl", "wb"))
