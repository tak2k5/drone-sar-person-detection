import sys, json, re
sys.path.insert(0, "/mnt/project-files/create_kaggle_dataset")
import fa26_common as C
ANN = json.load(open("/mnt/project-files/uploads/hearth/ba48dc6e-bc8a-4d3c-9f0a-b05cafcbd468"))
FIX = json.load(open(sys.argv[1])); ACTORS = {int(x) for x in sys.argv[2].split(",")}
imgs, anns = [], []; n = 0
for i, a in enumerate(ANN):
    ids = []
    for b in a["annotations"]: n += 1; ids.append(n)
    m = re.match(r"Actor(\d+)_a(\d+)_f(\d+)\.jpg$", a["file_name"])
    if int(m.group(1)) not in ACTORS: continue
    A, d = int(m.group(1)), int(m.group(2)); fn = f"Actor{A:03d}/Actor{A:03d}_a{d}/{a['file_name']}"
    imgs.append({"id": i + 1, "file_name": fn, "width": 1920, "height": 1080, "orig_width": 5472, "orig_height": 3078, "source": "nomad",
                 "seq": f"actor{A:03d}", "split": "train", "distance_m": d, "actor": A, "tn": False, "location": None, "weather": None, "season": None})
    for k, b in enumerate(a["annotations"]):
        p = int(b["visibility"])
        anns.append({"id": ids[k], "image_id": i + 1, "category_id": C.PERSON_ID, "bbox": list(b["bbox"]), "area": None, "iscrowd": 0,
                     "vis": C.NOMAD_VIS_MAIN.get(p), "vis_alt": C.NOMAD_VIS_ALT.get(p), "vis_raw": p, "pose": None, "src_id": ids[k], "fix": []})
def run(fx):
    raw = {"train": {"images": [dict(x) for x in imgs], "annotations": [dict(x, fix=[]) for x in anns], "categories": C.CATEGORIES},
           "val": {"images": [], "annotations": [], "categories": C.CATEGORIES}, "test": {"images": [], "annotations": [], "categories": C.CATEGORIES}}
    keep = {(f["file"], f["src_id"]) for f in fx if f["action"] == "keep"}
    clean, log, cnt = C.clean_labels(raw, source="nomad", single_actor=True, keep=keep)
    unused = C.apply_label_fixes(clean, fx, source="nomad", log=log, cnt=cnt)
    C.validate_labels(clean, source="nomad", single_actor=True)
    return clean, cnt, unused
for name, fx in (("TRƯỚC", []), ("SAU", FIX)):
    clean, cnt, unused = run(fx); t = clean["train"]; ims = {i["id"]: i for i in t["images"]}
    pos, ign, noimg, trainable = {}, {}, {}, 0
    has, hasign = set(), set()
    for a in t["annotations"]:
        k = (ims[a["image_id"]]["actor"], ims[a["image_id"]]["distance_m"])
        if a["iscrowd"]: ign[k] = ign.get(k, 0) + 1; hasign.add(a["image_id"])
        else: pos[k] = pos.get(k, 0) + 1; has.add(a["image_id"])
    print(name, "| ảnh", len(t["images"]), "| ảnh có vùng bỏ qua (không dùng để học)", len(hasign), "| ảnh không có positive", len(t["images"]) - len(has))
    print("   box dương", dict(sorted(pos.items())), "\n   box bỏ qua", dict(sorted(ign.items())), "\n   rules", dict(cnt["train"]), "| unused", len(unused))
