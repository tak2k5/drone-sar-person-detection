import sys, json, re, importlib.util
sys.path.insert(0, "/mnt/project-files/create_kaggle_dataset")
import fa26_common as C
ann = json.load(open("/mnt/project-files/uploads/hearth/ba48dc6e-bc8a-4d3c-9f0a-b05cafcbd468"))
fixes = json.load(open("fixes.json"))
# dựng bản thu nhỏ của nhãn thô chỉ cho Actor046 (mọi độ cao) theo đúng dạng nomad_common
imgs, anns = [], []; n = 0
for i, a in enumerate(ann):
    ids = []
    for b in a["annotations"]:
        n += 1; ids.append(n)
    m = re.match(r"Actor(\d+)_a(\d+)_f(\d+)\.jpg$", a["file_name"])
    if int(m.group(1)) != 46: continue
    d = int(m.group(2)); fn = f"Actor046/Actor046_a{d}/{a['file_name']}"
    imgs.append({"id": i + 1, "file_name": fn, "width": 1920, "height": 1080, "orig_width": 5472, "orig_height": 3078, "source": "nomad",
                 "seq": "actor046", "split": "test", "distance_m": d, "actor": 46, "tn": False, "location": None, "weather": None, "season": None})
    for k, b in enumerate(a["annotations"]):
        p = int(b["visibility"])
        anns.append({"id": ids[k], "image_id": i + 1, "category_id": C.PERSON_ID, "bbox": list(b["bbox"]), "area": None, "iscrowd": 0,
                     "vis": C.NOMAD_VIS_MAIN.get(p), "vis_alt": C.NOMAD_VIS_ALT.get(p), "vis_raw": p, "pose": None, "src_id": ids[k], "fix": []})
def run(fx):
    raw = {"train": {"images": [], "annotations": [], "categories": C.CATEGORIES}, "val": {"images": [], "annotations": [], "categories": C.CATEGORIES},
           "test": {"images": [dict(x) for x in imgs], "annotations": [dict(x, fix=[]) for x in anns], "categories": C.CATEGORIES}}
    keep = {(f["file"], f["src_id"]) for f in fx if f["action"] == "keep"}
    clean, log, cnt = C.clean_labels(raw, source="nomad", single_actor=True, keep=keep)
    unused = C.apply_label_fixes(clean, fx, source="nomad", log=log, cnt=cnt)
    C.validate_labels(clean, source="nomad", single_actor=True)
    return clean, cnt, unused
for name, fx in (("TRƯỚC (không sửa tay)", []), ("SAU (có sửa tay)", fixes)):
    clean, cnt, unused = run(fx)
    t = clean["test"]; ims = {i["id"]: i for i in t["images"]}
    pos = {d: 0 for d in (10, 30, 50, 70, 90)}; ign = {d: 0 for d in pos}; noimg = {d: 0 for d in pos}
    has = {}
    for a in t["annotations"]:
        d = ims[a["image_id"]]["distance_m"]
        if a["iscrowd"]: ign[d] += 1
        else: pos[d] += 1; has[a["image_id"]] = 1
    for i in t["images"]:
        if i["id"] not in has: noimg[i["distance_m"]] += 1
    print(name, "| ảnh", len(t["images"]), "| box dương", pos, "| box bỏ qua", ign, "| ảnh không có positive", noimg, "| cnt", dict(cnt["test"]), "| unused", len(unused))
