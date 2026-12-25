# Dựng lại toàn bộ NOMAD từ annotations.json gốc với split thật, đếm như 01d để so với log Kaggle.
import json, re, os, pathlib, importlib.util, shutil
from collections import Counter
import pandas as pd
B = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "nomad_rebuild"; shutil.rmtree(B, ignore_errors=True)
(B / "annotations").mkdir(parents=True); (B / "raw_meta").mkdir()
H = "/mnt/project-files/uploads/hearth/"
shutil.copy(H + "256cbfe0-8b9c-42e3-89f6-dd48fa1ce6d5", B / "raw_meta/activityLabels.json")
shutil.copy(H + "c51de312-b00e-4964-820f-53036800ab57", B / "raw_meta/activityLabels_waterRoutine.json")
os.environ["FA26_LABEL_FIXES"] = "/mnt/project-files/notes/code_v2/fa26_label_fixes.json"
spec = importlib.util.spec_from_file_location("C", "/mnt/project-files/notes/code_v2/fa26_common.py"); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
ANN = json.load(open(H + "ba48dc6e-bc8a-4d3c-9f0a-b05cafcbd468"))
TEST = [6, 13, 18, 28, 33, 34, 37, 39, 46, 50, 52, 54, 62, 63, 65, 66, 75, 80, 86, 98]
VAL = [10, 19, 40, 43, 61, 69, 72, 76, 78, 83]
sp = lambda A: "test" if A in TEST else "val" if A in VAL else "train"
raw = {s: {"images": [], "annotations": [], "categories": C.CATEGORIES} for s in ("train", "val", "test")}
n = 0
for i, a in enumerate(ANN):
    m = re.match(r"Actor(\d+)_a(\d+)_f(\d+)\.jpg$", a["file_name"]); A, d = int(m[1]), int(m[2]); s = sp(A)
    raw[s]["images"].append({"id": i + 1, "file_name": f"Actor{A:03d}/Actor{A:03d}_a{d}/{a['file_name']}", "width": 1920, "height": 1080,
        "orig_width": 5472, "orig_height": 3078, "source": "nomad", "seq": f"actor{A:03d}", "split": s, "distance_m": d, "actor": A,
        "tn": False, "location": None, "weather": None, "season": None})
    for b in a["annotations"]:
        n += 1; p = int(b["visibility"])
        raw[s]["annotations"].append({"id": n, "image_id": i + 1, "category_id": C.PERSON_ID, "bbox": list(b["bbox"]), "area": None,
            "iscrowd": 0, "vis": C.NOMAD_VIS_MAIN[p], "vis_alt": C.NOMAD_VIS_ALT[p], "vis_raw": p, "pose": None, "src_id": n, "fix": []})
for s, d in raw.items(): json.dump(d, open(B / f"annotations/raw_{s}.json", "w"))
json.dump({"dataset": "nomad", "single_actor": True, "stage_version": C.STAGE_VERSION, "max_side": 1920}, open(B / "STAGED.json", "w"))
st = C.Staged("nomad", [B], splits=())
print("unused fixes:", len(st.unused_fixes))
C.print_label_summary(st.fix_counts, "sửa nhãn")
def sb(b):
    s = (b[2] * b[3]) ** 0.5
    return "<8" if s < 8 else "8-16" if s < 16 else "16-32" if s < 32 else "32-96" if s < 96 else ">=96"
rows, imr = [], []
for split in ("train", "val", "test"):
    d = st.coco(split); ims = {im["id"]: im for im in d["images"]}
    pos = Counter(); ign = Counter()
    for a in d["annotations"]:
        im = ims[a["image_id"]]; c = bool(a["iscrowd"]); (ign if c else pos)[im["id"]] += 1
        rows.append(dict(split=split, dist=im["distance_m"], vis=a["vis"], size=sb(a["bbox"]), crowd=c, act=im.get("activity"), actor=im["actor"], file=im["file_name"]))
    for i, im in ims.items(): imr.append(dict(split=split, actor=im["actor"], dist=im["distance_m"], pos=i in pos, ign=i in ign))
Bx, I = pd.DataFrame(rows), pd.DataFrame(imr)
s = I.groupby("split").agg(anh=("pos", "size"), co_box_duong=("pos", "sum"), co_vung_bo_qua=("ign", "sum"))
s["box_duong"] = Bx[~Bx.crowd].groupby("split").size(); s["box_bo_qua"] = Bx[Bx.crowd].groupby("split").size(); print(s)
P = Bx[~Bx.crowd]
for k in ("vis", "size", "act"):
    print(P.pivot_table(index=["split", "dist"], columns=k, values="crowd", aggfunc="size", fill_value=0))
print("không có hoạt động:", P[P.act.isna()][["split", "actor", "dist", "file"]].to_string())
print("ảnh test không có box dương theo actor/độ cao:", I[(I.split == "test") & ~I.pos].groupby(["actor", "dist"]).size().to_dict())
print("ảnh train không có box dương:", I[(I.split == "train") & ~I.pos].groupby("actor").size().to_dict())
print("test md5", st.label_md5("test_eval")[:8])
