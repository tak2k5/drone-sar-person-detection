import sys; sys.path.insert(0, ".")
from evlib import *
S = 1920 / 5472


def load_val(path):
    """GT val (toạ độ 1920) từ file val_eval, gắn vis/vis_raw từ nhãn sạch (toạ độ gốc)."""
    L = pickle.load(open(f"{SP}/ev/lab/nomad_lab.pkl", "rb"))
    lv = L["clean"]["val"]
    fn2lab = {im["file_name"]: im for im in lv["images"]}
    labann = defaultdict(list)
    for a in lv["annotations"]:
        labann[a["image_id"]].append(a)
    d = json.load(gzip.open(path))
    g = d["gt"]
    ims = {im["id"]: im for im in g["images"]}
    gts = defaultdict(list)
    bad = 0
    for a in g["annotations"]:
        im = ims[a["image_id"]]
        li = fn2lab[im["file_name"].split("nomad/", 1)[1]]
        best, bd = None, 1e9
        for b in labann[li["id"]]:
            dd = sum(abs(x - y * S) for x, y in zip(a["bbox"], b["bbox"]))
            if dd < bd:
                best, bd = b, dd
        if best is None or bd > 1.0:
            bad += 1
            a = {**a, "vis": None, "vis_raw": None}
        else:
            a = {**a, "vis": best.get("vis"), "vis_raw": best.get("vis_raw")}
        gts[a["image_id"]].append(a)
    for iid, im in ims.items():
        li = fn2lab[im["file_name"].split("nomad/", 1)[1]]
        im["tn"] = li.get("tn")
    pr = defaultdict(list)
    for x in d["dets"]:
        pr[x["image_id"]].append(x)
    return ims, gts, pr, d["meta"], bad
