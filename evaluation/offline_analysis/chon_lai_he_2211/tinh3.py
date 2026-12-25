"""Số theo cách gộp che khuất của báo cáo nhóm (v10,20->v20; 30-50->v40; 60-80->v70; 90,100->v100): NOMAD riêng, FP riêng, gộp FP+NOMAD."""
import gzip, json, os, sys, copy
sys.path[:0] = ["/mnt/project-files/notes/code_v5", "/mnt/project-files/notes/code_v6"]
os.environ.setdefault("FA26_NOMAD_SPLIT", "v4")
import fa26_common as C
S, OUT = sys.argv[1], sys.argv[2]
def ld(p):
    z = json.load(gzip.open(p)); return z["gt"], z["dets"]
FM = {10: "20", 20: "20", 30: "40", 40: "40", 50: "40", 60: "70", 70: "70", 80: "70", 90: "100", 100: "100"}
P = {"L": (f"{S}/d/ket_qua_Lp2tnd/test_Lp2tnd_nomad.json.gz", f"{S}/d/ket_qua_Lp2tnd/test_Lp2tnd_fp.json.gz"),
     "V2": (f"{S}/r20/hc/he_cuoi/test_wbf_HE_CUOI_nomad.json.gz", f"{S}/r20/hc/he_cuoi/test_wbf_HE_CUOI_fp.json.gz")}
R = {}
for m, (pn, pf) in P.items():
    gn, dn = ld(pn); gf, df = ld(pf)
    gn = copy.deepcopy(gn)
    for a in gn["annotations"]:
        if a.get("vis_raw") is not None: a["fv"] = FM[int(a["vis_raw"])]
    gf = copy.deepcopy(gf)
    for a in gf["annotations"]: a["fv"] = str(a.get("vis"))
    # gộp: đổi id ảnh/box của FP
    off_i = max(i["id"] for i in gn["images"]) + 1; off_a = max(a["id"] for a in gn["annotations"]) + 1
    gp = {**gn, "images": gn["images"] + [{**i, "id": i["id"] + off_i} for i in gf["images"]],
          "annotations": gn["annotations"] + [{**a, "id": a["id"] + off_a, "image_id": a["image_id"] + off_i} for a in gf["annotations"]]}
    dp = dn + [{**d, "image_id": d["image_id"] + off_i} for d in df]
    out = {}
    for lab, g, d in (("nomad", gn, dn), ("fp", gf, df), ("pooled", gp, dp)):
        out[lab] = {L: C.coco_metrics(g, d, skip_empty=True, ignore=lambda a, L=L: a.get("fv") != L) for L in ("20", "40", "70", "100")}
        out[lab]["n"] = {L: sum(1 for a in g["annotations"] if a.get("fv") == L and not a.get("iscrowd")) for L in ("20", "40", "70", "100")}
    out["pooled_overall"] = C.coco_metrics(gp, dp)
    # pha trộn như báo cáo nhóm: số box FP / NOMAD trong mỗi nhóm bằng tỉ lệ của tập test nhóm
    import random
    from collections import defaultdict
    RATIO = {"20": 262 / 1901, "40": 360 / 1667, "70": 638 / 1724, "100": 1614 / 1083}
    fp_by = defaultdict(lambda: defaultdict(int))
    for a in gf["annotations"]:
        if not a.get("iscrowd"): fp_by[a["fv"]][a["image_id"] + off_i] += 1
    nomad_ids = {i["id"] for i in gn["images"]}
    mix = {}
    for L in ("20", "40", "70", "100"):
        target = RATIO[L] * out["nomad"]["n"][L]; vals = []
        for seed in range(5):
            ims = list(fp_by[L].items()); random.Random(seed).shuffle(ims); keep, n = [], 0
            for i, c in ims:
                if n >= target: break
                keep.append(i); n += c
            ids = [i["id"] for i in gn["images"]] + keep
            mm = C.coco_metrics(gp, dp, img_ids=ids, skip_empty=True, ignore=lambda a, L=L: a.get("fv") != L)
            vals.append((mm["AP"], mm["AR100"], n))
        mix[L] = {"AP": round(sum(v[0] for v in vals) / 5, 2), "AR100": round(sum(v[1] for v in vals) / 5, 2), "fp_boxes": vals[0][2], "runs": vals}
    out["mix"] = mix
    R[m] = out
    print(m, {k: {L: (v[L]["AP"], v[L]["AR100"]) for L in ("20", "40", "70", "100")} for k, v in out.items() if k not in ("pooled_overall", "mix")}, out["mix"], out["pooled_overall"], {k: out[k]["n"] for k in ("nomad", "fp")}, flush=True)
json.dump(R, open(OUT, "w"), indent=1, default=str)
