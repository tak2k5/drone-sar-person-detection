# Kiểm tra toàn bộ nhãn gốc ForestPersons (3 file COCO json + 3 file csv). Chỉ đọc, in kết quả.
import json, collections, re, sys, csv
P = {"train": "/mnt/project-files/forestpersons_train.json", "val": "/mnt/project-files/forestpersons_val.json",
     "test": "/mnt/project-files/uploads/hearth/4967afac-bfd4-4ae5-af3e-447c2b9bb334"}
C = Counter = collections.Counter
D = {s: json.load(open(p)) for s, p in P.items()}
cats0 = D["train"]["categories"]
for s, d in D.items():
    print(f"\n================ {s}")
    print("categories giống train:", d["categories"] == cats0, "| info.date", d["info"].get("date_created"))
    ims, anns = d["images"], d["annotations"]
    cat = {c["id"]: c["name"] for c in d["categories"]}
    idc = C(i["id"] for i in ims); fnc = C(i["file_name"] for i in ims)
    print(f"ảnh {len(ims)}, box {len(anns)}; id ảnh trùng {sum(v-1 for v in idc.values())}, file_name trùng {sum(v-1 for v in fnc.values())} "
          f"({sum(1 for v in fnc.values() if v>1)} tên)")
    print("cỡ ảnh:", C((i['width'], i['height']) for i in ims).most_common())
    vids = C(i["file_name"].split("/")[0] for i in ims)
    print("số video:", len(vids), "| ảnh/video min/median/max:", min(vids.values()), sorted(vids.values())[len(vids)//2], max(vids.values()))
    bad_fn = [i["file_name"] for i in ims if not re.fullmatch(r"(\d{3})_[A-Za-z]+_Person_(\w+?)_(\w+)/\1_[A-Za-z]+_Person_\2_\3-\d{4}\.jpg", i["file_name"])]
    print("file_name khác mẫu NNN_XXX_Person_<mùa>_<nơi>/...-NNNN.jpg:", len(bad_fn), bad_fn[:5])
    print("loại video (FPV/...):", C(i["file_name"].split("_")[1] for i in ims))
    aid = C(a["id"] for a in anns)
    print("id box trùng:", sum(v-1 for v in aid.values()), "| box trỏ tới ảnh không có:", sum(a["image_id"] not in idc for a in anns))
    print("iscrowd:", C(a["iscrowd"] for a in anns), "| category:", {cat[k]: v for k, v in sorted(C(a['category_id'] for a in anns).items())})
    print("khoá attributes:", C(tuple(sorted(a["attributes"])) for a in anns).most_common(4))
    for k in ("pose", "visibility_level", "camera", "weather", "season", "place"):
        print(f"  {k}:", dict(C(a['attributes'].get(k, '<thiếu>') for a in anns).most_common(12)))
    # category name vs attributes
    mism = [a for a in anns if cat[a["category_id"]] != f"{a['attributes'].get('pose')}_{a['attributes'].get('visibility_level')}"]
    print("tên category khác pose_visibility trong attributes:", len(mism), [(a['id'], cat[a['category_id']], a['attributes'].get('pose'), a['attributes'].get('visibility_level')) for a in mism[:6]])
    # bbox
    W = {i["id"]: (i["width"], i["height"]) for i in ims}
    nonint = sum(any(float(v) != int(v) for v in a["bbox"]) for a in anns)
    neg = [a for a in anns if a["bbox"][0] < 0 or a["bbox"][1] < 0]
    out = [a for a in anns if a["bbox"][0] + a["bbox"][2] > W[a["image_id"]][0] or a["bbox"][1] + a["bbox"][3] > W[a["image_id"]][1]]
    small = [a for a in anns if min(a["bbox"][2], a["bbox"][3]) < 4]
    zero = [a for a in anns if a["bbox"][2] <= 0 or a["bbox"][3] <= 0]
    area_bad = sum(abs(a["area"] - a["bbox"][2] * a["bbox"][3]) > 1 for a in anns)
    print(f"bbox không nguyên {nonint}; x/y âm {len(neg)}; vượt khung {len(out)} (vd {[(a['id'], a['bbox']) for a in out[:3]]}); "
          f"cạnh <4 px {len(small)}; w/h<=0 {len(zero)}; area khác w*h {area_bad}")
    s2 = sorted((min(a['bbox'][2], a['bbox'][3]) for a in anns)); print("cạnh ngắn box: p1/p50/p99", s2[len(s2)//100], s2[len(s2)//2], s2[-len(s2)//100])
    per = C(a["image_id"] for a in anns)
    print("ảnh không box:", sum(1 for i in ims if i["id"] not in per), "| box/ảnh:", dict(sorted(C(per[i['id']] for i in ims).items())[:12]))
    ex = C((a["image_id"], tuple(a["bbox"])) for a in anns)
    print("box trùng y hệt trong cùng ảnh:", sum(v-1 for v in ex.values() if v > 1))
    # mỗi video: thuộc tính có cố định không
    byv = collections.defaultdict(lambda: collections.defaultdict(set))
    fn = {i["id"]: i["file_name"] for i in ims}
    for a in anns:
        v = fn[a["image_id"]].split("/")[0]
        for k in ("camera", "weather", "season", "place"):
            byv[v][k].add(a["attributes"].get(k))
    for k in ("camera", "weather", "season", "place"):
        multi = [v for v in byv if len(byv[v][k]) > 1]
        print(f"  video có >1 giá trị {k}: {len(multi)}", [(v, sorted(map(str, byv[v][k]))) for v in multi[:3]])
    # mùa/nơi trong tên thư mục vs attributes
    mm = [v for v in byv if (m := re.match(r"\d{3}_[A-Za-z]+_Person_(\w+?)_(\w+)$", v)) and (byv[v]["season"] != {m.group(1)} or byv[v]["place"] != {m.group(2)})]
    print("  video có mùa/nơi trong tên khác attributes:", len(mm), [(v, sorted(map(str, byv[v]['season'])), sorted(map(str, byv[v]['place']))) for v in mm[:5]])
# chéo giữa các split
vs = {s: {i["file_name"].split("/")[0] for i in d["images"]} for s, d in D.items()}
fs = {s: {i["file_name"] for i in d["images"]} for s, d in D.items()}
print("\nvideo chung giữa split:", {f"{a}-{b}": len(vs[a] & vs[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))})
print("file chung giữa split:", {f"{a}-{b}": len(fs[a] & fs[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))})
print("tổng video:", len(set().union(*vs.values())))
