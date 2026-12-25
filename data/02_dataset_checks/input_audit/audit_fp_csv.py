# Đối chiếu 3 file csv ForestPersons với 3 file json (cùng ảnh, cùng box, cùng thuộc tính?). Chỉ đọc.
import json, collections
import pandas as pd
J = {"train": "/mnt/project-files/forestpersons_train.json", "val": "/mnt/project-files/forestpersons_val.json",
     "test": "/mnt/project-files/uploads/hearth/4967afac-bfd4-4ae5-af3e-447c2b9bb334"}
V = {"train": "/mnt/project-files/uploads/hearth/e3119da4-2d2b-4dc0-839c-5be307e2d2cf",
     "val": "/mnt/project-files/uploads/hearth/a0d1ae69-991d-490b-894f-83eacfafdd57",
     "test": "/mnt/project-files/uploads/hearth/b1256093-61b1-4be6-874e-1cc11e6551ab"}
for s in J:
    d = json.load(open(J[s])); df = pd.read_csv(V[s], keep_default_na=False, na_values=[""])
    print(f"\n================ {s}: csv {len(df)} dòng, cột {list(df.columns)}")
    print(df.head(2).to_string())
    print("split trong csv:", df.split.value_counts().to_dict(), "| ảnh khác nhau:", df.file_name.nunique(), "| image_id khác nhau:", df.image_id.nunique())
    print("dòng không có box (annotation_id trống):", df.annotation_id.isna().sum())
    ims = {i["id"]: i for i in d["images"]}; anns = {a["id"]: a for a in d["annotations"]}
    cat = {c["id"]: c["name"] for c in d["categories"]}
    print("số box json", len(anns), "| annotation_id trong csv có trong json:", df.annotation_id.dropna().astype(int).isin(list(anns)).sum(),
          "| annotation_id trùng trong csv:", df.annotation_id.dropna().duplicated().sum())
    bad = collections.Counter(); ex = collections.defaultdict(list)
    for r in df.itertuples(index=False):
        if pd.isna(r.annotation_id):
            continue
        a = anns.get(int(r.annotation_id))
        if a is None:
            bad["không có box json"] += 1; continue
        im = ims[a["image_id"]]
        at = a["attributes"]
        checks = {"image_id": int(r.image_id) == a["image_id"], "file_name": r.file_name == "images/" + im["file_name"],
                  "wh": (r.width, r.height) == (im["width"], im["height"]),
                  "bbox": [r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h] == a["bbox"], "area": r.bbox_area == a["area"],
                  "category": (int(r.category_id), r.category_name) == (a["category_id"], cat[a["category_id"]]),
                  "pose": r.pose == at.get("pose"), "visible": (pd.isna(r.visible_ratio) and at.get("visibility_level") is None) or r.visible_ratio == at.get("visibility_level"),
                  "weather": r.weather == at.get("weather"), "season": r.season == at.get("season"), "place": r.place == at.get("place"),
                  "aspect": abs(r.aspect_ratio - a["bbox"][2] / a["bbox"][3]) < 0.01 or abs(r.aspect_ratio - a["bbox"][3] / a["bbox"][2]) < 0.01}
        for k, ok in checks.items():
            if not ok:
                bad[k] += 1
                if len(ex[k]) < 3: ex[k].append((int(r.annotation_id), getattr(r, k if k in df.columns else "bbox_x", None)))
    print("lệch csv/json theo trường:", dict(bad), dict(ex))
    have = set(df.annotation_id.dropna().astype(int)); print("box json không có trong csv:", len(set(anns) - have))
    imgs_csv = set(df.file_name.str.replace("images/", "", n=1)); print("ảnh json không có trong csv:", len({i['file_name'] for i in d['images']} - imgs_csv))
    print("aspect_ratio = w/h hay h/w? mẫu:", df[["bbox_w", "bbox_h", "aspect_ratio"]].head(3).values.tolist())
