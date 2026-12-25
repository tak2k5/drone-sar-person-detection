"""27/11: bảng thuộc tính bbox cho nhãn của nhánh B trên test của bạn (đầu ra notebook 52), để chạy boot_xxvii.py với nhãn B.
Dùng: python boxes_nhanB.py <instances_test_nhanB.json> <boxes_test.csv của bạn> <ra boxes_test_nhanB.csv>
- dataset và độ cao lấy theo ẢNH (mọi box của một ảnh cùng nguồn, cùng độ cao) từ bảng của bạn; ảnh chỉ có ở nhãn B mà không có box
  nào ở bảng của bạn thì lấy theo tên file (nomad: _aNN_).
- box crowd của B không vào bảng: boot_xxvii coi chúng là vùng bỏ qua (pycocotools cũng bỏ qua box iscrowd).
Sau đó: python boot_xxvii.py instances_test_nhanB.json boxes_test_nhanB.csv pred_A.json pred_B.json ra.json"""
import json, re, sys
import pandas as pd

gt_p, box_p, out_p = sys.argv[1:4]
G = json.load(open(gt_p))
A = pd.read_csv(box_p, dtype=str)
A["image_id"] = A.image_id.astype(int)
per_img = A.groupby("image_id")[["dataset", "distance_label"]].agg(lambda s: s.mode().iat[0]).to_dict("index")


def info(im):
    if im["id"] in per_img:
        return per_img[im["id"]]
    f = im["file_name"].lower()
    if f.startswith("nomad"):
        m = re.search(r"_a(\d+)_", f)
        return dict(dataset="nomad", distance_label=f"{int(m.group(1))}m" if m else "unknown")
    return dict(dataset="forestpersons", distance_label="le2m")


ims = {im["id"]: im for im in G["images"]}
rows = [dict(ann_id=a["id"], image_id=a["image_id"], **info(ims[a["image_id"]]), visibility=f"v{a.get('vis_raw')}",
             visibility_4=f"v{a.get('vis')}") for a in G["annotations"] if not a.get("iscrowd")]
B = pd.DataFrame(rows)
B.to_csv(out_p, index=False)
print(f"{len(B)} box (bỏ {sum(1 for a in G['annotations'] if a.get('iscrowd'))} crowd) trên {B.image_id.nunique()} ảnh; "
      f"bảng của bạn: {len(A)} box trên {A.image_id.nunique()} ảnh")
print(B.groupby(["dataset", "distance_label"]).size().to_string())
