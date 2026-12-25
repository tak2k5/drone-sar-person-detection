# 01d · Thống kê dataset cho báo cáo (CPU, vài phút). Dán vào một notebook Kaggle mới.
# Input: fa26ai71-code + fa26-forestpersons + fa26-nomad. Không tải ảnh, chỉ đọc nhãn sạch (tính lại từ nhãn gốc như 01b).
# Ra: stats_*.csv trong /kaggle/working. Chạy SAU khi 01b báo TẤT CẢ ĐẠT.
import glob, hashlib, os, sys
import pandas as pd
_hits = sorted(glob.glob("/kaggle/input/**/fa26_common.py", recursive=True))
assert len({hashlib.md5(open(h, "rb").read()).hexdigest() for h in _hits}) == 1, f"cần đúng một bản fa26_common.py: {_hits}"
sys.path.insert(0, os.path.dirname(_hits[0]))
import fa26_common as C
IN = os.environ.get("FA26_INPUT", "/kaggle/input")
print("code md5", hashlib.md5(open(C.__file__, "rb").read()).hexdigest()[:8])

def size_bucket(b):
    s = (b[2] * b[3]) ** 0.5            # căn diện tích box, đơn vị px của ảnh đã stage (cạnh dài 1920)
    return "<8" if s < 8 else "8-16" if s < 16 else "16-32" if s < 32 else "32-96" if s < 96 else ">=96"

OUT = {}
for ds in ("fp", "nomad"):
    st = C.Staged(ds, C.find_staged(ds, IN), splits=())
    rows, imrows = [], []
    for split in ("train", "val", "test"):
        d = st.coco(split)
        ims = {im["id"]: im for im in d["images"]}
        npos, nign = {}, {}
        for a in d["annotations"]:
            im = ims[a["image_id"]]
            crowd = bool(a.get("iscrowd"))
            (nign if crowd else npos)[im["id"]] = (nign if crowd else npos).get(im["id"], 0) + 1
            rows.append(dict(split=split, distance_m=im.get("distance_m"), vis=a.get("vis"), vis_raw=a.get("vis_raw"),
                             pose=a.get("pose"), size=size_bucket(a["bbox"]), crowd=crowd, actor=im.get("actor"),
                             activity=im.get("activity")))
        for i, im in ims.items():
            imrows.append(dict(split=split, distance_m=im.get("distance_m"), has_pos=i in npos, has_ign=i in nign))
    B, I = pd.DataFrame(rows), pd.DataFrame(imrows)
    print(f"\n==================== {ds} ====================")
    s = I.groupby("split").agg(anh=("has_pos", "size"), co_box_duong=("has_pos", "sum"), co_vung_bo_qua=("has_ign", "sum"))
    s["box_duong"] = B[~B.crowd].groupby("split").size(); s["box_bo_qua"] = B[B.crowd].groupby("split").size()
    print(s.fillna(0).astype(int).to_string())
    P = B[~B.crowd]
    keys = ["distance_m"] if ds == "nomad" else []
    ORDER = {"size": ["<8", "8-16", "16-32", "32-96", ">=96"]}
    # NOMAD không có nhãn tư thế; thay vào đó là hoạt động của actor (cần fa26_common.py bản có trường activity)
    for name in ("vis", "size") + (("pose",) if ds == "fp" else ("activity",) if P.activity.notna().any() else ()):
        t = P.pivot_table(index=["split"] + keys, columns=name, values="crowd", aggfunc="size", fill_value=0)
        if name in ORDER: t = t.reindex(columns=[c for c in ORDER[name] if c in t.columns])
        print(f"\nBox dương theo {name}" + (" x độ cao" if keys else "") + ":\n" + t.to_string())
        t.to_csv(C.WORK_DIR / f"stats_{ds}_{name}.csv")
    if ds == "nomad":
        t = P.pivot_table(index=["split", "distance_m"], columns="vis_raw", values="crowd", aggfunc="size", fill_value=0)
        print("\nBox dương theo 10 mức gốc x độ cao:\n" + t.to_string()); t.to_csv(C.WORK_DIR / "stats_nomad_vis_raw.csv")
        if P.activity.isna().all():
            print("\nKHÔNG có trường activity: fa26_common.py bản cũ, hoặc raw_meta/ thiếu activityLabels*.json")
        else:
            print(f"\nBox dương không thuộc khoảng hoạt động nào: {int(P.activity.isna().sum())}")
        print("\nSố actor mỗi split:", B.groupby("split").actor.nunique().to_dict())
    s.to_csv(C.WORK_DIR / f"stats_{ds}_summary.csv")
print("\nXONG")
