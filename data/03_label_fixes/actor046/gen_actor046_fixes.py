"""Sinh danh sách sửa tay Actor046 (50/70/90 m) từ annotations.json gốc của NOMAD.
Dùng: python3 gen_a46.py <annotations.json> <activityLabels.json> <out_fixes.json> <out_map.json>
Quy ước id: image_id = vị trí trong annotations.json (từ 1), src_id của box = số thứ tự box chạy liên tục (từ 1).
(đã kiểm chứng khớp 681/681 dòng events.csv có src_ids đầy đủ)"""
import json, re, sys, statistics as st
from collections import defaultdict

ann = json.load(open(sys.argv[1])); labels = {e["id"]: e["labels"] for e in json.load(open(sys.argv[2]))}[46]
rows = defaultdict(list); n = 0
for i, a in enumerate(ann):
    ids = []
    for b in a["annotations"]:
        n += 1; ids.append(n)
    m = re.match(r"Actor046_a(\d+)_f(\d+)\.jpg$", a["file_name"])
    if m and int(m.group(1)) in (50, 70, 90):
        rows[int(m.group(1))].append((int(m.group(2)), a, ids))

def activity(d, f):
    for name, rs in labels[str(d)].items():
        for s, e in rs:
            if int(s) <= f <= int(e): return name

fixes, mapping, report = [], {}, {}
for d in (50, 70, 90):
    rs = sorted(rows[d], key=lambda t: t[0])
    assert all(len(a["annotations"]) == 2 for _, a, _ in rs), d
    # theo dõi hai cụm bằng khoảng cách gần nhất với khung trước
    ref = None; tr = {0: [], 1: []}
    for f, a, ids in rs:
        bs = [(b["bbox"], int(b["visibility"]), ids[k]) for k, b in enumerate(a["annotations"])]
        c = [(b[0][0] + b[0][2] / 2, b[0][1] + b[0][3] / 2) for b in bs]
        if ref is None: ref = c
        d00 = (c[0][0]-ref[0][0])**2 + (c[0][1]-ref[0][1])**2 + (c[1][0]-ref[1][0])**2 + (c[1][1]-ref[1][1])**2
        d01 = (c[0][0]-ref[1][0])**2 + (c[0][1]-ref[1][1])**2 + (c[1][0]-ref[0][0])**2 + (c[1][1]-ref[0][1])**2
        o = (0, 1) if d00 <= d01 else (1, 0)
        for k, j in enumerate(o): tr[j].append((f, bs[k]))
        ref = [(tr[0][-1][1][0][0] + tr[0][-1][1][0][2] / 2, tr[0][-1][1][0][1] + tr[0][-1][1][0][3] / 2),
               (tr[1][-1][1][0][0] + tr[1][-1][1][0][2] / 2, tr[1][-1][1][0][1] + tr[1][-1][1][0][3] / 2)]
    def xr(j): xs = [t[1][0][0] for t in tr[j]]; return max(xs) - min(xs)
    def gap(j):
        w = [t[1][1] for t in tr[j] if activity(d, t[0]) == "Walking"]; h = [t[1][1] for t in tr[j] if activity(d, t[0]) in ("Hiding", "Hiding (Laying)", "Laying")]
        return st.mean(w) - st.mean(h)
    actor = 0 if (xr(0) > xr(1) and gap(0) > gap(1)) else (1 if (xr(1) > xr(0) and gap(1) > gap(0)) else None)
    assert actor is not None, f"{d} m: hai tiêu chí không đồng thuận"
    report[d] = {"x_range": [round(xr(0)), round(xr(1))], "walk_minus_hide_vis": [round(gap(0), 1), round(gap(1), 1)], "actor_cluster": actor}
    other = 1 - actor
    for (f, ba), (_, bo) in zip(tr[actor], tr[other]):
        fn = f"Actor046/Actor046_a{d}/Actor046_a{d}_f{f:04d}.jpg"
        mapping[fn] = {"actor": {"src_id": ba[2], "bbox": ba[0], "vis": ba[1]}, "other": {"src_id": bo[2], "bbox": bo[0], "vis": bo[1]}}
        tiny = min(ba[0][2], ba[0][3]) < max(2.0, 5472 / 1920)  # = min_side của clean_labels (ảnh 5472 px thu về 1920)
        if not tiny:
            fixes.append({"source": "nomad", "file": fn, "src_id": ba[2], "action": "keep",
                          "why": "Actor046: box actor (di chuyển, mức nhìn thấy theo kịch bản Walking/Hiding)"})
        fixes.append({"source": "nomad", "file": fn, "src_id": bo[2], "action": "ignore",
                      "why": "Actor046: người ngoài (non-actor, đứng yên) theo metadata.json; không thưởng, không phạt"})
json.dump(fixes, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
json.dump({"report": report, "frames": mapping}, open(sys.argv[4], "w"), ensure_ascii=False)
print(json.dumps(report, ensure_ascii=False)); print(len(mapping), "khung;", len(fixes), "mục sửa tay")
