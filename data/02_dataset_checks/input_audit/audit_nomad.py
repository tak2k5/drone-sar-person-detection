# Kiểm tra toàn bộ 4 file json trong annotations/ của NOMAD. Chỉ đọc, in kết quả.
import json, re, collections, statistics as S
H = "/mnt/project-files/uploads/hearth/"
A = json.load(open(H + "ba48dc6e-bc8a-4d3c-9f0a-b05cafcbd468"))
L = json.load(open(H + "256cbfe0-8b9c-42e3-89f6-dd48fa1ce6d5"))
LW = json.load(open(H + "c51de312-b00e-4964-820f-53036800ab57"))
M = json.load(open(H + "be079d47-e8c8-4011-bbef-3be21446610e"))
C = collections.Counter
print("========== annotations.json:", type(A).__name__, len(A))
print("khoá bản ghi:", C(tuple(sorted(r)) for r in A).most_common(3))
print("khoá box:", C(tuple(sorted(b)) for r in A for b in r["annotations"]).most_common(3))
print("cỡ ảnh:", C((r["width"], r["height"]) for r in A), "| image_id == file_name:", sum(r["image_id"] == r["file_name"] for r in A))
print("bbox_mode:", C(b["bbox_mode"] for r in A for b in r["annotations"]), "category_id:", C(b["category_id"] for r in A for b in r["annotations"]),
      "iscrowd:", C(b["iscrowd"] for r in A for b in r["annotations"]))
print("visibility (kiểu, giá trị):", sorted(C((type(b["visibility"]).__name__, b["visibility"]) for r in A for b in r["annotations"]).items()))
pat = re.compile(r"Actor(\d{3})_a(\d+)_f(\d{4})\.jpg$")
bad = [r["file_name"] for r in A if not pat.fullmatch(r["file_name"])]
print("tên file khác mẫu ActorNNN_aDD_fFFFF.jpg:", len(bad), bad[:5])
key = [(int(m[1]), int(m[2]), int(m[3])) for r in A for m in [pat.fullmatch(r["file_name"])]]
print("tên trùng:", len(key) - len(set(key)), "| actor:", len({k[0] for k in key}), "| độ cao:", sorted(C(k[1] for k in key).items()))
per = C((k[0], k[1]) for k in key)
print("khung/(actor,độ cao):", C(per.values()), "| khác 85:", sorted(k for k, v in per.items() if v != 85)[:12],
      "| (actor,độ cao) thiếu:", [(a, d) for a in range(1, 101) for d in (10, 30, 50, 70, 90) if (a, d) not in per])
nb = C(len(r["annotations"]) for r in A); print("box/ảnh:", dict(nb))
W, H_ = 5472, 3078
out = [(r["file_name"], b["bbox"]) for r in A for b in r["annotations"] if b["bbox"][0] < 0 or b["bbox"][1] < 0 or b["bbox"][0] + b["bbox"][2] > W or b["bbox"][1] + b["bbox"][3] > H_]
nonpos = [(r["file_name"], b["bbox"]) for r in A for b in r["annotations"] if b["bbox"][2] <= 0 or b["bbox"][3] <= 0]
print("box vượt khung:", len(out), out[:3], "| w/h<=0:", len(nonpos), nonpos[:3])
sh = sorted(min(b["bbox"][2:]) for r in A for b in r["annotations"])
print("cạnh ngắn box (px ảnh gốc) p1/p10/p50/p90:", [sh[int(len(sh) * q)] for q in (.01, .1, .5, .9)], "| < 2.85 px (ngưỡng tiny):", sum(x < 2.85 for x in sh))
dist_size = collections.defaultdict(list)
for r, k in zip(A, key):
    for b in r["annotations"]:
        dist_size[k[1]].append((b["bbox"][2] * b["bbox"][3]) ** .5)
print("căn diện tích box trung vị theo độ cao (px gốc):", {d: round(S.median(v), 1) for d, v in sorted(dist_size.items())},
      "-> sau thu về 1920:", {d: round(S.median(v) * 1920 / 5472, 1) for d, v in sorted(dist_size.items())})
multi = C((k[0], k[1]) for r, k in zip(A, key) if len(r["annotations"]) > 1)
print("khung nhiều box theo (actor,độ cao) (top 15):", multi.most_common(15), "| tổng", sum(multi.values()))
print("khung nhiều box theo actor:", sorted(C(k[0] for (k, v) in multi.items() for _ in range(v)).items()))
# ---- activityLabels
print("\n========== activityLabels.json:", type(L).__name__, len(L), "| khoá:", C(tuple(sorted(x)) for x in L))
acts = C(); cover = C(); nolab = []; multi_act = 0
labs = {x["id"]: x["labels"] for x in L}
labw = {x["id"]: x["labels"] for x in LW} if isinstance(LW, list) else {}
print("activityLabels_waterRoutine.json:", type(LW).__name__, len(LW), "| actor:", sorted(labw), "| ví dụ:", json.dumps(LW[0])[:300] if isinstance(LW, list) else str(LW)[:300])
print("actor có trong activityLabels:", len(labs), "| không có:", [a for a in range(1, 101) if a not in labs], "| actor có cả hai file:", sorted(set(labs) & set(labw)))
for a, lab in labs.items():
    for d, m in lab.items():
        for act in m:
            acts[act] += 1
BAD = []
def rng(r):  # vài khoảng viết sai trong file (['0174.0334'], ['0728'], '1320}', ...): lấy các số trong đó
    n = [int(x) for x in re.findall(r"\d+", " ".join(map(str, r)))]
    if len(r) != 2 or any(not str(x).isdigit() for x in r):
        BAD.append(r)
    return n[0], n[-1]
def act_of(a, d, f):
    """Hoạt động của khung f: file nước (9 actor) ưu tiên trong khoảng nó ghi (Swimming thay cho Hiding ở file chính)."""
    for src in (labw.get(a), labs.get(a)):
        m = (src or {}).get(str(d), {})
        got = [act for act, rngs in m.items() for r in rngs for lo, hi in [rng(r)] if lo <= f <= hi]
        if got:
            return got
    return []
vis_by_act = collections.defaultdict(list)
for r, k in zip(A, key):
    got = act_of(*k)
    cover[len(got)] += 1
    if not got: nolab.append(r["file_name"])
    for b in r["annotations"][:1] if len(r["annotations"]) == 1 else []:
        if len(got) == 1: vis_by_act[got[0]].append(int(b["visibility"]))
print("khoảng viết sai:", sorted({json.dumps(b) for b in BAD}))
print("tên hoạt động (số lần xuất hiện theo actor x độ cao):", dict(acts))
print("khung ứng với số hoạt động (0 = ngoài mọi khoảng, 2 = ở mép hai khoảng):", dict(cover), "| ví dụ ngoài khoảng:", nolab[:5])
print("mức nhìn thấy trung bình theo hoạt động (khung 1 box, chỉ khung thuộc đúng 1 hoạt động):", {k: (round(S.mean(v), 1), len(v)) for k, v in sorted(vis_by_act.items())})
# ---- metadata
print("\n========== metadata.json:", type(M).__name__, len(M), "| id:", sorted(x["id"] for x in M) == list(range(1, 101)))
print("khoá:", C(tuple(sorted(x)) for x in M), "| environmental:", C(tuple(sorted(x["environmental"])) for x in M).most_common(2))
print("video:", C(json.dumps(x["environmental"]["video"], sort_keys=True) for x in M).most_common(4))
print("ev:", C(x["environmental"].get("ev[r,10,30,50,70,90]") for x in M).most_common(6))
print("giờ quay:", sorted(C(x["environmental"].get("time[HH]") for x in M).items()))
print("demographic khoá:", C(tuple(sorted(x["demographic"])) for x in M).most_common(2))
for k in ("gender", "age", "race"):
    v = [x["demographic"].get(k) for x in M]
    print(f"  {k}:", sorted(C(v).items(), key=lambda t: -t[1])[:8] if k != "age" else (min(v), S.median(v), max(v)))
print("ví dụ demographic:", json.dumps(M[0]["demographic"])[:500])

# hoạt động x độ cao: số khung và mức nhìn thấy
tab = collections.defaultdict(list)
for r, k in zip(A, key):
    got = act_of(*k)
    if len(got) == 1 and len(r["annotations"]) == 1:
        tab[(got[0], k[1])].append(int(r["annotations"][0]["visibility"]))
print("\nhoạt động x độ cao -> (số khung, vis trung bình):")
for act in sorted({a for a, _ in tab}):
    print(f"  {act:16s}", {d: (len(tab[(act, d)]), round(S.mean(tab[(act, d)]), 1)) for d in (10, 30, 50, 70, 90) if tab[(act, d)]})
wa = sorted(labw)
print("actor dưới nước: địa điểm", C(x["environmental"]["location"] for x in M if x["id"] in wa), "| split?", wa)
print("địa điểm theo actor:", {loc: sorted(x['id'] for x in M if x['environmental']['location'] == loc) for loc in sorted({x['environmental']['location'] for x in M})})
