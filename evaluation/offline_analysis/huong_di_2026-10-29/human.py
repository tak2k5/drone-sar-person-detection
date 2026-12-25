"""So người với model trên cùng ảnh của thí nghiệm psych_er (NOMAD): người click một lần; model "click" vào tâm box điểm cao nhất.
Trúng khi khoảng cách từ điểm click tới box người <= bán kính của chính lượt thử đó (dung sai tác giả ghi trong results.json)."""
import sys, json, re, pickle, statistics as st
sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/an5")
from evlib import load_preds, SP
from val_load import load_val
from collections import defaultdict

rows = [x for c in json.load(open(f"{SP}/r8/thu_thap/E_drive_files/psych_er/results.json")) for x in c["data"]]
L = pickle.load(open(f"{SP}/ev/lab/nomad_lab.pkl", "rb"))["clean"]
name2 = {}
for sp in ("val", "test"):
    for im in L[sp]["images"]:
        name2[im["file_name"].split("/")[-1]] = (sp, im)

def vbin(v):
    v = int(v); return 20 if v <= 30 else 40 if v <= 60 else 70 if v <= 90 else 100

def hit(px, py, box, rad):
    bx, by, bw, bh = box
    dx = max(bx - px, 0, px - (bx + bw)); dy = max(by - py, 0, py - (by + bh))
    return (dx * dx + dy * dy) ** 0.5 <= rad

# dự đoán test (toạ độ gốc) và val (toạ độ 1920, đổi về gốc)
test_p = {"S3": load_preds(f"{SP}/r4/results/nomad_yolo26m-p2_joint-v5s3z/nomad_yolo26m-p2_joint-v5s3z_preds.json"),
          "joint_v4@3840": load_preds("/mnt/project-files/nomad_yolo26m-p2_joint-v4-m_preds.json")}
va = load_val(f"{SP}/r4/val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz")
vb = load_val(f"{SP}/r4/val_eval_ref_joint_v4_nomad.json.gz")
val_fn2id = {im["file_name"].split("/")[-1]: iid for iid, im in va[0].items()}
WBF = pickle.load(open(f"{SP}/an5/val_wbf.pkl", "rb"))
val_p = {"S3": va[2], "joint_v4": vb[2], "WBF": WBF}
S = 5472 / 1920
test_fn2id = {im["file_name"].split("/")[-1]: im["id"] for im in L["test"]["images"]}

agg = defaultdict(lambda: defaultdict(list))
for x in rows:
    if x["name"] not in name2:
        continue
    sp, im = name2[x["name"]]
    alt = int(re.search(r"_a(\d+)_", x["name"]).group(1))
    if alt not in (10, 30, 50):
        continue
    key = (sp, alt, vbin(x["visibility"]))
    cx, cy, rad = x["circle"]
    agg[key]["human"].append(hit(cx, cy, x["bbox"], rad))
    agg[key]["human_lat"].append(x["latency"] / 1000)
    if sp == "test":
        iid = test_fn2id[x["name"]]
        for m, P in test_p.items():
            ds = sorted(P.get(iid, []), key=lambda d: -d["score"])
            ok = bool(ds) and hit(ds[0]["bbox"][0] + ds[0]["bbox"][2] / 2, ds[0]["bbox"][1] + ds[0]["bbox"][3] / 2, x["bbox"], rad)
            agg[key][m].append(ok)
    else:
        iid = val_fn2id.get(x["name"])
        if iid is None:
            continue
        for m, P in val_p.items():
            ds = sorted(P.get(iid, []), key=lambda d: -d["score"])
            ok = bool(ds) and hit((ds[0]["bbox"][0] + ds[0]["bbox"][2] / 2) * S, (ds[0]["bbox"][1] + ds[0]["bbox"][3] / 2) * S, x["bbox"], rad)
            agg[key][m].append(ok)

out = []
for sp in ("test", "val"):
    print(f"\n[{sp}] tỉ lệ trúng một lần click (%), cùng ảnh, cùng dung sai")
    for alts in ((10,), (30,), (10, 30), (50,)):
        for vb_ in (20, 40, 70, 100):
            ks = [k for k in agg if k[0] == sp and k[1] in alts and k[2] == vb_]
            if not ks:
                continue
            cols = defaultdict(list)
            for k in ks:
                for m, v in agg[k].items():
                    cols[m] += v
            n = len(cols["human"])
            line = {m: round(100 * sum(v) / len(v), 1) for m, v in cols.items() if m != "human_lat" and v}
            lat = round(st.median(cols["human_lat"]), 1)
            out.append(dict(split=sp, alt="-".join(map(str, alts)), vis=vb_, n=n, human_lat_s=lat, **line))
            print(f"  {'-'.join(map(str, alts)):6} vis {vb_:3d} n {n:4d} | người {line['human']:5.1f} (trung vị {lat:5.1f} s) | " +
                  " | ".join(f"{m} {v:5.1f}" for m, v in line.items() if m != "human"))
json.dump(out, open(f"{SP}/an6/human_out.json", "w"), indent=1)
