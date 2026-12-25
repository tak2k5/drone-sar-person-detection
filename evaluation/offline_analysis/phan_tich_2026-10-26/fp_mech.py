"""AP50 kiểu COCO (maxDets 100, vùng iscrowd bỏ qua) trên test NOMAD, rồi bootstrap theo actor (20 actor test) cho
NOMAD v4, joint v4 và hiệu joint - NOMAD. Mục đích: biết chênh bao nhiêu AP50 thì mới vượt nhiễu do ít actor."""
import pickle, json, sys
import numpy as np
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
L = pickle.load(open(HERE / "lab/nomad_lab.pkl", "rb"))
test = L["clean"]["test"]
ims = {im["id"]: im for im in test["images"]}
gts = defaultdict(list)
for a in test["annotations"]:
    gts[a["image_id"]].append(a)


def iou_m(d, g, crowd):
    dx0, dy0, dx1, dy1 = d[0], d[1], d[0] + d[2], d[1] + d[3]
    out = np.zeros(len(g))
    for j, (b, c) in enumerate(zip(g, crowd)):
        ix = min(dx1, b[0] + b[2]) - max(dx0, b[0]); iy = min(dy1, b[1] + b[3]) - max(dy0, b[1])
        if ix <= 0 or iy <= 0:
            continue
        i = ix * iy
        out[j] = i / (d[2] * d[3]) if c else i / (d[2] * d[3] + b[2] * b[3] - i)
    return out


def per_image(preds_path):
    pr = defaultdict(list)
    for d in json.load(open(preds_path)):
        pr[d["image_id"]].append(d)
    res = {}
    for iid in ims:
        g = sorted(gts.get(iid, []), key=lambda a: a["iscrowd"])  # không-crowd trước
        gb = [a["bbox"] for a in g]; gc = [a["iscrowd"] for a in g]
        n_gt = sum(1 for c in gc if not c)
        ds = sorted(pr.get(iid, []), key=lambda d: -d["score"])[:100]
        matched = np.zeros(len(g), bool)
        sc, tp, ign = [], [], []
        for d in ds:
            ious = iou_m(d["bbox"], gb, gc) if g else np.zeros(0)
            best, bj = 0.5 - 1e-10, -1
            for j in range(len(g)):
                if matched[j] and not gc[j]:
                    continue
                if bj > -1 and not gc[bj] and gc[j]:
                    break
                if ious[j] < best:
                    continue
                best, bj = ious[j], j
            sc.append(d["score"])
            if bj == -1:
                tp.append(0); ign.append(0)
            else:
                if not gc[bj]:
                    matched[bj] = True
                tp.append(0 if gc[bj] else 1); ign.append(1 if gc[bj] else 0)
        res[iid] = (np.array(sc), np.array(tp), np.array(ign), n_gt)
    return res


def ap50(parts):
    sc = np.concatenate([p[0] for p in parts]); tp = np.concatenate([p[1] for p in parts]); ig = np.concatenate([p[2] for p in parts])
    n = sum(p[3] for p in parts)
    keep = ig == 0
    sc, tp = sc[keep], tp[keep]
    o = np.argsort(-sc, kind="mergesort")
    tp = tp[o]; fp = 1 - tp
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    rc = ctp / max(n, 1); pc = ctp / np.maximum(ctp + cfp, 1e-12)
    pc = np.maximum.accumulate(pc[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rc, rs, side="left")
    pc0 = np.append(pc, 0.0)
    q = pc0[np.minimum(idx, len(pc))]
    return 100 * q.mean()


runs = {"nomad_v4": "/mnt/project-files/nomad_yolo26m-p2_result-v4-m_preds.json",
        "joint_v4": "/mnt/project-files/nomad_yolo26m-p2_joint-v4-m_preds.json"}
R = {k: per_image(p) for k, p in runs.items()}
actors = sorted({im["actor"] for im in ims.values()})
by_actor = {k: {a: [R[k][i] for i in ims if ims[i]["actor"] == a] for a in actors} for k in R}
cat = lambda ps: (np.concatenate([p[0] for p in ps]), np.concatenate([p[1] for p in ps]), np.concatenate([p[2] for p in ps]), sum(p[3] for p in ps))
by_actor = {k: {a: [cat(by_actor[k][a])] for a in actors} for k in R}
loc = {a: next(im.get("location") for im in ims.values() if im["actor"] == a) for a in actors}
for k in []:
    print(k, "AP50 toàn test", round(ap50(list(R[k].values())), 2))
    print("   theo actor:", {a: round(ap50(by_actor[k][a]), 1) for a in actors})

pickle.dump({"R": R, "ims": {i: {"actor": im["actor"], "location": im.get("location"), "distance": im.get("distance"), "file": im.get("file_name")} for i, im in ims.items()}}, open(HERE / "lab/per_image.pkl", "wb"))
for k in R:
    for name, sel in (("Paintball", lambda im: im.get("location") == "Paintball"), ("khác", lambda im: im.get("location") != "Paintball")):
        ids = [i for i in ims if sel(ims[i])]
        sc = np.concatenate([R[k][i][0] for i in ids]); tp = np.concatenate([R[k][i][1] for i in ids]); ig = np.concatenate([R[k][i][2] for i in ids])
        n = sum(R[k][i][3] for i in ids)
        fp = (tp == 0) & (ig == 0)
        out = []
        for t in (0.25, 0.5, 0.7):
            out.append(f"s>={t}: TP {int(((sc>=t)&(tp==1)).sum())} ({100*((sc>=t)&(tp==1)).sum()/n:.1f}% GT), FP {int(((sc>=t)&fp).sum())} ({((sc>=t)&fp).sum()/len(ids):.2f}/ảnh)")
        print(k, name, len(ids), "ảnh", n, "GT |", " | ".join(out))
