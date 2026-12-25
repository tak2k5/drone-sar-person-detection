"""Mục 1 (CPU): khoảng tin cậy bootstrap cho chênh AP / AP50 / AR giữa hai model trên cùng tập test (Bảng XXVII).
Dùng: python boot_xxvii.py <instances_test.json> <boxes_test.csv> <pred_A.json> <pred_B.json> <ra.json> [số lần, mặc định 2000]
- Mỗi nhóm (toàn test, FP, NOMAD, NOMAD 10-50 m, 70-90 m) chấm như bộ chấm của notebook 30: ảnh có ít nhất một bbox thuộc nhóm, bbox
  khác nhóm trong các ảnh đó là vùng bỏ qua; COCOeval bbox, 100 dự đoán mỗi ảnh, 101 điểm recall.
- COCOeval.evaluate chạy MỘT lần mỗi (model, nhóm); mỗi lần bootstrap chỉ gộp lại kết quả từng ảnh theo bộ ảnh đã lấy lại (như
  COCOeval.accumulate), nên số ở lần gốc trùng pycocotools.
- Đơn vị lấy lại: actor NOMAD (từ tên ảnh ActorNNN) và video FP (tên ảnh bỏ "-số khung"), lấy lại riêng trong từng nguồn; cùng bộ lấy lại
  cho hai model (so cặp)."""
import contextlib, io, json, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

gt_p, box_p, pa, pb, out_p = sys.argv[1:6]
NB = int(sys.argv[6]) if len(sys.argv) > 6 else 2000
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(gt_p)
B = pd.read_csv(box_p, dtype=str)
B[["ann_id", "image_id"]] = B[["ann_id", "image_id"]].astype(int)
fn = {i: gt.imgs[i]["file_name"] for i in gt.imgs}


def unit(i):
    f = fn[i].lower()
    if f.startswith("nomad"):
        m = re.search(r"actor[_\- ]?0*(\d{1,3})", f)
        return ("nomad", int(m.group(1)))
    return ("fp", Path(f).stem.rsplit("-", 1)[0])


UNIT = {i: unit(i) for i in gt.imgs}
nm = B.dataset == "nomad"
GROUPS = {"all": pd.Series(True, index=B.index), "forestpersons": B.dataset == "forestpersons", "nomad": nm,
          "nomad_10-50m": nm & B.distance_label.isin(["10m", "30m", "50m"]), "nomad_70-90m": nm & B.distance_label.isin(["70m", "90m"])}
IOU = np.linspace(0.5, 0.95, 10)
RS = np.linspace(0, 1, 101)


def load(p):
    d = json.load(open(p))
    n0 = len(d)
    d = [x for x in d if int(x["image_id"]) in gt.imgs]   # 27/11: đáp án có thể thiếu vài ảnh (nhãn B): bỏ dự đoán trên các ảnh đó
    if len(d) < n0:
        print(f"{p}: bỏ {n0 - len(d)} dự đoán trên ảnh không có trong đáp án", flush=True)
    df = pd.DataFrame(d).sort_values("score", ascending=False, kind="stable").groupby("image_id", sort=False).head(100)
    recs = [dict(image_id=int(i), category_id=1, bbox=[float(v) for v in b], score=float(s)) for i, b, s in zip(df.image_id, df.bbox, df.score)]
    with contextlib.redirect_stdout(io.StringIO()):
        return gt.loadRes(recs)


def per_image(dt, sel):
    """{image_id: (scores[D], tp[T,D] bool, dt_ignore[T,D] bool, n_gt_not_ignored)} cho nhóm sel, như COCOeval.evaluate."""
    b = B[sel]
    imgs = sorted(set(b.image_id))
    ign = set(B.ann_id[B.image_id.isin(imgs) & ~B.ann_id.isin(b.ann_id)])
    e = COCOeval(gt, dt, "bbox")
    e.params.imgIds, e.params.catIds, e.params.areaRng, e.params.areaRngLbl = imgs, [1], [[0, 1e10]], ["all"]
    e.params.maxDets = [100]
    with contextlib.redirect_stdout(io.StringIO()):
        e._prepare()
        for gts in e._gts.values():
            for g in gts:
                if g["id"] in ign:
                    g["ignore"] = 1
        e.ious = {(i, 1): e.computeIoU(i, 1) for i in imgs}
        res = {}
        for i in imgs:
            r = e.evaluateImg(i, 1, [0, 1e10], 100)
            if r is None:
                continue
            res[i] = (np.asarray(r["dtScores"], float), np.asarray(r["dtMatches"]) > 0, np.asarray(r["dtIgnore"], bool),
                      int(np.count_nonzero(~np.asarray(r["gtIgnore"], bool))))
    return imgs, res


def score(res, img_list):
    """AP, AP50, AR (%) gộp theo danh sách ảnh (có lặp), như COCOeval.accumulate + summarize."""
    parts = [res[i] for i in img_list if i in res]
    if not parts:
        return np.nan, np.nan, np.nan
    npig = sum(p[3] for p in parts)
    if npig == 0:
        return np.nan, np.nan, np.nan
    sc = np.concatenate([p[0] for p in parts])
    order = np.argsort(-sc, kind="mergesort")
    tpm = np.concatenate([p[1] for p in parts], axis=1)[:, order]
    dig = np.concatenate([p[2] for p in parts], axis=1)[:, order]
    tps = np.logical_and(tpm, ~dig).cumsum(1, dtype=float)
    fps = np.logical_and(~tpm, ~dig).cumsum(1, dtype=float)
    ap, rec_last = [], []
    for t in range(len(IOU)):
        tp, fp = tps[t], fps[t]
        rc = tp / npig
        pr = tp / np.maximum(tp + fp, np.spacing(1))
        rec_last.append(rc[-1] if len(rc) else 0.0)
        pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
        inds = np.searchsorted(rc, RS, side="left")
        q = np.zeros(len(RS))
        ok = inds < len(pr)
        q[ok] = pr[inds[ok]]
        ap.append(q.mean())
    return 100 * float(np.mean(ap)), 100 * float(ap[0]), 100 * float(np.mean(rec_last))


t0 = time.time()
DT = {"A": load(pa), "B": load(pb)}
rng = np.random.default_rng(0)
SAVE, UNITS = {}, {}
out = {"n_boot": NB, "files": dict(gt=gt_p, A=pa, B=pb), "groups": {}}
for g, sel in GROUPS.items():
    imgs, rA = per_image(DT["A"], sel)
    _, rB = per_image(DT["B"], sel)
    by = {}
    for i in imgs:
        by.setdefault(UNIT[i], []).append(i)
    units = {s: [u for u in by if u[0] == s] for s in ("nomad", "fp")}
    base = {k: score(r, imgs) for k, r in (("A", rA), ("B", rB))}
    D = []
    for _ in range(NB):
        lst = []
        for s, us in units.items():
            if us:
                for k in rng.integers(0, len(us), len(us)):
                    lst += by[us[k]]
        a, b = score(rA, lst), score(rB, lst)
        D.append([b[j] - a[j] for j in range(3)])
    D = np.asarray(D)
    rec = {"n_images": len(imgs), "n_units": {s: len(u) for s, u in units.items()}}
    for j, m in enumerate(("AP", "AP50", "AR")):
        d0 = base["B"][j] - base["A"][j]
        lo, hi = np.nanpercentile(D[:, j], [2.5, 97.5])
        rec[m] = dict(A=round(base["A"][j], 2), B=round(base["B"][j], 2), delta=round(d0, 2), ci95=[round(lo, 2), round(hi, 2)],
                      p_le0=round(float(np.mean(D[:, j] <= 0)), 4), p_ge0=round(float(np.mean(D[:, j] >= 0)), 4))
    out["groups"][g] = rec
    SAVE[g] = D; UNITS[g] = [str(u) for s_ in ("nomad", "fp") for u in units[s_]]
    print(g, json.dumps(rec), f"{time.time() - t0:.0f}s", flush=True)
json.dump(out, open(out_p, "w"), indent=1)
np.savez(out_p + ".npz", **{k: v for k, v in SAVE.items()})
json.dump(UNITS, open(out_p + ".units.json", "w"))
