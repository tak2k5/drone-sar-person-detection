"""TN báo nhầm 10-30 m và AP pycocotools cho vài hệ (như an25)."""
import gzip, json, sys
sys.path.insert(0, ".")
from lib import *

ids_d = {d: T.nomad_ids(gt, (d,)) for d in (10, 30, 50)}
ids79 = T.nomad_ids(gt, (70, 90))


def tnl(r):
    return json.load(gzip.open(R / r / ("tn_dets_swa.json.gz" if SWA[r] else "tn_dets.json.gz")))


def sysm(mem):
    d = E[mem[0]]["dets"] if len(mem) == 1 else C.fuse_runs([E[m]["dets"] for m in mem])
    tns = [tnl(m) for m in mem]
    td = tns[0]["dets"] if len(mem) == 1 else C.fuse_runs([t["dets"] for t in tns])
    thr = C.calibrate_threshold(gt, d, target_recall=0.9)["thr_op"]
    keep = {i["id"] for i in tns[0]["images"] if i["distance_m"] in (10, 30)}
    o = {"10-50": C.coco_metrics(gt, d, img_ids=sorted(ids))["AP50"]}
    for k, ii in ids_d.items():
        o[f"{k}m"] = C.coco_metrics(gt, d, img_ids=ii)["AP50"]
    o["70-90"] = C.coco_metrics(gt, d, img_ids=ids79)["AP50"]
    o["tn10_30"] = sum(1 for x in td if x["image_id"] in keep and x["score"] >= thr)
    return o


if __name__ == "__main__":
    out = {}
    for s in sys.argv[1:]:
        mem = s.split("+")
        out[s] = sysm(mem)
        print(s, out[s], flush=True)
    json.dump(out, open("../tn_out.json", "a"))
