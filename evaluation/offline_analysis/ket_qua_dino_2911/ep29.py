"""29/11: val theo epoch (results.csv) DINO và YOLO cùng công thức. argv: thư mục DINO, thư mục YOLO. Ghi ep29.json."""
import csv, json, sys
from pathlib import Path
DD, YD = Path(sys.argv[1]), Path(sys.argv[2])
P = {"DLp2tnd": "Lp2tnd", "DLd4": "Ld4", "DLd4s1": "Ld4s1", "DT13nb": "T13nb", "DV3ad20": "V3ad20", "DV3ms20": "V3ms20", "DV3synb": "V3synb20"}
out = {}
for d, y in P.items():
    dr = list(csv.DictReader(open(DD / f"ket_qua_{d}/train/results.csv")))
    yr = list(csv.DictReader(open(YD / f"ket_qua_{y}/train/results.csv")))
    k = "val1050/mAP50(B)" if "val1050/mAP50(B)" in yr[0] else "metrics/mAP50(B)"
    f = lambda r, c: round(100 * float(r[c]), 1)
    out[d] = {"yolo": y, "yolo_col": k,
              "dino": [{"epoch": float(r["epoch"]), "val1050": f(r, "val1050/mAP50(B)"), "metrics": f(r, "metrics/mAP50(B)"), "time_h": float(r["time_h"])} for r in dr],
              "yolo_rows": [{"epoch": int(float(r["epoch"])), k.split("/")[0]: f(r, k), "time_h": round(float(r["time"]) / 3600, 2)} for r in yr],
              "dino_h_per_epoch": round(float(dr[-1]["time_h"]) / float(dr[-1]["epoch"]), 2),
              "yolo_h_per_epoch": round(float(yr[0]["time"]) / 3600, 2)}   # epoch 1 (cột time đặt lại mỗi phiên)
    print(d, out[d]["dino"][-1], "| YOLO", y, k, [r[k.split("/")[0]] for r in out[d]["yolo_rows"][:2]], "cuối", out[d]["yolo_rows"][-1], "| h/ep", out[d]["dino_h_per_epoch"], out[d]["yolo_h_per_epoch"])
json.dump(out, open(Path(__file__).resolve().parent / "ep29.json", "w"), indent=1)
# cùng thời gian GPU: YOLO ở epoch có tổng giờ (cộng dồn theo epoch 1) gần nhất với giờ train của DINO
for d, o in out.items():
    T_ = o["dino"][-1]["time_h"]; k = o["yolo_col"].split("/")[0]
    e = max(1, min(len(o["yolo_rows"]), round(T_ / o["yolo_h_per_epoch"])))
    o["same_time"] = {"dino_h": T_, "yolo_epoch": e, "yolo_val": o["yolo_rows"][e - 1][k], "dino_val": o["dino"][-1]["val1050" if k == "val1050" else "metrics"], "col": k}
    print("cùng giờ", d, o["same_time"])
json.dump(out, open(Path(__file__).resolve().parent / "ep29.json", "w"), indent=1)
