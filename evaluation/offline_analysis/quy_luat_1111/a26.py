import json, pandas as pd, numpy as np
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
for nm in ("dan2", "dan3"):
    m = json.load(open(f"z3/{nm}_manifest.json")); its = m["items"] if "items" in m else m["images"]
    print("\n==", nm, len(its), {k: (v if not isinstance(v, (list, dict)) else type(v).__name__) for k, v in m.items() if k not in ("items", "images")})
    print(json.dumps(its[0], ensure_ascii=False)[:900])
    rows = []
    for it in its:
        W, H = it["wh"]
        for b in it["boxes"]:
            x, y, w, h = b["bbox"]
            rows.append({"bg": it.get("bg"), "bg_actor": it.get("bg_actor"), "dist": it.get("distance_m"), "kind": b.get("kind", "same"), "vis": b.get("vis"), "cx": (x + w / 2) / W, "cy": (y + h / 2) / H,
                         "sz": (w * h) ** .5, "masked": b.get("masked"), "src_actor": b.get("src_actor"), "src": b.get("src")})
    B = pd.DataFrame(rows)
    print("người mỗi ảnh:", round(len(B) / len(its), 2), "| nền (actor) khác nhau:", B.bg_actor.nunique(), "| ảnh nền khác nhau:", B.bg.nunique())
    print("vị trí cx, cy (phân vị 5,25,50,75,95):", B.cx.quantile([.05, .25, .5, .75, .95]).round(2).tolist(), B.cy.quantile([.05, .25, .5, .75, .95]).round(2).tolist())
    print("cỡ trung vị theo dist x kind:"); print(B.groupby(["dist", "kind"]).sz.median().unstack().round(1).to_string())
    print("số người theo dist x kind:"); print(B.groupby(["dist", "kind"]).size().unstack().to_string())
    if "masked" in B and B.masked.notna().any(): print("tỉ lệ có mask theo dist x kind:"); print(B.groupby(["dist", "kind"]).masked.mean().unstack().round(2).to_string())
    print("nguồn người: số actor NOMAD khác nhau:", B.src_actor.nunique(), "| số khung nguồn khác nhau:", B.src.nunique(), "/", len(B))
    if nm == "dan3":
        d = [len(it.get("distractors") or []) for it in its]; print("vật gây nhiễu mỗi ảnh:", pd.Series(d).value_counts().sort_index().to_dict())
        print(json.dumps(next(it for it in its if it.get("distractors"))["distractors"][:2], ensure_ascii=False)[:500])
