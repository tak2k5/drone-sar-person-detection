"""Sinh sửa tay cho Actor 45 và 60 (train NOMAD, 50/70/90 m). Quy ước như gen_actor046_fixes.py.
Actor = cụm có mức nhìn thấy bám kịch bản (Walking cao hơn Hiding 35-60 điểm); người ngoài = cụm còn lại (chênh lệch -4..10).
Ghi: fixes_a45_a60.json (keep actor + ignore người ngoài, ở khung có từ 2 box), map_a45_a60.json."""
import json, statistics as st
from track import collect, track, activity
fixes, mapping, rep = [], {}, {}
for A in (45, 60):
    for d, rs in sorted(collect(A).items()):
        t = track(rs)
        def gap(j):
            w = [t[i][j][1] for i in t if j in t[i] and activity(A, d, rs[i][0]) == "Walking"]
            h = [t[i][j][1] for i in t if j in t[i] and activity(A, d, rs[i][0]) in ("Hiding", "Hiding (Laying)", "Laying")]
            return st.mean(w) - st.mean(h)
        g = [gap(0), gap(1)]
        assert g[0] - g[1] > 25, f"A{A} {d}m: tiêu chí mức nhìn thấy không đủ rõ {g}"
        rep[f"{A}_{d}"] = {"gap_actor": round(g[0], 1), "gap_other": round(g[1], 1), "frames": len(rs), "frames_with_other": sum(1 for i in t if 1 in t[i])}
        for i in sorted(t):
            f, fn, bs = rs[i]
            if len(bs) < 2: continue
            fn = f"Actor{A:03d}/Actor{A:03d}_a{d}/Actor{A:03d}_a{d}_f{f:04d}.jpg"
            ba, bo = t[i][0], t[i][1]
            mapping[fn] = {"actor": {"src_id": ba[2], "bbox": ba[0], "vis": ba[1]}, "other": {"src_id": bo[2], "bbox": bo[0], "vis": bo[1]}}
            tiny = min(ba[0][2], ba[0][3]) < max(2.0, 5472 / 1920)
            if not tiny:
                fixes.append({"source": "nomad", "file": fn, "src_id": ba[2], "action": "keep", "why": f"Actor{A:03d}: box actor (mức nhìn thấy bám kịch bản Walking/Hiding)"})
            for b in [bo] + t[i].get("extra", []):
                fixes.append({"source": "nomad", "file": fn, "src_id": b[2], "action": "ignore", "why": f"Actor{A:03d}: người ngoài (non-actor) theo metadata.json; không thưởng, không phạt"})
json.dump(fixes, open("fixes_a45_a60.json", "w"), ensure_ascii=False, indent=1)
json.dump({"report": rep, "frames": mapping}, open("map_a45_a60.json", "w"), ensure_ascii=False)
print(json.dumps(rep, ensure_ascii=False, indent=0)); print(len(mapping), "khung;", len(fixes), "mục")
