"""Chọn trước tập 5 % (A5) cho T5, là tập con của tập A 10 % (luật chốt 29/10 tối, trước mọi run T5), ghi ra t5_tap_5pt.json.

Luật:
- NOMAD: 4 trong 7 actor của tập A (4/70 = 5,7 %, gần 5 % nhất; 3 actor là 4,3 %), rút bằng random.Random(2).
- FP: 13 trong 26 video của tập A; lần rút đầu tiên có tổng số ảnh trong 4,5–5,5 % số ảnh FP train thì nhận (random.Random(3)).
- A5 nằm trong A nên dùng lại bản tổng hợp của A (không sinh thêm) và cùng nơi đo với A (63 actor ngoài A).
Chạy: python chon_tap_5pt.py <nomad_lab.pkl> <fp_lab.pkl> <t5_tap_con.json> <file ra .json>
"""
import hashlib, json, pickle, random, sys, time
from collections import Counter

N_NOMAD, N_FP, FP_FRAC = 4, 13, (0.045, 0.055)


def describe(tr, keep):
    ids = {im["id"] for im in tr["images"] if keep(im)}
    vis = Counter(a.get("vis") for a in tr["annotations"] if a["image_id"] in ids and not a.get("iscrowd"))
    ign = len({a["image_id"] for a in tr["annotations"] if a["image_id"] in ids and a.get("iscrowd")})
    return {"n_images": len(ids), "n_images_with_ignore": ign, "persons_by_vis": {str(k): vis[k] for k in sorted(vis, key=str)},
            "n_persons": sum(vis.values())}


def main(nomad_pkl, fp_pkl, sel_json, out_path):
    N = pickle.load(open(nomad_pkl, "rb"))["clean"]
    F = pickle.load(open(fp_pkl, "rb"))["clean"]
    ntr, ftr = N["train"], F["train"]
    S = json.load(open(sel_json, encoding="utf-8"))
    A = S["A"]
    loc = {o["actor"]: o["location"] for o in A["nomad_detail"]}
    an = sorted(random.Random(2).sample(sorted(A["nomad_actors"]), N_NOMAD))
    n_img = Counter(im["seq"] for im in ftr["images"])
    total = sum(n_img.values())
    rng = random.Random(3)
    for att in range(1, 10001):
        fv = sorted(rng.sample(sorted(A["fp_videos"]), N_FP))
        n = sum(n_img[s] for s in fv)
        if FP_FRAC[0] * total <= n <= FP_FRAC[1] * total:
            break
    else:
        raise RuntimeError("không rút được tập FP 5 % thoả điều kiện")
    rep = {"made": time.strftime("%Y-%m-%d %H:%M"), "rule": __doc__.strip().split("Chạy:")[0].strip(),
           "parent_selection_md5": S["selection_md5"],
           "A5": {"nomad_actors": an, "nomad_locations": [loc[a] for a in an], "fp_videos": fv, "fp_attempt": att,
                  "nomad": describe(ntr, lambda im: im["actor"] in set(an)), "fp": describe(ftr, lambda im: im["seq"] in set(fv))}}
    r = rep["A5"]
    r["frac_images"] = {"nomad": round(r["nomad"]["n_images"] / len(ntr["images"]), 4),
                        "fp": round(r["fp"]["n_images"] / len(ftr["images"]), 4)}
    rep["selection_md5"] = hashlib.md5(json.dumps({"A5": {k: r[k] for k in ("nomad_actors", "fp_videos")},
                                                   "parent": S["selection_md5"]}, sort_keys=True).encode()).hexdigest()
    json.dump(rep, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"A5: NOMAD actor {an} {r['nomad_locations']} ({r['nomad']['n_images']} ảnh, {100 * r['frac_images']['nomad']:.1f} %), "
          f"FP {len(fv)} video ({r['fp']['n_images']} ảnh, {100 * r['frac_images']['fp']:.1f} %, lần rút {att})")
    print("   NOMAD theo mức thấy:", r["nomad"]["persons_by_vis"], "| FP:", r["fp"]["persons_by_vis"])
    print("md5:", rep["selection_md5"])


if __name__ == "__main__":
    main(*sys.argv[1:5])
