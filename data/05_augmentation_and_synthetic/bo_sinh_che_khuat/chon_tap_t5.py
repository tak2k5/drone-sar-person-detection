"""Chọn trước tập 10 % dữ liệu thật cho T5 (luật chốt trước khi train, seed cố định), ghi ra t5_tap_con.json.

Luật (theo tài liệu "Hướng đi tiếp theo cho đề tài", 29/10):
- NOMAD: chỉ lấy trong 70 actor train của split v4. Mỗi địa điểm lớn một actor, theo thứ tự cố định
  Paintball, School, Forest, Golf Course, Lake, Farm, Quarry; actor phải có đủ 5 độ cao. 7/70 actor = 10 %.
- FP: chỉ lấy trong 262 video train. Rút 26 video (10 % số video); lần rút đầu tiên có tổng số ảnh trong 9–11 % số ảnh FP train
  thì nhận (số ảnh mỗi video lệch rất nhiều, 11 đến 1.645, nên nếu không ràng buộc thì "10 % video" có thể là 4 % hay 20 % ảnh).
- Tập B (cho lần lặp ở giai đoạn 2, chỉ chạy nếu H1 đạt): cùng luật, rút từ phần còn lại, không trùng tập A.
- Nơi đo của T5: val v4 như cũ; 63 actor train không thuộc tập A; các video FP train không thuộc tập A; FP val đủ.
  So hai tập A và B trên cùng nơi đo thì dùng 56 actor không thuộc A lẫn B.
Chạy: python chon_tap_t5.py <nomad_lab.pkl> <fp_lab.pkl> <file ra .json>
"""
import hashlib, json, pickle, random, sys, time
from collections import Counter, defaultdict

SEED = 0
NOMAD_LOCS = ["Paintball", "School", "Forest", "Golf Course", "Lake", "Farm", "Quarry"]
DISTS = {10, 30, 50, 70, 90}
FP_N_VIDEO = 26
FP_FRAC = (0.09, 0.11)


def nomad_pick(tr, exclude, rng):
    by_loc, dists, n_img = defaultdict(set), defaultdict(set), Counter()
    for im in tr["images"]:
        by_loc[im["location"]].add(im["actor"])
        dists[im["actor"]].add(im["distance_m"])
        n_img[im["actor"]] += 1
    out = []
    for loc in NOMAD_LOCS:
        cand = sorted(a for a in by_loc[loc] if a not in exclude and dists[a] >= DISTS)
        out.append({"location": loc, "actor": rng.choice(cand), "n_candidates": len(cand)})
    for o in out:
        o["n_images"] = n_img[o["actor"]]
    return out


def fp_pick(tr, exclude, rng):
    n_img = Counter(im["seq"] for im in tr["images"])
    total = sum(n_img.values())
    pool = sorted(s for s in n_img if s not in exclude)
    for attempt in range(1, 10001):
        sel = sorted(rng.sample(pool, FP_N_VIDEO))
        n = sum(n_img[s] for s in sel)
        if FP_FRAC[0] * total <= n <= FP_FRAC[1] * total:
            return sel, n, attempt
    raise RuntimeError("không rút được tập FP thoả điều kiện")


def describe(tr, keep):
    """Số ảnh, số người theo mức thấy (không tính vùng bỏ qua) của phần nhãn train thoả keep(im)."""
    ids = {im["id"] for im in tr["images"] if keep(im)}
    vis = Counter(a.get("vis") for a in tr["annotations"] if a["image_id"] in ids and not a.get("iscrowd"))
    ign_img = len({a["image_id"] for a in tr["annotations"] if a["image_id"] in ids and a.get("iscrowd")})
    return {"n_images": len(ids), "n_images_with_ignore": ign_img, "persons_by_vis": {str(k): vis[k] for k in sorted(vis, key=str)},
            "n_persons": sum(vis.values())}


def main(nomad_pkl, fp_pkl, out_path):
    N = pickle.load(open(nomad_pkl, "rb"))["clean"]
    F = pickle.load(open(fp_pkl, "rb"))["clean"]
    ntr, ftr = N["train"], F["train"]
    assert len({im["actor"] for im in ntr["images"]}) == 70, "NOMAD train phải là 70 actor của split v4"
    rng = random.Random(SEED)
    A_n = nomad_pick(ntr, set(), rng)
    B_n = nomad_pick(ntr, {o["actor"] for o in A_n}, rng)
    rng_f = random.Random(SEED + 1)
    A_f, nA, attA = fp_pick(ftr, set(), rng_f)
    B_f, nB, attB = fp_pick(ftr, set(A_f), rng_f)
    an, bn = {o["actor"] for o in A_n}, {o["actor"] for o in B_n}
    all_n = sorted({im["actor"] for im in ntr["images"]})
    all_f = sorted({im["seq"] for im in ftr["images"]})
    rep = {
        "made": time.strftime("%Y-%m-%d %H:%M"), "seed": SEED, "rule": __doc__.strip().split("Chạy:")[0].strip(),
        "label_source": {"nomad": "nhãn sạch split v4 (train 70 actor)", "fp": "nhãn sạch FP train",
                         "nomad_train_images": len(ntr["images"]), "fp_train_images": len(ftr["images"]),
                         "fp_train_videos": len(all_f)},
        "A": {"nomad_actors": sorted(an), "nomad_detail": A_n, "fp_videos": A_f, "fp_attempt": attA,
              "nomad": describe(ntr, lambda im: im["actor"] in an), "fp": describe(ftr, lambda im: im["seq"] in set(A_f))},
        "B": {"nomad_actors": sorted(bn), "nomad_detail": B_n, "fp_videos": B_f, "fp_attempt": attB,
              "nomad": describe(ntr, lambda im: im["actor"] in bn), "fp": describe(ftr, lambda im: im["seq"] in set(B_f))},
        "eval_pool": {
            "nomad_actors_not_A": [a for a in all_n if a not in an],
            "nomad_actors_not_A_or_B": [a for a in all_n if a not in an and a not in bn],
            "fp_videos_not_A": [s for s in all_f if s not in set(A_f)],
        },
        "full_train": {"nomad": describe(ntr, lambda im: True), "fp": describe(ftr, lambda im: True)},
    }
    for k in ("A", "B"):
        r = rep[k]
        r["frac_images"] = {"nomad": round(r["nomad"]["n_images"] / len(ntr["images"]), 4),
                            "fp": round(r["fp"]["n_images"] / len(ftr["images"]), 4)}
    body = json.dumps({k: rep[k] for k in ("seed", "A", "B")}, sort_keys=True).encode()
    rep["selection_md5"] = hashlib.md5(body).hexdigest()
    json.dump(rep, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k in ("A", "B"):
        r = rep[k]
        print(f"Tập {k}: NOMAD actor {r['nomad_actors']} ({r['nomad']['n_images']} ảnh, {100 * r['frac_images']['nomad']:.1f} %), "
              f"FP {len(r['fp_videos'])} video ({r['fp']['n_images']} ảnh, {100 * r['frac_images']['fp']:.1f} %, lần rút {r['fp_attempt']})")
        print("   NOMAD theo mức thấy:", r["nomad"]["persons_by_vis"], "| FP:", r["fp"]["persons_by_vis"])
    print("Toàn bộ train NOMAD:", rep["full_train"]["nomad"]["persons_by_vis"], "| FP:", rep["full_train"]["fp"]["persons_by_vis"])
    print("md5 lựa chọn:", rep["selection_md5"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
