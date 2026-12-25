"""T5 và F0 + mẫu âm TN (29/10, tài liệu "Hướng đi tiếp theo cho đề tài"). Dùng cùng fa26_common.py bản v5 (không sửa) và
fa26_occ.py (bộ sinh che khuất). Notebook 10 (sinh bản tổng hợp, CPU), 11 (train và chấm một run) và 12 (test cuối) import file này.

- Tập con chọn trước: t5_tap_con.json (tập A, tập B, nơi đo) và t5_tap_5pt.json (A5); kiểm md5 trước khi dùng.
- Bản tổng hợp: notebook 10 ghi occ_<chế độ><số bản>.tar (thành viên "<chế độ><số bản>/<tên ảnh phẳng>") và occ_labels.json.gz.
  Trong tập train, bản sao có file_name "<nguồn>/occ<chế độ><số bản>/<file_name gốc>", tên phẳng khớp OCC_RE.
- Cách trộn (T5SwapSampler): như bộ lấy mẫu của joint v4 (mọi ảnh NOMAD + 40 % ảnh FP mỗi epoch, thứ tự theo seed), rồi mỗi lượt
  của một ảnh có bản tổng hợp được thay bằng một bản (chọn đều) với xác suất FA26_T5_Q. Số ngẫu nhiên chỉ phụ thuộc seed, epoch
  và vị trí, nên R, R+E và R+P của cùng một tập có đúng cùng thứ tự ảnh thật, và R+E, R+P thay đúng cùng các lượt.
- Ảnh TN (không người) của actor train: mỗi ảnh có TN_REPEAT mục train (tên khác nhau, không box), mỗi epoch duyệt đủ cả.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import shutil
import tarfile
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import fa26_common as C


def _occ_path() -> None:
    """fa26_occ.py (bộ sinh) nằm cùng thư mục, ở thư mục con bo_sinh_che_khuat/, hoặc ở đâu đó trong Input: thêm vào sys.path
    (và PYTHONPATH cho tiến trình con) để `import fa26_occ` chạy được."""
    import sys

    here = Path(__file__).resolve().parent
    cands = [here, here / "bo_sinh_che_khuat"]
    if not any((d / "fa26_occ.py").is_file() for d in cands):
        cands = [p.parent for p in find_files("fa26_occ.py")][:1]
    for d in cands:
        if (d / "fa26_occ.py").is_file():
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
            if str(d) not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
                os.environ["PYTHONPATH"] = str(d) + os.pathsep + os.environ.get("PYTHONPATH", "")
            return


VERSION = "t5-10"   # t5-10 (20/11, file fa26_t5d.py; fa26_t5c.py t5-9 giữ nguyên): wandb ghi theo trục "epoch" riêng, không ép bước (bản cũ mất epoch đầu sau mỗi lần chạy tiếp phiên vì on_train_end của Ultralytics đẩy bước wandb lên trước); wandb_history_check đếm theo epoch; t5-9 (18/11 tối, file fa26_t5c.py; fa26_t5b.py t5-8 giữ nguyên cho Lfin4th đang chạy): FA26_T5_MOD nhận thêm "ms" = MixStyle (Zhou và cộng sự, ICLR 2021) sau các tầng C3k2 đầu backbone, chỉ khi train, không thêm tham số; mỗi tiến trình train ghi số lần MixStyle thật sự trộn; t5-8 (18/11 chiều): mỗi epoch chấm thêm 500 ảnh val NOMAD 10–50 m (FA26_VAL1050_EVAL, tiền tố val1050/, lên results.csv và wandb), in dòng [val] mỗi epoch, wandb_history_check; t5-7 (18/11): file riêng fa26_t5b.py (fa26_t5.py t5-6 giữ nguyên cho các run đang chạy), thêm FA26_T5_THIN: mỗi epoch chỉ lấy 1/k khung NOMAD thật của mỗi chuỗi, luân phiên theo epoch; t5-6 (16/11): công tắc NWD đổi sang FA26_T5_NWD (FA26_NWD bị C.yolo_env xoá trước khi tiến trình DDP con chạy: bản t5-4, t5-5 train 2 GPU KHÔNG có NWD), mỗi tiến trình train tự kiểm và ghi fa26_t5_rank*.json; tầng thích nghi ngữ cảnh FA26_T5_MOD; t5-5 (15/11 tối): FA26_DAN_POOL, mỗi epoch rút k ảnh từ kho ảnh dán (không đặt thì như t5-4); t5-4 (15/11): thêm vá NWD khi đặt FA26_NWD (không đặt thì như t5-3); t5-2 (30/10): bộ sinh occ-2, E ghép cặp với đúng bản P cùng seed; t5-3 (30/10 tối): occ-3, E che cả người P che lây
SEL_FILE, A5_FILE = "t5_tap_con.json", "t5_tap_5pt.json"
SEL_MD5 = "4d813bcae83934d671fad5781adf7d6f"    # tập A, B và nơi đo (chọn 29/10 bằng seed 0)
A5_MD5 = "ce25708de0b8600e2ff734c0a880bd35"     # tập A5 (chọn tối 29/10, nằm trong A)
OCC_RE = re.compile(r"^(fp|nomad)__occ([PE])(\d+)__(.+)$")
OCC_MANIFEST = "OCC.json"
OCC_LABELS = "occ_labels.json.gz"
TN_REPEAT = 8
EVAL_DISTS = (10, 30, 50)
FP_VAL_EVERY, FP_POOL_EVERY = 2, 8   # FP val: 1 trên 2 khung mỗi video; FP train ngoài tập: 1 trên 8 khung
MIN_SCORE = 0.005                    # dự đoán lưu trong file kết quả gọn (AP50 gần như không đổi so với 0,001)
AVG_MB = {"nomad": 0.75, "fp": 0.30}  # cỡ trung bình một ảnh đã stage, để ước lượng ổ đĩa trước khi giải nén
SETS = ("A", "A5", "B")
GEN_OF = {"A": "A", "A5": "A", "B": "B"}   # A5 dùng lại bản tổng hợp của A


def _smoke() -> bool:
    return os.environ.get("FA26_SMOKE") == "1"


def _input_root() -> Path:
    return Path(os.environ.get("FA26_INPUT") or ("/kaggle/input" if C.IS_KAGGLE else C.WORK_DIR))


def find_files(name: str, roots=None, depth: int = 6) -> list[Path]:
    """Mọi file `name` trong các thư mục gốc (mặc định Input), sâu tối đa `depth` cấp. Dùng glob từng cấp (không duyệt hết
    cây: Input có thể chứa thư mục ảnh Kaggle đã tự giải nén)."""
    out = []
    for r in roots or [_input_root()]:
        r = Path(r)
        for k in range(depth + 1):
            out += [Path(p) for p in sorted(r.glob("/".join(["*"] * k + [name])))]
    return sorted({p.resolve(): p for p in out if p.is_file()}.values())


def find_one(name: str) -> Path:
    """File cấu hình đi kèm code (cùng thư mục fa26_t5.py, hoặc thư mục con bo_sinh_che_khuat/), không thì tìm trong Input.
    Nhiều bản khác nội dung thì dừng."""
    here = Path(__file__).resolve().parent
    over = os.environ.get("FA26_T5_SEL_DIR")
    hits = [p for p in ([Path(over) / name] if over else []) + [here / name, here / "bo_sinh_che_khuat" / name] if p.is_file()]
    if not hits:
        hits = find_files(name)
    if not hits:
        raise FileNotFoundError(f"Không thấy {name}: cập nhật dataset mã nguồn fa26ai71-code bằng thư mục notes/code_v6")
    md5s = {hashlib.md5(p.read_bytes()).hexdigest() for p in hits[:1] + ([] if over else hits[1:])}
    if len(md5s) > 1:
        raise RuntimeError(f"Có nhiều bản {name} khác nhau: {[str(p) for p in hits]}. Chỉ giữ đúng một bản trong Input.")
    return hits[0]


# ------------------------------------------------------------------------------------------------ tập con chọn trước
def load_selection() -> dict:
    """Tập A, A5, B và nơi đo, đã kiểm md5 (luật chọn và file: notes/code_v6/bo_sinh_che_khuat/)."""
    p, p5 = find_one(SEL_FILE), find_one(A5_FILE)
    S, S5 = C.load_json(p), C.load_json(p5)
    md5 = hashlib.md5(json.dumps({k: S[k] for k in ("seed", "A", "B")}, sort_keys=True).encode()).hexdigest()
    md5_5 = hashlib.md5(json.dumps({"A5": {k: S5["A5"][k] for k in ("nomad_actors", "fp_videos")},
                                    "parent": S5["parent_selection_md5"]}, sort_keys=True).encode()).hexdigest()
    for got, stored, want, f in ((md5, S["selection_md5"], SEL_MD5, p), (md5_5, S5["selection_md5"], A5_MD5, p5)):
        if got != stored:
            raise RuntimeError(f"{f}: nội dung không khớp md5 ghi trong file ({got[:8]} khác {stored[:8]}): file đã bị sửa")
        if got != want and not _smoke():
            raise RuntimeError(f"{f}: md5 {got[:8]} khác bản đã chốt {want[:8]}: dùng đúng file trong notes/code_v6")
    if S5["parent_selection_md5"] != S["selection_md5"]:
        raise RuntimeError("t5_tap_5pt.json không được chọn từ đúng t5_tap_con.json này")
    A, B, A5, ev = S["A"], S["B"], S5["A5"], S["eval_pool"]
    sets = {"A": (set(A["nomad_actors"]), set(A["fp_videos"])), "A5": (set(A5["nomad_actors"]), set(A5["fp_videos"])),
            "B": (set(B["nomad_actors"]), set(B["fp_videos"]))}
    assert sets["A5"][0] <= sets["A"][0] and sets["A5"][1] <= sets["A"][1], "A5 phải nằm trong A"
    assert not (sets["A"][0] & sets["B"][0]) and not (sets["A"][1] & sets["B"][1]), "A và B không được trùng"
    pool_a = (set(ev["nomad_actors_not_A"]), set(ev["fp_videos_not_A"]))
    pools = {"A": pool_a, "A5": pool_a, "B": (set(ev["nomad_actors_not_A_or_B"]), pool_a[1] - sets["B"][1])}
    for k in SETS:
        assert not (pools[k][0] & sets[k][0]) and not (pools[k][1] & sets[k][1]), f"nơi đo của {k} trùng tập train"
    return {"sets": sets, "pools": pools, "md5": md5, "md5_A5": md5_5, "files": [str(p), str(p5)],
            "counts": {k: {"nomad_actors": len(v[0]), "fp_videos": len(v[1])} for k, v in sets.items()}}


def take(d: dict, keep) -> dict:
    """Tập con COCO theo keep(im), giữ nguyên id ảnh và id box."""
    ids = {im["id"] for im in d["images"] if keep(im)}
    return {**d, "images": [im for im in d["images"] if im["id"] in ids],
            "annotations": [a for a in d["annotations"] if a["image_id"] in ids]}


def in_set(im: dict, nomad: set, fp: set) -> bool:
    return (im["source"] == "nomad" and im.get("actor") in nomad) or (im["source"] == "fp" and im.get("seq") in fp)


def subset_train(stj, sel: dict, key: str) -> dict:
    """Ảnh train thật của tập key ("A", "A5", "B"): như joint v4, bỏ ảnh có vùng bỏ qua (trainable)."""
    n, f = sel["sets"][key]
    d = take(stj.trainable("train"), lambda im: in_set(im, n, f))
    got = (len({im["actor"] for im in d["images"] if im["source"] == "nomad"}),
           len({im["seq"] for im in d["images"] if im["source"] == "fp"}))
    if got != (len(n), len(f)) and not _smoke():
        raise RuntimeError(f"tập {key}: nhãn train có {got[0]}/{len(n)} actor và {got[1]}/{len(f)} video của tập chọn trước: "
                           f"sai version fa26-joint hoặc sai split (cần split v4)")
    return d


GENS = ("A", "B", "full")


def gen_base(stj, sel: dict, gen: str) -> dict:
    """Ảnh train thật mà một lượt sinh của notebook 10 làm bản tổng hợp: "A", "B" là tập con 10 %; "full" (cho F0 + TN + che
    khuất) là mọi ảnh NOMAD train và một nửa số video FP train (chọn cố định theo tên video), để vừa 20 GB output của Kaggle."""
    if gen in ("A", "B"):
        return subset_train(stj, sel, gen)
    if gen == "full":
        return take(stj.trainable("train"), lambda im: im["source"] == "nomad" or C.stable_bucket(str(im["seq"]), 2) == 0)
    raise ValueError(gen)


def iter_staged_bytes(stj, images: list[dict]):
    """(ảnh, bytes JPEG hoặc None) cho từng ảnh của bộ gộp: đọc thẳng từ tar của video/actor (lần lượt từng tar, không giải nén
    ra ổ). Ảnh đã có trên ổ (đã giải nén, hoặc Kaggle đã tự giải nén tar thành thư mục) thì đọc file."""
    import tarfile as _tf

    groups = defaultdict(list)
    for im in images:
        groups[(im["source"], C.safe_name(im["seq"]))].append(im)
    for (src, sq), ims in sorted(groups.items()):
        st = stj.parts[src]
        want = {im["file_name"][len(src) + 1:]: im for im in ims}
        for fn in list(want):
            for c in [st.img_dir / fn] + [r / "images_tar" / x for r in st.roots for x in (fn, f"{sq}.tar/{fn}", f"{sq}/{fn}")]:
                if c.is_file():
                    yield want.pop(fn), c.read_bytes()
                    break
        if not want:
            continue
        t = next((r / "images_tar" / f"{sq}.tar" for r in st.roots if (r / "images_tar" / f"{sq}.tar").is_file()), None)
        if t is not None:
            with _tf.open(t) as tf:
                for m in tf:
                    im = want.pop(m.name.lstrip("./"), None) if m.isfile() else None
                    if im is not None:
                        yield im, tf.extractfile(m).read()
                    if not want:
                        break
        for im in want.values():
            yield im, None


def _every_k(d: dict, src: str, k: int, seqs=None) -> set:
    by = defaultdict(list)
    for im in d["images"]:
        if im["source"] == src and (seqs is None or im.get("seq") in seqs):
            by[im.get("seq")].append(im)
    return {im["id"] for v in by.values() for i, im in enumerate(sorted(v, key=lambda x: x["file_name"])) if i % k == 0}


def eval_sets(stj, sel: dict, key: str) -> dict:
    """Bốn nơi đo của một run T5 (ảnh nguyên ở 1920, chấm cả ảnh có vùng bỏ qua như test):
    nomad_pool: actor train ngoài tập (A, A5: 63 actor ngoài A; B: 56 actor ngoài A và B) ở 10, 30, 50 m;
    nomad_val: val v4 ở 10, 30, 50 m; fp_val: FP val, 1 trên 2 khung; fp_pool: video FP train ngoài tập, 1 trên 8 khung."""
    pn, pf = sel["pools"][key]
    tr, va = stj.coco("train"), stj.coco("val")
    fv, fpp = _every_k(va, "fp", FP_VAL_EVERY), _every_k(tr, "fp", FP_POOL_EVERY, pf)
    out = {"nomad_pool": take(tr, lambda im: im["source"] == "nomad" and im.get("actor") in pn
                              and im.get("distance_m") in EVAL_DISTS),
           "nomad_val": take(va, lambda im: im["source"] == "nomad" and im.get("distance_m") in EVAL_DISTS),
           "fp_val": take(va, lambda im: im["id"] in fv),
           "fp_pool": take(tr, lambda im: im["id"] in fpp)}
    for k, v in out.items():
        assert v["images"], f"nơi đo {k} không có ảnh"
    return out


# ------------------------------------------------------------------------------------------------ giải nén có chọn lọc
def disk_free_gb(p=None) -> float:
    p = Path(p or C.SCRATCH)
    p.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(p).free / 2**30


def _tar_pick(job) -> int:
    """Đọc lần lượt một file tar, chỉ ghi các thành viên cần (tên -> đường dẫn đích). Trả về số file đã ghi."""
    tpath, want = job
    n = 0
    with tarfile.open(tpath) as tf:
        for m in tf:
            if not m.isfile():
                continue
            dst = want.get(m.name.lstrip("./"))
            if dst is None or dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            with tf.extractfile(m) as f, open(tmp, "wb") as g:
                shutil.copyfileobj(f, g, 1 << 20)
            os.replace(tmp, dst)
            n += 1
    return n


def extract_images(stj, images: list[dict], tag: str = "t5", workers: int = 4) -> dict:
    """Giải nén đúng các ảnh cần của bộ gộp (ảnh train của tập con và ảnh các nơi đo), không giải nén cả tập train: đọc lần lượt
    từng tar video/actor, chỉ ghi file cần. Kaggle đã tự giải nén tar thành thư mục thì Staged._check_present dùng symlink.
    Cuối cùng kiểm đủ ảnh (thiếu thì dừng)."""
    t0 = time.time()
    todo = defaultdict(lambda: defaultdict(dict))   # nguồn -> seq -> {tên trong tar: đích}
    by_src = defaultdict(list)
    for im in images:
        src = im["source"]
        st = stj.parts[src]
        fn = im["file_name"][len(src) + 1:]
        by_src[src].append({**im, "file_name": fn})
        dst = st.img_dir / fn
        if not dst.exists():
            todo[src][C.safe_name(im["seq"])][fn] = dst
    need_gb = sum(len(v) * AVG_MB[src] for src, seqs in todo.items() for v in seqs.values()) / 1024
    free = disk_free_gb()
    print(f"[t5] giải nén {sum(len(v) for s in todo.values() for v in s.values())} ảnh (khoảng {need_gb:.1f} GB), "
          f"ổ còn trống {free:.1f} GB")
    if need_gb > 0.95 * free:
        raise RuntimeError(f"Không đủ ổ đĩa: cần khoảng {need_gb:.1f} GB, còn {free:.1f} GB. Ghi lại hai số này, báo Claude.")
    jobs = []
    for src, seqs in todo.items():
        st = stj.parts[src]
        for sq, want in seqs.items():
            t = next((r / "images_tar" / f"{sq}.tar" for r in st.roots if (r / "images_tar" / f"{sq}.tar").is_file()), None)
            if t is not None:
                jobs.append((t, want))
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(_tar_pick, jobs))
    for src, ims in by_src.items():
        st = stj.parts[src]
        st._cache[tag] = {"images": ims, "annotations": [], "categories": C.CATEGORIES}
        st._check_present([tag])   # thiếu ảnh thì dừng; thư mục Kaggle tự giải nén thì tạo symlink
    print(f"[t5] đã ghi {n} ảnh từ {len(jobs)} file tar trong {(time.time() - t0) / 60:.1f} phút")
    return {"written": n, "tars": len(jobs), "min": round((time.time() - t0) / 60, 1), "free_gb_before": round(free, 1),
            "need_gb_est": round(need_gb, 1)}


# ------------------------------------------------------------------------------------------------ bản tổng hợp (notebook 10)
def flat(file_name: str) -> str:
    return file_name.replace("/", "__")


def occ_file_name(orig_file_name: str, mode: str, c: int) -> str:
    """'nomad/Actor001/.../x.jpg' -> 'nomad/occP0/Actor001/.../x.jpg' (tên phẳng khớp OCC_RE)."""
    src, rel = orig_file_name.split("/", 1)
    return f"{src}/occ{mode}{c}/{rel}"


def occ_member(orig_file_name: str, mode: str, c: int) -> str:
    return f"{mode}{c}/{flat(orig_file_name)}"


def gen_seed(file_name: str, c: int) -> tuple:
    """Seed của một bản tổng hợp: P và E cùng seed nên cùng người, cùng mức che mục tiêu, cùng chỗ vật che nền."""
    return 0, zlib.crc32(file_name.encode()), int(c)


def _compact_info(info: dict) -> dict:
    keep = ("id", "i", "ok", "family", "f_target", "f_used", "occ_real", "try", "tex")
    return {"n_occluded": info.get("n_occluded"),
            "persons": [{k: p[k] for k in keep if k in p} for p in info.get("persons", [])],
            "distractors_ok": sum(1 for d in info.get("distractors", []) if d.get("ok")),
            "distractors": len(info.get("distractors", []))}


def gen_one(job):
    """Một ảnh của notebook 10 (chạy trong tiến trình con). job = (file_name bộ gộp, nguồn, bytes JPEG, nhãn, [(chế độ, số bản)],
    chất lượng JPEG). Trả về (file_name, {"P0": {"jpg", "anns", "info", "sec"} hoặc None, ...})."""
    import cv2

    import fa26_occ as O

    cv2.setNumThreads(1)
    fn, src, data, anns, plan, q = job
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return fn, {"error": "không đọc được ảnh"}
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out, p_info = {}, {}
    plan = sorted(plan, key=lambda mc: (mc[1], mc[0] != "P"))   # P trước E trong cùng bản c: E ghép cặp với P (occ-2)
    modes = {m for m, _ in plan}
    for mode, c in plan:
        t = time.time()
        like = (p_info.get(c) or {"persons": []}) if mode == "E" and "P" in modes else None
        try:
            r = O.synth(rgb, anns, source=src, mode=mode, seed=gen_seed(fn, c), like=like)
        except Exception as e:   # một ảnh lỗi không làm hỏng cả lượt sinh; đếm và báo ở cuối
            out[f"{mode}{c}"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            continue
        if r is None:
            out[f"{mode}{c}"] = None
            continue
        img, new, info = r
        if mode == "P":
            p_info[c] = info
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
        if not ok:
            out[f"{mode}{c}"] = {"error": "không mã hoá được JPEG"}
            continue
        out[f"{mode}{c}"] = {
            "jpg": buf.tobytes(), "sec": round(time.time() - t, 3), "info": _compact_info(info),
            "anns": [{"orig_ann": a0["id"], "bbox": [round(float(v), 2) for v in a1["bbox"]], "vis": a1.get("vis"),
                      "vis_raw": a1.get("vis_raw"), "vis_alt": a1.get("vis_alt"), "occ": a1.get("occ"),
                      "vis_cont": a1.get("vis_cont")} for a0, a1 in zip(anns, new)]}
    return fn, out


def find_occ(gen: str) -> Path:
    """Thư mục bản tổng hợp của lượt sinh `gen` ("A", "B", "full") trong Input (Output của notebook 10)."""
    hits, old = [], set()
    for p in find_files(OCC_MANIFEST):
        try:
            m = C.load_json(p)
        except Exception:
            continue
        if m.get("gen") == gen and m.get("version") != VERSION:
            old.add(str(m.get("version")))
        keys = [f"{x}{c}" for c in m.get("copies", ()) for x in m.get("modes", ())]
        if m.get("gen") == gen and m.get("version") == VERSION and keys and all(
                (p.parent / f"occ_{k}.tar").exists() or (p.parent / k).is_dir() for k in keys):   # thư mục có ảnh, không phải bản sao nhãn
            hits.append(p.parent)
    if not hits and old:
        raise FileNotFoundError(f"Output notebook 10 lượt '{gen}' trong Input làm bằng bản cũ {sorted(old)}, cần {VERSION}: chạy lại "
                                f"notebook 10 với fa26ai71-code mới nhất, rồi ở Input chọn version mới nhất của notebook 10")
    if not hits:
        raise FileNotFoundError(f"Không thấy bản tổng hợp lượt '{gen}' (file {OCC_MANIFEST}) trong Input: thêm Output của notebook "
                                f"10 chạy với GEN = '{gen}' vào Input")
    md5s = {hashlib.md5((h / OCC_LABELS).read_bytes()).hexdigest() for h in hits}
    if len(md5s) > 1:
        raise RuntimeError(f"Input có {len(hits)} lượt sinh '{gen}' khác nhau: {[str(h) for h in hits]}. Chỉ giữ một.")
    return hits[0]


def load_occ(d: Path) -> dict:
    d = Path(d)
    man = C.load_json(d / OCC_MANIFEST)
    with gzip.open(d / OCC_LABELS, "rt", encoding="utf-8") as f:
        lab = json.load(f)
    md5 = hashlib.md5((d / OCC_LABELS).read_bytes()).hexdigest()
    if man.get("labels_md5") and man["labels_md5"] != md5:
        raise RuntimeError(f"{d / OCC_LABELS}: md5 khác {OCC_MANIFEST} (file hỏng hoặc trộn hai lượt sinh)")
    return {"dir": d, "manifest": man, "items": lab["items"], "labels_md5": md5}


def occ_train(base: dict, occ: dict, mode: str, start_id: int, start_ann: int) -> tuple[dict, dict]:
    """Ảnh và nhãn của các bản tổng hợp chế độ `mode` cho đúng các ảnh trong base (tập train thật). Trả về (coco các bản sao,
    {file_name bản sao: thành viên tar}). Nhãn của ảnh gốc phải đúng như lúc sinh (cùng id box, cùng thứ tự)."""
    by_fn = {im["file_name"]: im for im in base["images"]}
    anns = defaultdict(list)
    for a in base["annotations"]:
        anns[a["image_id"]].append(a)
    ims, out, members = [], [], {}
    nid, aid, bad = start_id, start_ann, []
    for it in occ["items"]:
        if it["mode"] != mode or it["orig"] not in by_fn:
            continue
        im = by_fn[it["orig"]]
        a0 = sorted(anns[im["id"]], key=lambda a: a["id"])
        if [a["id"] for a in a0] != [x["orig_ann"] for x in it["anns"]]:
            bad.append(it["orig"])
            continue
        fn = occ_file_name(im["file_name"], mode, it["c"])
        ims.append({**im, "id": nid, "file_name": fn, "occ_of": im["id"], "occ": f"{mode}{it['c']}"})
        for a, x in zip(a0, it["anns"]):
            b = [float(v) for v in x["bbox"]]
            out.append({**a, "id": aid, "image_id": nid, "bbox": b, "area": b[2] * b[3], "vis": x["vis"],
                        "vis_raw": x["vis_raw"], "vis_alt": x.get("vis_alt", x["vis"]), "occ": x.get("occ"),
                        "vis_cont": x.get("vis_cont"), "orig_ann": a["id"]})
            aid += 1
        members[fn] = it["member"]
        nid += 1
    if bad:
        raise RuntimeError(f"{len(bad)} ảnh có nhãn khác lúc sinh bản tổng hợp (ví dụ {bad[:3]}): sinh lại bằng notebook 10 với "
                           f"đúng version fa26-joint đang dùng")
    return {"images": ims, "annotations": out, "categories": C.CATEGORIES}, members


def extract_occ(occ: dict, members: dict, dst_root: Path, workers: int = 4) -> dict:
    """Giải nén các bản sao cần ({file_name: thành viên "P0/<tên>"}) vào dst_root. Trả về {file_name: đường dẫn}."""
    t0 = time.time()
    d = occ["dir"]
    by_tar = defaultdict(dict)
    paths = {}
    for fn, m in members.items():
        dst = Path(dst_root) / m
        paths[fn] = dst
        if dst.exists():
            continue
        k = m.split("/", 1)[0]
        for cand in (d / f"occ_{k}.tar" / m, d / f"occ_{k}.tar" / m.split("/", 1)[1], d / m):   # Kaggle đã tự giải nén
            if cand.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(cand, dst)
                break
        else:
            by_tar[d / f"occ_{k}.tar"][m] = dst
    need_gb = sum(len(v) for v in by_tar.values()) * 0.5 / 1024
    free = disk_free_gb(dst_root)
    if need_gb > 0.95 * free:
        raise RuntimeError(f"Không đủ ổ đĩa cho bản tổng hợp: cần khoảng {need_gb:.1f} GB, còn {free:.1f} GB. Báo Claude.")
    jobs = [(t, w) for t, w in by_tar.items() if t.is_file()]
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(_tar_pick, jobs))
    miss = [fn for fn, p in paths.items() if not p.exists()]
    if miss:
        raise RuntimeError(f"Thiếu {len(miss)} bản tổng hợp sau khi giải nén (ví dụ {miss[:3]}): Output notebook 10 thiếu file tar")
    print(f"[t5] bản tổng hợp: {len(paths)} ảnh ({n} giải nén từ {len(jobs)} tar) trong {(time.time() - t0) / 60:.1f} phút")
    return paths


# ------------------------------------------------------------------------------------------------ ảnh TN
def find_tn() -> Path:
    """Thư mục tn_1920/ (Output của notebook 09) trong Input."""
    hits = [p.parent for p in find_files("manifest.json") if p.parent.name == "tn_1920"]
    if not hits:
        raise FileNotFoundError("Không thấy tn_1920/manifest.json trong Input: thêm Output của notebook 09 vào Input")
    return hits[0]


def tn_train(tn_dir: Path, repeat: int, start_id: int) -> tuple[dict, dict]:
    """Ảnh TN của actor train (không người), mỗi ảnh `repeat` mục train tên khác nhau ("nomad/TN/r<k>/<tên>"), không box.
    Trả về (coco, {file_name: (đường dẫn, (cao, rộng))})."""
    man = C.load_json(Path(tn_dir) / "manifest.json")
    rows = sorted((m for m in man["images"] if m["role"] == "train"), key=lambda m: m["name"])
    held = set(C.NOMAD_VAL_ACTORS["v4"]) | set(C.NOMAD_TEST_ACTORS)
    bad = [m["name"] for m in rows if m["actor"] in held]
    if bad:
        raise RuntimeError(f"Ảnh TN của actor val/test lẫn vào phần train: {bad[:5]}")
    ims, extra, nid = [], {}, start_id
    for r in range(int(repeat)):
        for m in rows:
            p = Path(tn_dir) / m["file"]
            if not p.is_file():
                raise FileNotFoundError(f"thiếu ảnh TN {p}")
            fn = f"nomad/TN/r{r}/{m['name']}"
            w, h = m["wh"]
            ims.append({"id": nid, "file_name": fn, "width": w, "height": h, "source": "nomad", "actor": m["actor"],
                        "distance_m": m["distance_m"], "seq": f"tn_actor{m['actor']:03d}", "tn": True})
            extra[fn] = (p, (h, w))
            nid += 1
    return {"images": ims, "annotations": [], "categories": C.CATEGORIES}, extra


def tn_eval(tn_dir: Path) -> tuple[list[dict], list[Path]]:
    """150 ảnh TN của actor val và test (chỉ để đo báo nhầm), như phần T của notebook 09."""
    man = C.load_json(Path(tn_dir) / "manifest.json")
    ev = [m for m in man["images"] if m["role"] != "train"]
    ims = [{"id": i + 1, "file_name": m["name"], "width": m["wh"][0], "height": m["wh"][1], "actor": m["actor"],
            "distance_m": m["distance_m"], "role": m["role"]} for i, m in enumerate(ev)]
    return ims, [Path(tn_dir) / m["file"] for m in ev]


def tn_table(ims: list[dict], dets: list[dict], thrs: dict) -> dict:
    """Báo nhầm mỗi ảnh và số ảnh có báo nhầm trên ảnh TN, theo ngưỡng và độ cao (như notebook 09)."""
    by = defaultdict(list)
    for d in dets:
        by[d["image_id"]].append(d["score"])
    tab = {}
    for lbl, t in thrs.items():
        if t is None:
            continue
        for grp in ("all", "10-30", 10, 30, 50, 70, 90):
            sel = [im for im in ims if grp == "all" or (grp == "10-30" and im["distance_m"] in (10, 30)) or im["distance_m"] == grp]
            if sel:
                cnt = [sum(1 for v in by[im["id"]] if v >= t) for im in sel]
                tab[f"{lbl}@{grp}"] = {"thr": round(float(t), 5), "n_img": len(sel), "fa_per_img": round(float(np.mean(cnt)), 3),
                                       "img_with_fa": int(sum(c > 0 for c in cnt))}
    return tab


# ------------------------------------------------------------------------------------------------ bộ dữ liệu cho Ultralytics
class T5Staged:
    """Bọc bộ gộp (JointStaged) cho build_yolo_dataset: train = tập train đưa vào (ảnh thật + bản tổng hợp + ảnh TN); val, test
    và mọi thứ khác như bộ gộp. Ảnh ngoài bộ gộp (bản tổng hợp, TN) lấy đường dẫn và cỡ từ `extra`."""

    dataset = "joint"

    def __init__(self, base, train: dict, extra: dict):
        self.base, self.train, self.extra = base, train, extra
        self.parts, self.roots, self.meta, self.dir = base.parts, base.roots, base.meta, base.dir
        bad = sum(1 for a in train["annotations"] if a.get("iscrowd"))
        if bad:
            raise RuntimeError(f"tập train T5 có {bad} vùng bỏ qua (phải bỏ ảnh đó như joint v4)")
        n = len({im["id"] for im in train["images"]})
        if n != len(train["images"]) or len({im["file_name"] for im in train["images"]}) != n:
            raise RuntimeError("tập train T5 trùng id hoặc trùng tên ảnh")

    def coco(self, split: str) -> dict:
        return self.train if split == "train" else self.base.coco(split)

    def trainable(self, split: str = "train") -> dict:
        return self.train if split == "train" else self.base.trainable(split)

    def subset(self, split: str, n, seed: int = 0, no_ignore: bool = False) -> dict:
        assert split != "train"
        return self.base.subset(split, n, seed, no_ignore)

    def label_md5(self, split: str = "train") -> str:
        return C.gt_md5(self.coco(split))

    def json_path(self, split: str) -> Path:
        return C.save_json(self.coco(split), self.base.dir / f"t5_{split}.json")

    def image_path(self, im: dict) -> Path:
        e = self.extra.get(im["file_name"])
        return Path(e[0]) if e else self.base.image_path(im)

    def file_shape(self, im: dict) -> tuple[int, int]:
        e = self.extra.get(im["file_name"])
        return tuple(e[1]) if e else self.base.file_shape(im)


def merge(*parts: dict) -> dict:
    return {"images": [im for p in parts for im in p["images"]], "annotations": [a for p in parts for a in p["annotations"]],
            "categories": C.CATEGORIES}


def describe(d: dict) -> dict:
    """Số ảnh, số người theo nguồn, theo mức thấy và theo loại ảnh (thật, bản tổng hợp, TN) của một tập train."""
    kind = {im["id"]: "tn" if im.get("tn") else f"occ{im['occ'][0]}" if im.get("occ") else "real" for im in d["images"]}
    src = {im["id"]: im["source"] for im in d["images"]}
    out = {"n_images": dict(Counter((src[i], kind[i]) for i in kind)), "persons_by_vis": {}}
    out["n_images"] = {f"{s}/{k}": v for (s, k), v in sorted(out["n_images"].items())}
    pv = Counter((src[a["image_id"]], kind[a["image_id"]], a.get("vis")) for a in d["annotations"] if not a.get("iscrowd"))
    out["persons_by_vis"] = {f"{s}/{k}/{v}": n for (s, k, v), n in sorted(pv.items(), key=str)}
    return out


# ------------------------------------------------------------------------------------------------ NWD (t5-4, 15/11)
def nwd(a, b, c: float):
    """Normalized Gaussian Wasserstein Distance (Wang và cộng sự 2021, arXiv 2110.13389) giữa từng cặp box xyxy (pixel), shape
    (..., 4) -> (...). Mỗi box là Gauss 2 chiều tâm (cx, cy), phương sai (w/2)², (h/2)²; W2² = |Δtâm|² + (|Δw|² + |Δh|²)/4;
    NWD = exp(-W2 / c). Khác IoU, NWD không bằng 0 khi hai box nhỏ không chồng nhau và ít nhạy với lệch vài pixel."""
    import torch

    a, b = a.float(), b.float()
    ca, cb = (a[..., :2] + a[..., 2:4]) / 2, (b[..., :2] + b[..., 2:4]) / 2
    wa, wb = a[..., 2:4] - a[..., :2], b[..., 2:4] - b[..., :2]
    d2 = ((ca - cb) ** 2).sum(-1) + ((wa - wb) ** 2).sum(-1) / 4
    return torch.exp(-d2.clamp(min=1e-9).sqrt() / c)


def nwd_spec() -> tuple[float, float] | None:
    """FA26_T5_NWD = "w:c" (ví dụ "0.5:16"): trộn (1 - w)·CIoU + w·NWD với hằng số c pixel. Rỗng: không đổi gì (mọi run cũ).
    t5-6 (16/11): KHÔNG đọc FA26_NWD nữa. FA26_NWD là biến của fa26_common (JSON {"C", "s_half"}) và C.yolo_env(nwd=None) đặt
    nó về rỗng ngay trước khi train; tiến trình DDP con (nơi thật sự train trên 2 GPU) vì thế không thấy công tắc và không vá."""
    s = os.environ.get("FA26_T5_NWD", "").strip()
    if not s:
        return None
    w, c = (float(x) for x in s.split(":"))
    assert 0 < w <= 1 and c > 0, s
    return w, c


def nwd_active() -> tuple[float, float] | None:
    """Tham số NWD đang THẬT SỰ nằm trong hai hàm của Ultralytics ở tiến trình này (None: không vá). Đọc dấu gắn trên chính hàm
    đang được gọi, không đọc biến môi trường hay cờ của lớp."""
    from ultralytics.utils import loss as UL
    from ultralytics.utils import tal as UT

    a = getattr(UT.TaskAlignedAssigner.iou_calculation, "_fa26_t5_nwd", None)
    b = getattr(UL.BboxLoss.forward, "_fa26_t5_nwd", None)
    if a != b:
        raise RuntimeError(f"NWD chỉ vá được một trong hai chỗ (gán nhãn {a}, loss box {b}): gửi Claude log")
    return a


def nwd_patch() -> tuple[float, float] | None:
    """Vá Ultralytics (8.4.x) khi FA26_T5_NWD được đặt: (1) TaskAlignedAssigner.iou_calculation (độ chồng dùng để chọn anchor
    dương và làm nhãn mềm cho phân loại, box pixel) và (2) BboxLoss.forward (loss box: thay loss_iou bằng (1 - w)·loss_iou +
    w·loss_nwd, tính NWD trên box pixel = box lưới × stride của từng anchor). Cả hai nhánh one2many và one2one của YOLO26
    (E2ELoss) đều dùng hai lớp này. Gọi trong _build() nên tiến trình DDP con (import lớp trainer từ module này) cũng được vá;
    T5DetectionTrainer.__init__ kiểm lại bằng nwd_active() ở từng tiến trình và dừng nếu lệch."""
    sp = nwd_spec()
    if sp is None:
        return None
    if (os.environ.get("FA26_NWD") or "").strip():
        raise RuntimeError("FA26_NWD (NWD của fa26_common) và FA26_T5_NWD cùng bật: chỉ dùng một")
    from ultralytics.utils import loss as UL
    from ultralytics.utils import tal as UT

    if nwd_active() == sp:
        return sp
    assert nwd_active() is None, "đã vá NWD với tham số khác"
    w, c = sp
    iou0, fwd0 = UT.TaskAlignedAssigner.iou_calculation, UL.BboxLoss.forward

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        iou = iou0(self, gt_bboxes, pd_bboxes)
        return ((1 - w) * iou + w * nwd(gt_bboxes, pd_bboxes, c).to(iou.dtype).view(iou.shape)).clamp_(0, 1)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask,
                imgsz=None, stride=None):
        loss_iou, loss_dfl = fwd0(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
                                  fg_mask, imgsz, stride)
        if stride is None:
            raise RuntimeError("FA26_T5_NWD cần stride trong BboxLoss.forward (Ultralytics 8.4.x)")
        fg = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg].sum(-1, keepdim=True)
        s = stride[fg[1]]
        n = nwd(pred_bboxes[fg] * s, target_bboxes[fg] * s, c).unsqueeze(-1)
        loss_nwd = ((1.0 - n) * weight).sum() / target_scores_sum
        return (1 - w) * loss_iou + w * loss_nwd.to(loss_iou.dtype), loss_dfl

    iou_calculation._fa26_t5_nwd = forward._fa26_t5_nwd = sp
    UT.TaskAlignedAssigner.iou_calculation = iou_calculation
    UL.BboxLoss.forward = forward
    # fa26_common.nwd_patch(None) (gọi trong FA26DetectionTrainer.__init__) "trả lại nguyên bản" từ hai thuộc tính này: trỏ
    # chúng vào bản đã vá để lệnh đó không gỡ NWD, dù nó chạy trước hay sau lệnh vá này
    UT.TaskAlignedAssigner._fa26_orig_iou, UL.BboxLoss._fa26_orig_fwd = iou_calculation, forward
    print(f"[nwd] đã vá Ultralytics: gán nhãn và loss box = {1 - w:g}·CIoU + {w:g}·NWD (c = {c:g} px), pid {os.getpid()}",
          flush=True)
    return sp


# ------------------------------------------------------------------------------------------------ tầng thêm vào model (t5-6)
AD_TAG = ".fa26_ad."   # tên tham số của tầng thích nghi trong state_dict: model.<i>.fa26_ad.<...>


def mod_spec() -> dict | None:
    """FA26_T5_MOD = JSON {"ad": [19, 22], "r": 2, "d": [1, 3], "lr": 5}: thêm một bộ thích nghi ngữ cảnh (CtxAdapter) sau các
    tầng C3k2 có chỉ số trong "ad" (yolo26-p2: 19 = P2/4, 22 = P3/8, hai tầng đưa vào đầu dò cho người nhỏ). "r": tỉ lệ thu kênh,
    "d": độ giãn của các conv 3×3 song song, "lr": hệ số nhân tốc độ học của tầng mới. Rỗng: model không đổi (mọi run cũ).
    t5-9: {"ms": [2, 4], "p": 0.5, "a": 0.1}: MixStyle sau các tầng C3k2 trong "ms" (yolo26-p2: 2 = P2/4, 4 = P3/8 của backbone);
    "p": xác suất trộn ở mỗi lượt qua tầng, "a": tham số phân phối Beta(a, a) của hệ số trộn. Có thể có cả "ad" lẫn "ms"."""
    raw = json.loads(os.environ.get("FA26_T5_MOD") or "null")
    if not raw:
        return None
    sp = {}
    if raw.get("ad"):
        sp.update({"ad": [int(i) for i in raw["ad"]], "r": int(raw.get("r", 2)), "d": [int(x) for x in raw.get("d", (1, 3))],
                   "lr": float(raw.get("lr", 1.0))})
        assert sp["r"] >= 1 and sp["d"] and sp["lr"] > 0, sp
    if raw.get("ms"):
        sp.update({"ms": [int(i) for i in raw["ms"]], "p": float(raw.get("p", 0.5)), "a": float(raw.get("a", 0.1))})
        assert 0 < sp["p"] <= 1 and sp["a"] > 0 and not set(sp["ms"]) & set(sp.get("ad", [])), sp
    assert sp, raw
    return sp


def _build_mod():
    """Dựng lớp tầng thích nghi khi cần (không bắt mọi notebook import Ultralytics). Lớp nằm ở mức module để checkpoint
    (pickle cả model) mở lại được ở mọi notebook đã import fa26_t5."""
    import torch
    from torch import nn
    from ultralytics.nn.modules import C3k2, Conv

    class CtxAdapter(nn.Module):
        """Nhánh dư: 1×1 thu kênh -> các conv 3×3 song song với độ giãn khác nhau (ngữ cảnh 3 và 7 ô quanh mỗi vị trí) -> 1×1
        trả về số kênh cũ. Conv cuối khởi tạo bằng 0 nên lúc bắt đầu model cho đúng kết quả của model gốc (zero-init residual,
        Goyal và cộng sự 2017; bộ thích nghi dư, Rebuffi và cộng sự 2017, Houlsby và cộng sự 2019)."""

        def __init__(self, c: int, r: int = 2, d=(1, 3)):
            super().__init__()
            h = max(16, c // r)
            self.cv1 = Conv(c, h, 1)
            self.ctx = nn.ModuleList([Conv(h, h, 3, d=int(x)) for x in d])
            self.out = nn.Conv2d(h, c, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            y = self.cv1(x)
            z = self.ctx[0](y)
            for m in self.ctx[1:]:
                z = z + m(y)
            return self.out(z)

    class AdC3k2(C3k2):
        """C3k2 của Ultralytics cộng thêm CtxAdapter trên đầu ra. Kế thừa C3k2 nên tên tham số cũ giữ nguyên (trọng số model L
        nạp vào đúng chỗ), tham số mới nằm dưới fa26_ad."""

        def forward(self, x):
            y = super().forward(x)
            return y + self.fa26_ad(y)

    class MsC3k2(C3k2):
        """t5-9: C3k2 của Ultralytics, đầu ra qua MixStyle khi train (Zhou và cộng sự, "Domain Generalization with MixStyle", ICLR
        2021): với xác suất p, chuẩn hoá từng kênh của mỗi ảnh theo trung bình và độ lệch chuẩn không gian của chính nó, rồi gán
        lại thống kê trộn với một ảnh khác trong lô (hệ số ~ Beta(a, a)). Thống kê kênh ở tầng nông mang "phong cách" (màu áo,
        ánh sáng, nền của từng chuỗi quay) chứ không mang hình dạng người, nên model khó dựa vào phong cách của 70 người NOMAD
        đã thấy. Không đổi vị trí không gian (không xoá người nhỏ), không có tham số; khi chấm (eval) tầng y hệt C3k2 gốc."""

        def forward(self, x):
            y = super().forward(x)
            if not self.training or y.shape[0] < 2 or float(torch.rand(())) >= self.fa26_ms[0]:
                return y
            B = y.shape[0]
            yf = y.float()
            mu = yf.mean(dim=(2, 3), keepdim=True)
            sig = (yf.var(dim=(2, 3), keepdim=True) + 1e-6).sqrt()
            mu, sig = mu.detach(), sig.detach()
            lmda = torch.distributions.Beta(self.fa26_ms[1], self.fa26_ms[1]).sample((B, 1, 1, 1)).to(y.device)
            perm = torch.randperm(B, device=y.device)
            out = (yf - mu) / sig * (sig * lmda + sig[perm] * (1 - lmda)) + (mu * lmda + mu[perm] * (1 - lmda))
            self.fa26_ms_hits = getattr(self, "fa26_ms_hits", 0) + 1
            return out.to(y.dtype)

    for c in (CtxAdapter, AdC3k2, MsC3k2):
        c.__module__, c.__qualname__ = __name__, c.__name__
    globals().update(CtxAdapter=CtxAdapter, AdC3k2=AdC3k2, MsC3k2=MsC3k2)


def apply_mod(model, sp: dict | None = None) -> dict | None:
    """Gắn tầng thích nghi vào model (DetectionModel) theo mod_spec(). Gọi TRƯỚC khi nạp trọng số: nạp model L thì tầng mới
    giữ khởi tạo (đầu ra 0), nạp checkpoint của chính run (train tiếp) thì tầng mới nhận lại trọng số đã học."""
    sp = mod_spec() if sp is None else sp
    if not sp:
        return None
    from ultralytics.nn.modules import C3k2

    if "AdC3k2" not in globals():
        _build_mod()
    Ad, Ctx, Ms = globals()["AdC3k2"], globals()["CtxAdapter"], globals()["MsC3k2"]
    n = 0
    for i in sp.get("ms", []):
        m = model.model[i]
        if type(m) is not Ms:
            if type(m) is not C3k2:
                raise RuntimeError(f"FA26_T5_MOD: tầng {i} là {type(m).__name__}, không phải C3k2 (MixStyle chỉ dùng cho yolo26-p2)")
            m.__class__ = Ms
        m.fa26_ms = (sp["p"], sp["a"])
        m.fa26_ms_hits = 0
    for i in sp.get("ad", []):
        m = model.model[i]
        if isinstance(m, Ad):
            continue
        if type(m) is not C3k2:
            raise RuntimeError(f"FA26_T5_MOD: tầng {i} là {type(m).__name__}, không phải C3k2 (chỉ dùng cho yolo26-p2)")
        c = m.cv2.conv.out_channels
        m.__class__ = Ad
        m.fa26_ad = Ctx(c, sp["r"], sp["d"]).to(next(m.parameters()).device)
        n += sum(p.numel() for p in m.fa26_ad.parameters())
    model.fa26_mod = dict(sp)
    return {**sp, "params_added": n}


def mod_param_groups(optimizer, model, mult: float) -> int:
    """Tách tham số của tầng thích nghi thành nhóm riêng với tốc độ học × mult (tầng mới khởi tạo ngẫu nhiên, phần còn lại đã
    train: cách làm quen thuộc khi tinh chỉnh). Gọi ngay sau build_optimizer, trước khi tạo bộ điều lr."""
    ids = {id(p) for k, p in model.named_parameters() if AD_TAG in "." + k}
    new = []
    for g in optimizer.param_groups:
        mine = [p for p in g["params"] if id(p) in ids]
        if mine:
            g["params"] = [p for p in g["params"] if id(p) not in ids]
            ng = {k: v for k, v in g.items() if k != "params"}
            ng.update(params=mine, lr=g["lr"] * mult, param_group=str(g.get("param_group", "")) + "_ad")
            new.append(ng)
    for ng in new:
        optimizer.add_param_group(ng)
    return sum(len(g["params"]) for g in new)


# ------------------------------------------------------------------------------------------------ thưa khung (t5-7)
THIN_RE = re.compile(r"^nomad__(Actor\d+)__(Actor\d+_a\d+)__.*_f(\d+)\.[A-Za-z]+$")   # khung NOMAD thật (train, và val ở bản v)


def thin_spec() -> int:
    """FA26_T5_THIN = k (2 đến 8): mỗi epoch chỉ dùng 1/k khung NOMAD thật của mỗi chuỗi (actor × độ cao). Không đặt: 0 (mọi khung)."""
    k = int(os.environ.get("FA26_T5_THIN") or 0)
    assert k == 0 or 2 <= k <= 8, f"FA26_T5_THIN = {k}: chỉ nhận 2 đến 8"
    return k


def thin_sets(names, k: int, seed: int):
    """Chia các khung NOMAD thật (tên phẳng khớp THIN_RE) thành k nhóm: trong mỗi chuỗi, xếp khung theo số khung, khung thứ r vào nhóm
    (r + o) mod k với o = (crc32(tên chuỗi) + seed) mod k. Epoch e dùng nhóm e mod k, nên mỗi epoch thấy đều một nửa (k = 2) khung
    của mọi chuỗi, các khung liền nhau (gần trùng) rơi vào epoch khác nhau, và sau k epoch mọi khung đã được dùng đúng một lần.
    Trả về (vị trí mọi khung khớp, [k mảng vị trí]); vị trí là chỉ số trong names. Chỉ phụ thuộc tên, k và seed: notebook và
    từng tiến trình train tính ra y hệt nhau."""
    by = defaultdict(list)
    for j, n in enumerate(names):
        m = THIN_RE.match(n)
        if m:
            by[m.group(2)].append((int(m.group(3)), n, j))
    sets = [[] for _ in range(k)]
    for sq, v in sorted(by.items()):
        o = (zlib.crc32(sq.encode()) + int(seed)) % k
        for r, (_, _, j) in enumerate(sorted(v)):
            sets[(r + o) % k].append(j)
    match = sorted(j for v in by.values() for _, _, j in v)
    return match, [np.asarray(sorted(x), dtype=np.int64) for x in sets]


def thin_views(names, k: int, seed: int) -> tuple[int, int]:
    """(số khung khớp, số lượt nhiều nhất một epoch dùng) cho notebook tính trước số lượt mỗi epoch."""
    match, sets = thin_sets(names, k, seed)
    return len(match), max(len(x) for x in sets)


# ------------------------------------------------------------------------------------------------ kho ảnh dán (t5-5)
def dan_pool_spec() -> dict:
    """FA26_DAN_POOL = JSON {tiền tố tên phẳng: k}: mỗi epoch chỉ lấy k ảnh (khác nhau mỗi epoch, xoay vòng hết kho) trong các
    ảnh train có tên bắt đầu bằng tiền tố đó, ví dụ {"nomad__DAN_dan5__r0__": 5845}. Không đặt: {} (mọi ảnh mỗi epoch)."""
    sp = json.loads(os.environ.get("FA26_DAN_POOL") or "null") or {}
    assert isinstance(sp, dict) and all(isinstance(k, str) and k and int(v) > 0 for k, v in sp.items()), sp
    return {k: int(v) for k, v in sorted(sp.items())}


class RotTake:
    """Như SourceSubsetSampler._take_sub của fa26_common: lấy k chỉ số mỗi epoch trên chuỗi hoán vị nối tiếp của kho, nên sau
    khoảng len/k epoch mọi ảnh trong kho đều đã được dùng, không ảnh nào lặp trước khi hết kho (ở chỗ nối hai hoán vị, ảnh đã có
    trong epoch đang lấy được dời sang epoch sau). Kết quả chỉ phụ thuộc seed, tag và số epoch: như nhau ở mọi GPU và khi train
    tiếp ở phiên sau."""

    def __init__(self, idx, k: int, seed: int, tag: int):
        self.idx, self.k, self.seed, self.tag = np.asarray(idx, dtype=np.int64), int(k), int(seed), int(tag)
        assert 0 < self.k <= len(self.idx), (self.k, len(self.idx))
        self._hist, self._j, self._pos, self._pend, self._pj = [], 0, 0, [], (None, None)

    def _perm(self, j: int) -> np.ndarray:
        if self._pj[0] != j:
            self._pj = (j, np.random.default_rng([self.seed, self.tag, j]).permutation(len(self.idx)))
        return self._pj[1]

    def take(self, e: int) -> np.ndarray:
        while len(self._hist) <= e:   # dựng lần lượt từ epoch 0: epoch e luôn ra cùng kết quả
            out, seen = list(self._pend), set(self._pend)
            self._pend = []
            while len(out) < self.k:
                if self._pos >= len(self.idx):
                    self._j, self._pos = self._j + 1, 0
                x = int(self._perm(self._j)[self._pos])
                self._pos += 1
                if x in seen:
                    self._pend.append(x)
                else:
                    out.append(x)
                    seen.add(x)
            self._hist.append(np.asarray(out, dtype=np.int64))
        return self.idx[self._hist[e]]


# ------------------------------------------------------------------------------------------------ trainer và bộ lấy mẫu
def _build():
    import torch
    nwd_patch()
    from ultralytics.data.build import InfiniteDataLoader, seed_worker
    from ultralytics.utils.torch_utils import torch_distributed_zero_first

    Base = C.SourceSubsetSampler   # fa26_common dựng lớp khi được gọi lần đầu
    Trainer = C.FA26DetectionTrainer

    class T5SwapSampler(Base):
        """SourceSubsetSampler (mọi ảnh NOMAD + frac ảnh FP mỗi epoch) trên các ảnh THẬT; bản tổng hợp (tên khớp OCC_RE) không
        được lấy trực tiếp mà thay vào lượt của ảnh gốc với xác suất q. Ảnh TN nằm trong phần "mọi ảnh" (tên nomad__TN__...)."""

        def __init__(self, dataset, frac: float, rank: int = -1, world: int = 1, seed: int = 0, q: float = 0.5):
            super().__init__(dataset, frac, rank=rank, world=world, seed=seed, src="fp", repeat=0)
            names = [Path(f).name for f in dataset.im_files]
            pos = {n: i for i, n in enumerate(names)}
            swap, modes, orphan = defaultdict(list), set(), []
            for i, n in enumerate(names):
                m = OCC_RE.match(n)
                if m:
                    o = pos.get(f"{m.group(1)}__{m.group(4)}")
                    if o is None:
                        orphan.append(n)
                        continue
                    swap[o].append((m.group(2), int(m.group(3)), i))
                    modes.add(m.group(2))
            if orphan:
                raise ValueError(f"{len(orphan)} bản tổng hợp không có ảnh gốc trong tập train, ví dụ {orphan[:2]}")
            if len(modes) > 1:
                raise ValueError(f"một run chỉ dùng một chế độ bản tổng hợp, đang có {sorted(modes)}")
            cidx = {i for v in swap.values() for _, _, i in v}
            self.sub = np.array([i for i in self.sub if int(i) not in cidx], dtype=np.int64)
            self.rest = np.array([i for i in self.rest if int(i) not in cidx], dtype=np.int64)
            self.k = min(len(self.sub), max(1, int(round(frac * len(self.sub))))) if len(self.sub) else 0
            self.n = math.ceil((len(self.rest) + self.k + len(self.extra)) / self.world)
            self.swap = {int(o): [i for _, _, i in sorted(v)] for o, v in swap.items()}
            self.q, self.mode = float(q), (modes.pop() if modes else None)
            self.n_copies = len(cidx)
            exp = json.loads(os.environ.get("FA26_T5_EXPECT") or "null")
            if exp is not None and (exp.get("copies") != self.n_copies or exp.get("with_copies") != len(self.swap)
                                    or exp.get("real") != len(self.sub) + len(self.rest)):
                raise ValueError(f"bộ lấy mẫu T5 thấy {self.n_copies} bản tổng hợp cho {len(self.swap)} ảnh, "
                                 f"{len(self.sub) + len(self.rest)} ảnh thật; notebook chờ {exp}")
            self.pools = []   # t5-5: kho ảnh dán, mỗi epoch rút k ảnh (FA26_DAN_POOL)
            for j, (pre, k) in enumerate(dan_pool_spec().items()):
                m = np.array([Path(dataset.im_files[int(i)]).name.startswith(pre) for i in self.rest], dtype=bool)
                if not m.any():
                    raise ValueError(f"FA26_DAN_POOL: không ảnh train nào có tiền tố {pre}")
                if k > int(m.sum()):
                    raise ValueError(f"FA26_DAN_POOL: cần {k} ảnh mỗi epoch nhưng kho {pre} chỉ có {int(m.sum())} ảnh")
                self.pools.append((pre, RotTake(self.rest[m], k, self.seed, 101 + j)))
                self.rest = self.rest[~m]
            self.n_views = len(self.rest) + self.k + len(self.extra) + sum(p.k for _, p in self.pools)
            self.n_views_full, self.thin, self.thin_sets, self.thin_real = self.n_views, thin_spec(), [], 0   # t5-7
            if exp is not None and int(exp.get("thin") or 0) != self.thin:
                raise ValueError(f"FA26_T5_THIN = {self.thin} trong tiến trình train, notebook chờ {exp.get('thin')}: gửi Claude log")
            if self.thin:
                match, sets = thin_sets([Path(dataset.im_files[int(i)]).name for i in self.rest], self.thin, self.seed)
                if not match:
                    raise ValueError("FA26_T5_THIN: không khung NOMAD thật nào khớp THIN_RE")
                keep = np.ones(len(self.rest), dtype=bool)
                keep[match] = False
                self.thin_sets, self.thin_real = [self.rest[x] for x in sets], len(match)
                self.rest = self.rest[keep]
                self.n_views = self.n_views_full - len(match) + max(len(x) for x in sets)
                if self.rank in (-1, 0):
                    print(f"[t5] thưa khung: {len(match)} khung NOMAD thật, mỗi epoch dùng 1/{self.thin} "
                          f"({[len(x) for x in sets]} theo epoch chẵn/lẻ)", flush=True)
            self.n = math.ceil(self.n_views / self.world)
            if exp is not None and exp.get("views") is not None and int(exp["views"]) != self.n_views:   # t5-6
                raise ValueError(f"bộ lấy mẫu T5 có {self.n_views} lượt mỗi epoch, notebook chờ {exp['views']} "
                                 f"(kho ảnh dán FA26_DAN_POOL = {dan_pool_spec() or 'không đặt'}): gửi Claude log")
            self.fa26_t5 = True

        def __iter__(self):
            e = self.epoch
            self.epoch += 1
            idx = np.concatenate([self.rest, self._take_sub(e) if self.k else np.zeros(0, dtype=np.int64), self.extra]
                                 + [p.take(e) for _, p in self.pools] + ([self.thin_sets[e % self.thin]] if self.thin else []))
            np.random.default_rng([self.seed, 13, e]).shuffle(idx)
            r = np.random.default_rng([self.seed, 17, e])   # cùng số rút ở mọi run: R+E và R+P thay đúng cùng các lượt
            u, c = r.random(len(idx)), r.integers(0, 1 << 30, len(idx))
            ns = 0
            if self.swap:
                for p in range(len(idx)):
                    cs = self.swap.get(int(idx[p]))
                    if cs and u[p] < self.q:
                        idx[p] = cs[int(c[p]) % len(cs)]
                        ns += 1
            self.last_swaps = ns
            if self.rank == 0 and (e < 2 or e % 10 == 0):
                print(f"[t5] epoch {e + 1}: {len(idx)} lượt, {ns} lượt thay bằng bản tổng hợp {self.mode or ''}", flush=True)
            total = self.n * self.world
            idx = np.concatenate([idx, idx[:total - len(idx)]])
            return iter(idx[self.rank:total:self.world].tolist())

    def t5_loader(dataset, batch: int, workers: int, rank: int, world: int, frac: float, seed: int, q: float):
        """Như _subset_loader của fa26_common, thay bộ lấy mẫu bằng T5SwapSampler."""
        sampler = T5SwapSampler(dataset, frac, rank=rank, world=world, seed=seed, q=q)
        nd = torch.cuda.device_count()
        nw = min(os.cpu_count() // max(nd, 1), workers)
        g = torch.Generator()
        g.manual_seed((6148914691236517205 + max(rank, 0) + seed) % (1 << 64))
        if rank in (-1, 0):
            tn = sum(1 for i in sampler.rest if "__TN__" in Path(dataset.im_files[int(i)]).name)
            _th = max([len(x) for x in sampler.thin_sets] or [0])
            print(f"[t5] mỗi epoch: {len(sampler.rest) - tn} ảnh NOMAD" + (f" khác + {_th}/{sampler.thin_real} khung NOMAD thật (thưa khung)"
                  if sampler.thin else "") + f" + {tn} lượt ảnh TN + {sampler.k}/{len(sampler.sub)} ảnh FP "
                  f"(FA26_FP_FRAC {frac}) = {len(sampler.rest) + _th + sampler.k} lượt; {sampler.n_copies} bản tổng hợp "
                  f"{sampler.mode or '(không có)'} cho {len(sampler.swap)} ảnh, thay với xác suất {q}")
            for pre, p in sampler.pools:
                print(f"[t5] kho ảnh dán {pre}: mỗi epoch rút {p.k}/{len(p.idx)} ảnh (FA26_DAN_POOL), "
                      f"tổng mỗi epoch {sampler.n_views} lượt")
        return InfiniteDataLoader(dataset=dataset, batch_size=batch, shuffle=False, num_workers=nw, sampler=sampler,
                                  prefetch_factor=4 if nw > 0 else None, pin_memory=nd > 0,
                                  collate_fn=getattr(dataset, "collate_fn", None), worker_init_fn=seed_worker, generator=g,
                                  drop_last=False)

    class T5DetectionTrainer(Trainer):
        """FA26DetectionTrainer, train bằng T5SwapSampler khi FA26_T5=1 (mọi run của notebook 11)."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            from ultralytics.utils import RANK

            # t5-6: công tắc (biến môi trường) và thứ thật sự đang chạy trong TIẾN TRÌNH NÀY phải khớp nhau; in ở mọi tiến trình
            sp, act = nwd_spec(), nwd_active()
            if sp != act:
                raise RuntimeError(f"NWD: công tắc FA26_T5_NWD = {sp} nhưng tiến trình này (rank {RANK}, pid {os.getpid()}) "
                                   f"đang chạy {act}: gửi Claude log")
            if sp:
                print(f"[nwd] rank {RANK}, pid {os.getpid()}: NWD đang bật trong tiến trình train ({sp[0]:g}:{sp[1]:g})", flush=True)
            _wb_epoch_axis(self)
            if _t5_mark not in self.callbacks["on_train_start"]:
                self.add_callback("on_train_start", _t5_mark)
            if mod_spec() and mod_spec().get("ms") and _t5_ms_count not in self.callbacks["on_train_epoch_end"]:
                self.add_callback("on_train_epoch_end", _t5_ms_count)

        def get_model(self, cfg=None, weights=None, verbose=True):
            sp = mod_spec()
            if not sp:
                return super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            from ultralytics.utils import RANK

            if not sp.get("ad"):   # t5-9: chỉ MixStyle (không tham số): nạp trọng số y như run thường (khớp theo tên và cỡ, như từ COCO), rồi đổi lớp
                model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
                apply_mod(model, sp)
                if RANK in (-1, 0):
                    print(f"[mod] MixStyle sau các tầng {sp['ms']} (p {sp['p']:g}, Beta({sp['a']:g}, {sp['a']:g})), chỉ khi train, "
                          "không thêm tham số", flush=True)
                return model

            if weights is not None and not any(AD_TAG in "." + k for k in
                                               (weights["model"] if isinstance(weights, dict) else weights).state_dict()):
                # t5-9: trọng số chưa có tầng thích nghi (khởi đầu từ COCO): nạp y như run thường (khớp theo tên và cỡ; đầu dò 80 lớp
                # của COCO không nạp, như mọi run train từ đầu), rồi gắn tầng thích nghi (đầu ra 0) và MixStyle
                model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
                info = apply_mod(model, sp)
                if RANK in (-1, 0):
                    if sp.get("ms"):
                        print(f"[mod] MixStyle sau các tầng {sp['ms']} (p {sp['p']:g}, Beta({sp['a']:g}, {sp['a']:g})), chỉ khi train, "
                              "không thêm tham số", flush=True)
                    print(f"[mod] tầng thích nghi sau các tầng {sp['ad']} (+{info['params_added']} tham số, lr × {sp['lr']:g}): "
                          "khởi tạo mới (đầu ra 0), phần còn lại nạp như run thường", flush=True)
                return model
            model = super().get_model(cfg=cfg, weights=None, verbose=False)
            info = apply_mod(model, sp)
            if weights is not None:
                src = (weights["model"] if isinstance(weights, dict) else weights).float().state_dict()
                dst = model.state_dict()
                miss = [k for k in dst if k not in src or src[k].shape != dst[k].shape]
                bad = [k for k in miss if AD_TAG not in "." + k]
                if bad:
                    raise RuntimeError(f"FA26_T5_MOD: {len(bad)} tham số của model gốc không nạp được, ví dụ {bad[:3]}")
                model.load(weights)
                new = sum(1 for k in miss if AD_TAG in "." + k)
                if RANK in (-1, 0) and sp.get("ms"):
                    print(f"[mod] MixStyle sau các tầng {sp['ms']} (p {sp['p']:g}, Beta({sp['a']:g}, {sp['a']:g})), chỉ khi train, "
                          "không thêm tham số", flush=True)
                if RANK in (-1, 0):
                    print(f"[mod] tầng thích nghi sau các tầng {sp['ad']} (+{info['params_added']} tham số, lr × {sp['lr']:g}): "
                          + (f"{new} tham số mới giữ khởi tạo (đầu ra 0), phần còn lại nạp từ model gốc" if new else
                             "nạp lại cả tầng thích nghi từ checkpoint"), flush=True)
            return model

        def build_optimizer(self, model, *a, **k):
            opt = super().build_optimizer(model, *a, **k)
            sp = mod_spec()
            if sp and sp.get("ad"):
                n = mod_param_groups(opt, model, sp["lr"])
                if n == 0:
                    raise RuntimeError("FA26_T5_MOD được đặt nhưng model không có tầng thích nghi nào: gửi Claude log")
            return opt

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "train" and os.environ.get("FA26_T5") == "1":
                assert C._env_int("FA26_HN_REPEAT", 0) == 0, "notebook 11 không dùng mẫu âm khó lặp"
                with torch_distributed_zero_first(rank):
                    dataset = self.build_dataset(dataset_path, mode, batch_size)
                return t5_loader(dataset, batch_size, self.args.workers, rank, self.world_size,
                                 C._env_float("FA26_FP_FRAC", 1.0), int(self.args.seed or 0), C._env_float("FA26_T5_Q", 0.5))
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def validate(self):
            """04/11: FA26_TRAIN_EVAL = thư mục ảnh train (500 ảnh NOMAD gốc, như val 500 ảnh) thì mỗi lần val chấm thêm tập này
            bằng cùng validator, cùng cỡ ảnh; số ghi thêm với tiền tố train_sub/ (results.csv, wandb) để xem gap train/val
            theo epoch. t5-8 (18/11): FA26_VAL1050_EVAL = 500 ảnh val NOMAD ở 10–50 m (thước chính), tiền tố val1050/. Số nằm trong
            trainer.metrics nên callback wandb của Ultralytics ghi chúng cùng bước epoch với val thường. Mọi tiến trình DDP cùng gọi."""
            metrics, fitness = super().validate()
            if os.environ.get("FA26_PROBE") == "1":
                return metrics, fitness
            from ultralytics.utils import LOCAL_RANK, LOGGER, RANK

            extra = [(k, os.environ.get(e)) for k, e in (("train_sub", "FA26_TRAIN_EVAL"), ("val1050", "FA26_VAL1050_EVAL"))]
            if not hasattr(self, "_fa26_dl"):
                self._fa26_dl = {}
            for pre, d in extra:
                if not d:
                    continue
                if pre not in self._fa26_dl:
                    bs = max(self.batch_size // max(self.world_size, 1), 1) * 2   # như test_loader của Ultralytics
                    self._fa26_dl[pre] = self.get_dataloader(d, batch_size=bs, rank=LOCAL_RANK, mode="val")
                v = self.validator
                old_dl, old_plots = v.dataloader, v.args.plots
                v.dataloader, v.args.plots = self._fa26_dl[pre], False
                if RANK in (-1, 0):
                    LOGGER.info(f"{pre} ({'500 ảnh NOMAD train' if pre == 'train_sub' else '500 ảnh val NOMAD 10–50 m'}, cùng cỡ val):")
                try:
                    m2 = v(self)
                finally:
                    v.dataloader, v.args.plots = old_dl, old_plots
                if m2 is not None and metrics is not None:
                    m2.pop("fitness", None)
                    metrics = {**metrics, **{pre + "/" + k.split("/", 1)[-1]: x for k, x in m2.items()}}
            if metrics is not None and RANK in (-1, 0):
                g = lambda k: metrics.get(k)
                a_v, a_t, a_1 = g("metrics/mAP50(B)"), g("train_sub/mAP50(B)"), g("val1050/mAP50(B)")
                if a_v is not None and a_t is not None:
                    metrics["gap/AP50_train_minus_val"] = float(a_t) - float(a_v)
                parts = [f"val 10–50 m {100 * float(a_1):.1f}" if a_1 is not None else None,
                         f"val mọi độ cao {100 * float(a_v):.1f}" if a_v is not None else None,
                         f"train {100 * float(a_t):.1f}" if a_t is not None else None,
                         f"gap train − val {100 * (float(a_t) - float(a_v)):.1f}" if a_v is not None and a_t is not None else None]
                print(f"[val] epoch {self.epoch + 1}: AP50 " + " | ".join(x for x in parts if x), flush=True)
            return metrics, fitness

    def _t5_mark(trainer):
        """on_train_start, ở MỌI tiến trình train: ghi fa26_t5_rank<r>.json (thứ đang thật sự chạy) vào thư mục run; notebook
        đọc lại sau khi train và dừng nếu một GPU thiếu NWD, thiếu kho ảnh dán hay thiếu tầng thích nghi."""
        from ultralytics.utils import RANK
        from ultralytics.utils.torch_utils import unwrap_model

        smp = getattr(getattr(trainer, "train_loader", None), "sampler", None)
        mdl = unwrap_model(trainer.model)
        rec = {"t5": VERSION, "rank": int(RANK), "world": int(getattr(trainer, "world_size", 1) or 1), "pid": os.getpid(),
               "nwd": nwd_active(), "nwd_env": nwd_spec(), "dan_pool": {pre: [p.k, len(p.idx)] for pre, p in getattr(smp, "pools", [])},
               "views": getattr(smp, "n_views", None), "views_full": getattr(smp, "n_views_full", None),
               "thin": [getattr(smp, "thin", 0), getattr(smp, "thin_real", 0), [len(x) for x in getattr(smp, "thin_sets", [])]],
               "mod": getattr(mdl, "fa26_mod", None),
               "ms_layers": [i for i, m_ in enumerate(getattr(mdl, "model", [])) if type(m_).__name__ == "MsC3k2"],
               "ms_hits": None,
               "mod_params": sum(p.numel() for k_, p in mdl.named_parameters() if AD_TAG in "." + k_),
               "mod_trainable": sum(p.numel() for k_, p in mdl.named_parameters() if AD_TAG in "." + k_ and p.requires_grad),
               "frozen_params": sum(p.numel() for p in mdl.parameters() if not p.requires_grad),
               "lr_groups": [[str(g.get("param_group")), len(g["params"]), float(g.get("initial_lr", g["lr"]))]
                             for g in trainer.optimizer.param_groups],
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        p = Path(trainer.save_dir) / f"fa26_t5_rank{max(int(RANK), 0)}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, ensure_ascii=False))
        print(f"[t5] rank {RANK}: nwd {rec['nwd']}, kho ảnh dán {rec['dan_pool'] or 'không'}, {rec['views']} lượt mỗi epoch, "
              f"tầng thích nghi {rec['mod_params']} tham số, {rec['frozen_params']} tham số đóng băng, thưa khung {rec['thin']}"
              + (f", MixStyle ở tầng {rec['ms_layers']}" if rec["ms_layers"] else ""), flush=True)

    def _t5_ms_count(trainer):
        """t5-9, on_train_epoch_end ở MỌI tiến trình train: ghi vào fa26_t5_rank<r>.json số lần MixStyle thật sự trộn trong
        tiến trình này (cộng dồn từ đầu phiên), để notebook chứng minh MixStyle đã chạy ở từng GPU."""
        from ultralytics.utils import RANK
        from ultralytics.utils.torch_utils import unwrap_model

        mdl = unwrap_model(trainer.model)
        hits = {str(i): int(getattr(m_, "fa26_ms_hits", 0)) for i, m_ in enumerate(mdl.model) if type(m_).__name__ == "MsC3k2"}
        p = Path(trainer.save_dir) / f"fa26_t5_rank{max(int(RANK), 0)}.json"
        try:
            rec = json.loads(p.read_text())
        except Exception:   # noqa: BLE001
            return
        first = rec.get("ms_hits") is None
        rec["ms_hits"], rec["ms_epoch"] = hits, int(trainer.epoch) + 1
        p.write_text(json.dumps(rec, ensure_ascii=False))
        if first:
            print(f"[mod] rank {RANK}: MixStyle đã trộn {hits} lần trong epoch đầu của phiên này", flush=True)

    _t5_mark.__module__, _t5_mark.__qualname__ = __name__, "_t5_mark"
    _t5_ms_count.__module__, _t5_ms_count.__qualname__ = __name__, "_t5_ms_count"
    globals().update(_t5_mark=_t5_mark, _t5_ms_count=_t5_ms_count)
    for c in (T5SwapSampler, T5DetectionTrainer):   # cloudpickle (DDP) đóng gói lớp theo tên module
        c.__module__, c.__qualname__ = __name__, c.__name__
    globals().update(T5SwapSampler=T5SwapSampler, T5DetectionTrainer=T5DetectionTrainer, t5_loader=t5_loader)


def __getattr__(name: str):
    if name in ("T5SwapSampler", "T5DetectionTrainer", "t5_loader", "_t5_mark", "_t5_ms_count"):
        _build()
        return globals()[name]
    if name in ("CtxAdapter", "AdC3k2", "MsC3k2"):
        _build_mod()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def t5_env(*, q: float, expect: dict | None) -> dict:
    """Biến môi trường cho T5DetectionTrainer (tiến trình DDP thừa hưởng)."""
    env = {"FA26_T5": "1", "FA26_T5_Q": str(float(q)), "FA26_T5_EXPECT": json.dumps(expect) if expect else ""}
    os.environ.update(env)
    return env



def _wb_epoch_axis(trainer) -> bool:
    """t5-10 (20/11): thay 4 callback wandb của Ultralytics (chỉ có ở rank 0) bằng bản ghi KHÔNG ép bước (step) mà kèm khoá
    "epoch", và đặt define_metric("*", step_metric="epoch") để biểu đồ wandb vẽ theo epoch.
    Lỗi cũ (Lfin4thad, Lfin4thadms 19/11): cuối mỗi phiên, on_train_end gọi _log_plots(step=wb.run.step) làm bước wandb tăng
    thêm 1; phiên sau chạy tiếp run wandb cũ và ghi epoch đầu với step = epoch + 1 nhỏ hơn bước hiện tại, nên wandb bỏ cả dòng
    (val, val1050, train_sub). Ghi không ép bước thì wandb luôn nhận; số epoch nằm trong khoá "epoch"."""
    try:
        from ultralytics.utils.callbacks import wb as W
        from ultralytics.utils.torch_utils import model_info_for_loggers
    except Exception:   # noqa: BLE001
        return False
    wbm = getattr(W, "wb", None)
    if not wbm or not any(f is W.on_fit_epoch_end for f in trainer.callbacks.get("on_fit_epoch_end", [])):
        return False

    def _plots(tr, plots):
        for name, params in plots.copy().items():
            ts = params["timestamp"]
            if W._processed_plots.get(name) != ts:
                wbm.run.log({name.stem: wbm.Image(str(name)), "epoch": int(tr.epoch) + 1})
                W._processed_plots[name] = ts

    def fa26_wb_pretrain_end(tr):
        W.on_pretrain_routine_end(tr)
        if wbm.run:
            wbm.run.define_metric("epoch")
            wbm.run.define_metric("*", step_metric="epoch")

    def fa26_wb_train_epoch_end(tr):
        tr.fa26_wb_buf = {**tr.label_loss_items(tr.tloss, prefix="train"), **tr.lr}

    def fa26_wb_fit_epoch_end(tr):
        d = dict(getattr(tr, "fa26_wb_buf", None) or {})
        tr.fa26_wb_buf = {}
        if tr.epoch == 0:
            d.update(model_info_for_loggers(tr))
        d.update(tr.metrics)
        d["epoch"] = int(tr.epoch) + 1
        wbm.run.log(d, commit=True)
        _plots(tr, tr.plots)
        _plots(tr, tr.validator.plots)

    def fa26_wb_train_end(tr):
        old = W._log_plots
        W._log_plots = lambda plots, step=None: _plots(tr, plots)
        try:
            W.on_train_end(tr)
        finally:
            W._log_plots = old

    rep = {"on_pretrain_routine_end": (W.on_pretrain_routine_end, fa26_wb_pretrain_end),
           "on_train_epoch_end": (W.on_train_epoch_end, fa26_wb_train_epoch_end),
           "on_fit_epoch_end": (W.on_fit_epoch_end, fa26_wb_fit_epoch_end),
           "on_train_end": (W.on_train_end, fa26_wb_train_end)}
    for ev, (old, new) in rep.items():
        trainer.callbacks[ev] = [new if f is old else f for f in trainer.callbacks.get(ev, [])]
    print("[t5] wandb: ghi theo trục epoch (không ép bước), không mất epoch khi chạy tiếp phiên", flush=True)
    return True

def wandb_history_check(save_dir, keys=("metrics/mAP50(B)", "val1050/mAP50(B)", "train_sub/mAP50(B)"), epochs: int = 0) -> dict:
    """t5-8 (18/11, Kiet: log val phải lên wandb): đọc lại lịch sử của run train trên wandb (id lấy từ thư mục wandb/ của run) và
    đếm số epoch có từng khoá. Trả về {khoá: số epoch}; lỗi mạng hay không tìm thấy run thì trả về {"error": ...} (notebook chỉ cảnh báo)."""
    try:
        import wandb

        runs = sorted(Path(save_dir).glob("wandb/run-*"))
        if not runs:
            return {"error": f"không có thư mục wandb/run-* trong {save_dir}"}
        rid = runs[-1].name.split("-", 2)[-1]
        api = wandb.Api(timeout=60)
        ent = os.environ.get("WANDB_ENTITY") or api.default_entity
        prj = os.environ.get("WANDB_PROJECT") or getattr(C, "WANDB_PROJECT", None)
        r = api.run(f"{ent}/{prj}/{rid}")
        out = {"run": f"{ent}/{prj}/{rid}"}
        for k in keys:   # t5-10: đếm số epoch khác nhau (khoá "epoch"); run cũ không có khoá này thì đếm theo _step
            ep = {int(row["epoch"]) for row in r.scan_history(keys=[k, "epoch"]) if row.get(k) is not None and row.get("epoch") is not None}
            out[k] = len(ep) if ep else len({int(row.get("_step", -1)) for row in r.scan_history(keys=[k]) if row.get(k) is not None})
        out["ok"] = all(out[k] >= epochs for k in keys) if epochs else None
        return out
    except Exception as ex:   # noqa: BLE001
        return {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}


def check_marks(save_dir, *, world: int = 0, nwd=None, dan_pool: dict | None = None, views: int | None = None,
                mod: dict | None = None, freeze: int | None = None, thin: int | None = None) -> list[dict]:
    """t5-6: đọc fa26_t5_rank*.json do từng tiến trình train ghi lúc bắt đầu (lần train gần nhất của run này) và so với công
    thức của notebook. Lệch ở bất kỳ GPU nào thì dừng: kết quả của run đó không phải công thức ghi trên tên run."""
    recs = [json.loads(f.read_text()) for f in sorted(Path(save_dir).glob("fa26_t5_rank*.json"))]
    want = int(world) or max([int(r.get("world") or 1) for r in recs] or [1])   # world = 0: phiên chỉ chấm, lấy số tiến trình đã ghi
    errs = []
    if sorted(max(r["rank"], 0) for r in recs) != list(range(want)):
        errs.append(f"có file của rank {sorted(r['rank'] for r in recs)}, cần đủ {want} tiến trình train")
    nwd = None if nwd is None else [float(x) for x in nwd]
    for r in recs:
        tag = f"rank {r['rank']}"
        if r.get("t5") != VERSION:
            errs.append(f"{tag}: fa26_t5 {r.get('t5')}, notebook dùng {VERSION}")
        if (r.get("nwd") and [float(x) for x in r["nwd"]]) != nwd:
            errs.append(f"{tag}: NWD đang chạy {r.get('nwd')}, công thức cần {nwd}")
        if {k: v[0] for k, v in (r.get("dan_pool") or {}).items()} != dict(dan_pool or {}):
            errs.append(f"{tag}: kho ảnh dán {r.get('dan_pool')}, công thức cần {dan_pool}")
        if views is not None and r.get("views") != int(views):
            errs.append(f"{tag}: {r.get('views')} lượt mỗi epoch, công thức cần {views}")
        if (r.get("mod") or None) != (mod or None) or (mod and mod.get("ad") and (r.get("mod_params", 0) <= 0 or r.get("mod_trainable") != r.get("mod_params"))):
            errs.append(f"{tag}: tầng thích nghi {r.get('mod')} ({r.get('mod_trainable')}/{r.get('mod_params')} tham số được học), "
                        f"công thức cần {mod}")
        if mod and mod.get("ms") and (sorted(r.get("ms_layers") or []) != sorted(mod["ms"]) or not r.get("ms_hits")
                                      or min(r["ms_hits"].values()) <= 0):
            errs.append(f"{tag}: MixStyle ở tầng {r.get('ms_layers')}, số lần trộn {r.get('ms_hits')}, công thức cần tầng {mod['ms']}")
        if int((r.get("thin") or [0])[0] or 0) != int(thin or 0) or (thin and not (r.get("thin") or [0, 0])[1]):
            errs.append(f"{tag}: thưa khung {r.get('thin')}, công thức cần 1/{thin or 1}")
        if (r.get("frozen_params", 0) > 0) != bool(freeze):
            errs.append(f"{tag}: {r.get('frozen_params')} tham số đóng băng, công thức freeze = {freeze}")
    if errs:
        raise RuntimeError("Tiến trình train KHÔNG chạy đúng công thức của run này:\n  " + "\n  ".join(errs)
                           + "\nKết quả của run này không dùng được. Gửi Claude log.")
    return recs


# ------------------------------------------------------------------------------------------------ kết quả gọn
_IM_KEYS = ("id", "file_name", "width", "height", "seq", "actor", "distance_m", "source", "location", "role")


def save_eval(path, *, run: str, name: str, gt: dict, dets: list[dict], meta: dict | None = None,
              min_score: float = MIN_SCORE) -> Path:
    """GT (chỉ trường cần chấm, có mức thấy) và dự đoán (điểm >= min_score, tối đa 100 mỗi ảnh) của một nơi đo, một file
    .json.gz: script phân tích chấm lại, bootstrap theo actor/video mà không cần ảnh."""
    by = defaultdict(list)
    for d in dets:
        if d["score"] >= min_score:
            by[d["image_id"]].append(d)
    D = []
    for i in sorted(by):
        for d in sorted(by[i], key=lambda x: -x["score"])[:100]:
            D.append({"image_id": i, "category_id": C.PERSON_ID, "bbox": [round(float(v), 2) for v in d["bbox"]],
                      "score": round(float(d["score"]), 5)})
    data = {"version": VERSION, "run": run, "set": name, "gt_md5": C.gt_md5(gt), "made": time.strftime("%Y-%m-%d %H:%M"),
            "min_score": min_score, "meta": meta or {},
            "gt": {"images": [{k: im[k] for k in _IM_KEYS if k in im} for im in gt["images"]],
                   "annotations": [{"id": a["id"], "image_id": a["image_id"], "category_id": a.get("category_id", C.PERSON_ID),
                                    "bbox": [round(float(v), 2) for v in a["bbox"]], "area": float(a.get("area") or
                                                                                                 a["bbox"][2] * a["bbox"][3]),
                                    "iscrowd": int(a.get("iscrowd") or 0), "vis": a.get("vis"), "vis_raw": a.get("vis_raw")}
                                   for a in gt["annotations"]], "categories": C.CATEGORIES},
            "dets": D}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    return path


def load_eval(path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def nomad_ids(gt: dict, dists) -> list:
    return [im["id"] for im in gt["images"] if im.get("distance_m") in dists]


def quick(gt: dict, dets: list[dict], nomad: bool) -> dict:
    """Vài số chính của một nơi đo (bảng đủ: script phân tích). NOMAD: H1 = AP50 người thấy 20 + 40 % ở 10–30 m."""
    out = {"AP50": C.coco_metrics(gt, dets)["AP50"]}
    for v in C.VIS_LEVELS:
        out[f"AP50_vis{v}"] = C.coco_metrics(gt, dets, ignore=lambda a, v=v: a.get("vis") != v, skip_empty=True)["AP50"]
    out["AP50_vis20_40"] = C.coco_metrics(gt, dets, ignore=lambda a: a.get("vis") not in (20, 40), skip_empty=True)["AP50"]
    if nomad:
        for ds in ((10, 30), (10,), (30,), (50,)):
            ids = nomad_ids(gt, ds)
            if ids:
                k = "_".join(map(str, ds))
                out[f"AP50_{k}m"] = C.coco_metrics(gt, dets, img_ids=ids)["AP50"]
                out[f"AP50_{k}m_vis20_40"] = C.coco_metrics(gt, dets, img_ids=ids, ignore=lambda a: a.get("vis") not in (20, 40),
                                                             skip_empty=True)["AP50"]
    return out


_occ_path()
