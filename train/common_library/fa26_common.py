"""FA26AI71 / GFA26AI34 — thư viện dùng chung cho các notebook Kaggle.

Một file duy nhất, được 8 notebook import. Gồm:
  1. Môi trường: secret Kaggle, đăng nhập wandb, kiểm tra GPU.
  2. Stage dữ liệu: ForestPersons (tải từ Hugging Face) và NOMAD (tải từ Google Drive của tác giả, hoặc thư mục gốc)
     -> ảnh thu nhỏ + nhãn COCO chuẩn hoá; ảnh gốc chỉ nằm tạm trên ổ của phiên chạy rồi bị xoá.
  3. Đọc dữ liệu đã stage và tạo dữ liệu cho 3 framework (YOLO, RF-DETR, Faster R-CNN).
  4. Dự đoán (baseline và result) cho 3 mô hình, cùng quy tắc: conf 0,001, tối đa 100 box person/ảnh.
  5. Đánh giá bằng pycocotools: tổng, theo mức che khuất, tư thế, độ cao; bootstrap theo sequence/actor.
  6. Ghi lên wandb: metric, bảng, biểu đồ, file dự đoán, checkpoint để resume giữa các phiên Kaggle.
  7. Script huấn luyện Faster R-CNN (torchrun 2 GPU T4; v3: anchor nhỏ, ô cắt, tự chọn batch theo bộ nhớ, SyncBN).
  8. (v3) Recall cho bài toán cứu hộ: recall theo FPPI, LAMR, ngưỡng vận hành chọn trên val rồi áp lên test.
  9. (v3) YOLO: train trên ô cắt ở độ phân giải gốc, chọn best.pt theo AP50, đo tốc độ/bộ nhớ, chạy thử batch DDP.
 10. (v3) Ô cắt dựng sẵn, RF-DETR DDP 2 GPU (TPU thử nghiệm), suy luận pad/tiles, chọn cách suy luận trên val,
     theo dõi GPU/CPU để biết nút thắt.

Quy ước chung cho CẢ HAI bộ (cùng tên trường, cùng ý nghĩa; xem mục 1b, IMAGE_KEYS / ANN_KEYS):
  - Ảnh thu nhỏ về cạnh dài 1920, giữ tỉ lệ; category_id của person = 1 (đúng mã person của COCO).
  - images[i]: id, file_name, width/height (sau thu nhỏ), orig_width/orig_height (file gốc), source (fp | nomad), seq
    (nhóm bootstrap: video ForestPersons / actor NOMAD), split, distance_m, actor, tn, location, weather, season
    (trường không áp dụng = null).
  - annotations[j]: bbox (toạ độ ảnh đã thu nhỏ), area, iscrowd (1 = vùng bỏ qua khi đo), vis (che khuất chung 4 mức
    20/40/70/100 của ForestPersons), vis_alt (cách gộp thứ hai, kiểm tra độ nhạy), vis_raw (giá trị gốc; NOMAD: vis và
    vis_alt luôn tính lại từ vis_raw khi đọc nhãn, xem NOMAD_VIS_MAIN), pose (standing/sitting/lying hoặc null), src_id
    (id trong nhãn gốc), fix (các quy tắc sửa đã áp dụng).
  - annotations/test_eval.json: tập test theo toạ độ ẢNH GỐC, dùng cho mọi phép đo trên test.
  - annotations/raw_*.json: nhãn chưa sửa (đã đổi sang bộ trường chung, toạ độ gốc); label_fix_log.json: từng chỗ sửa.
"""
from __future__ import annotations

import contextlib
import copy
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# ============================================================================ 1. Môi trường

# Tiến trình con (torchrun, DDP của Ultralytics, RF-DETR) in thẳng ra log thay vì gom từng khối 8 KB: log khi Save & Run All
# hiện dần theo thời gian thật.
os.environ.setdefault("PYTHONUNBUFFERED", "1")
IS_KAGGLE = Path("/kaggle/input").exists()
WORK_DIR = Path("/kaggle/working") if IS_KAGGLE else Path(os.environ.get("FA26_WORK", Path.cwd() / "work"))
SCRATCH = Path(os.environ.get("FA26_SCRATCH", "/tmp/fa26"))
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "FA26AI71-baseline-result")
PERSON_ID = 1
VIS_LEVELS = (20, 40, 70, 100)
VIS_LABELS = {20: "20 che nặng", 40: "40 che một phần", 70: "70 che ít", 100: "100 không che"}  # thang chung (định nghĩa ForestPersons)
NOMAD_DISTANCES = (10, 30, 50, 70, 90)
NOMAD_MAIN_DISTANCES = (10, 30, 50)  # vùng chính; 70 và 90 m là kiểm tra chịu tải
# Hoạt động của actor theo khung hình (annotations/activityLabels*.json của NOMAD, chép vào raw_meta/ lúc stage). Swimming,
# Drowning chỉ có ở 9 actor quay ở hồ (activityLabels_waterRoutine.json). Dùng để đo AP theo hoạt động (như AP theo tư thế
# của ForestPersons); không đổi nhãn.
NOMAD_ACTIVITIES = ("Walking", "Laying", "Hiding", "Hiding (Laying)", "Swimming", "Drowning")
# Nhóm cỡ người để đo AP theo cỡ: căn diện tích box, tính bằng px của ảnh đã stage (cạnh dài IMG_SIDE).
SIZE_BINS = (("<8", 0, 8), ("8-16", 8, 16), ("16-32", 16, 32), (">=32", 32, 1e5))
# Tăng mỗi khi cách stage thay đổi (chia phần, thu nhỏ, ánh xạ nhãn...): dataset stage bằng hai phiên bản khác nhau không được gộp.
STAGE_VERSION = 3  # 3: nhãn chung cho hai bộ + sửa nhãn lỗi + raw_*.json, cạnh dài 1920 cho cả hai bộ
IMG_SIDE = 1920  # cạnh dài ảnh đã stage VÀ cỡ đầu vào của cả 3 model, như nhau cho hai bộ (so sánh công bằng)
MAX_SKIP_FRAC = 0.05  # một video/actor có quá 5 % ảnh hỏng hoặc không tải được thì coi là lỗi hệ thống, dừng thay vì bỏ qua

for _d in (WORK_DIR, SCRATCH):
    _d.mkdir(parents=True, exist_ok=True)


def get_secret(name: str, required: bool = True) -> str | None:
    """Đọc secret: Kaggle Secrets (Add-ons > Secrets) trước, rồi biến môi trường."""
    val = os.environ.get(name)
    if not val and IS_KAGGLE:
        try:
            from kaggle_secrets import UserSecretsClient

            val = UserSecretsClient().get_secret(name)
        except Exception:
            val = None
    if required and not val:
        raise RuntimeError(f"Thiếu secret {name}. Trên Kaggle: Add-ons > Secrets > thêm {name} và bật cho notebook này.")
    return val


def wandb_login() -> None:
    import wandb

    if os.environ.get("WANDB_MODE") in ("offline", "disabled"):
        print("wandb chạy offline/disabled — không đăng nhập.")
        return
    key = get_secret("WANDB_API_KEY")
    os.environ["WANDB_API_KEY"] = key  # để các tiến trình con (DDP) cũng đăng nhập được
    entity = get_secret("WANDB_ENTITY", required=False)
    if entity:  # đặt TRƯỚC wandb.login: login chụp lại biến môi trường, run tạo sau đó trong cùng tiến trình không đọc lại
        os.environ["WANDB_ENTITY"] = entity
    wandb.login(key=key, relogin=True)
    print(f"wandb OK — project={WANDB_PROJECT}, entity={os.environ.get('WANDB_ENTITY', '(mặc định của tài khoản)')}")
    if not os.environ.get("WANDB_ENTITY"):
        print("  LƯU Ý: chưa có secret WANDB_ENTITY -> run vào project riêng của tài khoản này. Muốn cả nhóm chung một "
              "project thì mọi người thêm secret WANDB_ENTITY = tên team wandb (cùng một giá trị).")


def gpu_report() -> dict:
    """In GPU, kiểm tra một phép tính CUDA chạy thật (bản PyTorch mới không còn chạy trên P100)."""
    import torch

    info = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "gpus": []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["gpus"].append({"name": p.name, "vram_gb": round(p.total_memory / 2**30, 1), "cc": f"{p.major}.{p.minor}"})
        try:
            x = torch.randn(256, 256, device="cuda")
            (x @ x).sum().item()
            info["cuda_ok"] = True
        except Exception as e:  # "no kernel image is available" trên GPU quá cũ
            info["cuda_ok"] = False
            info["cuda_error"] = str(e)[:300]
    print(json.dumps(info, indent=1, ensure_ascii=False))
    if info["cuda_available"] and not info.get("cuda_ok"):
        raise RuntimeError("GPU này không chạy được với PyTorch hiện tại. Đổi Accelerator sang GPU T4 x2.")
    return info


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def deadline_from_budget(hours: float) -> float:
    """Mốc thời gian (epoch seconds) phải dừng train để kịp lưu và đánh giá trong phiên Kaggle 12 giờ."""
    t = time.time() + hours * 3600
    os.environ["FA26_DEADLINE"] = str(t)
    print(f"Sẽ dừng train sau {hours:.1f} giờ (lúc {time.strftime('%H:%M', time.localtime(t))}).")
    return t


def n_cpus() -> int:
    """Số CPU tiến trình này được dùng (trong container, os.cpu_count() có thể báo cả máy chủ)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def disk_report(*paths) -> dict:
    """In và trả về dung lượng trống (GB) ở các thư mục làm việc: thiếu đĩa là lỗi khó đoán nhất giữa phiên."""
    out = {}
    for p in paths:
        p = Path(p)
        q = p if p.exists() else p.parent
        try:
            out[str(p)] = round(shutil.disk_usage(q).free / 2**30, 1)
        except OSError:
            out[str(p)] = None
    print("Ổ đĩa còn trống (GB):", out)
    return out


def past_deadline(margin_s: float = 0.0) -> bool:
    t = os.environ.get("FA26_DEADLINE")
    return bool(t) and time.time() + margin_s > float(t)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def save_json(obj, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists() and not path.exists():
            tmp.unlink(missing_ok=True)
    return path


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class DeadlineReached(RuntimeError):
    """Hết giờ của phiên Kaggle khi đang tải: dừng tải ngay (NOMAD giữ các actor đã xong)."""


class DownloadStalled(RuntimeError):
    """Lâu không tải xong file nào (nguồn hoặc mạng gặp sự cố): dừng thay vì chờ tới hết phiên."""


class FileSkip(Exception):
    """Một file không tải được (404, Drive từ chối riêng file đó, hỏng 5 lần): bỏ file đó, ghi lại, không dừng cả lần chạy."""


class _Aborted(Exception):
    """Lần tải chung đã bị huỷ (luồng khác gặp lỗi): các luồng còn lại dừng ngay."""


class DriveDenied(RuntimeError):
    """Drive từ chối một yêu cầu với lý do không thuộc các trường hợp đã biết (key, API chưa bật, bị chặn)."""


def code_md5() -> str:
    """md5 của chính file thư viện này: ghi vào STAGED.json để biết dataset được stage bằng bản code nào."""
    try:
        return hashlib.md5(Path(__file__).resolve().read_bytes()).hexdigest()
    except Exception:
        return "unknown_code_md5"


def stable_bucket(key: str, n: int) -> int:
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % n


# ============================================================================ 2. Stage dữ liệu

def new_size(w: int, h: int, max_side: int) -> tuple[int, int]:
    s = min(1.0, max_side / max(w, h))
    return max(1, round(w * s)), max(1, round(h * s))


def _open_rgb(src, max_side: int):
    from PIL import Image

    with Image.open(src) as im:
        w, h = im.size
        nw, nh = new_size(w, h, max_side)
        if (nw, nh) != (w, h) and im.format == "JPEG":
            im.draft("RGB", (nw, nh))  # giải mã JPEG ở 1/2, 1/4, 1/8 kích thước khi được: nhanh hơn nhiều với ảnh 5.4K
        return im.convert("RGB"), w, h, nw, nh


def _gray_tail_frac(im) -> float:
    """Tỉ lệ số hàng cuối ảnh toàn màu xám đồng nhất: phần PIL tô thay cho dữ liệu thiếu của JPEG bị cắt cụt."""
    a = np.asarray(im.convert("L"))
    n = 0
    for row in a[::-1]:
        if row.min() != row.max() or abs(int(row[0]) - 128) > 2:
            break
        n += 1
    return n / max(1, a.shape[0])


def resize_one(args) -> tuple[str, int, int, int, int, int, str | None]:
    """(src, dst, max_side, quality) -> (dst, orig_w, orig_h, new_w, new_h, bytes, lỗi). Giữ nguyên ảnh nếu đã nhỏ.

    Ảnh không đọc được (file rỗng, hỏng, JPEG bị cắt cụt quá 1 % chiều cao) không làm hỏng cả lần chạy: trả về lỗi để
    bên gọi bỏ ảnh đó và ghi lại. JPEG chỉ thiếu vài byte cuối (phần xám dưới 1 %) vẫn được giữ.
    """
    src, dst, max_side, quality = args
    from PIL import Image, ImageFile

    try:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES = False
            im, w, h, nw, nh = _open_rgb(src, max_side)
        except OSError as e:
            if "truncated" not in str(e).lower():
                raise
            ImageFile.LOAD_TRUNCATED_IMAGES = True  # giải mã phần còn lại; phần thiếu thành xám
            try:
                im, w, h, nw, nh = _open_rgb(src, max_side)
            finally:
                ImageFile.LOAD_TRUNCATED_IMAGES = False
            if im.info.get("progressive") or im.info.get("progression"):  # JPEG progressive cụt: mờ cả ảnh, không đo được
                raise OSError("JPEG (progressive) bị cắt cụt") from None
            frac = _gray_tail_frac(im)
            if frac > 0.01:
                raise OSError(f"JPEG bị cắt cụt, thiếu khoảng {100 * frac:.0f} % phía dưới ảnh") from None
        if im.size != (nw, nh):
            im = im.resize((nw, nh), Image.BILINEAR)
        im.save(dst, quality=quality, optimize=True)
        return dst, w, h, nw, nh, os.path.getsize(dst), None
    except Exception as e:
        with contextlib.suppress(OSError):
            os.remove(dst)
        return dst, 0, 0, 0, 0, 0, f"{type(e).__name__}: {str(e)[:150]}"


def resize_many(jobs, workers: int | None = None, retries: int = 2) -> list:
    """Thu nhỏ nhiều ảnh song song (mỗi tiến trình một lõi CPU). Biến FA26_RESIZE_WORKERS (nếu đặt) thắng số workers.
    Một tiến trình con bị hệ điều hành giết (thường do thiếu RAM) làm hỏng cả pool: chạy lại các ảnh chưa xong với nửa số
    tiến trình, tối đa `retries` lần, rồi mới báo lỗi rõ ràng (thay vì treo như multiprocessing.Pool)."""
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    jobs = list(jobs)
    workers = int(os.environ.get("FA26_RESIZE_WORKERS", 0) or 0) or workers or os.cpu_count() or 4
    out: dict[str, tuple] = {}
    for attempt in range(retries + 1):
        todo = [j for j in jobs if j[1] not in out]
        if not todo:
            break
        try:
            with ProcessPoolExecutor(max(1, min(workers, len(todo)))) as ex:
                for r in ex.map(resize_one, todo, chunksize=8):
                    out[r[0]] = r
        except BrokenProcessPool:
            if attempt == retries:
                raise RuntimeError(f"Tiến trình thu nhỏ ảnh bị dừng đột ngột {retries + 1} lần (thường do thiếu RAM). Đặt "
                                   f"os.environ['FA26_RESIZE_WORKERS'] = '2' ở cell cấu hình của notebook chạy tiếp (README 5.3); không chạy lại "
                                   f"chính notebook này (lần chạy mới thay output đang giữ phần đã xong).") from None
            workers = max(1, workers // 2)
            print(f"  CẢNH BÁO: tiến trình thu nhỏ ảnh bị dừng đột ngột (thường do thiếu RAM); chạy lại "
                  f"{len(jobs) - len(out)} ảnh còn lại với {workers} tiến trình.")
    return [out[j[1]] for j in jobs if j[1] in out]


def guess_attr_key(anns: list[dict], patterns: tuple[str, ...]) -> str | None:
    keys = Counter(k for a in anns[:5000] for k in a.keys())
    for p in patterns:
        for k in keys:
            if p in k.lower():
                return k
    return None


def inspect_coco(path) -> dict:
    """In tóm tắt một file nhãn COCO: số ảnh/box, các trường, giá trị của trường lạ (để biết tên trường che khuất/tư thế)."""
    d = load_json(path)
    anns, imgs = d["annotations"], d["images"]
    std = {"id", "image_id", "category_id", "bbox", "area", "iscrowd", "segmentation"}
    extra = sorted({k for a in anns[:5000] for k in a} - std)
    print(f"{Path(path).name}: {len(imgs)} ảnh, {len(anns)} box, categories={d.get('categories')}")
    print("  trường ảnh:", sorted({k for i in imgs[:2000] for k in i}))
    print("  trường box ngoài chuẩn COCO:", extra)
    for k in extra:
        vals = Counter(str(a.get(k)) for a in anns)
        print(f"    {k}: {vals.most_common(8)}")
    print("  ví dụ ảnh:", imgs[0] if imgs else "(không có: các video của lần chạy này không có ảnh ở split này)")
    print("  ví dụ box:", anns[0] if anns else "(không có)")
    return {"n_images": len(imgs), "n_anns": len(anns), "extra_keys": extra}


def _norm_pose(v) -> str | None:
    """Tư thế -> standing | sitting | lying; giá trị khác hoặc thiếu -> None."""
    if v is None:
        return None
    s = str(v).strip().lower()
    for k in ("stand", "sit", "ly", "lie"):
        if s.startswith(k):
            return {"stand": "standing", "sit": "sitting", "ly": "lying", "lie": "lying"}[k]
    return None


def _lift_box_attributes(anns: list[dict]) -> list[str]:
    """Box có thuộc tính lồng trong a["attributes"] (dict, vd. ForestPersons: pose, weather, ...): chép lên cấp box
    (không ghi đè trường đã có). Trả về tên các trường đã chép."""
    keys = set()
    for a in anns:
        at = a.get("attributes")
        if isinstance(at, dict):
            for k, v in at.items():
                if isinstance(k, str) and k not in a:
                    a[k] = v
                    keys.add(k)
    return sorted(keys)


def _fp_cat_attrs(raw: dict) -> tuple[dict, dict]:
    """Mức che khuất và tư thế đọc từ TÊN category (vd. "standing_70", "person-sitting-40"): {id: mức}, {id: tư thế}.
    Chỉ nhận số đúng 20/40/70/100; tên không có (vd. "unknown_0") -> không có giá trị."""
    vis, pose = {}, {}
    for d in raw.values():
        for c in d.get("categories") or []:
            name = str(c.get("name", ""))
            nums = [int(x) for x in re.findall(r"\d+", name)]
            lv = [x for x in nums if x in VIS_LEVELS]
            if len(lv) == 1:
                vis.setdefault(c["id"], lv[0])
            ps = {p for t in re.split(r"[^A-Za-z]+", name) if (p := _norm_pose(t))}
            if len(ps) == 1:
                pose.setdefault(c["id"], ps.pop())
    return vis, pose


def _norm_vis_fp(v) -> int | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    if x <= 1.0:  # có thể lưu dạng tỉ lệ 0..1
        x *= 100
    return min(VIS_LEVELS, key=lambda L: abs(L - x))


# ---------------------------------------------------------------- 1b. Nhãn chung cho hai bộ và sửa nhãn lỗi
#
# Hai bộ được đưa về CÙNG một kiểu nhãn (cùng tên trường, cùng ý nghĩa, cùng thang che khuất 4 mức), cùng cỡ ảnh
# (cạnh dài 1920) và cùng bố cục output. Nhãn lỗi được sửa bằng các quy tắc cố định dưới đây, trên toạ độ ảnh gốc và
# kích thước ảnh thật; mọi thay đổi được ghi vào nhật ký (label_fix_log.json). Nhãn gốc (chưa sửa, đã đổi sang bộ
# trường chung) được giữ trong annotations/raw_*.json: Staged luôn tính lại nhãn sạch từ đó bằng code hiện tại, nên
# sửa quy tắc hay sửa tay (fa26_label_fixes.json) không cần stage lại.

LABEL_SCHEMA = 1       # bộ trường chung (xem IMAGE_KEYS, ANN_KEYS)
# Phiên bản quy tắc sửa nhãn của từng bộ: đổi quy tắc của bộ nào thì tăng số của bộ đó (01b chỉ so nhãn sạch đã lưu với nhãn
# tính lại khi mọi phần của bộ đó cùng phiên bản). nomad 2: cách gộp che khuất mới (quy tắc dup dùng vis).
# nomad 3: box actor quá nhỏ -> bỏ qua khi đo (tiny_ignore) thay vì bỏ box; bỏ khung hình lẫn actor (actor_mix).
LABEL_FIX_VERSIONS = {"fp": 1, "nomad": 3}
FIX_PARAMS = {
    "dup_iou": 0.80,         # hai box IoU ≥ 0,80 trong cùng ảnh = có thể là một người vẽ hai lần ...
    "dup_sure_iou": 0.95,    # ... chắc chắn trùng khi IoU ≥ 0,95, hoặc khi cùng tư thế và che khuất lệch ≤ 1 mức
    "dup_match_iou": 0.50,   # một ảnh hai mục: box của mục bỏ đi khớp box của mục giữ lại khi IoU ≥ 0,5
    "nested_ioa": 0.90,      # box nhỏ nằm ≥ 90 % trong box lớn ...
    "nested_min_area": 0.15,  # ... và có diện tích 15–80 % box lớn (dưới 0,8 vì từ 0,8 đã là trùng)
    "edge_tol": 0.05,        # hai cạnh "trùng nhau" khi lệch ≤ 5 % cạnh box lớn (box nửa trên nằm trong box cả người)
    "overlap_iou": 0.50,     # hai box người chồng IoU 0,5–0,8 không lồng nhau: chỉ ghi lại để xem, không sửa
    "min_side": 2.0,         # cạnh < 2 px (ảnh gốc) sau khi cắt mép = box hỏng ...
    "min_side_staged": 1.0,  # ... hoặc < 1 px ở ảnh đã thu nhỏ (model không học được)
    "clip_log_px": 0.5,      # chỉ ghi nhật ký khi cắt mép quá 0,5 px
    "frag_gap": 0.30,        # hai mảnh một người: khe hở ≤ 0,3 cạnh ngắn của mảnh nhỏ ...
    "frag_overlap": 0.60,    # ... và chồng ≥ 60 % theo chiều còn lại
    "frag_max_area": 0.70,   # NOMAD: mỗi mảnh < 70 % diện tích box actor thường gặp (cùng actor, cùng độ cao) ...
    "union_area": (0.5, 1.6),  # ... và hộp bao hai mảnh bằng 0,5–1,6 lần diện tích đó
    "person_area": 0.50,     # NOMAD: box ≥ 50 % diện tích đó = cỡ một người (ảnh có thêm người thật, giữ cả nếu không chồng)
    "outer_max_area": 8.0,   # NOMAD: box ngoài > 8 lần cỡ actor bao một box cỡ actor = box ngoài sai, không phải actor
}
FIX_RULES = {  # mã quy tắc -> mô tả (in ra log, bảng tổng kết, báo cáo). "nghi vấn": chỉ ghi lại, không sửa nhãn.
    "cat": "box không phải lớp person -> bỏ",
    "dangling": "box trỏ tới ảnh không có trong nhãn -> bỏ",
    "missing_file": "ảnh có trong nhãn nhưng không có file ảnh -> bỏ ảnh",
    "bad_image": "file ảnh hỏng hoặc không tải được khi stage -> bỏ ảnh (STAGED.json, mục skipped_images)",
    "size_mismatch": "kích thước ảnh trong nhãn khác ảnh thật và không cùng tỉ lệ (hoặc xoay 90°) -> bỏ ảnh",
    "rescale": "kích thước ảnh trong nhãn khác ảnh thật nhưng cùng tỉ lệ -> co giãn box theo ảnh thật",
    "dup_id": "id ảnh hoặc id box bị trùng trong file nhãn gốc -> cấp id mới",
    "dup_id_ambiguous": "hai ảnh khác nhau dùng chung một id, không biết box thuộc ảnh nào -> bỏ các ảnh đó",
    "dup_image": "một file ảnh có nhiều mục trong nhãn (đo trùng) -> giữ một mục; box của mục bỏ đi khớp được thì bỏ "
                 "(mục giữ lại không có box: dùng box của mục trùng có nhiều box nhất)",
    "dup_image_conflict": "box của mục ảnh trùng không khớp box nào của mục giữ lại -> bỏ qua khi đo",
    "geom": "box không hợp lệ (thiếu số, NaN, rộng hoặc cao ≤ 0) -> bỏ",
    "outside": "box nằm hoàn toàn ngoài ảnh -> bỏ",
    "clip": "box tràn mép ảnh -> cắt theo khung ảnh",
    "tiny": "box nhỏ hơn 2 px (ảnh gốc) hoặc 1 px (ảnh đã thu nhỏ) sau khi cắt mép -> bỏ",
    "tiny_ignore": "NOMAD: box actor nhỏ hơn ngưỡng tiny (actor gần như bị che hết, gần như luôn mức 10) -> giữ làm vùng bỏ "
                   "qua khi đo (actor vẫn có trong ảnh: không thưởng, không phạt), giữ ảnh ở val/test, không dùng để train",
    "actor_mix": "NOMAD: khung hình mà metadata.json ghi là quay nhầm actor khác (NOMAD_ACTOR_MIX) -> bỏ ảnh (tránh lẫn danh "
                 "tính actor giữa các split)",
    "dup": "hai box gần trùng (IoU ≥ 0,95, hoặc ≥ 0,8 cùng tư thế và che khuất lệch ≤ 1 mức; box chép từ mục ảnh trùng: "
           "IoU ≥ 0,5 với box của mục giữ lại): một người có hai box -> giữ box đầu",
    "dup_conflict": "hai box IoU ≥ 0,8 nhưng khác tư thế hoặc che khuất lệch ≥ 2 mức (có thể là hai người) -> box sau "
                    "bỏ qua khi đo",
    "nested_ignore": "box nhỏ nằm gọn trong box lớn của cùng người (FP: cùng tư thế và cỡ gần bằng hoặc chung ≥ 2 cạnh; "
                     "NOMAD: mọi box lồng trong box actor, trừ khi box ngoài quá 8 lần cỡ actor) -> bỏ qua khi đo",
    "merge_parts": "NOMAD: hai mảnh của actor bị vật che cắt rời (sát nhau, mỗi mảnh nhỏ hơn cỡ người, gộp lại vừa cỡ "
                   "người) -> gộp thành một box",
    "multi_person": "NOMAD: có thêm người thật cỡ như actor, các box không chồng nhau (IoU < 0,5) -> giữ mọi box (chỉ ghi lại)",
    "ambiguous_ignore": "NOMAD: nhiều box không gộp được và không đều cỡ người, hoặc chồng nhau (IoU ≥ 0,5), hoặc box cỡ actor "
                        "nằm trong một box quá 8 lần cỡ actor -> các box đó bỏ qua khi đo, giữ ảnh ở test, không dùng để train",
    "exclude_nobox": "NOMAD: ảnh không có box nào dù mọi khung hình đều có actor -> bỏ ảnh",
    "suspect_nested": "nghi vấn: box nhỏ nằm trong box lớn nhưng có thể là người khác (khác tư thế, ...) -> giữ, xem lại",
    "suspect_overlap": "nghi vấn: hai box chồng nhiều (IoU 0,5–0,8) -> giữ, xem lại",
    "suspect_split": "nghi vấn FP: hai box sát nhau như hai mảnh của một người -> giữ, xem lại",
    "suspect_empty": "nghi vấn FP: ảnh không có box nào -> giữ làm ảnh âm (không có người), xem lại",
    "manual": "sửa tay theo fa26_label_fixes.json",
    "vis_missing": "thiếu hoặc sai mức che khuất -> giữ box, không tính vào AP theo mức che khuất",
    "pose_missing": "thiếu hoặc sai tư thế -> giữ box, không tính vào AP theo tư thế",
}
# áp dụng lúc stage, trước khi ghi raw_*.json (đếm từ nhật ký của từng phần)
PRE_RULES = ("cat", "dangling", "missing_file", "bad_image", "size_mismatch", "rescale", "dup_id", "dup_id_ambiguous")
SUSPECT_RULES = ("suspect_nested", "suspect_overlap", "suspect_split", "suspect_empty", "multi_person")  # không đổi nhãn
CATEGORIES = [{"id": PERSON_ID, "name": "person", "supercategory": "person"}]
IMAGE_KEYS = ("id", "file_name", "width", "height", "orig_width", "orig_height", "source", "seq", "split",
              "distance_m", "actor", "tn", "location", "weather", "season")
ANN_KEYS = ("id", "image_id", "category_id", "bbox", "area", "iscrowd", "vis", "vis_alt", "vis_raw", "pose", "src_id", "fix")
POSES = ("standing", "sitting", "lying")
# Thang che khuất chung = 4 mức của ForestPersons (§3.2 bài báo, không có ngưỡng số): 20 = che nặng, gần như không nhận ra;
# 40 = che một phần, vẫn nhận ra; 70 = che ít, thấy rõ phần lớn cơ thể; 100 = thấy toàn bộ, không bị che.
# NOMAD (WACV 2024, §4.4.1 và Hình 4): cộng điểm bộ phận nhìn thấy (đầu 6, thân 14, cánh tay trên 8, cẳng tay 6, bàn tay 4,
# đùi 10, cẳng chân 8, bàn chân 4; thấy dưới nửa bộ phận -> nửa điểm, trên nửa -> đủ điểm), mức = cận trên khoảng 10 điểm
# của tổng (10 = (0, 10], ..., 100 = (90, 100]). Tổng điểm >= phần thật sự nhìn thấy; mọi mức < 100 đều có bộ phận bị khuất.
# NOMAD không gộp mức (báo cáo đủ 10 mức): cách gộp 4 mức dưới đây là quy ước của nhóm, AP theo 10 mức gốc vẫn được ghi.
# vis: điểm giữa khoảng (mức - 5) -> mức ForestPersons gần nhất; cách đều hai mức thì lấy mức thấp hơn (tổng điểm thiên cao).
NOMAD_VIS_MAIN = {10: 20, 20: 20, 30: 20, 40: 40, 50: 40, 60: 40, 70: 70, 80: 70, 90: 70, 100: 100}
# vis_alt (kiểm tra độ nhạy): chỉ khác vis ở hai mức còn tranh cãi, 30 -> 40 và 60 -> 70 (cách gộp dùng đến 06/10/2026).
# Đổi một trong hai bảng thì tăng LABEL_FIX_VERSIONS["nomad"] (quy tắc dup dùng vis), không cần stage lại.
NOMAD_VIS_ALT = {10: 20, 20: 20, 30: 40, 40: 40, 50: 40, 60: 70, 70: 70, 80: 70, 90: 70, 100: 100}
assert NOMAD_VIS_MAIN == {L: min(VIS_LEVELS, key=lambda v, L=L: (abs(L - 5 - v), v)) for L in range(10, 101, 10)}
NOMAD_VIS_SCHEME = ("NOMAD 10 mức -> 4 mức ForestPersons: vis theo NOMAD_VIS_MAIN (điểm giữa khoảng -> mức gần nhất, "
                    "cách đều lấy mức thấp), vis_alt theo NOMAD_VIS_ALT; tính lại từ vis_raw mỗi lần đọc nhãn")


# Ghi chú trong metadata.json của NOMAD: actor 6 "Actor010 at 90m, f0420 to f0985 from annotated images" — các khung
# hình này của video 90 m có Actor010 (actor khác split) -> bỏ. (actor, độ cao): (khung đầu, khung cuối), tính cả hai đầu.
NOMAD_ACTOR_MIX = {(6, 90): (420, 985)}
NOMAD_FRAME_RE = re.compile(r"_f(\d+)", re.I)


def nomad_vis_levels(v) -> tuple:
    """Mức gốc NOMAD (10..100) -> (vis, vis_alt) trên thang chung; thiếu hoặc lạ -> (None, None)."""
    return (NOMAD_VIS_MAIN[v], NOMAD_VIS_ALT[v]) if v in NOMAD_VIS_MAIN else (None, None)


def remap_nomad_vis(splits: dict) -> int:
    """Tính lại vis, vis_alt của mọi box NOMAD từ vis_raw theo NOMAD_VIS_MAIN / NOMAD_VIS_ALT hiện tại (sửa tại chỗ).
    Nhờ vậy đổi cách gộp mức không cần stage lại: dữ liệu stage bằng bản code trước cũng theo đúng cách gộp hiện tại.
    splits: {tên: coco dict}. Trả về số box có giá trị đổi."""
    n = 0
    for d in splits.values():
        for a in d.get("annotations", []):
            new = nomad_vis_levels(a.get("vis_raw"))
            if (a.get("vis"), a.get("vis_alt")) != new:
                a["vis"], a["vis_alt"] = new
                n += 1
    return n


def _r(b) -> list:
    try:
        return [round(float(v), 1) for v in b]
    except (TypeError, ValueError):
        return [str(v) for v in b] if isinstance(b, (list, tuple)) else [str(b)]


def _box_ok(b) -> bool:
    return (isinstance(b, (list, tuple)) and len(b) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in b))


def _iou_ioa(a, b) -> tuple[float, float]:
    """(IoU, phần giao / diện tích box nhỏ hơn) của hai box [x, y, w, h]."""
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0, 0.0
    inter = ix * iy
    aa, bb = a[2] * a[3], b[2] * b[3]
    return inter / (aa + bb - inter), inter / min(aa, bb)


def _src_order(a) -> tuple:
    """Thứ tự cố định của box trong một ảnh: theo src_id (số trước, chữ sau), rồi id."""
    v = a.get("src_id")
    return (0, v, "", a["id"]) if isinstance(v, int) and not isinstance(v, bool) else (1, 0, str(v), a["id"])


def _union(boxes) -> list:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


def _area(b) -> float:
    return b[2] * b[3]


def _same_pose(a, b) -> bool:
    return a.get("pose") is None or b.get("pose") is None or a.get("pose") == b.get("pose")


def _vis_gap(a, b) -> int:
    """Số mức che khuất chung lệch nhau (0 nếu thiếu)."""
    if a.get("vis") not in VIS_LEVELS or b.get("vis") not in VIS_LEVELS:
        return 0
    return abs(VIS_LEVELS.index(a["vis"]) - VIS_LEVELS.index(b["vis"]))


def _shared_edges(a, big, tol: float) -> int:
    """Số cạnh của box a trùng (lệch ≤ tol x cạnh box big) với cạnh tương ứng của box big."""
    ex, ey = tol * big[2], tol * big[3]
    return sum((abs(a[0] - big[0]) <= ex, abs(a[0] + a[2] - big[0] - big[2]) <= ex,
                abs(a[1] - big[1]) <= ey, abs(a[1] + a[3] - big[1] - big[3]) <= ey))


def _fragments(a, b, P) -> bool:
    """Hai box như hai mảnh của một vật bị cắt ngang hoặc dọc: gần như không chồng, sát nhau, thẳng hàng.
    "Không chồng" xét theo phần giao / box nhỏ (IoA < 0,1), không theo IoU: box nhỏ nằm trong box lớn có IoU thấp nhưng
    không phải hai mảnh."""
    if _iou_ioa(a, b)[1] >= 0.10:
        return False
    short = min(a[2], a[3], b[2], b[3])
    for i in (0, 1):  # i = 0: xếp chồng theo chiều dọc (thẳng hàng theo x); i = 1: cạnh nhau theo chiều ngang
        j = 1 - i
        ov = min(a[i] + a[i + 2], b[i] + b[i + 2]) - max(a[i], b[i])
        gap = max(a[j], b[j]) - min(a[j] + a[j + 2], b[j] + b[j + 2])
        if ov >= P["frag_overlap"] * min(a[i + 2], b[i + 2]) and gap <= P["frag_gap"] * short:
            return True
    return False


def clean_labels(splits: dict, *, source: str, single_actor: bool = False, params: dict | None = None,
                 keep: set | None = None) -> tuple[dict, list, dict]:
    """Sửa nhãn lỗi theo các quy tắc cố định (FIX_RULES), trên toạ độ ảnh GỐC và kích thước ảnh thật.

    splits: {split: COCO theo bộ trường chung, toạ độ gốc (orig_width/orig_height là kích thước file ảnh thật)}.
    single_actor: NOMAD — mỗi video một actor, mọi khung hình đều có actor (có thể có thêm người thật khác).
    keep: {(file, src_id)} box được sửa tay giữ lại — không quy tắc tự động nào bỏ, gộp hay đánh dấu chúng.
    Trả về (splits đã sửa, nhật ký từng thay đổi, đếm {split: {quy tắc: số box, số ảnh hoặc số cặp}}).
    Nguyên tắc: chỉ BỎ box khi chắc là trùng; trường hợp không chắc thì đổi thành vùng "bỏ qua khi đo" (iscrowd = 1:
    không thưởng, không phạt khi đo; ảnh chứa vùng này không dùng để train) hoặc chỉ ghi "nghi vấn" để xem lại.
    Mọi quy tắc chỉ xét từng ảnh (dup_image: từng file ảnh; cỡ actor NOMAD: từng actor), nên sửa từng phần rồi gộp cho
    kết quả giống hệt sửa cả bộ. Không đánh lại id: box và ảnh giữ id; box gộp giữ id của box lớn nhất.
    """
    P = {**FIX_PARAMS, **(params or {})}
    keep = keep or set()
    order = [s for s in ("train", "val", "test") if s in splits] + sorted(s for s in splits if s not in ("train", "val", "test"))
    log: list[dict] = []
    cnt = {s: Counter() for s in order}

    def note(rule, split, im, boxes=(), after=None, extra="", count=True):
        if count:
            cnt[split][rule] += 1
        e = {"rule": rule, "split": split, "file": im["file_name"], "image_id": im["id"]}
        if boxes:
            e["src_ids"] = [b.get("src_id") for b in boxes]
            e["before"] = [_r(b["bbox"]) for b in boxes]
        if after is not None:
            e["after"] = _r(after)
        if extra:
            e["note"] = extra
        log.append(e)

    # dup_image: một file ảnh có nhiều mục (cùng split hoặc khác split) -> giữ một mục; box của các mục kia đánh dấu
    # "_dup_of" để khớp với box của mục giữ lại sau khi đã cắt mép (bên dưới).
    entries = defaultdict(list)
    seq_split = defaultdict(Counter)
    for s in order:
        for im in splits[s]["images"]:
            entries[im["file_name"]].append((s, im))
            seq_split[im.get("seq")][s] += 1
    redirect = {}  # (split, image_id) bị bỏ -> (split, image_id) giữ lại
    for fn, lst in entries.items():
        if len(lst) < 2:
            continue
        sp = Counter(s for s, _ in lst)
        if len(sp) > 1:  # ảnh nằm ở hai split: giữ ở split chứa phần lớn ảnh của cùng video/actor (tránh rò rỉ train/test)
            pref = seq_split[lst[0][1].get("seq")]
            ks = max(sp, key=lambda s: (pref[s], -order.index(s)))
        else:
            ks = lst[0][0]
        kid = min(im["id"] for s, im in lst if s == ks)
        for s, im in lst:
            if (s, im["id"]) != (ks, kid):
                redirect[(s, im["id"])] = (ks, kid)
                note("dup_image", s, im, extra=f"giữ mục id {kid} ở {ks}")
    anns_of = {s: [] for s in order}
    for s in order:
        for a in splits[s]["annotations"]:
            t = redirect.get((s, a["image_id"]))
            if t is None:
                anns_of[s].append(a)
            else:
                ts, tid = t
                b = {**a, "image_id": tid, "_dup_of": (order.index(s), str(a["image_id"]))}  # mục nguồn: (split, id)
                if ts != s:  # id box chỉ duy nhất trong một split: box chuyển split nhận id mới, cố định theo (split, id)
                    b["id"] = (order.index(s) + 1) * 10**12 + int(a["id"])
                anns_of[ts].append(b)

    out = {}
    n_single = Counter()
    for s in order:
        by_img = defaultdict(list)
        for a in anns_of[s]:
            by_img[a["image_id"]].append(a)
        # NOMAD: diện tích box actor thường gặp theo (actor, độ cao) = trung vị ở các khung hình chỉ có đúng một box.
        med = {}
        if single_actor:
            pool = defaultdict(list)
            for im in splits[s]["images"]:
                own = [a for a in by_img.get(im["id"], []) if "_dup_of" not in a]
                if not im.get("tn") and len(own) == 1 and _box_ok(own[0].get("bbox")) and _area(own[0]["bbox"]) > 0:
                    pool[(im.get("actor"), im.get("distance_m"))].append(_area(own[0]["bbox"]))
            med = {k: float(np.median(v)) for k, v in pool.items()}
        keep_ims, keep_anns = [], []
        for im in splits[s]["images"]:
            if (s, im["id"]) in redirect:
                continue
            W, H = float(im["orig_width"]), float(im["orig_height"])
            min_side = max(P["min_side"], P["min_side_staged"] * W / float(im.get("width") or W))
            fn = im["file_name"]
            if single_actor:
                rng = NOMAD_ACTOR_MIX.get((im.get("actor"), im.get("distance_m")))
                fm = NOMAD_FRAME_RE.search(Path(str(fn)).name)
                if rng and fm and rng[0] <= int(fm.group(1)) <= rng[1]:
                    note("actor_mix", s, im, extra=f"metadata.json: khung {rng[0]}-{rng[1]} lẫn actor khác")
                    continue
            live = []
            for a0 in sorted(by_img.get(im["id"], []), key=_src_order):
                a = {k: v for k, v in a0.items() if k != "_dup_of"}
                a["fix"] = list(a0.get("fix") or [])
                a["_dup"] = a0.get("_dup_of")  # None: box của chính mục này; (split, id): chép từ mục ảnh trùng
                prot = (fn, a.get("src_id")) in keep
                b = a.get("bbox")
                if not _box_ok(b) or b[2] <= 0 or b[3] <= 0:
                    note("geom", s, im, [a])
                    continue
                x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[0]) + float(b[2]), float(b[1]) + float(b[3])
                c = (max(0.0, x0), max(0.0, y0), min(W, x1), min(H, y1))
                if c[2] <= c[0] or c[3] <= c[1]:
                    note("outside", s, im, [a])
                    continue
                if c != (x0, y0, x1, y1):
                    nb = [c[0], c[1], c[2] - c[0], c[3] - c[1]]
                    if max(abs(c[0] - x0), abs(c[1] - y0), abs(c[2] - x1), abs(c[3] - y1)) > P["clip_log_px"]:
                        note("clip", s, im, [a], nb)
                        a["fix"].append("clip")
                    a["bbox"] = nb
                else:
                    a["bbox"] = [x0, y0, x1 - x0, y1 - y0]
                if (a["bbox"][2] < min_side or a["bbox"][3] < min_side) and not prot:
                    if single_actor and not a.get("iscrowd"):  # NOMAD: actor có trong ảnh, chỉ gần như bị che hết
                        a["iscrowd"] = 1
                        a["fix"].append("tiny_ignore")
                        note("tiny_ignore", s, im, [a])
                    else:
                        note("tiny", s, im, [a])
                        continue
                if prot:
                    a["fix"].append("manual_keep")
                live.append(a)

            def free(a):
                return not a.get("iscrowd") and "manual_keep" not in a["fix"]

            # dup_image: box của mục ảnh bị bỏ khớp 1-1 (IoU ≥ 0,5) với box của mục giữ lại -> bỏ; không khớp -> bỏ qua khi đo.
            own = [a for a in live if not a["_dup"]]
            extra = [a for a in live if a["_dup"]]
            if extra and not own:  # mục giữ lại không có box: box của mục trùng nhiều box nhất là box của ảnh
                n_src = Counter(e["_dup"] for e in extra)
                s0 = min(n_src, key=lambda k: (-n_src[k], k))
                own = [e for e in extra if e["_dup"] == s0]
                extra = [e for e in extra if e["_dup"] != s0]
                note("dup_image", s, im, own, extra=f"mục giữ lại không có box: dùng {len(own)} box của mục trùng "
                                                    f"(id {s0[1]} ở {order[s0[0]]})", count=False)
            if extra:
                pairs = sorted(((_iou_ioa(e["bbox"], o["bbox"])[0], i, j) for i, e in enumerate(extra) for j, o in enumerate(own)),
                               key=lambda t: (-t[0], t[1], t[2]))
                used_e, used_o = set(), set()
                for iou, i, j in pairs:
                    if iou < P["dup_match_iou"]:
                        break
                    if i in used_e or j in used_o:
                        continue
                    used_e.add(i)
                    used_o.add(j)
                    note("dup", s, im, [extra[i]], extra=f"chép từ mục ảnh trùng, khớp box src_id {own[j].get('src_id')} (IoU {iou:.2f})")
                for i, e in enumerate(extra):
                    if i not in used_e and free(e):
                        e["iscrowd"] = 1
                        e["fix"].append("dup_image_conflict")
                        note("dup_image_conflict", s, im, [e])
                live = own + [e for i, e in enumerate(extra) if i not in used_e]

            # dup: lần lượt theo src_id, box trùng IoU ≥ dup_iou với một box đã giữ -> bỏ nếu chắc là cùng người,
            # không chắc (khác tư thế, che khuất lệch ≥ 2 mức) -> bỏ qua khi đo. So với box đã giữ (không nối chuỗi).
            kept, dropped = [], set()
            for a in [a for a in live if free(a)]:
                best = max(((_iou_ioa(a["bbox"], k["bbox"])[0], k) for k in kept), key=lambda t: t[0], default=(0.0, None))
                iou, k = best
                if iou < P["dup_iou"]:
                    kept.append(a)
                    continue
                if iou >= P["dup_sure_iou"] or (_same_pose(a, k) and _vis_gap(a, k) <= 1):
                    diff = [f for f in ("vis", "pose") if k.get(f) != a.get(f)]
                    note("dup", s, im, [a], extra=f"trùng box src_id {k.get('src_id')} (IoU {iou:.2f})"
                         + (f"; khác {', '.join(f'{f} {a.get(f)} vs {k.get(f)}' for f in diff)} (giữ của box đầu)" if diff else ""))
                    dropped.add(id(a))
                else:
                    a["iscrowd"] = 1
                    a["fix"].append("dup_conflict")
                    note("dup_conflict", s, im, [a, k], extra=f"IoU {iou:.2f}; vis {a.get('vis')}/{k.get('vis')}, "
                                                              f"pose {a.get('pose')}/{k.get('pose')}")
            live = [a for a in live if id(a) not in dropped]

            # nested: box nhỏ nằm gọn trong một box lớn hơn. Chỉ đổi thành "bỏ qua khi đo" khi chắc là cùng người.
            act = sorted((a for a in live if free(a)), key=lambda a: -_area(a["bbox"]))
            for i, a in enumerate(act):
                for big in act[:i]:
                    if big.get("iscrowd"):
                        continue
                    iou, ioa = _iou_ioa(a["bbox"], big["bbox"])
                    ratio = _area(a["bbox"]) / _area(big["bbox"])
                    if ioa < P["nested_ioa"]:
                        continue
                    m0 = med.get((im.get("actor"), im.get("distance_m"))) if single_actor else None
                    if (m0 and _area(big["bbox"]) > P["outer_max_area"] * m0
                            and P["person_area"] * m0 <= _area(a["bbox"]) <= P["union_area"][1] * m0):
                        # NOMAD: box cỡ actor nằm trong một box quá to -> không biết box nào đúng, cả hai bỏ qua khi đo
                        for x in (a, big):
                            x["iscrowd"] = 1
                            x["fix"].append("ambiguous_ignore")
                        note("ambiguous_ignore", s, im, [a, big], extra=f"box cỡ actor nằm trong box "
                                                                         f"{_area(big['bbox']) / m0:.1f} lần cỡ actor")
                        n_single["ambiguous_ignore"] += 1
                        break
                    same = single_actor or (_same_pose(a, big) and ratio >= P["nested_min_area"] and (
                        iou >= 0.6 or _shared_edges(a["bbox"], big["bbox"], P["edge_tol"]) >= 2))
                    if same:
                        a["iscrowd"] = 1
                        a["fix"].append("nested_ignore")
                        note("nested_ignore", s, im, [a, big], extra=f"nằm trong box src_id {big.get('src_id')} "
                                                                      f"({100 * ratio:.0f} % diện tích)")
                    else:
                        note("suspect_nested", s, im, [a, big], extra=f"{100 * ratio:.0f} % diện tích; pose "
                                                                       f"{a.get('pose')}/{big.get('pose')}")
                    break

            # NOMAD: mỗi khung hình có actor. Không box -> bỏ ảnh. Nhiều box người -> gộp mảnh / giữ người thật / bỏ qua khi đo.
            if single_actor and not im.get("tn"):
                if not live:
                    note("exclude_nobox", s, im)
                    n_single["exclude_nobox"] += 1
                    continue
                act = [a for a in live if not a.get("iscrowd")]
                if len(act) >= 2 and not any("manual_keep" in a["fix"] for a in act):
                    m = med.get((im.get("actor"), im.get("distance_m")))
                    u = _union([a["bbox"] for a in act])
                    areas = [_area(a["bbox"]) for a in act]
                    if (len(act) == 2 and m and _fragments(act[0]["bbox"], act[1]["bbox"], P)
                            and max(areas) < P["frag_max_area"] * m and P["union_area"][0] * m <= _area(u) <= P["union_area"][1] * m):
                        main = max(act, key=lambda a: (_area(a["bbox"]), -act.index(a)))
                        best_vis = max(act, key=lambda a: (a.get("vis_raw") is not None, a.get("vis_raw") or 0))
                        note("merge_parts", s, im, act, u, extra=f"giữ id của box src_id {main.get('src_id')}; "
                                                                 f"vis_raw {[a.get('vis_raw') for a in act]} -> {best_vis.get('vis_raw')}")
                        merged = {**main, "bbox": u, "fix": main["fix"] + ["merge_parts"],
                                  **{f: best_vis.get(f) for f in ("vis", "vis_alt", "vis_raw")}}
                        live = [merged] + [a for a in live if a.get("iscrowd")]
                    elif m and min(areas) >= P["person_area"] * m and not any(
                            _iou_ioa(x["bbox"], y["bbox"])[0] >= P["overlap_iou"] for i, x in enumerate(act) for y in act[i + 1:]):
                        for a in act:
                            a["fix"].append("multi_person")
                        note("multi_person", s, im, act, extra=f"{len(act)} box cỡ người")
                    else:
                        for a in act:
                            a["iscrowd"] = 1
                            a["fix"].append("ambiguous_ignore")
                        iou_max = max(_iou_ioa(x["bbox"], y["bbox"])[0] for i, x in enumerate(act) for y in act[i + 1:])
                        note("ambiguous_ignore", s, im, act, extra="không có cỡ actor để so" if not m else
                             f"diện tích {[round(x / m, 2) for x in areas]} lần cỡ actor; IoU lớn nhất {iou_max:.2f}")
                        n_single["ambiguous_ignore"] += 1

            # nghi vấn (chỉ ghi lại): hai box người chồng nhiều mà không lồng nhau; FP: hai box như hai mảnh một người.
            act = [a for a in live if free(a)]
            for i in range(len(act)):
                for j in range(i + 1, len(act)):
                    a, b = act[i], act[j]
                    iou, ioa = _iou_ioa(a["bbox"], b["bbox"])
                    if P["overlap_iou"] <= iou < P["dup_iou"] and ioa < P["nested_ioa"]:
                        note("suspect_overlap", s, im, [a, b], extra=f"IoU {iou:.2f}")
                    elif (source == "fp" and _same_pose(a, b) and _fragments(a["bbox"], b["bbox"], P)
                          and _area(_union([a["bbox"], b["bbox"]])) <= 1.5 * (_area(a["bbox"]) + _area(b["bbox"]))):
                        note("suspect_split", s, im, [a, b])
            if source == "fp" and not live:  # FP không hứa mọi ảnh có người: giữ làm ảnh âm, chỉ ghi lại để xem
                note("suspect_empty", s, im, extra="ảnh không có box nào (kể cả sau khi gộp mục ảnh trùng): giữ làm ảnh âm")
            for a in live:
                a.pop("_dup", None)
                a["area"] = _area(a["bbox"])
                if a.get("vis") is None:
                    cnt[s]["vis_missing"] += 1
                if source == "fp" and a.get("pose") is None:
                    cnt[s]["pose_missing"] += 1
            keep_ims.append(im)
            keep_anns += live
        out[s] = {"images": keep_ims, "annotations": keep_anns, "categories": CATEGORIES}
    n_imgs = sum(len(splits[s]["images"]) for s in order)
    n_bad = sum(n_single.values())
    if single_actor and n_imgs and n_bad > 0.10 * n_imgs:
        print(f"  CẢNH BÁO: {n_bad}/{n_imgs} ảnh NOMAD không có box ({n_single['exclude_nobox']}) hoặc có nhiều box không xác "
              f"định được actor ({n_single['ambiguous_ignore']}) — quá nhiều so với giả định một actor mỗi ảnh. Xem ảnh trong "
              f"label_review/ và bảng theo độ cao ở notebook 01b trước khi dùng kết quả.")
    return out, log, {s: dict(c) for s, c in cnt.items()}


def load_label_fixes(path=None) -> tuple[list[dict], str | None, str | None]:
    """Danh sách sửa tay: fa26_label_fixes.json đặt cạnh fa26_common.py (trong dataset fa26ai71-code), hoặc FA26_LABEL_FIXES.

    Mỗi mục: {"source": "fp"|"nomad", "file": <file_name như trong nhãn đã stage>, "src_id": <id box gốc>,
              "bbox_orig": [x, y, w, h] (tuỳ chọn: box hiện tại theo toạ độ ảnh gốc, chép từ label_review/events.csv;
                         có thì code kiểm tra đúng box, lệch quá 2 px là mục cũ -> dừng; có thể thay cho src_id),
              "action": "drop" | "ignore" | "keep" | "vis" (kèm "value": FP 20|40|70|100, NOMAD 10|20|...|100 theo thang gốc)
                        | "bbox" (kèm "value": [x, y, w, h] theo toạ độ ảnh gốc)}
           hoặc {"source", "file", "action": "exclude_image"}. Nên thêm "why" ghi lý do (vào nhật ký).
    Chỉ sửa tay theo ảnh minh hoạ/nhật ký của quy tắc hoặc mẫu ngẫu nhiên, KHÔNG theo lỗi của một model cụ thể trên test.
    Trả về (danh sách, md5 của file, đường dẫn).
    """
    p = path or os.environ.get("FA26_LABEL_FIXES") or str(Path(__file__).resolve().parent / "fa26_label_fixes.json")
    if not Path(p).is_file():
        return [], None, None
    raw = Path(p).read_bytes()
    d = json.loads(raw)
    fixes = d.get("fixes", []) if isinstance(d, dict) else d
    bad = []
    for k, f in enumerate(fixes):
        act = f.get("action") if isinstance(f, dict) else None
        ok = isinstance(f, dict) and f.get("source") in ("fp", "nomad") and f.get("file") and act in (
            "drop", "ignore", "keep", "vis", "bbox", "exclude_image")
        if ok and act != "exclude_image" and f.get("src_id") is None and (act == "keep" or not _box_ok(f.get("bbox_orig"))):
            ok = False
        if ok and f.get("bbox_orig") is not None and not _box_ok(f["bbox_orig"]):
            ok = False
        if ok and act == "vis" and f.get("value") not in (VIS_LEVELS if f["source"] == "fp" else tuple(NOMAD_VIS_MAIN)):
            ok = False
        if ok and act == "bbox" and not (_box_ok(f.get("value")) and f["value"][2] > 0 and f["value"][3] > 0):
            ok = False
        if not ok:
            bad.append((k, f))
    if bad:
        raise RuntimeError(f"{p}: mục sửa tay sai dạng {bad[:3]} — xem hướng dẫn trong load_label_fixes()")
    return fixes, hashlib.md5(raw).hexdigest(), p


def apply_label_fixes(splits: dict, fixes: list[dict], *, source: str, log: list, cnt: dict) -> list[dict]:
    """Áp các mục sửa tay của `source` (sau quy tắc tự động). Trả về các mục không khớp ảnh/box nào.
    Mục có bbox_orig mà box tìm được lệch quá 2 px (nhãn đã đổi từ khi viết mục này) -> dừng, không sửa nhầm box."""
    mine = [f for f in fixes if f.get("source") == source]
    if not mine:
        return []
    where = {}
    for s, d in splits.items():
        for im in d["images"]:
            where[im["file_name"]] = (s, im)
    unused = []
    for f in mine:
        hit = where.get(f["file"])
        if hit is None:
            unused.append(f)
            continue
        s, im = hit
        d = splits[s]
        e = {"rule": "manual", "split": s, "file": f["file"], "image_id": im["id"], "action": f["action"],
             "src_ids": [f.get("src_id")], "note": f.get("why", "")}
        if f["action"] == "exclude_image":
            d["images"] = [x for x in d["images"] if x["id"] != im["id"]]
            d["annotations"] = [a for a in d["annotations"] if a["image_id"] != im["id"]]
            log.append(e)
            cnt[s]["manual"] = cnt[s].get("manual", 0) + 1
            continue
        boxes = [a for a in d["annotations"] if a["image_id"] == im["id"]
                 and (f.get("src_id") is None or a.get("src_id") == f["src_id"])]
        if f.get("bbox_orig") is not None:
            near = [a for a in boxes if max(abs(float(u) - float(v)) for u, v in zip(a["bbox"], f["bbox_orig"])) <= 2.0]
            if f.get("src_id") is not None and boxes and not near:
                raise RuntimeError(f"Mục sửa tay cũ: {f} — box src_id {f['src_id']} hiện là {[_r(a['bbox']) for a in boxes]}, "
                                   f"khác bbox_orig. Xem lại label_review/events.csv rồi sửa mục này.")
            boxes = near
        if not boxes:
            unused.append(f)
            continue
        for a in boxes:
            e["before"] = [_r(a["bbox"])]
            if f["action"] == "drop":
                d["annotations"] = [x for x in d["annotations"] if x is not a]
                continue
            a["fix"] = list(a.get("fix") or []) + [f"manual_{f['action']}"]
            if f["action"] == "ignore":
                a["iscrowd"] = 1
            elif f["action"] == "vis":
                v = int(f["value"])
                if source == "nomad":  # giá trị theo thang gốc NOMAD -> cả hai cách ánh xạ
                    a.update(vis=NOMAD_VIS_MAIN[v], vis_alt=NOMAD_VIS_ALT[v], vis_raw=v)
                else:
                    a.update(vis=v, vis_alt=v, vis_raw=v)
            elif f["action"] == "bbox":
                x, y, w, h = (float(v) for v in f["value"])
                W, H = float(im["orig_width"]), float(im["orig_height"])
                x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(W, x + w), min(H, y + h)
                a["bbox"] = [x0, y0, x1 - x0, y1 - y0]
                a["area"] = a["bbox"][2] * a["bbox"][3]
                e["after"] = _r(a["bbox"])
        log.append(e)
        cnt[s]["manual"] = cnt[s].get("manual", 0) + 1
    return unused


def validate_labels(splits: dict, *, source: str, coords: str = "orig", single_actor: bool = False,
                    params: dict | None = None) -> None:
    """Hậu kiểm nhãn sau khi sửa (chạy ở notebook stage, mỗi lần nạp dữ liệu, và ở 01b). Sai bất kỳ điều nào thì dừng.

    Kiểm: đủ trường chung và đúng kiểu; id ảnh/box không trùng; mỗi file ảnh chỉ một mục; box nằm trong ảnh, không quá
    nhỏ; không còn hai box IoU ≥ 0,8 trong một ảnh; NOMAD: mỗi ảnh có người đúng một box (multi_person: các box không chồng
    IoU ≥ 0,5); mức che khuất, tư thế hợp lệ.
    coords: "orig" (toạ độ ảnh gốc) | "staged" (ảnh đã thu nhỏ) | "eval" (test_eval: width/height là kích thước gốc).
    """
    P = {**FIX_PARAMS, **(params or {})}
    errs = []
    files = Counter()
    for s, d in splits.items():
        for k, n in Counter(im.get("id") for im in d["images"]).items():
            if n > 1:
                errs.append(f"{s}: id ảnh {k} trùng {n} lần")
        bad_ids = [x.get("id") for k0, xs in ((0, d["images"]), (1, d["annotations"])) for x in xs
                   if not isinstance(x.get("id"), int) or isinstance(x.get("id"), bool) or x.get("id") < k0]
        if bad_ids:  # pycocotools coi box id 0 là "chưa khớp": AP sai mà không báo lỗi
            errs.append(f"{s}: {len(bad_ids)} id ảnh < 0 hoặc id box < 1 hoặc không phải số nguyên, ví dụ {bad_ids[:3]}")
        for k, n in Counter(a.get("id") for a in d["annotations"]).items():
            if n > 1:
                errs.append(f"{s}: id box {k} trùng {n} lần")
        ims = {}
        for im in d["images"]:
            miss = [k for k in IMAGE_KEYS if k not in im]
            if miss:
                errs.append(f"{s}: ảnh {im.get('file_name')} thiếu trường {miss}")
                continue
            if im["source"] != source or im["split"] != ("test" if s == "test_eval" else s):
                errs.append(f"{s}: ảnh {im['file_name']} có source={im['source']!r}, split={im['split']!r}")
            if not all(isinstance(im[k], int) and im[k] > 0 for k in ("width", "height", "orig_width", "orig_height")):
                errs.append(f"{s}: ảnh {im['file_name']} có kích thước sai")
                continue
            if s != "test_eval":
                files[im["file_name"]] += 1
            ims[im["id"]] = im
        by = defaultdict(list)
        for a in d["annotations"]:
            miss = [k for k in ANN_KEYS if k not in a]
            if miss:
                errs.append(f"{s}: box id {a.get('id')} thiếu trường {miss}")
                continue
            im = ims.get(a["image_id"])
            if im is None:
                errs.append(f"{s}: box id {a['id']} trỏ tới ảnh {a['image_id']} không có")
                continue
            if a["category_id"] != PERSON_ID or a["iscrowd"] not in (0, 1):
                errs.append(f"{s}: box id {a['id']} có category_id={a['category_id']}, iscrowd={a['iscrowd']}")
            if a["vis"] not in VIS_LEVELS + (None,) or a["vis_alt"] not in VIS_LEVELS + (None,) or a["pose"] not in POSES + (None,):
                errs.append(f"{s}: box id {a['id']} có vis={a['vis']}, vis_alt={a['vis_alt']}, pose={a['pose']}")
            W, H = (im["width"], im["height"]) if coords in ("staged", "eval") else (im["orig_width"], im["orig_height"])
            b = a["bbox"]
            tol = 0.01
            if not _box_ok(b) or b[2] <= 0 or b[3] <= 0 or b[0] < -tol or b[1] < -tol or b[0] + b[2] > W + tol or b[1] + b[3] > H + tol:
                errs.append(f"{s}: box id {a['id']} {_r(b) if isinstance(b, (list, tuple)) else b} ra ngoài ảnh {W}x{H} hoặc hỏng")
                continue
            if coords == "orig" and min(b[2], b[3]) < P["min_side"] - 1e-6 and not {"manual_keep", "tiny_ignore"} & set(a["fix"]):
                errs.append(f"{s}: box id {a['id']} nhỏ hơn {P['min_side']} px")
            by[a["image_id"]].append(a)
        for iid, lst in by.items():
            act = [a for a in lst if not a["iscrowd"] and "manual_keep" not in a["fix"]]
            for i in range(len(act)):
                for j in range(i + 1, len(act)):
                    if _iou_ioa(act[i]["bbox"], act[j]["bbox"])[0] >= P["dup_iou"] - 1e-9:
                        errs.append(f"{s}: {ims[iid]['file_name']} còn hai box trùng (id {act[i]['id']}, {act[j]['id']})")
        if single_actor:
            for iid, im in ims.items():
                if im["tn"]:
                    continue
                act = [a for a in by.get(iid, []) if not a["iscrowd"]]
                n = len(act)
                kept = any("manual_keep" in a["fix"] for a in by.get(iid, [])) or all("multi_person" in a["fix"] for a in act)
                if not by.get(iid) or (n > 1 and not kept):
                    errs.append(f"{s}: {im['file_name']} có {n} box người (NOMAD: mỗi ảnh đúng một người)")
                elif n > 1 and not any("manual_keep" in a["fix"] for a in act):  # multi_person: các box không được chồng nhau
                    tol = 1e-6 if coords == "orig" else 0.01  # thu nhỏ ảnh + cắt mép làm IoU lệch rất ít
                    if any(_iou_ioa(x["bbox"], y["bbox"])[0] >= P["overlap_iou"] + tol for i, x in enumerate(act) for y in act[i + 1:]):
                        errs.append(f"{s}: {im['file_name']} giữ {n} box người chồng nhau (IoU ≥ {P['overlap_iou']})")
    if files:
        dup = [f for f, n in files.items() if n > 1]
        if dup:
            errs.append(f"{len(dup)} file ảnh có nhiều mục, ví dụ {dup[:3]}")
    if errs:
        raise RuntimeError(f"Nhãn {source} chưa sạch ({len(errs)} lỗi), ví dụ: {errs[:6]}. Đây là lỗi code sửa nhãn hoặc "
                           f"file sửa tay — gửi log cho nhóm, chưa dùng dữ liệu này.")


def gt_md5(d: dict) -> str:
    """md5 dạng chuẩn của một bộ nhãn test (id ảnh, file, id box, box làm tròn 0,01 px, iscrowd, vis, vis_alt, vis_raw, tư
    thế): mọi trường mà một bảng kết quả dùng (AP theo mức che khuất, theo 10 mức gốc NOMAD, theo tư thế)."""
    ims = sorted((im["id"], im["file_name"]) for im in d["images"])
    anns = sorted((a["id"], a["image_id"], tuple(round(float(v), 2) for v in a["bbox"]), int(a.get("iscrowd") or 0),
                   str(a.get("vis")), str(a.get("vis_alt")), str(a.get("vis_raw")), str(a.get("pose")))
                  for a in d["annotations"])
    return hashlib.md5(json.dumps([ims, anns]).encode()).hexdigest()


def geom_md5(d: dict) -> str:
    """md5 của phần nhãn mà model thật sự học: id ảnh, file, id box, box làm tròn 0,01 px, iscrowd. Không gồm che khuất và
    tư thế (không model nào học các trường này; quy tắc sửa nhãn có dùng che khuất thì kết quả đã hiện ở box/iscrowd)."""
    ims = sorted((im["id"], im["file_name"]) for im in d["images"])
    anns = sorted((a["id"], a["image_id"], tuple(round(float(v), 2) for v in a["bbox"]), int(a.get("iscrowd") or 0))
                  for a in d["annotations"])
    return hashlib.md5(json.dumps([ims, anns]).encode()).hexdigest()


def to_staged(d: dict) -> dict:
    """Nhãn theo toạ độ ảnh gốc -> toạ độ ảnh đã thu nhỏ (width/height của mục ảnh)."""
    ims = {im["id"]: im for im in d["images"]}
    anns = []
    for a in d["annotations"]:
        im = ims[a["image_id"]]
        sx, sy = im["width"] / im["orig_width"], im["height"] / im["orig_height"]
        x, y, w, h = a["bbox"]
        b = [x * sx, y * sy, max(0.0, min(w * sx, im["width"] - x * sx)), max(0.0, min(h * sy, im["height"] - y * sy))]
        anns.append({**a, "bbox": b, "area": b[2] * b[3]})
    return {"images": [dict(im) for im in d["images"]], "annotations": anns, "categories": CATEGORIES}


def to_eval(d: dict) -> dict:
    """Nhãn test theo toạ độ ảnh gốc, width/height = kích thước gốc (test_eval.json, dùng cho mọi phép đo trên test)."""
    return {"images": [{**im, "width": im["orig_width"], "height": im["orig_height"]} for im in d["images"]],
            "annotations": [dict(a) for a in d["annotations"]], "categories": CATEGORIES}


def label_summary_table(cnt: dict) -> list[list]:
    """{split: {quy tắc: số}} -> các dòng [quy tắc, train, val, test, mô tả] (bỏ quy tắc không có trường hợp nào)."""
    rows = []
    for rule, desc in FIX_RULES.items():
        vals = [int(cnt.get(s, {}).get(rule, 0)) for s in ("train", "val", "test")]
        if any(vals):
            rows.append([rule, *vals, desc])
    return rows


def print_label_summary(cnt: dict, title: str) -> None:
    rows = label_summary_table(cnt)
    if not rows:
        print(f"{title}: không có nhãn nào phải sửa.")
        return
    print(f"{title} (số box; số ảnh với missing_file, bad_image, size_mismatch, dup_id_ambiguous, dup_image, exclude_nobox, actor_mix, suspect_empty):")
    print(f"    {'quy tắc':<14}{'train':>8}{'val':>8}{'test':>8}  ý nghĩa")
    for r in rows:
        print(f"    {r[0]:<14}{r[1]:>8}{r[2]:>8}{r[3]:>8}  {r[4]}")


LOSS_RULES = ("exclude_nobox", "actor_mix", "size_mismatch", "dup_id_ambiguous")  # ảnh bị bỏ vì nhãn không dùng được
LABEL_LOSS_GATE = 0.10       # ảnh bị bỏ + ảnh có vùng bỏ qua quá 10 % một bộ -> dừng ở 01b (FA26_ALLOW_LABEL_LOSS=1 để chạy tiếp)
SIZE_MISMATCH_GATE = 0.005   # ảnh lệch kích thước quá 0,5 % -> lỗi hệ thống (vd. ảnh xoay EXIF), không phải lỗi lẻ tẻ


def label_quality(st) -> dict:
    """Số liệu chất lượng nhãn sau khi sửa (01b in ra, ghi vào báo cáo), và các ngưỡng dừng:
    - tỉ lệ ảnh mất vì nhãn (LOSS_RULES) + ảnh có vùng bỏ qua (không dùng để học) <= LABEL_LOSS_GATE;
    - tỉ lệ ảnh lệch kích thước <= SIZE_MISMATCH_GATE;
    - NOMAD: một actor chỉ nằm ở một split (FP: chỉ in số video có ở nhiều split, vì split là của tác giả);
    - bảng quy tắc x độ cao (NOMAD) để thấy lỗi nhãn có dồn vào độ cao nào không;
    - quy ước box: diện tích box (so với ảnh) của box che nhiều (vis <= 40) / box không che (vis = 100), cùng độ cao.
      Gần 1 = box vẽ cả người kể cả phần bị che; nhỏ hẳn = box chỉ phần nhìn thấy (ForestPersons theo bài báo)."""
    lab = st.labels()
    log = st.fix_log
    splits = ("train", "val", "test")
    n_img = sum(len(lab[s]["images"]) for s in splits)
    lost = Counter(e["rule"] for e in log if e.get("rule") in LOSS_RULES)
    ign_imgs = {(s, a["image_id"]) for s in splits for a in lab[s]["annotations"] if a.get("iscrowd")}
    total = n_img + sum(lost.values())
    out = {"n_images": n_img, "lost": dict(lost), "ignore_images": len(ign_imgs),
           "loss_rate": round((sum(lost.values()) + len(ign_imgs)) / max(1, total), 4),
           "size_mismatch_rate": round(lost.get("size_mismatch", 0) / max(1, total), 4)}
    seqs = {s: {im["seq"] for im in lab[s]["images"]} for s in splits}
    out["seq_in_many_splits"] = len((seqs["train"] & seqs["val"]) | (seqs["train"] & seqs["test"]) | (seqs["val"] & seqs["test"]))
    if st.dataset == "nomad":
        tab = defaultdict(Counter)
        for e in log:
            d = nomad_parse(e.get("file") or "")[1]
            if d and e.get("rule"):
                tab[e["rule"]][d] += 1
        out["rule_by_distance"] = {r: dict(sorted(c.items())) for r, c in sorted(tab.items())}
    conv = {}
    for s in splits:
        ims = {im["id"]: im for im in lab[s]["images"]}
        for a in lab[s]["annotations"]:
            im = ims[a["image_id"]]
            if a.get("iscrowd") or a.get("vis") is None:
                continue
            g = conv.setdefault(im.get("distance_m") or "all", {"low": [], "full": []})
            rel = a["bbox"][2] * a["bbox"][3] / max(1, im["width"] * im["height"])
            if a["vis"] <= 40:
                g["low"].append(rel)
            elif a["vis"] == 100:
                g["full"].append(rel)
    out["box_convention"] = {str(k): {"n_low": len(g["low"]), "n_full": len(g["full"]),
                                      "area_ratio_low_vs_full": round(float(np.median(g["low"]) / np.median(g["full"])), 3)
                                      if g["low"] and g["full"] else None} for k, g in sorted(conv.items(), key=lambda x: str(x[0]))}
    return out


def print_label_quality(q: dict, ds: str) -> None:
    print(f"    {ds}: ảnh bị bỏ vì nhãn {q['lost'] or 0}; ảnh có vùng bỏ qua (không dùng để học) {q['ignore_images']}; "
          f"tổng {100 * q['loss_rate']:.1f} % số ảnh (ngưỡng dừng {100 * LABEL_LOSS_GATE:.0f} %)")
    print(f"    {ds}: video/actor có ở nhiều split: {q['seq_in_many_splits']}")
    if q.get("rule_by_distance"):
        print("    quy tắc sửa nhãn theo độ cao (số trường hợp):")
        for r, c in q["rule_by_distance"].items():
            print(f"      {r:<18}" + "  ".join(f"{d} m: {v}" for d, v in c.items()))
    print("    quy ước box (diện tích box che nhiều vis<=40 / box không che vis=100; gần 1 = vẽ cả người, nhỏ hẳn = chỉ phần nhìn thấy):")
    for k, g in q["box_convention"].items():
        print(f"      {k if k == 'all' else k + ' m':<6} {g['area_ratio_low_vs_full']}  (n = {g['n_low']} / {g['n_full']})")


def check_label_quality(q: dict, ds: str) -> None:
    """Ngưỡng dừng của label_quality (01b)."""
    allow = os.environ.get("FA26_ALLOW_LABEL_LOSS") == "1"
    errs = []
    if q["size_mismatch_rate"] > SIZE_MISMATCH_GATE:
        errs.append(f"{100 * q['size_mismatch_rate']:.2f} % ảnh lệch kích thước giữa nhãn và file ảnh (quá "
                    f"{100 * SIZE_MISMATCH_GATE} %): lỗi hệ thống, ví dụ ảnh xoay theo EXIF hoặc nhầm bộ ảnh")
    if q["loss_rate"] > LABEL_LOSS_GATE:
        errs.append(f"{100 * q['loss_rate']:.1f} % ảnh bị bỏ hoặc có vùng bỏ qua vì nhãn (quá {100 * LABEL_LOSS_GATE:.0f} %): "
                    "xem label_review/ và events.csv, có thể quy tắc không hợp với nhãn thật")
    if ds == "nomad" and q["seq_in_many_splits"]:
        errs.append(f"{q['seq_in_many_splits']} actor có ở nhiều split (phải chia theo actor)")
    if errs:
        msg = f"{ds}: " + "; ".join(errs)
        if allow and not (ds == "nomad" and q["seq_in_many_splits"]):
            print("CẢNH BÁO (FA26_ALLOW_LABEL_LOSS=1, ghi vào báo cáo):", msg)
        else:
            raise RuntimeError(msg + ". Báo nhóm, chưa chạy 02-06 (đã xem và chấp nhận: đặt FA26_ALLOW_LABEL_LOSS=1).")


def pre_counts(events: list) -> dict:
    """Đếm {split: {quy tắc: số}} của các sửa đổi lúc stage (PRE_RULES) từ nhật ký."""
    out = defaultdict(Counter)
    for e in events:
        if e.get("rule") in PRE_RULES and e.get("split"):  # split None: ảnh của actor không có file nào (chỉ ở nhật ký)
            out[e["split"]][e["rule"]] += 1
    return out


def finalize_labels(out_root: Path, raw_splits: dict, *, source: str, single_actor: bool, meta: dict,
                    pre_log: list | None = None) -> dict:
    """Ghi nhãn của một lần stage: raw_*.json (chưa sửa) và STAGED.json TRƯỚC, rồi mới sửa nhãn: {train,val,test}.json
    (đã sửa, toạ độ ảnh nhỏ), test_eval.json (đã sửa, toạ độ gốc), label_fix_log.json, label_review/ (ảnh minh hoạ, events.csv).
    Lỗi ở bước sửa nhãn không làm mất lần stage (ảnh và nhãn gốc đã ghi; Staged tự tính lại nhãn sạch bằng code mới).
    pre_log: sửa đổi lúc stage (PRE_RULES) CỦA RIÊNG phần này, để cộng các phần không bị đếm trùng."""
    ann = Path(out_root) / "annotations"
    for s, d in raw_splits.items():
        save_json(d, ann / f"raw_{s}.json")
    pre_log = [e for e in (pre_log or []) if e.get("rule") in PRE_RULES]
    meta.update(label_schema=LABEL_SCHEMA, label_fix_version=LABEL_FIX_VERSIONS[source], fix_params=FIX_PARAMS,
                single_actor=single_actor, labels_ok=False)
    save_json(meta, Path(out_root) / "STAGED.json")
    save_json({"label_fix_version": LABEL_FIX_VERSIONS[source], "params": FIX_PARAMS, "rules": FIX_RULES, "counts": {},
               "events": pre_log}, Path(out_root) / "label_fix_log.json")
    try:
        clean, log, cnt = clean_labels(raw_splits, source=source, single_actor=single_actor)
        for s, c in pre_counts(pre_log).items():
            cnt.setdefault(s, {})
            for k, v in c.items():
                cnt[s][k] = cnt[s].get(k, 0) + v
        log = pre_log + log
        validate_labels(clean, source=source, single_actor=single_actor)
        staged = {s: to_staged(d) for s, d in clean.items()}
        validate_labels(staged, source=source, coords="staged", single_actor=single_actor)
        for s, d in staged.items():
            save_json(d, ann / f"{s}.json")
        save_json(to_eval(clean["test"]), ann / "test_eval.json")
        save_json({"label_fix_version": LABEL_FIX_VERSIONS[source], "params": FIX_PARAMS, "rules": FIX_RULES, "counts": cnt,
                   "events": log}, Path(out_root) / "label_fix_log.json")
        write_events_csv(log, Path(out_root) / "label_review" / "events.csv")
    except Exception as e:
        meta["label_clean_error"] = f"{type(e).__name__}: {str(e)[:500]}"
        save_json(meta, Path(out_root) / "STAGED.json")
        print(f"LỖI khi sửa nhãn {source}: {meta['label_clean_error']}\n  Ảnh và nhãn gốc (raw_*.json) đã ghi đủ: output này VẪN dùng "
              f"được, notebook 01a vẫn gộp (các ô sau trong lần chạy này có thể báo lỗi, không sao). Gửi log cho nhóm; sửa code xong, "
              f"các notebook sau tự tính lại nhãn sạch, không cần stage lại.")
        return {}
    try:
        draw_fix_review(out_root, raw_splits, staged, log)
    except Exception as e:  # ảnh minh hoạ chỉ để xem bằng mắt, lỗi vẽ không làm hỏng lần stage
        print(f"  (bỏ qua ảnh minh hoạ sửa nhãn: {type(e).__name__}: {e})")
    meta.update(labels_ok=True, label_fix_counts=cnt)
    save_json(meta, Path(out_root) / "STAGED.json")
    print_label_summary(cnt, f"Sửa nhãn {source} (ghi bảng này vào báo cáo; từng box trong label_fix_log.json và label_review/events.csv)")
    for s, d in staged.items():
        n_ign = sum(1 for a in d["annotations"] if a["iscrowd"])
        print(f"  {s}: {len(d['images'])} ảnh, {len(d['annotations'])} box" + (f" ({n_ign} box bỏ qua khi đo)" if n_ign else ""))
    return cnt


def draw_fix_review(out_root: Path, raw_splits: dict, staged: dict, log: list, per_rule: int = 6) -> list[Path]:
    """Ảnh minh hoạ các chỗ sửa nhãn (đỏ: box trước khi sửa, xanh: sau khi sửa), mỗi quy tắc một ảnh, tối đa per_rule ví dụ.

    Đọc ảnh đã thu nhỏ từ images_tar/<seq>.tar. Dùng để kiểm tra bằng mắt quy tắc có đúng không, rồi sửa tay nếu cần.
    """
    import tarfile

    from PIL import Image, ImageDraw

    rules = ("dup_image", "dup_image_conflict", "dup", "dup_conflict", "nested_ignore", "merge_parts", "multi_person",
             "ambiguous_ignore", "exclude_nobox", "suspect_nested", "suspect_overlap", "suspect_split", "suspect_empty", "clip",
             "outside", "tiny", "tiny_ignore", "actor_mix")
    anns, after_im = defaultdict(list), {}
    for s, d in staged.items():
        for im in d["images"]:
            after_im[im["file_name"]] = (s, im["id"])
        for a in d["annotations"]:
            anns[(s, a["image_id"])].append(a)
    by_file = {im["file_name"]: im for d in raw_splits.values() for im in d["images"]}
    out_dir = Path(out_root) / "label_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):  # chỉ xoá ảnh cũ; giữ events.csv vừa ghi
        old.unlink()
    made = []
    rng = random.Random(0)
    for rule in rules:
        ev = [e for e in log if e["rule"] == rule]
        if not ev:
            continue
        ev = sorted(ev, key=lambda e: (e["file"], str(e.get("src_ids"))))
        rng.shuffle(ev)
        tiles = []
        for e in ev[:per_rule * 3]:
            im = by_file.get(e["file"])
            if im is None:
                continue
            tar = Path(out_root) / "images_tar" / f"{safe_name(im['seq'])}.tar"
            if not tar.is_file():
                continue
            try:
                with tarfile.open(tar) as tf:
                    f = tf.extractfile(im["file_name"])
                    I = Image.open(io.BytesIO(f.read())).convert("RGB")
            except (KeyError, OSError, AttributeError):
                continue
            sx, sy = im["width"] / im["orig_width"], im["height"] / im["orig_height"]
            dr = ImageDraw.Draw(I)
            for a in anns.get(after_im.get(e["file"]), []):  # sau khi sửa: xanh = box người, vàng = bỏ qua khi đo
                x, y, w, h = a["bbox"]
                dr.rectangle([x - 2, y - 2, x + w + 2, y + h + 2], outline=(255, 255, 0) if a["iscrowd"] else (0, 255, 0), width=3)
            for b in e.get("before", []):  # các box của sự kiện này trước khi sửa: đỏ, vẽ đè lên
                if all(isinstance(v, (int, float)) for v in b):
                    dr.rectangle([b[0] * sx, b[1] * sy, (b[0] + b[2]) * sx, (b[1] + b[3]) * sy], outline=(255, 0, 0), width=2)
            dr.text((8, 8), f"{rule}: {e['file']}", fill=(255, 255, 0))
            I.thumbnail((640, 640))
            tiles.append(I)
            if len(tiles) >= per_rule:
                break
        if not tiles:
            continue
        cols = 3
        rows = math.ceil(len(tiles) / cols)
        tw, th = max(t.width for t in tiles), max(t.height for t in tiles)
        sheet = Image.new("RGB", (cols * tw, rows * th), (30, 30, 30))
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % cols) * tw, (k // cols) * th))
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{rule}.jpg"
        sheet.save(p, quality=85)
        made.append(p)
    if made:
        print(f"  Ảnh minh hoạ sửa nhãn (đỏ = trước, xanh = sau, vàng = bỏ qua khi đo): {[p.name for p in made]} trong label_review/")
    return made


def write_events_csv(log: list, path: Path) -> Path:
    """Mọi sự kiện sửa nhãn và nghi vấn thành một file CSV (mở bằng Excel/Sheets để duyệt và chọn mục sửa tay)."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rule", "meaning", "split", "file", "image_id", "src_ids", "before_xywh_orig", "after_xywh_orig", "note"])
        for e in log:
            w.writerow([e.get("rule"), FIX_RULES.get(e.get("rule"), ""), e.get("split"), e.get("file"), e.get("image_id"),
                        json.dumps(e.get("src_ids", [])), json.dumps(e.get("before", [])), json.dumps(e.get("after")),
                        e.get("note", "")])
    return path


def safe_name(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(x))


def tar_folder(src_dir: Path, rel_paths: list[str], tar_path: Path) -> int:
    """Gói các ảnh (giữ đường dẫn tương đối) vào một file .tar không nén.

    Output của notebook Kaggle chỉ giữ được khoảng 500 file, nên ảnh được gói theo video/actor thay vì để rời.
    """
    import tarfile

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as t:
        for r in rel_paths:
            t.add(str(Path(src_dir) / r), arcname=r)
    return tar_path.stat().st_size


def tar_append(tar_path: Path, items: list[tuple[Path, str]]) -> int:
    """Thêm (file, tên trong tar) vào cuối tar; lỗi giữa chừng thì cắt bỏ phần vừa thêm để tar cũ vẫn đọc được."""
    import tarfile

    tar_path = Path(tar_path)
    existed = tar_path.exists()
    t = tarfile.open(tar_path, "a" if existed else "w")
    start, n = t.offset, 0
    try:
        for src, arc in items:
            t.add(str(src), arcname=arc)
            n += Path(src).stat().st_size
    except BaseException:
        t.fileobj.close()
        t.closed = True
        if existed:
            with open(tar_path, "r+b") as f:
                f.truncate(start)
                f.seek(start)
                f.write(b"\0" * 1024)  # hai khối rỗng = kết thúc tar
        else:
            tar_path.unlink(missing_ok=True)
        raise
    t.close()
    return n


# ---------------------------------------------------------------- 2a. ForestPersons

FP_REPO = "etri/ForestPersons"
# Phiên bản (commit) của repo trên Hugging Face, đọc ngày 2026-10-04. Cố định để hai phần (và lần chạy lại) dùng cùng dữ liệu;
# annotations.zip từng được thay một lần (2025-05-16) mà không có ghi chú. None = bản mới nhất (main).
FP_REVISION = "56533206faf83aa424fd9ac6471f0b5ef23a7b37"


def fp_folder_of(file_name: str) -> str:
    p = file_name[len("images/"):] if file_name.startswith("images/") else file_name
    return p.split("/")[0] if "/" in p else "_root"


def fp_rel(file_name: str) -> str:
    return file_name[len("images/"):] if file_name.startswith("images/") else file_name


def fp_get_annotations(dst: Path, token: str | None = None, local_zip: str | None = None, revision: str | None = None) -> Path:
    """Tải và giải nén annotations.zip; trả về thư mục chứa train/val/test.json."""
    dst = Path(dst)
    if not local_zip:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()  # mỗi lần tải một thanh tiến độ (widget) sẽ làm notebook commit phình to
        local_zip = hf_hub_download(FP_REPO, "annotations.zip", repo_type="dataset", token=token, local_dir=dst / "dl",
                                    revision=revision)
    with zipfile.ZipFile(local_zip) as z:
        z.extractall(dst / "ann")
    found = {p.name: p for p in (dst / "ann").rglob("*.json")}
    for need in ("train.json", "val.json", "test.json"):
        assert need in found, f"Không thấy {need} trong annotations.zip: {list(found)}"
    return found["test.json"].parent


def fp_check_counts(ann_dir: Path) -> None:
    expect = {"train": (67686, 145816), "val": (18243, 37395), "test": (10553, 20867)}
    for s, (ni, na) in expect.items():
        d = load_json(Path(ann_dir) / f"{s}.json")
        ok = (len(d["images"]), len(d["annotations"])) == (ni, na)
        print(f"  {s}: {len(d['images'])} ảnh / {len(d['annotations'])} box — bài báo {ni} / {na} — {'KHỚP' if ok else 'LỆCH, ghi vào báo cáo'}")


def _hf_download_files(files: list[str], local_dir: Path, token: str | None, workers: int = 16,
                       revision: str | None = None, deadline: float | None = None) -> dict[str, str]:
    """Tải các file của ForestPersons; trả {file: lý do} cho file không tồn tại trên Hugging Face (404, bỏ qua được).

    Lỗi tạm (429, mạng, Hugging Face gián đoạn) thì chờ rồi thử lại tới khoảng 75 phút cho mỗi file. Lỗi quyền truy cập
    dừng ngay. deadline (mốc time.time()): quá mốc thì dừng chờ và báo DeadlineReached, không để Kaggle cắt ngang lúc 12 giờ.
    """
    from concurrent.futures import FIRST_COMPLETED, wait as _wait

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RemoteEntryNotFoundError, RepositoryNotFoundError
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()  # mỗi lần tải một thanh tiến độ (widget) sẽ làm notebook commit phình to hàng trăm MB
    missing: dict[str, str] = {}

    def one(f):
        for attempt in range(20):
            if deadline and time.time() > deadline:
                raise DeadlineReached("hết giờ của phiên khi đang tải ảnh ForestPersons")
            try:
                return hf_hub_download(FP_REPO, f, repo_type="dataset", token=token, local_dir=local_dir, revision=revision)
            except RemoteEntryNotFoundError as e:  # Hugging Face trả 404 thật cho file này: bỏ ảnh này, ghi lại
                missing[f] = f"không có trên Hugging Face ({type(e).__name__})"
                return None
            except (GatedRepoError, RepositoryNotFoundError):
                raise
            except Exception as e:  # 429 / mạng chập chờn / Hugging Face gián đoạn: chờ rồi thử lại
                if attempt == 19:
                    raise DownloadStalled(f"tải {f} lỗi 20 lần liên tiếp (khoảng 75 phút): {str(e)[:200]}") from e
                wait = min(300, 5 * 2**attempt)
                print(f"    tải {f} lỗi ({str(e)[:80]}), thử lại sau {wait}s")
                time.sleep(wait)

    stall_s = float(os.environ.get("FA26_STALL_MIN", 60)) * 60  # quá lâu không xong file nào: coi là treo
    ex = ThreadPoolExecutor(workers)
    pending = {ex.submit(one, f) for f in files}
    n_done, last_done = 0, time.time()

    def late() -> DeadlineReached:  # kèm tiến độ của video đang tải để bên gọi dự đoán đúng
        e = DeadlineReached("hết giờ của phiên khi đang tải ảnh ForestPersons")
        e.files_done, e.idle_s = n_done, time.time() - last_done
        return e

    try:
        while pending:
            timeout = max(1.0, stall_s - (time.time() - last_done))
            if deadline:
                timeout = min(timeout, max(1.0, deadline - time.time()))
            done, pending = _wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            for fu in done:
                if isinstance(fu.exception(), DeadlineReached):
                    raise late() from None
                if fu.exception():
                    raise fu.exception()
            if done:
                n_done, last_done = n_done + len(done), time.time()
            if pending and deadline and time.time() > deadline:
                raise late()
            if pending and time.time() - last_done >= stall_s:
                raise DownloadStalled(f"{stall_s / 60:.0f} phút không tải xong file nào")
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)  # bỏ các file chưa tải, không chờ luồng đang treo
        raise
    ex.shutdown(wait=True)
    return missing


def _size_check(jw, jh, ow: int, oh: int) -> tuple[str, float, float]:
    """So kích thước ảnh ghi trong nhãn (jw, jh) với ảnh thật (ow, oh): ("ok" | "rescale" | "mismatch", sx, sy).
    Cùng tỉ lệ (lệch ≤ 1 %): box co giãn theo (sx, sy). Xoay 90° hoặc khác tỉ lệ: không biết box nằm ở đâu -> bỏ ảnh."""
    if not (isinstance(jw, (int, float)) and isinstance(jh, (int, float)) and jw > 0 and jh > 0):
        return "ok", 1.0, 1.0
    if (round(jw), round(jh)) == (ow, oh):
        return "ok", 1.0, 1.0
    if (round(jw), round(jh)) != (oh, ow) and abs((jw / jh) / (ow / oh) - 1) <= 0.01:
        return "rescale", ow / jw, oh / jh
    return "mismatch", 1.0, 1.0


def _size_events(ims_json: list, sz_of, split_of, rel_of_fn) -> tuple[dict, list, set]:
    """Áp _size_check cho từng ảnh: trả về ({id: (sx, sy)} cần co giãn box, nhật ký rescale/size_mismatch, id ảnh bỏ)."""
    scale, ev, drop = {}, [], set()
    for im in ims_json:
        z = sz_of(im)
        if z is None:
            continue
        how, sx, sy = _size_check(im.get("width"), im.get("height"), z[0], z[1])
        if how == "ok":
            continue
        e = {"rule": "rescale" if how == "rescale" else "size_mismatch", "split": split_of(im), "file": rel_of_fn(im),
             "image_id": im["id"], "note": f"nhãn {im.get('width')}x{im.get('height')}, ảnh thật {z[0]}x{z[1]}"}
        ev.append(e)
        if how == "rescale":
            scale[im["id"]] = (sx, sy)
        else:
            drop.add(im["id"])
    return scale, ev, drop


def _unique_ids(raw: dict) -> tuple[list, dict]:
    """Id ảnh hoặc id box bị trùng trong một split của file nhãn gốc -> cấp id mới, cố định (mọi phần đọc cùng một file
    nhãn đầy đủ nên cấp giống nhau). Box trỏ tới id ảnh bị trùng gắn vào mục ảnh đầu tiên mang id đó (không xác định được
    hơn). Mỗi box nhận src_id = id trong file gốc. Trả về (nhật ký, đếm {split: Counter})."""
    log, cnt = [], {s: Counter() for s in raw}
    for s, d in raw.items():
        by_id = defaultdict(set)
        for im in d["images"]:
            by_id[im.get("id")].add(im.get("file_name"))
        amb = {k for k, fs in by_id.items() if k is not None and len(fs) > 1}
        if amb:  # một id cho nhiều file khác nhau: box trỏ tới id đó không biết thuộc ảnh nào -> bỏ các ảnh này
            for im in d["images"]:
                if im.get("id") in amb:
                    log.append({"rule": "dup_id_ambiguous", "split": s, "file": im.get("file_name"), "image_id": im.get("id"),
                                "note": f"id ảnh {im.get('id')} dùng cho {len(by_id[im['id']])} file khác nhau"})
                    cnt[s]["dup_id_ambiguous"] += 1
            n_img = sum(1 for im in d["images"] if im.get("id") in amb)
            if n_img > max(10, 0.001 * len(d["images"])):
                raise RuntimeError(f"{s}: {n_img} ảnh dùng chung id với file khác trong file nhãn gốc — không ghép được box với "
                                   f"ảnh. File nhãn khác dạng mong đợi: gửi log cho nhóm.")
            d["images"] = [im for im in d["images"] if im.get("id") not in amb]
            d["annotations"] = [a for a in d["annotations"] if a.get("image_id") not in amb]
        ints = [im["id"] for im in d["images"] if isinstance(im.get("id"), int)]
        nxt, seen = max(ints + [0]) + 1, set()
        for im in d["images"]:
            if im.get("id") in seen or im.get("id") is None:
                log.append({"rule": "dup_id", "split": s, "file": im.get("file_name"), "image_id": nxt,
                            "note": f"id ảnh {im.get('id')} trùng -> {nxt}"})
                cnt[s]["dup_id"] += 1
                im["id"] = nxt
                nxt += 1
            seen.add(im["id"])
        ints = [a["id"] for a in d["annotations"] if isinstance(a.get("id"), int)]
        nxt, seen = max(ints + [0]) + 1, set()
        name = {im["id"]: im.get("file_name") for im in d["images"]}
        for a in d["annotations"]:
            a["src_id"] = a.get("id")
            v = a.get("id")
            if v in seen or not isinstance(v, int) or isinstance(v, bool) or v < 1:  # id box 0: pycocotools đếm sai
                log.append({"rule": "dup_id", "split": s, "file": name.get(a.get("image_id")), "image_id": a.get("image_id"),
                            "note": f"id box {a.get('id')} trùng -> {nxt}"})
                cnt[s]["dup_id"] += 1
                a["id"] = nxt
                nxt += 1
            seen.add(a["id"])
    return log, cnt


def fp_vis_check(values, vis_map: dict | None = None):
    """Kiểm tra giá trị gốc của trường che khuất ForestPersons -> hàm giá trị gốc -> mức 20/40/70/100.

    Bài báo: 4 mức 20/40/70/100. Chấp nhận 20/40/70/100 hoặc 0,2/0,4/0,7/1,0; giá trị khác (vd. mã 1..4 hay chữ) thì
    dừng và yêu cầu khai báo VIS_MAP, thay vì đoán sai mà không báo.
    """
    values = list(values)
    cnt = Counter(str(v) for v in values if v is not None and str(v).strip() != "")
    n_missing = len(values) - sum(cnt.values())
    print("  giá trị che khuất gốc (giá trị: số box):", cnt.most_common(12),
          f"; {n_missing} box không có giá trị" if n_missing else "")
    if vis_map:
        m = {str(k): int(v) for k, v in vis_map.items()}
        bad = sorted(k for k in cnt if k not in m or m[k] not in VIS_LEVELS)
        if bad:
            raise RuntimeError(f"VIS_MAP thiếu hoặc sai cho các giá trị gốc {bad[:12]} (mỗi giá trị phải ứng với 20/40/70/100)")
        return lambda v: m.get(str(v))
    nums = set()
    for k in cnt:
        try:
            nums.add(float(k))
        except ValueError:
            nums.add(float("nan"))
    pct = all(any(abs(x - L) < 1e-6 for L in VIS_LEVELS) for x in nums)
    frac = all(any(abs(x * 100 - L) < 1e-6 for L in VIS_LEVELS) for x in nums)
    if not nums or not (pct or frac):
        raise RuntimeError(f"Giá trị che khuất gốc {sorted(cnt)[:12]} không phải 20/40/70/100 như bài báo. Xem dòng "
                           f"'giá trị che khuất gốc' ngay phía trên, rồi khai báo VIS_MAP = {{giá trị gốc: 20|40|70|100}} "
                           f"ở cell 3 (Cấu hình) và chạy lại.")
    return _norm_vis_fp


def _progress(cb, **row) -> None:
    """Gọi callback tiến độ (vd. DataRun.log): một điểm trên biểu đồ. Lỗi của callback không bao giờ làm dừng việc tạo dữ liệu."""
    if cb is None:
        return
    try:
        cb({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if v is not None})
    except Exception as e:
        print(f"  (bỏ qua ghi tiến độ: {type(e).__name__}: {str(e)[:150]})")


def fp_stage(out_root, *, token: str | None = None, src_root: str | None = None, n_parts: int = 1, part_index: int = 0,
             max_side: int = IMG_SIDE, quality: int = 90, vis_key: str | None = None, pose_key: str | None = None,
             max_output_gb: float = 18.0, limit_folders: int | None = None, revision: str | None = FP_REVISION,
             vis_map: dict | None = None, max_hours: float = 11.0, t_start: float | None = None,
             videos: str | None = None, progress=None) -> dict:
    """Stage ForestPersons vào out_root (mặc định /kaggle/working -> thành output của notebook).

    Hai nguồn: src_root (đã có sẵn bản gốc: images/ + annotations.zip hoặc annotations/*.json) hoặc tải từ Hugging Face.
    Ảnh xử lý theo từng thư mục (video) rồi xoá bản gốc, nên ổ đĩa chỉ cần chứa một thư mục mỗi lúc.
    n_parts/part_index: chia theo video thành các phần (mặc định 2), mỗi phần một dataset.
    videos: "" = mọi video của phần; "61-120" = chỉ các video thứ 61..120 (đánh số từ 1 theo danh sách video của phần,
      đã sắp xếp) — để chạy tiếp phần còn lại sau một lần dừng sớm.
    max_output_gb (GiB): ngưỡng an toàn dưới giới hạn 20 GB của /kaggle/working.
    revision: commit của repo Hugging Face (FP_REVISION); mọi phần phải dùng cùng một commit.
    Dừng gọn (không mất phần đã xong): trước mỗi video, nếu làm thêm video đó dự kiến quá max_hours giờ hoặc quá
      max_output_gb; khi đang tải mà quá max_hours + 0,5 giờ; khi tải bị treo; khi một video có quá 5 % ảnh hỏng hoặc không
      tải được; hoặc khi gặp lỗi bất kỳ trong một video. Video đang dở bị bỏ; STAGED.json ghi video đã xong (folders_done) và
      chuỗi VIDEOS còn lại (remaining) để chạy tiếp ở notebook mới.
    Ảnh không tải được (404) hoặc không đọc được bị bỏ và ghi vào STAGED.json (skipped_images).
    progress: hàm nhận một dict sau mỗi video (vd. DataRun.log để vẽ biểu đồ trên wandb); lỗi của nó không làm dừng stage.
    Nhãn được đổi sang bộ trường chung (giống NOMAD) và sửa lỗi bằng clean_labels() (xem FIX_RULES); nhãn gốc giữ ở
    annotations/raw_*.json, nhật ký sửa ở label_fix_log.json.
    """
    t_start = t_start or time.time()
    deadline = t_start + (max_hours + 0.5) * 3600
    out_root = Path(out_root)
    shutil.rmtree(out_root / "images_tar", ignore_errors=True)  # bỏ tar của lần chạy trước (nếu có) trong cùng output
    work = SCRATCH / "fp_stage"
    work.mkdir(parents=True, exist_ok=True)
    if src_root:
        src_root = Path(src_root)
        zips = [p for p in walk_files(src_root, (".zip",)) if p.name == "annotations.zip"]
        ann_dir = fp_get_annotations(work, local_zip=str(zips[0])) if zips else \
            next(p for p in walk_files(src_root, (".json",)) if p.name == "test.json").parent
    else:
        ann_dir = fp_get_annotations(work, token=token, revision=revision)
    print("Bước 1 — kiểm tra số lượng:")
    fp_check_counts(ann_dir)
    ann_sha256 = {s: hashlib.sha256((ann_dir / f"{s}.json").read_bytes()).hexdigest() for s in ("train", "val", "test")}
    raw = {s: load_json(ann_dir / f"{s}.json") for s in ("train", "val", "test")}
    pre_log, _ = _unique_ids(raw)  # id trùng trong file nhãn gốc -> id mới, cố định ở mọi phần
    all_anns = [a for s in raw.values() for a in s["annotations"]]
    lifted = _lift_box_attributes(all_anns)
    if lifted:
        print(f"  thuộc tính box nằm trong trường 'attributes': {lifted} -> đọc từ đó")
    vis_key = vis_key or guess_attr_key(all_anns, ("visib", "occlu", "vis"))
    pose_key = pose_key or guess_attr_key(all_anns, ("pose", "posture"))
    if not vis_key or not pose_key:  # dự phòng: mức che khuất / tư thế ghi trong tên category
        cat_vis, cat_pose = _fp_cat_attrs(raw)
        for a in all_anns:
            if not vis_key and cat_vis:
                a["cat_vis"] = cat_vis.get(a.get("category_id"))
            if not pose_key and cat_pose:
                a["cat_pose"] = cat_pose.get(a.get("category_id"))
        if not vis_key and cat_vis:
            vis_key = "cat_vis"
            print(f"  mức che khuất lấy từ tên category: {cat_vis}")
        if not pose_key and cat_pose:
            pose_key = "cat_pose"
            print(f"  tư thế lấy từ tên category: {cat_pose}")
    print(f"Trường che khuất = {vis_key!r}, trường tư thế = {pose_key!r}")
    if not vis_key:
        std = {"id", "image_id", "category_id", "bbox", "area", "iscrowd", "segmentation"}
        extra = sorted({k for a in all_anns[:5000] for k in a} - std)
        raise RuntimeError(f"Không tìm thấy mức che khuất trong nhãn ForestPersons. Trường box: {extra}; ví dụ box: "
                           f"{str(all_anns[0])[:400] if all_anns else None}; categories: {str(raw['test'].get('categories'))[:600]}. "
                           f"Gửi nguyên log này cho nhóm.")
    vis_fn = fp_vis_check([a.get(vis_key) for a in all_anns], vis_map)
    if pose_key:
        poses = Counter(_norm_pose(a.get(pose_key)) for a in all_anns)
        print("  tư thế (sau chuẩn hoá):", dict(poses.most_common(8)))
        if set(poses) - set(POSES):
            print("  CẢNH BÁO: có giá trị tư thế ngoài standing/sitting/lying (thành None) — ghi vào báo cáo, kiểm tra lại pose_key.")
    img_keys = Counter(k for d in raw.values() for im in d["images"][:5000] for k in im)
    attr_pats = (("location", ("locat", "place", "site")), ("weather", ("weather",)), ("season", ("season",)))
    attr_key = {t: next((k for k in sorted(img_keys) if any(p in k.lower() for p in pats)), None) for t, pats in attr_pats}
    print(f"Trường ảnh dùng cho location/weather/season: {attr_key}")
    # ảnh không có trường đó nhưng box có (vd. trong 'attributes'): lấy giá trị của box đầu tiên trong ảnh
    box_keys = Counter(k for a in all_anns[:5000] for k in a)
    box_attr_key = {t: next((k for k in sorted(box_keys) if any(p in k.lower() for p in pats)), None)
                    for t, pats in attr_pats if not attr_key[t]}
    box_attr = defaultdict(dict)
    if any(box_attr_key.values()):
        print(f"  lấy từ box: {box_attr_key}")
        for s, d in raw.items():
            for a in d["annotations"]:
                for t, k in box_attr_key.items():
                    if k and a.get(k) not in (None, "") and t not in box_attr[(s, a.get("image_id"))]:
                        box_attr[(s, a.get("image_id"))][t] = str(a[k]).strip()
    cats = raw["test"]["categories"]
    person_ids = {c["id"] for c in cats if "person" in str(c.get("name", "")).lower()} or {c["id"] for c in cats}
    print(f"categories gốc = {cats} -> dùng id {person_ids} làm person, chuẩn hoá thành {PERSON_ID}")

    # Danh sách ảnh thật của nguồn, dạng "images/<video>/<file>.jpg". file_name trong json có thể thiếu thư mục video,
    # nên vị trí từng ảnh (và video của nó) lấy từ danh sách này, tra theo tên file khi cần.
    if src_root:
        base = src_root / "images" if (src_root / "images").exists() else src_root
        src_files = ["images/" + p.relative_to(base).as_posix() for p in walk_files(base, (".jpg", ".jpeg", ".png"))]
    else:
        from huggingface_hub import HfApi

        src_files = [f for f in HfApi(token=token).list_repo_files(FP_REPO, repo_type="dataset", revision=revision)
                     if f.startswith("images/")]
        print(f"Hugging Face ({FP_REPO}@{(revision or 'main')[:8]}) có {len(src_files)} file ảnh")
    src_set = set(src_files)
    by_base = defaultdict(list)
    for f in src_files:
        by_base[f.rsplit("/", 1)[-1]].append(f)

    def locate(im) -> str | None:
        f = "images/" + fp_rel(im["file_name"])
        if f in src_set:
            return f
        c = by_base.get(f.rsplit("/", 1)[-1], [])
        return c[0] if len(c) == 1 else None

    # Khoá (split, id): không giả định image_id duy nhất giữa train/val/test.
    src_of, lost = {}, []
    for s in raw:
        for im in raw[s]["images"]:
            f = locate(im)
            if f is None:
                lost.append((s, im))
            else:
                src_of[(s, im["id"])] = f
    n_all = sum(len(d["images"]) for d in raw.values())
    if lost:
        print(f"  {len(lost)} ảnh có trong file nhãn nhưng không có (hoặc trùng tên) trong nguồn ảnh, ví dụ "
              f"{[im['file_name'] for _, im in lost[:5]]} -> bỏ các ảnh này (quy tắc missing_file)")
        if len(lost) > max(10, 0.005 * n_all):
            raise RuntimeError(f"{len(lost)}/{n_all} ảnh trong nhãn không có file: nguồn ảnh hoặc phiên bản (REVISION) không "
                               f"khớp file nhãn, không phải lỗi lẻ tẻ. Gửi log cho nhóm.")
        for s, im in lost:  # ảnh không có file thì không thuộc phần nào: chỉ dataset "chủ" giữ dòng này (xem owner)
            pre_log.append({"rule": "missing_file", "split": s, "file": im["file_name"], "image_id": im["id"]})
    rel_of = {k: v[len("images/"):] for k, v in src_of.items()}  # file_name đã stage = đường dẫn thật "<video>/<ảnh>"
    folder_of = {k: fp_folder_of(v) for k, v in src_of.items()}
    folders = sorted(set(folder_of.values()))
    if limit_folders:  # chỉ để chạy thử: mỗi phần lấy limit_folders video đầu (như nhau ở mọi phần)
        folders = [f for p in range(n_parts) for f in [x for x in folders if stable_bucket(x, n_parts) == p][:limit_folders]]
        folders.sort()
    part_folders = [f for f in folders if stable_bucket(f, n_parts) == part_index]
    spec = (videos or "").replace("–", "-").replace("—", "-").replace(" ", "")
    n_pf = len(part_folders)
    if spec:
        if not re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", spec) or any(int(a) > int(b) for a, b in re.findall(r"(\d+)-(\d+)", spec)):
            raise ValueError(f'VIDEOS = "{videos}" sai dạng: chỉ gồm số, "-" và ",", vd. "61-120" (để trống = cả phần)')
        want = parse_actor_spec(spec, list(range(1, 10**6)))
        if not want or want[-1] > n_pf or want[0] < 1:
            raise ValueError(f'VIDEOS = "{videos}": phần {part_index} (N_PARTS = {n_parts}) chỉ có video 1-{n_pf}')
    else:
        want = list(range(1, n_pf + 1))
    mine = [part_folders[i - 1] for i in want]
    owner = False  # dataset giữ các dòng nhật ký không thuộc video nào: phần 0 có video 1 của phần (đặt lại ở cuối)
    print(f"{len(folders)} thư mục (video); phần {part_index}/{n_parts} có {n_pf} video; lần chạy này làm {len(mine)} video"
          + (f' (VIDEOS = "{spec}")' if spec else ""))

    by_folder = defaultdict(list)
    for s in raw:
        for im in raw[s]["images"]:
            if (s, im["id"]) in folder_of:
                by_folder[folder_of[(s, im["id"])]].append((s, im))
    seq_of = {k: safe_name(v) for k, v in folder_of.items()}
    ids_all = {s: {im["id"] for im in raw[s]["images"]} for s in raw}

    def fp_common(sz: dict, folders=None) -> tuple[dict, list]:
        """Nhãn ForestPersons -> bộ trường chung, toạ độ gốc. sz: (split, id) -> (orig_w, orig_h, new_w, new_h).
        Trả về (splits, nhật ký cat/dangling của phần này; dangling chỉ phần 0 ghi vì box đó không thuộc phần nào)."""
        out, ev = {}, []
        for s in ("train", "val", "test"):
            mine_ims = [im for im in raw[s]["images"] if (s, im["id"]) in sz
                        and (folders is None or folder_of[(s, im["id"])] in folders)]
            scale, sev, drop = _size_events(mine_ims, lambda im: sz[(s, im["id"])], lambda im: s,
                                            lambda im: rel_of[(s, im["id"])])
            ev += sev
            ims = []
            for im in mine_ims:
                k = (s, im["id"])
                if im["id"] in drop:
                    continue
                ow, oh, nw, nh = sz[k]
                ims.append({"id": im["id"], "file_name": rel_of[k], "width": nw, "height": nh, "orig_width": ow,
                            "orig_height": oh, "source": "fp", "seq": seq_of[k], "split": s, "distance_m": None,
                            "actor": None, "tn": False,
                            **{t: (str(im[key]).strip() if key and im.get(key) is not None
                                   else box_attr.get(k, {}).get(t)) for t, key in attr_key.items()}})
            here = {im["id"] for im in ims}
            fname = {im["id"]: im["file_name"] for im in ims}
            anns = []
            for a in raw[s]["annotations"]:
                if a.get("image_id") not in ids_all[s]:
                    if owner and folders is not None:
                        ev.append({"rule": "dangling", "split": s, "file": None, "image_id": a.get("image_id"),
                                   "src_ids": [a.get("src_id", a.get("id"))], "before": [_r(a.get("bbox"))]})
                    continue
                if a["image_id"] not in here:
                    continue
                if a.get("category_id") not in person_ids:
                    ev.append({"rule": "cat", "split": s, "file": fname[a["image_id"]], "image_id": a["image_id"],
                               "src_ids": [a.get("src_id", a["id"])], "before": [_r(a.get("bbox"))],
                               "note": f"category_id {a.get('category_id')}"})
                    continue
                v = a.get(vis_key)
                bb = list(a["bbox"]) if isinstance(a.get("bbox"), (list, tuple)) else a.get("bbox")
                if a["image_id"] in scale and _box_ok(bb):
                    sx, sy = scale[a["image_id"]]
                    bb = [bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy]
                anns.append({"id": a["id"], "image_id": a["image_id"], "category_id": PERSON_ID, "bbox": bb,
                             "area": None, "iscrowd": 1 if a.get("iscrowd") else 0, "vis": vis_fn(v), "vis_alt": vis_fn(v),
                             "vis_raw": v, "pose": _norm_pose(a.get(pose_key)) if pose_key else None,
                             "src_id": a.get("src_id", a["id"]), "fix": []})
            out[s] = {"images": ims, "annotations": anns, "categories": CATEGORIES}
        return out, ev

    # Xem trước (theo kích thước ghi trong file nhãn, cả bộ): bao nhiêu nhãn sẽ phải sửa — ghi nhanh vào log từ đầu.
    sz_json = {k: (int(im["width"]), int(im["height"]), *new_size(int(im["width"]), int(im["height"]), max_side))
               for s in raw for im in raw[s]["images"] if (k := (s, im["id"])) in src_of
               and isinstance(im.get("width"), (int, float)) and isinstance(im.get("height"), (int, float))
               and im["width"] > 0 and im["height"] > 0}
    # chạy thật quy tắc sửa nhãn + hậu kiểm TRƯỚC khi tải ảnh: lỗi code lộ ra ngay, không phải sau nhiều giờ tải
    prev_clean, _, prev = clean_labels(fp_common(sz_json)[0], source="fp")
    validate_labels(prev_clean, source="fp")
    print_label_summary(prev, "Xem trước nhãn ForestPersons cần sửa (cả bộ, theo kích thước trong file nhãn)")

    sizes: dict[str, dict[int, tuple[int, int, int, int]]] = {s: {} for s in raw}
    skipped: list[dict] = []
    total_bytes, done, t0 = 0, 0, time.time()
    planned = sum(len(by_folder[f]) for f in mine)
    folders_done: list[str] = []
    stopped = None
    cap = max_output_gb * 2**30

    def budget_stop(n_next: int) -> str | None:
        """Trước khi làm một video n_next ảnh: còn kịp giờ và còn chỗ trong output không (dự đoán theo tốc độ đến lúc này)."""
        now = time.time()
        if now > t_start + max_hours * 3600:
            return f"đã chạy {(now - t_start) / 3600:.1f} giờ (giới hạn {max_hours:g} giờ)"
        if not done:
            return None
        est_s, est_b = (now - t0) / done * n_next * 1.3, total_bytes / done * n_next * 1.3
        if now + est_s > t_start + max_hours * 3600:
            return f"sắp hết giờ: đã chạy {(now - t_start) / 3600:.1f} giờ, video tiếp theo dự kiến {est_s / 60:.0f} phút"
        if total_bytes + est_b > cap:
            return f"output sắp đầy: {total_bytes / 2**30:.1f} GB, ngưỡng {max_output_gb:g} GB"
        return None

    stop_kind = None  # "time" | "output" | "network" | "error": notebook 00 chỉ khuyên đợi khi là lỗi mạng hoặc lỗi
    _progress(progress, videos_done=0, videos_total=len(mine), images_done=0, images_total=planned, output_gb=0.0,
              hours=(time.time() - t_start) / 3600, skipped_images=0)
    for k, folder in enumerate(mine):
        pairs = by_folder[folder]
        stopped = budget_stop(len(pairs))
        if stopped:
            stop_kind = "output" if stopped.startswith("output") else "time"
            break
        tar_path = out_root / "images_tar" / f"{safe_name(folder)}.tar"
        v_sizes, v_skip, v_bytes = {}, [], 0
        try:
            bad: dict[tuple, str] = {}  # (split, id) -> lý do bỏ ảnh
            if src_root:
                local = {(s, im["id"]): base / src_of[(s, im["id"])][len("images/"):] for s, im in pairs}
            else:
                miss = _hf_download_files(sorted({src_of[(s, im["id"])] for s, im in pairs}), work / "raw", token,
                                          revision=revision, deadline=deadline)
                local = {(s, im["id"]): work / "raw" / src_of[(s, im["id"])] for s, im in pairs}
                bad.update({(s, im["id"]): miss[src_of[(s, im["id"])]] for s, im in pairs if src_of[(s, im["id"])] in miss})
            tmp_out = work / "out"
            jobs = list({str(tmp_out / rel_of[(s, im["id"])]): (str(local[(s, im["id"])]), str(tmp_out / rel_of[(s, im["id"])]),
                                                                 max_side, quality)
                         for s, im in pairs if (s, im["id"]) not in bad}.values())  # một file ảnh chỉ xử lý một lần
            by_dst = {r[0]: r for r in resize_many(jobs)}
            ok_names = []
            for s, im in pairs:
                if (s, im["id"]) in bad:
                    continue
                _, ow, oh, nw, nh, nb, err = by_dst[str(tmp_out / rel_of[(s, im["id"])])]
                if err:
                    bad[(s, im["id"])] = f"không đọc được ảnh ({err})"
                    continue
                v_sizes[(s, im["id"])] = (ow, oh, nw, nh)
                if rel_of[(s, im["id"])] not in ok_names:
                    v_bytes += nb
                    ok_names.append(rel_of[(s, im["id"])])
            if len(bad) > max(3, MAX_SKIP_FRAC * len(pairs)):
                raise RuntimeError(f"video {folder}: {len(bad)}/{len(pairs)} ảnh hỏng hoặc không tải được — có thể là lỗi mạng "
                                   f"hoặc Hugging Face, không phải lỗi từng ảnh")
            for (s, iid), why in bad.items():
                f = src_of[(s, iid)]
                print(f"  BỎ ẢNH {f} ({s}): {why}")
                v_skip.append({"split": s, "id": iid, "file": f, "reason": why})
            tar_folder(tmp_out, ok_names, tar_path)
        except DeadlineReached:
            stopped, stop_kind = f"hết {max_hours + 0.5:g} giờ khi đang tải video {k + 1}/{len(mine)}", "time"
        except DownloadStalled as e:
            stopped, stop_kind = f"tải bị treo ở video {k + 1}/{len(mine)} (Hugging Face hoặc mạng): {e}", "network"
        except Exception as e:  # lỗi bất kỳ trong một video: giữ phần đã xong, không để cả lần chạy hỏng
            stopped, stop_kind = f"lỗi ở video {k + 1}/{len(mine)} ({folder}): {type(e).__name__}: {str(e)[:300]}", "error"
        shutil.rmtree(work / "out", ignore_errors=True)
        if not src_root:
            shutil.rmtree(work / "raw", ignore_errors=True)
        if stopped:
            tar_path.unlink(missing_ok=True)  # video đang dở: bỏ hẳn, lần chạy tiếp làm lại từ đầu video này
            break
        for (s, iid), v in v_sizes.items():
            sizes[s][iid] = v
        skipped += v_skip
        total_bytes += v_bytes
        done += len(pairs)
        folders_done.append(folder)
        if k % 10 == 0 or k == len(mine) - 1:
            print(f"  [{k + 1}/{len(mine)}] {done}/{planned} ảnh, {total_bytes / 2**30:.2f} GB, "
                  f"{(time.time() - t_start) / 3600:.2f} giờ từ đầu phiên")
        save_json({"folders_done": len(folders_done), "of": len(mine), "gb": round(total_bytes / 2**30, 2),
                   "hours": round((time.time() - t_start) / 3600, 2)}, out_root / "stage_progress.json")
        el = time.time() - t0
        _progress(progress, videos_done=len(folders_done), videos_total=len(mine), images_done=done, images_total=planned,
                  output_gb=total_bytes / 2**30, hours=(time.time() - t_start) / 3600, images_per_min=done / max(1e-9, el / 60),
                  skipped_images=len(skipped), eta_hours=(planned - done) * el / max(1, done) / 3600)

    idx_of = {f: i + 1 for i, f in enumerate(part_folders)}
    remaining = ranges_str(idx_of[f] for f in mine if f not in set(folders_done))
    if stopped:
        print(f"DỪNG GỌN vì {stopped}. Đã xong {len(folders_done)}/{len(mine)} video; phần đã xong vẫn ghi đủ nhãn bên dưới.")
    if skipped:
        print(f"Đã bỏ {len(skipped)} ảnh hỏng hoặc không tải được (ghi trong STAGED.json, mục skipped_images; ghi vào báo cáo).")
    done_set = set(folders_done)
    owner = part_index == 0 and bool(part_folders) and part_folders[0] in done_set
    sz = {(s, iid): v for s in sizes for iid, v in sizes[s].items()}
    raw_common, conv_log = fp_common(sz, folders=done_set)
    files_here = {rel_of[k] for k in rel_of if folder_of[k] in done_set}
    # dup_id tính trên cả file nhãn: mỗi dataset chỉ giữ dòng của ảnh thuộc mình (missing_file, dup_id_ambiguous: dataset chủ)
    base_here = {f.rsplit("/", 1)[-1] for f in files_here}
    pre_log = [e for e in pre_log if (owner if e["rule"] in ("missing_file", "dup_id_ambiguous")
                                      else e.get("file") in files_here or e.get("file") in base_here)]
    pre_log += conv_log
    pre_log += [{"rule": "bad_image", "split": k["split"], "file": k["file"][len("images/"):], "image_id": k["id"],
                 "note": k["reason"]} for k in skipped]
    done_idx = [idx_of[f] for f in folders_done]
    name = None
    if folders_done:
        name = f"fa26-forestpersons-p{part_index}" + ("" if len(folders_done) == n_pf else
                                                       f"-v{min(done_idx):03d}-{max(done_idx):03d}")
    ex = next((im for im in raw_common["test"]["images"]), None)
    meta = {"dataset": "fp", "stage_version": STAGE_VERSION, "code_md5": code_md5(), "n_parts": n_parts,
            "part_index": part_index, "max_side": max_side, "quality": quality, "vis_map": vis_map,
            "skipped_images": skipped, "hf_revision": None if src_root else (revision or "main"),
            "vis_key": vis_key, "pose_key": pose_key, "orig_person_ids": sorted(person_ids, key=str),
            "box_convention": "visible", "vis_scheme": "ForestPersons 4 mức 20/40/70/100 (gốc)",
            "example_size": [ex["orig_width"], ex["orig_height"], ex["width"], ex["height"]] if ex else None,
            "n_folders": len(folders_done), "gb": round(total_bytes / 2**30, 2), "created": time.strftime("%Y-%m-%d %H:%M"),
            "ann_sha256": ann_sha256, "videos": spec, "folders_all": folders, "part_folders": part_folders,
            "folders_done": folders_done, "remaining": remaining, "stopped": stopped, "stop_kind": stop_kind, "dataset_name": name}
    finalize_labels(out_root, raw_common, source="fp", single_actor=False, meta=meta, pre_log=pre_log)
    print("Xong:", json.dumps({k: v for k, v in meta.items() if k not in ("label_fix_counts", "skipped_images", "folders_all",
                                                                         "part_folders", "folders_done")}, ensure_ascii=False))
    return meta


# ---------------------------------------------------------------- 2a'. Đối chiếu báo cáo rà soát ForestPersons của nhóm

FP_AUDIT_FILE = "fa26_fp_audit.json"  # report.md của nhóm đã chuyển sang JSON; đặt cạnh fa26_common.py (tuỳ chọn)
FP_AUDIT_PAIR_CODES = ("near_duplicate_boxes", "duplicate_bbox_different_category", "duplicate_bbox_same_category")


def load_fp_audit(path=None) -> dict | None:
    """Đọc fa26_fp_audit.json (cạnh fa26_common.py trong dataset fa26ai71-code, hoặc biến FA26_FP_AUDIT). Không có thì None."""
    for c in (path, os.environ.get("FA26_FP_AUDIT"), Path(__file__).with_name(FP_AUDIT_FILE)):
        if c and Path(c).is_file():
            return {**load_json(c), "_path": str(c)}
    return None


def fp_audit_reconcile(st, audit: dict, out_csv=None) -> dict:
    """Đối chiếu từng mục của báo cáo rà soát ForestPersons với nhãn sạch hiện tại (tính lại từ nhãn gốc + sửa tay) và
    nhật ký sửa nhãn. Chỉ đọc, không sửa nhãn. Mỗi mục nhận một kết quả:
      "đã xử lý"        quy tắc của pipeline đã xử lý (cột why ghi quy tắc nào);
      "cần xem"         pipeline chưa xử lý (vd. hai box gần trùng vẫn cùng được tính): xem ảnh, sửa tay nếu đúng là lỗi;
      "không áp dụng"   pipeline không dùng dữ liệu đó (file CSV);
      "không có dữ liệu" ảnh thuộc video chưa có trong Input (chạy thiếu phần).
    Trả về {"counts": {code: {kết quả: số}}, "rows": [...], "sha256": kết quả so file nhãn}."""
    import csv

    lab = st.labels()
    base = lambda f: str(f or "").rsplit("/", 1)[-1]  # noqa: E731 (tên file FP có tên video ở đầu: duy nhất)
    ims_of, boxes_of, nbox = defaultdict(list), defaultdict(list), Counter()
    for s in ("train", "val", "test"):
        fn = {}
        for im in lab[s]["images"]:
            fn[im["id"]] = base(im["file_name"])
            ims_of[fn[im["id"]]].append((s, im["id"]))
        for a in lab[s]["annotations"]:
            boxes_of[(fn[a["image_id"]], a.get("src_id"))].append(a)
            nbox[(s, a["image_id"])] += 1
    ev_file, ev_box = defaultdict(list), defaultdict(list)
    excluded = {base(e.get("file")) for e in st.fix_log if e.get("rule") == "manual" and e.get("action") == "exclude_image"}
    for e in st.fix_log:
        f = base(e.get("file"))
        ev_file[f].append(e["rule"])
        for sid in e.get("src_ids") or []:
            ev_box[(f, sid)].append(e["rule"])
    video = lambda f: fp_folder_of(f) if "/" in str(f) else base(f).rsplit("-", 1)[0]  # noqa: E731
    staged_videos = {video(im["file_name"]) for s in ("train", "val", "test") for im in lab[s]["images"]} | \
        {video(e["file"]) for e in st.fix_log if e.get("file")}

    def rules(keys) -> str:
        r = sorted({x for k in keys for x in ev_box.get(k, [])})
        return ", ".join(r) or "không có quy tắc nào ghi lại"

    rows, counts = [], defaultdict(Counter)
    for it in audit.get("issues", []):
        code, f, ids = it.get("code"), base(it.get("file")), list(it.get("ids") or [])
        here = ims_of.get(f, [])
        gone = sorted(set(ev_file.get(f, [])) & {"missing_file", "bad_image", "size_mismatch", "dup_id_ambiguous"})
        if f in excluded:
            gone.append("sửa tay exclude_image")
        if code == "csv_json_mismatch":
            res, why = "không áp dụng", "pipeline chỉ đọc nhãn JSON (annotations/*.json), không đọc labels/*.csv"
        elif not here and not gone:
            res, why = ("không có dữ liệu", "video của ảnh này chưa có trong Input") \
                if video(it.get("file") or "") not in staged_videos else ("cần xem", "ảnh không có trong nhãn sạch")
        elif not here:
            res, why = "đã xử lý", f"ảnh bị bỏ ({', '.join(gone)})"
        elif code in FP_AUDIT_PAIR_CODES:
            act = [a for i in ids for a in boxes_of.get((f, i), []) if not a.get("iscrowd")]
            lost = [i for i in ids if not boxes_of.get((f, i)) and not ev_box.get((f, i))]
            if lost:
                res, why = "cần xem", f"không tìm thấy box id {lost} trong nhãn sạch hay nhật ký sửa nhãn (báo cáo làm trên file nhãn khác?)"
            elif any("manual_keep" in (a.get("fix") or []) for a in act) or any("manual" in ev_box.get((f, i), []) for i in ids):
                res, why = "đã xử lý", f"sửa tay theo fa26_label_fixes.json; còn {len(act)} box được tính"
            elif len(act) <= 1:
                res, why = "đã xử lý", f"còn {len(act)} box được tính; quy tắc: {rules((f, i) for i in ids)}"
            else:
                res, why = "cần xem", f"vẫn còn {len(act)} box được tính (IoU {(it.get('detail') or {}).get('iou', 1.0)})"
        elif code == "duplicate_file_name":
            res, why = ("đã xử lý", "còn đúng một mục ảnh (dup_image)") if len(here) == 1 else \
                ("cần xem", f"còn {len(here)} mục ảnh cùng file")
        elif code == "image_without_annotations":
            n = sum(nbox[k] for k in here)
            res, why = ("đã xử lý", f"có {n} box từ mục ảnh trùng (dup_image)") if n else \
                ("cần xem", "ảnh không có box nào, đang giữ làm ảnh âm (suspect_empty): mở ảnh; không có người thì giữ nguyên, "
                            "có người thì thêm sửa tay exclude_image")
        elif code in ("missing_visibility", "category_attribute_mismatch"):
            bs = [a for i in ids for a in boxes_of.get((f, i), [])]
            lost = [i for i in ids if not boxes_of.get((f, i)) and not ev_box.get((f, i))]
            if lost:
                res, why = "cần xem", f"không tìm thấy box id {lost} trong nhãn sạch hay nhật ký sửa nhãn (báo cáo làm trên file nhãn khác?)"
            elif not bs:
                res, why = "đã xử lý", f"box đã bị bỏ ({rules((f, i) for i in ids)})"
            elif code == "missing_visibility" and all(a.get("vis") is None for a in bs):
                res, why = "đã xử lý", "giữ box, không tính vào AP theo mức che khuất (vis_missing)"
            elif code == "missing_visibility":
                res, why = "cần xem", f"box có vis = {[a.get('vis') for a in bs]} dù báo cáo ghi thiếu"
            else:
                res, why = "đã xử lý", "box giữ là person; tư thế và che khuất lấy từ thuộc tính box, không từ tên lớp"
        else:
            res, why = "cần xem", "mã lỗi chưa có cách đối chiếu"
        counts[code][res] += 1
        rows.append({"code": code, "split": it.get("split"), "file": it.get("file"), "ids": ids, "result": res, "why": why})
    # file nhãn mà báo cáo đã rà có đúng là file nhãn đã stage không (sha256 của annotations/*.json gốc)
    want = {k.split("/")[-1][:-5]: v for k, v in (audit.get("sha256") or {}).items() if k.startswith("annotations/")}
    got_all = {json.dumps(load_json(r / "STAGED.json").get("ann_sha256"), sort_keys=True) for r in st.roots}
    got = got_all - {"null"}  # dataset tạo bằng bản code trước không ghi sha256: bỏ qua khi so
    if not got:
        sha = "không so được (dataset stage bằng bản code trước, chưa ghi sha256)"
    elif len(got) > 1:
        sha = "các dataset FP ghi sha256 khác nhau"
    else:
        have = json.loads(next(iter(got)))
        sha = "khớp" if all(have.get(k) == v for k, v in want.items()) and want else \
            f"KHÁC ({[k for k, v in want.items() if have.get(k) != v]}): báo cáo rà trên file nhãn khác bản đã stage"
        if "null" in got_all:
            sha += " (một số dataset tạo bằng bản code trước, chưa ghi sha256)"
    print(f"    Đối chiếu báo cáo rà soát ForestPersons ({len(rows)} mục; file nhãn: {sha}):")
    for code, c in sorted(counts.items()):
        print(f"      {code:<36}" + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    need = [r for r in rows if r["result"] == "cần xem"]
    for r in need[:60]:
        print(f"      CẦN XEM {r['code']} {r['split']} {r['file']} id {r['ids']}: {r['why']}")
    if len(need) > 60:
        where = f"file {Path(out_csv).name} trong Output" if out_csv else "bảng fp_audit_items"
        print(f"      … và {len(need) - 60} mục CẦN XEM khác: danh sách đủ ở {where} (cột result = cần xem).")
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["code", "split", "file", "ids", "result", "why"])
            w.writeheader()
            w.writerows({**r, "ids": " ".join(map(str, r["ids"]))} for r in rows)
        print(f"      từng mục: {out_csv}")
    return {"counts": {k: dict(v) for k, v in counts.items()}, "rows": rows, "sha256": sha, "need_review": len(need)}


# ---------------------------------------------------------------- 2b. NOMAD

NOMAD_DRIVE_FOLDER = "1zRiOzedR-PzO1bps5I1vb6jtVoQHFWzg"  # Drive công khai của tác giả (link trong github.com/ArtRuss/NOMAD)
NOMAD_SKIP_DIRS = ("videos", "labels", "psych_er")  # video gốc rất nặng, nhãn YOLO trùng annotations.json, dữ liệu khảo sát
IMG_EXTS = (".jpg", ".jpeg", ".png")
ACTOR_RE = re.compile(r"actor[_\-]?(\d+)", re.I)
DIST_RES = [re.compile(r"(?:^|[_\-/])a(\d{2})(?=[_\-./]|$)", re.I), re.compile(r"(?<!\d)(\d{2})\s*m(?=[_\-./]|$)", re.I)]


def nomad_parse(path: str) -> tuple[int | None, int | None, bool]:
    """Tên file/thư mục NOMAD -> (actor, distance_m, là ảnh true-negative)."""
    m = ACTOR_RE.search(path)
    actor = int(m.group(1)) if m else None
    dist = None
    for r in DIST_RES:
        for mm in r.finditer(path):
            v = int(mm.group(1))
            if v in NOMAD_DISTANCES:
                dist = v
    return actor, dist, "_tn" in path.lower()


def _num(v) -> float | None:
    """Số trong một giá trị nhãn: 30 -> 30, "30%" -> 30, "0-10%" -> 10 (cận trên)."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", str(v))]
    return max(nums) if nums else None


def nomad_vis_scale(values) -> tuple:
    """Hàm đổi giá trị mức che khuất NOMAD sang % cơ thể nhìn thấy (10..100), chọn theo TOÀN BỘ giá trị có trong nhãn.

    Bài báo (§4.4.1) dùng 10 mức 10, 20, ..., 100 (cận trên khoảng 10 điểm của tổng điểm bộ phận nhìn thấy), nên giá trị
    10 là mức che nhiều nhất và không được nhân 10 thành 100. Chỉ khi mọi giá trị đều ≤ 10 mới hiểu là bậc 1..10, hoặc 0..9 (Detectron2 đánh số lớp từ 0).
    """
    nums = sorted({x for x in (_num(v) for v in values) if x is not None})
    if not nums:
        return None, "không có giá trị"
    if any(x != int(x) for x in nums) and 0 < nums[0] and nums[-1] <= 1.0:
        return (lambda v: int(round(_num(v) * 10)) * 10), f"tỉ lệ 0..1 x 100 ({nums[:10]})"
    if nums[-1] > 10 and nums[0] >= 10 and nums[-1] <= 100:
        return (lambda v: int(round(_num(v) / 10)) * 10), f"% nhìn thấy ({[int(x) for x in nums]})"
    if nums[0] >= 1 and nums[-1] <= 10:
        return (lambda v: int(round(_num(v))) * 10), f"bậc 1..10 -> x 10 % ({[int(x) for x in nums]})"
    if nums[0] >= 0 and nums[-1] <= 9:
        return (lambda v: (int(round(_num(v))) + 1) * 10), f"bậc 0..9 -> (bậc + 1) x 10 % ({[int(x) for x in nums]})"
    return None, f"không rõ thang ({nums[:12]})"


def nomad_vis_mapper(anns: list[dict], vis_field: str | None = None):
    """Chọn cách đọc mức che khuất NOMAD -> (hàm box -> % nhìn thấy, mô tả).

    Thứ tự: trường do người dùng chỉ định; trường có tên chứa "visib"/"occlu"; tên category; category_id.
    """
    vis_field = vis_field or guess_attr_key(anns, ("visib", "occlu"))
    if vis_field:
        f, how = nomad_vis_scale(a.get(vis_field) for a in anns)
        return ((lambda a: f(a.get(vis_field)) if _num(a.get(vis_field)) is not None else None) if f else (lambda a: None)), \
            f"trường {vis_field!r}: {how}"
    if any(a.get("src_cat_name") for a in anns):
        f, how = nomad_vis_scale(a.get("src_cat_name") for a in anns)
        return ((lambda a: f(a.get("src_cat_name")) if _num(a.get("src_cat_name")) is not None else None) if f
                else (lambda a: None)), f"tên category: {how}"
    f, how = nomad_vis_scale(a["category_id"] for a in anns)
    return ((lambda a: f(a["category_id"])) if f else (lambda a: None)), f"category_id: {how}"


def nomad_actor_split(actors: list[int], seed: int = 0, folds_json: str | None = None) -> dict:
    """100 actor -> 10 fold x 10 người (seed cố định); fold 1–7 train, 8 val, 9–10 test."""
    if folds_json:
        folds = load_json(folds_json)["folds"]
    else:
        a = sorted(actors)
        random.Random(seed).shuffle(a)
        k = math.ceil(len(a) / 10)
        folds = [sorted(a[i * k:(i + 1) * k]) for i in range(10)]
    split = {"train": sorted(x for f in folds[:7] for x in f), "val": sorted(folds[7]),
             "test": sorted(x for f in folds[8:] for x in f), "folds": folds, "seed": seed}
    s = [set(split[k]) for k in ("train", "val", "test")]
    assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2]), "Có actor nằm ở hai tập"
    return split


def parse_actor_spec(spec, all_actors: list[int]) -> list[int]:
    """"1-25,30" | [1, 2] | None/"all" -> danh sách actor (chỉ những actor có trong nhãn)."""
    if spec is None or str(spec).strip().lower() in ("", "all", "*"):
        return sorted(all_actors)
    want = set()
    if isinstance(spec, (list, tuple, set)):
        want = {int(x) for x in spec}
    else:
        for part in str(spec).replace(" ", "").split(","):
            if "-" in part:
                a, b = part.split("-")
                want |= set(range(int(a), int(b) + 1))
            elif part:
                want.add(int(part))
    missing = sorted(want - set(all_actors))
    if missing and len(missing) < len(want):
        print(f"  (bỏ qua actor không có trong nhãn: {ranges_str(missing)})")
    return sorted(want & set(all_actors))


def ranges_str(xs) -> str:
    """[1, 2, 3, 7, 9, 10] -> "1-3,7,9-10"."""
    xs, out = sorted(set(xs)), []
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(f"{xs[i]}-{xs[j]}" if j > i else f"{xs[i]}")
        i = j + 1
    return ",".join(out)


def _bbox_mode(m) -> int:
    if m is None:
        return 1
    s = str(m).upper()
    if "XYXY_ABS" in s:
        return 0
    if "XYWH_ABS" in s:
        return 1
    try:
        return int(s)
    except ValueError:
        return -1


def _d2_to_coco(lst: list[dict]) -> dict:
    """Detectron2 dataset dicts -> COCO (bbox_mode 0 = XYXY_ABS, 1 = XYWH_ABS, thiếu = XYWH_ABS).
    Id ảnh = vị trí bản ghi trong file (image_id gốc giữ ở src_image_id): box luôn đi theo đúng bản ghi của nó, kể cả khi
    file gốc dùng lặp image_id (vd. số khung hình đếm lại theo từng video)."""
    out = {"images": [], "annotations": [], "categories": []}
    aid = 0
    for k, r in enumerate(lst):
        if not isinstance(r, dict) or "file_name" not in r:
            continue
        iid = k + 1
        out["images"].append({"id": iid, "file_name": r["file_name"], "width": r.get("width"), "height": r.get("height"),
                              "src_image_id": r.get("image_id")})
        for a in r.get("annotations", []) or []:
            x0, y0, x1, y1 = a["bbox"]
            mode = _bbox_mode(a.get("bbox_mode"))
            if mode == 0:
                bb = [x0, y0, x1 - x0, y1 - y0]
            elif mode == 1:
                bb = [x0, y0, x1, y1]
            else:
                raise RuntimeError(f"bbox_mode {a.get('bbox_mode')!r} chưa hỗ trợ (chỉ XYXY_ABS = 0, XYWH_ABS = 1): {r['file_name']}")
            aid += 1
            out["annotations"].append({"id": aid, "image_id": iid, "bbox": bb, "category_id": a.get("category_id", 0),
                                       "iscrowd": a.get("iscrowd", 0), **{k2: v for k2, v in a.items()
                                                                          if k2 not in ("bbox", "bbox_mode", "segmentation")}})
    return out


def _is_d2(d) -> bool:
    return isinstance(d, list) and any(isinstance(r, dict) and "file_name" in r and "annotations" in r for r in d[:200])


def walk_files(root, exts: tuple[str, ...]) -> list[Path]:
    """Mọi file có đuôi trong exts dưới root, đi theo cả symlink/lối tắt (Drive trên Colab)."""
    out = []
    for d, _, files in os.walk(root, followlinks=True):
        out += [Path(d) / f for f in files if f.lower().endswith(exts)]
    return sorted(out)


def nomad_find_root(raw_root) -> Path:
    """Thư mục NOMAD chứa cả images/ và annotations/ (tìm sâu tối đa 3 cấp: shortcut Drive có thể là thư mục cha)."""
    raw_root = Path(raw_root)
    cands = [raw_root] + [p for p in sorted(raw_root.glob("*")) if p.is_dir()] + \
            [p for p in sorted(raw_root.glob("*/*")) if p.is_dir()] + [p for p in sorted(raw_root.glob("*/*/*")) if p.is_dir()]
    for c in cands:
        if c.name not in NOMAD_SKIP_DIRS and (c / "images").is_dir() and (c / "annotations").is_dir():
            if c != raw_root:
                print(f"Dùng thư mục NOMAD: {c}")
            return c
    print(f"CẢNH BÁO: không thấy thư mục có cả images/ và annotations/ trong {raw_root}; quét toàn bộ.")
    return raw_root


class LocalSource:
    """Bản NOMAD gốc có sẵn dạng thư mục (Drive gắn trên Colab, dataset Kaggle, máy đủ ổ). Không tải, không xoá gì."""

    kind = "local"

    def __init__(self, raw_root):
        self.root = nomad_find_root(raw_root)
        self.stats = None
        self.last_failed: dict[str, str] = {}

    def list_files(self) -> dict[str, int]:
        """rel path (vd. "images/Actor001/Actor001_a10/x.jpg", "annotations/annotations.json") -> số byte."""
        out = {}
        subs = [s for s in ("annotations", "images") if (self.root / s).is_dir()] or [""]
        for sub in subs:
            for p in walk_files(self.root / sub, (".json",) + IMG_EXTS):
                rel = p.relative_to(self.root).as_posix()
                if not set(rel.split("/")[:-1]) & set(NOMAD_SKIP_DIRS) and "STAGED" not in p.name:
                    out[rel] = 0
        return out

    def fetch(self, rels) -> dict[str, Path]:
        return {r: self.root / r for r in rels}

    def release(self, rels) -> None:
        pass


class DriveSource:
    """Thư mục Google Drive công khai ("ai có link đều xem được") đọc bằng Google Drive API v3 và một API key.

    Không đăng nhập Google, không chép gì vào Drive của mình (không tốn dung lượng Drive). Ảnh được tải vào SCRATCH
    theo từng actor, thu nhỏ, rồi xoá (release), nên ổ đĩa chỉ cần chứa ảnh gốc của một actor (khoảng 3 GB).
    """

    kind = "drive"
    RETRY_REASONS = ("rateLimitExceeded", "userRateLimitExceeded", "RATE_LIMIT_EXCEEDED", "downloadQuotaExceeded",
                     "backendError", "internalError")

    def __init__(self, api_key: str, folder_id: str = NOMAD_DRIVE_FOLDER, workers: int = 16, base: str | None = None,
                 resource_key: str | None = None):
        import requests

        folder_id, rk = parse_drive_link(folder_id)
        self.key, self.folder, self.workers = api_key, folder_id, workers
        # resourceKey: link chia sẻ cũ của Drive có thể cần "?resourcekey=..." mới đọc được bằng API
        self.rkeys: dict[str, str] = {folder_id: resource_key or rk} if (resource_key or rk) else {}
        self.base = (base or os.environ.get("FA26_DRIVE_API") or "https://www.googleapis.com/drive/v3").rstrip("/")
        self.cache = SCRATCH / "nomad_raw"
        self.files: dict[str, dict] = {}
        self.http = requests.Session()
        self.http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=max(16, workers)))
        self.http.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=max(16, workers)))
        self.stats = {"files": 0, "bytes": 0, "seconds": 0.0, "retries": 0}
        self.deadline: float | None = None  # mốc time.time(): quá mốc này thì ngừng tải (nomad_stage đặt)
        self.last_failed: dict[str, str] = {}  # file lỗi riêng lẻ của lần fetch gần nhất -> lý do
        self._abort = False
        self.local_json: dict[str, Path] = {}  # md5 -> bản sao file .json có sẵn trong Input (dùng thay Drive)
        self.via = "key"  # "copy": CopyDriveSource (tạo bản sao từng file rồi tải bản sao)

    def _find_local_json(self) -> None:
        """Bản sao file nhãn NOMAD (.json) trong Input (vd. dataset nomad-annotations), ghép với Drive theo md5 nên tên file
        đổi ("Copy of annotations.json") vẫn được. Dùng khi Drive khoá lượt tải trong ngày của file (downloadQuotaExceeded)."""
        want = {m["md5"]: r for r, m in self.files.items() if r.lower().endswith(".json") and m.get("md5")}
        roots = [r for r in (os.environ.get("FA26_NOMAD_JSON_DIR"), "/kaggle/input", "/content/drive/MyDrive/nomad-annotations")
                 if r and os.path.isdir(r)]
        found = {}
        for root in roots:
            for q in sorted(Path(root).rglob("*.json"))[:2000]:
                try:
                    if q.stat().st_size > 2 * 2**30 or "fa26" in q.name:
                        continue
                    h = hashlib.md5()
                    with open(q, "rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            h.update(chunk)
                except OSError:
                    continue
                if h.hexdigest() in want:
                    found.setdefault(h.hexdigest(), q)
        self.local_json = found
        if found:
            print(f"Dùng bản trong Input (md5 khớp Drive) thay vì tải: {sorted(want[k] for k in found)}")

    def _check_deadline(self) -> None:
        if self._abort:
            raise _Aborted("lần tải này đã bị huỷ vì một file khác lỗi")
        if self.deadline and time.time() > self.deadline:
            raise DeadlineReached("hết giờ của phiên (đang tải dở thì bỏ actor này, lần sau làm lại)")

    # --- HTTP
    @staticmethod
    def _error(r) -> tuple[str, str]:
        try:
            e = r.json().get("error", {})
        except Exception:
            return "", r.text[:200]
        rs = [x.get("reason", "") for x in e.get("errors", []) if isinstance(x, dict)]
        rs += [x.get("reason", "") for x in e.get("details", []) if isinstance(x, dict)]
        return ",".join(x for x in rs if x), str(e.get("message", ""))[:200]

    def _get(self, url: str, params: dict, stream: bool = False, fid: str | None = None, method: str = "GET",
             body: dict | None = None):
        import requests

        last = ""
        hdr = {"X-Goog-Drive-Resource-Keys": f"{fid}/{self.rkeys[fid]}"} if fid in self.rkeys else None
        params = {**params, "key": self.key} if self.key else dict(params)
        for attempt in range(10):
            self._check_deadline()
            try:
                r = self.http.request(method, url, params=params, json=body, headers=hdr, stream=stream, timeout=(30, 300))
            except requests.RequestException as e:
                last = f"lỗi mạng {type(e).__name__}"
            else:
                if r.status_code in (200, 204):
                    return r
                reason, msg = self._error(r)
                last = f"HTTP {r.status_code} {reason} {msg}".strip()
                if "storageQuotaExceeded" in reason:
                    raise RuntimeError(f"Google Drive của tài khoản đang chạy đã đầy ({last}): xoá bớt file (và dọn Thùng rác) "
                                       f"cho trống ít nhất 1 GB rồi chạy lại.")
                if self.key and (r.status_code == 400 or "API_KEY_INVALID" in reason or "keyInvalid" in reason):
                    raise RuntimeError(f"Google từ chối API key ({last}). Kiểm tra secret GDRIVE_API_KEY.")
                if r.status_code == 401:
                    raise RuntimeError(f"Google từ chối đăng nhập ({last}). Chạy lại cell đăng nhập Google rồi chạy tiếp.")
                if "accessNotConfigured" in reason or "SERVICE_DISABLED" in reason:
                    raise RuntimeError(f"Project của API key chưa bật Google Drive API ({last}). Vào Google Cloud Console > "
                                       f"APIs & Services > Library > Google Drive API > Enable, đợi vài phút rồi chạy lại.")
                if "BLOCKED" in reason.upper():  # API_KEY_SERVICE_BLOCKED, API_KEY_HTTP_REFERRER_BLOCKED, ipRefererBlocked, ...
                    raise RuntimeError(f"API key bị giới hạn không cho gọi Drive API ({last}). Trong Credentials, sửa key: "
                                       f"API restrictions chọn Google Drive API, Application restrictions để None.")
                if r.status_code == 404:
                    raise FileNotFoundError(f"Drive không thấy {url} ({last}). Link NOMAD có thể đã đổi, không còn công khai, "
                                            f"hoặc cần resourcekey: dán nguyên link thư mục (có '?resourcekey=...') vào DRIVE_FOLDER.")
                html_block = r.status_code == 403 and not reason and "<html" in (r.text or "")[:400].lower()
                retry = html_block or r.status_code in (429, 500, 502, 503, 504) or any(x in reason for x in self.RETRY_REASONS)
                if not retry:
                    raise DriveDenied(f"Drive từ chối truy cập: {last}")
                if "downloadQuotaExceeded" in reason and attempt >= 5 and self.via == "copy":
                    raise RuntimeError(f"Bản sao cũng hết lượt tải ({last}). Đợi vài giờ rồi chạy tiếp ở Colab với chuỗi ACTORS "
                                       f"in ở cuối log; vẫn bị thì nhóm liên hệ tác giả NOMAD xin link tải khác.")
                if "downloadQuotaExceeded" in reason and attempt >= 5:
                    raise RuntimeError(f"File đã hết lượt tải trong ngày của Google ({last}). Ảnh bị khoá kéo dài: chép NOMAD "
                                       f"sang Drive nhóm (notebook 01pre, README 5.13) hoặc Colab theo README 5.12. Nếu là file nhãn .json: "
                                       f"không cần đợi, làm theo README mục 5.11 (thêm bản sao vào Input). Ảnh: đợi vài giờ (tới 24 giờ) rồi chạy "
                                       f"tiếp ở một notebook MỚI (README 5.3) với chuỗi ACTORS in ở cuối log; không chạy lại "
                                       f"chính notebook này (lần chạy mới thay output đang giữ các actor đã xong).")
            self.stats["retries"] += 1
            time.sleep(min(300, 2 ** attempt + random.random() * 2) * float(os.environ.get("FA26_DRIVE_BACKOFF", 1)))
        raise RuntimeError(f"Drive API lỗi sau 10 lần thử: {last}")

    def _ls(self, folder_id: str) -> list[dict]:
        items, token = [], None
        while True:
            p = {"q": f"'{folder_id}' in parents and trashed = false", "pageSize": 1000,
                 "fields": "nextPageToken, files(id, name, mimeType, size, md5Checksum, resourceKey, shortcutDetails)",
                 "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
            if token:
                p["pageToken"] = token
            j = self._get(f"{self.base}/files", p, fid=folder_id).json()
            for it in j.get("files", []):
                if it.get("resourceKey"):
                    self.rkeys[it["id"]] = it["resourceKey"]
                sd = it.get("shortcutDetails") or {}
                if sd.get("targetId") and sd.get("targetResourceKey"):
                    self.rkeys[sd["targetId"]] = sd["targetResourceKey"]
                items.append(it)
            token = j.get("nextPageToken")
            if not token:
                return items

    @staticmethod
    def _is_folder(it: dict) -> bool:
        return it.get("mimeType") == "application/vnd.google-apps.folder" or \
            (it.get("shortcutDetails") or {}).get("targetMimeType") == "application/vnd.google-apps.folder"

    @staticmethod
    def _target(it: dict) -> str:
        return (it.get("shortcutDetails") or {}).get("targetId") or it["id"]

    # --- giao diện chung với LocalSource
    def list_files(self) -> dict[str, int]:
        """Liệt kê annotations/ và images/ (bỏ videos/, labels/, psych_er/). Tìm thư mục chứa cả hai trong 2 cấp đầu."""
        root, level = self.folder, [(self.folder, "")]
        for _ in range(3):
            found = None
            nxt = []
            for fid, path in level:
                kids = self._ls(fid)
                names = {it["name"] for it in kids if self._is_folder(it)}
                if {"images", "annotations"} <= names:
                    found = (fid, path, kids)
                    break
                nxt += [(self._target(it), f"{path}{it['name']}/") for it in kids
                        if self._is_folder(it) and it["name"] not in NOMAD_SKIP_DIRS]
            if found:
                break
            level = nxt
        if not found:
            raise FileNotFoundError("Không thấy thư mục có cả images/ và annotations/ trong thư mục Drive NOMAD.")
        root, path, kids = found
        if path:
            print(f"Thư mục NOMAD trên Drive: {path}")
        todo = [(self._target(it), it["name"] + "/") for it in kids if self._is_folder(it) and it["name"] in ("images", "annotations")]
        t0 = time.time()
        with ThreadPoolExecutor(8) as ex:
            while todo:
                res = list(ex.map(lambda fp: (fp[1], self._ls(fp[0])), todo))
                todo = []
                for prefix, items in res:
                    for it in items:
                        if self._is_folder(it):
                            if it["name"] not in NOMAD_SKIP_DIRS:
                                todo.append((self._target(it), prefix + it["name"] + "/"))
                        elif it["name"].lower().endswith((".json",) + IMG_EXTS):
                            self.files[prefix + it["name"]] = {"id": self._target(it), "size": int(it.get("size") or 0),
                                                               "md5": it.get("md5Checksum")}
        n_img = sum(1 for r in self.files if r.lower().endswith(IMG_EXTS))
        gb = sum(m["size"] for r, m in self.files.items() if r.lower().endswith(IMG_EXTS)) / 2**30
        print(f"Drive: {n_img} ảnh gốc ({gb:.1f} GB), {len(self.files) - n_img} file json; liệt kê mất {time.time() - t0:.0f}s")
        self._find_local_json()
        return {r: m["size"] for r, m in self.files.items()}

    def _media_id(self, m: dict):
        """File cần tải và việc dọn dẹp sau khi tải: ở đây là chính file gốc, không cần dọn."""
        return m["id"], None

    def _download(self, rel: str) -> Path:
        m = self.files[rel]
        dst = self.cache / rel
        if dst.exists() and (not m["size"] or dst.stat().st_size == m["size"]):
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        if m.get("md5") in self.local_json:
            shutil.copyfile(self.local_json[m["md5"]], dst)
            return dst
        tmp = dst.with_name(dst.name + ".part")
        for attempt in range(5):
            self._check_deadline()
            h = hashlib.md5()
            n, cleanup = 0, None
            try:
                try:
                    mid, cleanup = self._media_id(m)
                    r = self._get(f"{self.base}/files/{mid}", {"alt": "media", "supportsAllDrives": "true"}, stream=True, fid=mid)
                except FileNotFoundError:
                    raise FileSkip("Drive không thấy file (404)") from None
                except DriveDenied as e:
                    raise FileSkip(str(e)[:200]) from None
                try:
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                            h.update(chunk)
                            n += len(chunk)
                            self._check_deadline()
                except (DeadlineReached, _Aborted):
                    raise
                except Exception as e:  # mất kết nối giữa chừng (ChunkedEncodingError, ReadTimeout, ...): tải lại file này
                    print(f"    {rel}: mất kết nối sau {n} byte ({type(e).__name__}) — tải lại")
                    self.stats["retries"] += 1
                    time.sleep(min(60, 2 ** attempt) * float(os.environ.get("FA26_DRIVE_BACKOFF", 1)))
                    continue
                finally:
                    r.close()
            finally:
                if cleanup:
                    cleanup()
            if (not m["size"] or n == m["size"]) and (not m["md5"] or h.hexdigest() == m["md5"]):
                os.replace(tmp, dst)
                self.stats["files"] += 1
                self.stats["bytes"] += n
                return dst
            print(f"    {rel}: tải về {n} byte, md5 không khớp — tải lại")
            self.stats["retries"] += 1
        raise FileSkip("tải hỏng 5 lần liên tiếp (mất kết nối hoặc md5 không khớp)")

    def fetch(self, rels) -> dict[str, Path]:
        """Tải các file. File lỗi riêng lẻ (404, hỏng 5 lần) bị bỏ: không có trong kết quả, lý do ở self.last_failed.

        Quá max(3, 5 %) file lỗi thì dừng hẳn: đó là lỗi chung của Drive hoặc mạng, không phải lỗi từng file.
        """
        from concurrent.futures import as_completed

        rels = list(rels)
        limit = max(3, MAX_SKIP_FRAC * len(rels))
        t0, paths, failed = time.time(), {}, {}
        self._abort, self.last_failed = False, failed
        ex = ThreadPoolExecutor(self.workers)
        futs = {ex.submit(self._download, r): r for r in rels}
        try:
            for fu in as_completed(futs):
                try:
                    paths[futs[fu]] = fu.result()
                except FileSkip as e:
                    failed[futs[fu]] = str(e)
                    if len(failed) > limit:
                        raise RuntimeError(f"{len(failed)}/{len(rels)} file không tải được (ví dụ {futs[fu]}: {e}) — lỗi chung "
                                           f"của Drive hoặc mạng, không phải lỗi từng file") from None
        except BaseException:
            self._abort = True  # các luồng đang tải dừng ở lần kiểm tra kế tiếp, file chưa bắt đầu thì bỏ
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        finally:
            ex.shutdown(wait=True)
            self._abort = False  # mọi luồng đã dừng: lần gọi sau (list_files, fetch) dùng lại được nguồn này
            self.stats["seconds"] += time.time() - t0
        return paths

    def release(self, rels) -> None:
        for r in rels:
            (self.cache / r).unlink(missing_ok=True)

    def speed_mb_s(self) -> float:
        return self.stats["bytes"] / 1e6 / max(1e-6, self.stats["seconds"])


class CopyDriveSource(DriveSource):
    """Như DriveSource nhưng đăng nhập bằng tài khoản Google (Colab) và tải qua BẢN SAO: mỗi file được tạo bản sao ngay trên
    Google Drive (vào thư mục tạm trong My Drive), tải bản sao về, rồi xoá hẳn bản sao (không qua Thùng rác).

    Dùng khi file gốc hết lượt tải trong ngày (downloadQuotaExceeded): bản sao là file mới của người chạy nên có lượt tải
    riêng. Cùng lúc chỉ có vài bản sao (workers file, vài chục MB) trong Drive. session: phiên HTTP đã đăng nhập (mặc định:
    google.auth.default(), tức tài khoản đã đăng nhập bằng google.colab.auth.authenticate_user()).
    """

    TMP_NAME = "fa26_nomad_tmp_copies"
    FOLDER_MIME = "application/vnd.google-apps.folder"

    def __init__(self, folder_id: str = NOMAD_DRIVE_FOLDER, session=None, workers: int = 8, base: str | None = None,
                 resource_key: str | None = None):
        super().__init__(None, folder_id, workers=workers, base=base, resource_key=resource_key)
        if session is None:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession

            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
            session = AuthorizedSession(creds)
        import requests

        session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=max(16, workers)))
        session.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=max(16, workers)))
        self.http, self.via = session, "copy"
        self._tmp: str | None = None
        self._tmp_lock = threading.Lock()
        self.stats["copies_left"] = 0  # bản sao xoá không được (nằm trong thư mục tạm, xoá ở close() hoặc lần chạy sau)

    def _delete(self, fid: str) -> bool:
        try:
            self._get(f"{self.base}/files/{fid}", {"supportsAllDrives": "true"}, method="DELETE")
            return True
        except FileNotFoundError:
            return True
        except Exception:
            return False

    def _tmp_folder(self) -> str:
        with self._tmp_lock:
            if self._tmp is None:
                q = f"name = '{self.TMP_NAME}' and mimeType = '{self.FOLDER_MIME}' and 'root' in parents and trashed = false"
                for it in self._get(f"{self.base}/files", {"q": q, "fields": "files(id)"}).json().get("files", []):
                    self._delete(it["id"])  # thư mục tạm của lần chạy trước bị ngắt giữa chừng
                self._tmp = self._get(f"{self.base}/files", {"fields": "id"}, method="POST",
                                      body={"name": self.TMP_NAME, "mimeType": self.FOLDER_MIME}).json()["id"]
            return self._tmp

    def _media_id(self, m: dict):
        if m.get("md5") in self.local_json:  # file nhãn đã có bản trong Input: _download không gọi tới đây
            return m["id"], None
        try:
            new = self._get(f"{self.base}/files/{m['id']}/copy", {"supportsAllDrives": "true", "fields": "id"}, method="POST",
                            body={"parents": [self._tmp_folder()]}, fid=m["id"]).json()["id"]
        except DriveDenied as e:  # thường là lỗi chung (mọi file đều vậy), không phải lỗi riêng một ảnh: dừng gọn
            raise RuntimeError(f"Google không cho tạo bản sao file NOMAD ({str(e)[:200]}). Cách bản sao không dùng được: đợi "
                               f"vài giờ rồi chạy lại; vẫn bị thì nhóm liên hệ tác giả NOMAD xin link tải khác.") from None

        def cleanup():
            if not self._delete(new):
                self.stats["copies_left"] += 1
        return new, cleanup

    def close(self) -> None:
        """Xoá thư mục tạm (cùng mọi bản sao còn sót)."""
        if self._tmp and self._delete(self._tmp):
            self._tmp = None


NOMAD_COPY_NAME = "NOMAD_fa26_copy"


def _print_missing_by_folder(rels, files: dict, limit: int = 40) -> None:
    """In các thư mục còn thiếu file: đường dẫn thư mục, số file thiếu / tổng file của thư mục, dung lượng thiếu."""
    tot, miss = Counter(r.rsplit("/", 1)[0] for r in files), defaultdict(list)
    for r in rels:
        miss[r.rsplit("/", 1)[0]].append(r)
    rows = sorted(miss.items())
    print(f"  Thiếu file ở {len(rows)} thư mục:")
    for d, rs in rows[:limit]:
        print(f"    {d}/  thiếu {len(rs)}/{tot[d]} file ({sum(files[r]['size'] for r in rs) / 2**30:.2f} GB)")
    if len(rows) > limit:
        print(f"    … và {len(rows) - limit} thư mục khác ({sum(len(v) for _, v in rows[limit:])} file)")


def nomad_copy_to_drive(folder_id: str = NOMAD_DRIVE_FOLDER, dest_name: str = NOMAD_COPY_NAME, actors=None, session=None,
                        workers: int = 8, base: str | None = None, max_hours: float = 11.0, t_start: float | None = None) -> dict:
    """Chép images/ và annotations/ của NOMAD (Drive tác giả) vào My Drive/<dest_name> của tài khoản đang đăng nhập (Colab).

    Chép ngay trên Google (files.copy), không tải ảnh về máy Colab. Giữ nguyên cây thư mục và md5, nên notebook 01 trên
    Kaggle đọc bản chép (đã chia sẻ "ai có link đều xem được") y như Drive tác giả. Chạy lại thì chỉ chép phần còn thiếu
    (so theo đường dẫn và md5); bản chép hỏng hoặc trùng bị xoá rồi chép lại. actors: vd. "1" để thử trước một actor
    (file json luôn được chép). Dừng gọn trước max_hours. Trả về {"dest_id", "link", "copied", "missing", "gb", "done"}.
    """
    t_start = t_start or time.time()
    stop_at = t_start + max_hours * 3600
    src = CopyDriveSource(folder_id, session=session, workers=workers, base=base)
    src.list_files()
    files = dict(src.files)
    if actors not in (None, "", "all"):
        all_actors = sorted({a for a in (nomad_parse(r)[0] for r in files) if a is not None})
        want = set(parse_actor_spec(actors, all_actors))
        files = {r: m for r, m in files.items() if r.lower().endswith(".json") or nomad_parse(r)[0] in want}
    gb_all = sum(m["size"] for m in files.values()) / 2**30
    fm = CopyDriveSource.FOLDER_MIME

    # thư mục đích trong My Drive (tìm theo tên, không có thì tạo)
    q = f"name = '{dest_name}' and mimeType = '{fm}' and 'root' in parents and trashed = false"
    found = src._get(f"{src.base}/files", {"q": q, "fields": "files(id)"}).json().get("files", [])
    if len(found) > 1:
        raise RuntimeError(f"My Drive có {len(found)} thư mục tên {dest_name}: giữ một thư mục (thư mục chép được nhiều nhất), "
                           f"xoá các thư mục còn lại (và dọn Thùng rác) rồi chạy lại.")
    dest = found[0]["id"] if found else src._get(f"{src.base}/files", {"fields": "id"}, method="POST",
                                                 body={"name": dest_name, "mimeType": fm}).json()["id"]
    link = f"https://drive.google.com/drive/folders/{dest}"

    # đã có gì ở đích
    dirs, have = {"": dest}, {}
    todo = [(dest, "")]
    while todo:
        res = []
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda fp: (fp[1], src._ls(fp[0])), todo))
        todo = []
        for prefix, items in res:
            for it in items:
                rel = prefix + it["name"]
                if src._is_folder(it):
                    dirs.setdefault(rel, it["id"])
                    todo.append((it["id"], rel + "/"))
                else:
                    have.setdefault(rel, []).append(it)
    extra = []
    for rel, items in have.items():
        m = files.get(rel)
        good = [it for it in items if m and it.get("md5Checksum") == m["md5"] and int(it.get("size") or 0) == m["size"]]
        extra += [it["id"] for it in items if not good or it is not good[0]]
    if extra:
        print(f"Xoá {len(extra)} bản chép hỏng hoặc trùng (lần chạy trước bị ngắt giữa chừng)")
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(src._delete, extra))
    ok = {rel for rel, items in have.items() for it in items if it["id"] not in extra}
    need = sorted(r for r in files if r not in ok)
    print(f"Cần {len(files)} file ({gb_all:.1f} GB); đã có {len(files) - len(need)}; còn chép {len(need)} file "
          f"({sum(files[r]['size'] for r in need) / 2**30:.1f} GB). Thư mục chép: My Drive/{dest_name}")
    if need:
        _print_missing_by_folder(need, files)

    # tạo thư mục còn thiếu, từng tầng một
    want_dirs = sorted({"/".join(r.split("/")[:i]) for r in need for i in range(1, r.count("/") + 1)} - set(dirs),
                       key=lambda d: d.count("/"))
    for depth in sorted({d.count("/") for d in want_dirs}):
        layer = [d for d in want_dirs if d.count("/") == depth]

        def mk(d):
            parent = dirs[d.rsplit("/", 1)[0] if "/" in d else ""]
            return d, src._get(f"{src.base}/files", {"fields": "id"}, method="POST",
                               body={"name": d.rsplit("/", 1)[-1], "mimeType": fm, "parents": [parent]}).json()["id"]
        with ThreadPoolExecutor(8) as ex:
            dirs.update(dict(ex.map(mk, layer)))

    # chép từng file
    lock = threading.Lock()
    st = {"n": 0, "bytes": 0, "failed": [], "t": time.time(), "last": time.time(), "abort": False}

    def one(rel):
        if st["abort"] or time.time() > stop_at:
            return
        m = files[rel]
        try:
            src._get(f"{src.base}/files/{m['id']}/copy", {"supportsAllDrives": "true", "fields": "id"}, method="POST",
                     body={"name": rel.rsplit("/", 1)[-1], "parents": [dirs[rel.rsplit("/", 1)[0]]]}, fid=m["id"])
        except FileNotFoundError:
            with lock:
                st["failed"].append(rel)
            return
        except DriveDenied as e:
            st["abort"] = True
            raise RuntimeError(f"Google không cho tạo bản sao file NOMAD ({str(e)[:200]}). Đợi vài giờ rồi chạy lại cell "
                               f"này; vẫn bị thì nhóm liên hệ tác giả NOMAD xin link tải khác.") from None
        except BaseException:
            st["abort"] = True
            raise
        with lock:
            st["n"] += 1
            st["bytes"] += m["size"]
            now = time.time()
            if now - st["last"] > 60 or st["n"] == len(need):
                st["last"] = now
                rate = st["n"] / max(1.0, now - st["t"])
                print(f"  đã chép {st['n']}/{len(need)} file ({st['bytes'] / 2**30:.1f} GB), {rate * 60:.0f} file/phút, "
                      f"còn khoảng {(len(need) - st['n']) / max(rate, 1e-6) / 3600:.1f} giờ", flush=True)

    err = None
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, r) for r in need]
        for f in futs:
            try:
                f.result()
            except RuntimeError as e:  # vd. Google giới hạn số lệnh của tài khoản: vẫn kiểm tra và in phần còn thiếu
                err = err or e
    # kiểm tra lại đích theo md5 (nguồn sự thật là Drive, không phải bộ đếm)
    got = {}
    todo = [(dest, "")]
    while todo:
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda fp: (fp[1], src._ls(fp[0])), todo))
        todo = []
        for prefix, items in res:
            for it in items:
                if src._is_folder(it):
                    todo.append((it["id"], prefix + it["name"] + "/"))
                else:
                    got[prefix + it["name"]] = it.get("md5Checksum")
    missing = sorted(r for r, m in files.items() if got.get(r) != m["md5"])
    done = not missing
    print(f"Kết quả: {len(files) - len(missing)}/{len(files)} file đã có trong My Drive/{dest_name} (đúng md5).")
    if missing:
        _print_missing_by_folder(missing, files)
    if st["failed"]:
        print(f"{len(st['failed'])} file không còn trên Drive tác giả (404), vd. {st['failed'][:3]}")
    if err and not done:
        if "không cho tạo bản sao" in str(err):
            raise err
        print(f"DỪNG vì Google từ chối tiếp: {str(err)[:200]}")
        print("Google đang giới hạn số lệnh chép của tài khoản này. Đợi vài giờ (lần trước cần khoảng 24 giờ) rồi chạy lại "
              "cell này; chỉ các file còn thiếu ở trên được chép tiếp.")
    elif done:
        print(f"XONG. Link thư mục chép: {link}")
    elif time.time() > stop_at:
        print(f"DỪNG GỌN vì gần hết {max_hours:g} giờ: còn {len(missing)} file. Chạy lại cell này (cùng tài khoản) để chép tiếp.")
    else:
        print(f"CHƯA XONG: còn {len(missing)} file, vd. {missing[:3]}. Chạy lại cell này để chép tiếp.")
    return {"dest_id": dest, "link": link, "copied": st["n"], "missing": missing, "gb": gb_all, "done": done}


def parse_drive_link(s: str) -> tuple[str, str | None]:
    """'https://drive.google.com/drive/folders/<id>?resourcekey=<rk>&usp=sharing' hoặc '<id>' -> (id, rk hoặc None)."""
    s = str(s).strip()
    m = re.search(r"/folders/([\w-]+)", s) or re.search(r"[?&]id=([\w-]+)", s)
    fid = m.group(1) if m else s.split("?")[0]
    rk = re.search(r"[?&]resourcekey=([\w-]+)", s)
    return fid, (rk.group(1) if rk else None)


def as_source(src):
    return src if hasattr(src, "list_files") else LocalSource(src)


def nomad_collect(source, cat_id_to_pct=None) -> tuple[dict, dict]:
    """Gộp mọi file nhãn (COCO hoặc Detectron2) của NOMAD thành một COCO duy nhất (đánh lại id từ 1).

    Ảnh được ghép với file thật theo tên; nếu trùng tên ở nhiều thư mục thì chọn đường dẫn khớp nhiều thành phần nhất.
    Ảnh trong json không có file thật: ghi vào merged["missing"] (quy tắc missing_file); quá max(10, 0,5 %) ảnh -> dừng
    (thường do tên file khác quy ước, vd. .JPG/.jpg), FA26_ALLOW_MISSING=1 để chạy tiếp.
    Trả về (COCO đã gộp, {đường dẫn tương đối của file json: file json trên máy}).
    """
    source = as_source(source)
    files = source.list_files()
    ann_rels = sorted(r for r in files if r.lower().endswith(".json"))
    img_rels = sorted(r for r in files if r.lower().endswith(IMG_EXTS))
    ann_local = source.fetch(ann_rels)
    lost = {r: getattr(source, "last_failed", {}).get(r, "không tải được") for r in ann_rels if r not in ann_local}
    if lost:  # file nhãn và metadata là bắt buộc, không bỏ qua như ảnh
        raise RuntimeError(f"Không tải được file nhãn/metadata NOMAD: {lost}. Thường do Drive hoặc mạng: chạy lại sau ít phút; "
                           f"vẫn lỗi thì gửi log cho nhóm.")
    by_name = defaultdict(list)
    for r in img_rels:
        by_name[r.rsplit("/", 1)[-1]].append(r)

    def match(file_name: str, json_rel: str) -> str | None:
        fn = str(file_name).replace("\\", "/")
        cands = by_name.get(fn.rsplit("/", 1)[-1], [])
        if len(cands) <= 1:
            return cands[0] if cands else None
        want = set(fn.split("/")) | set(json_rel.split("/")[:-1]) | set(re.split(r"[_\-.]", Path(json_rel).stem))
        return max(cands, key=lambda c: len(set(c.split("/")) & want) + len(set(re.split(r"[_\-./]", c)) & want))

    merged = {"images": [], "annotations": [], "categories": None}
    nid, aid, missing, used, ambiguous, n_json, missing_ev = 0, 0, 0, [], 0, 0, []
    for jr in ann_rels:
        try:
            d = load_json(ann_local[jr])
        except Exception:
            continue
        if _is_d2(d):
            d = _d2_to_coco(d)
        if not isinstance(d, dict) or "images" not in d or "annotations" not in d:
            continue
        used.append(jr)
        cats = {c["id"]: c.get("name") for c in d.get("categories", []) or []}
        files_of = defaultdict(set)
        for im in d["images"]:
            files_of[im["id"]].add(str(im["file_name"]))
        amb = {k for k, fs in files_of.items() if len(fs) > 1}
        if amb:  # một id cho nhiều file: không biết box thuộc ảnh nào -> bỏ các ảnh đó (COCO; Detectron2 đã tách theo bản ghi)
            n_amb = sum(1 for im in d["images"] if im["id"] in amb)
            print(f"  {jr}: {n_amb} ảnh dùng chung id với file khác -> bỏ (không ghép được box), ví dụ id {sorted(amb, key=str)[:5]}")
            if n_amb > max(10, 0.001 * len(d["images"])):
                raise RuntimeError(f"{jr}: {n_amb} ảnh dùng chung id với file khác — file nhãn khác dạng mong đợi, gửi log cho nhóm.")
            ambiguous += n_amb
        idmap = {}
        for im in d["images"]:
            if im["id"] in amb or im["id"] in idmap:  # id mơ hồ, hoặc mục lặp của cùng file (box đã gắn vào mục đầu)
                continue
            n_json += 1
            rel = match(im["file_name"], jr)
            if rel is None:
                missing += 1
                missing_ev.append({"rule": "missing_file", "file": str(im["file_name"]).replace("\\", "/"), "note": f"trong {jr}"})
                continue
            nid += 1
            idmap[im["id"]] = nid
            merged["images"].append({**im, "id": nid, "src_rel": rel,
                                     "file_name": rel[len("images/"):] if rel.startswith("images/") else rel})
        for a in d["annotations"]:
            if a["image_id"] in idmap:
                aid += 1
                name = cats.get(a["category_id"])
                if name is None and cat_id_to_pct is not None:
                    name = str(cat_id_to_pct(a["category_id"]))
                merged["annotations"].append({**a, "id": aid, "image_id": idmap[a["image_id"]], "src_cat_name": name})
        merged["categories"] = d.get("categories")
    print(f"File nhãn dùng: {used}; bỏ qua (không phải nhãn box): {[r for r in ann_rels if r not in used]}")
    print(f"{len(merged['images'])} ảnh có nhãn / {len(img_rels)} file ảnh; {len(merged['annotations'])} box; "
          f"{missing} ảnh trong json không tìm thấy file" + (f"; {ambiguous} ảnh bỏ vì id mơ hồ" if ambiguous else ""))
    if missing:
        print(f"  ví dụ ảnh không có file: {[e['file'] for e in missing_ev[:5]]} (quy tắc missing_file, ghi vào label_fix_log.json)")
    if missing > max(10, 0.005 * n_json) and os.environ.get("FA26_ALLOW_MISSING") != "1":
        raise RuntimeError(f"{missing}/{n_json} ảnh trong file nhãn NOMAD không có file ảnh (ví dụ {[e['file'] for e in missing_ev[:3]]}): "
                           f"thường do tên file trong nhãn khác tên trên Drive. Gửi log cho nhóm; nếu chắc Drive thiếu ảnh thật, "
                           f"đặt FA26_ALLOW_MISSING=1 để chạy tiếp (ghi số ảnh thiếu vào báo cáo).")
    merged["missing"] = missing_ev
    return merged, ann_local


def _season(month: int) -> str | None:
    """Tháng (bắc bán cầu, NOMAD quay ở Mỹ) -> mùa."""
    return {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer",
            8: "summer", 9: "fall", 10: "fall", 11: "fall"}.get(month)


def _act_range(r) -> tuple[int, int] | None:
    """Một khoảng khung trong activityLabels*.json -> (khung đầu, khung cuối). File gốc có vài khoảng viết sai
    (["0174.0334"], ["1140.1598"], ["0728"], ["0876", "1320}"]): lấy số đầu và số cuối trong đó."""
    n = [int(x) for x in re.findall(r"\d+", " ".join(map(str, r or [])))]
    return (n[0], n[-1]) if n else None


def nomad_activity_index(roots) -> dict[tuple[int, int], list[tuple[int, int, int, str]]]:
    """{(actor, độ cao): [(ưu tiên, khung đầu, khung cuối, hoạt động)]} từ raw_meta/activityLabels*.json của các phần NOMAD.
    File nước (activityLabels_waterRoutine.json, 9 actor ở hồ) ghi Swimming/Drowning cho đoạn mà file chính ghi Hiding:
    file nước được ưu tiên. Không có file nào thì trả {}."""
    out: dict = {}
    for prio, name in enumerate(("activityLabels.json", "activityLabels_waterRoutine.json")):
        p = next((Path(r) / "raw_meta" / name for r in roots if (Path(r) / "raw_meta" / name).is_file()), None)
        if p is None:
            continue
        for rec in load_json(p):
            for d, acts in (rec.get("labels") or {}).items():
                for act, rngs in (acts or {}).items():
                    for r in rngs or []:
                        lr = _act_range(r)
                        if lr:
                            out.setdefault((int(rec["id"]), int(d)), []).append((prio, lr[0], lr[1], act))
    return out


def nomad_activity(index: dict, actor, dist, file_name: str) -> str | None:
    """Hoạt động của một khung NOMAD. Khung nằm ở mép hai khoảng (khoảng sau bắt đầu đúng khung khoảng trước kết thúc):
    lấy hoạt động vừa bắt đầu. Khung ngoài mọi khoảng: None."""
    m = re.search(r"_f(\d+)\.\w+$", str(file_name))
    if not m or actor is None or dist is None:
        return None
    f = int(m.group(1))
    hits = [(prio, lo, act) for prio, lo, hi, act in index.get((int(actor), int(dist)), []) if lo <= f <= hi]
    return max(hits)[2] if hits else None


def nomad_actor_meta(ann_local: dict) -> dict[int, dict]:
    """Đọc metadata.json (mỗi actor: địa điểm, thời tiết, mùa) nếu nhận ra cấu trúc; không thì in cấu trúc và trả {}.

    Bài báo: 12 địa điểm, chỉ 1 là công viên rừng. Gắn "location" vào ảnh để tách riêng kết quả ở địa điểm rừng.
    File thật (bản 2024): list 100 mục {"id", "environmental": {"date[MM-DD]", "location", "weather": {"descriptor", ...},
    ...}, "demographic": {...}, "notes"}. Chỉ đọc "location" trong "environmental" ("location" trong "demographic.outfit"
    là vị trí quần áo). Mùa suy ra từ tháng trong "date[MM-DD]". Vẫn đọc được dạng phẳng cũ (khoá location/weather/season).
    """
    p = next((v for k, v in ann_local.items() if k.rsplit("/", 1)[-1].lower() == "metadata.json"), None)
    if p is None:
        return {}
    d = load_json(p)
    recs = []
    if isinstance(d, dict):
        recs = [(k, v) for k, v in d.items() if isinstance(v, dict)]
        if not recs:
            recs = [(None, v) for vs in d.values() if isinstance(vs, list) for v in vs if isinstance(v, dict)]
    elif isinstance(d, list):
        recs = [(None, v) for v in d if isinstance(v, dict)]
    out, notes = {}, {}
    for k, v in recs:
        actor = None
        keys = [k] + [v[x] for x in v if "actor" in x.lower() or x.lower() in ("id", "name", "video")]
        for c in keys:
            m = ACTOR_RE.search(str(c)) if c is not None else None
            if m:
                actor = int(m.group(1))
                break
            if isinstance(c, int) or (isinstance(c, str) and c.isdigit()):
                actor = int(c)
                break
        if actor is None:
            continue
        sel = {}
        env = next((v[x] for x in v if x.lower().startswith("environ") and isinstance(v[x], dict)), None)
        for src in ([env] if env else []) + [v]:
            for key, val in src.items():
                kl = key.lower()
                for tag in ("location", "weather", "season"):
                    if tag in kl and tag not in sel:
                        if isinstance(val, dict):  # weather: {"descriptor": "Sunny", "temperature[F]": ...}
                            val = next((val[x] for x in val if "descr" in x.lower()), None)
                        if isinstance(val, (str, int, float)) and not isinstance(val, bool) and str(val).strip():
                            sel[tag] = str(val).strip()
                if kl.startswith("date") and "season" not in sel:
                    mm = re.match(r"\s*(\d{1,2})\D", str(val))
                    if mm and _season(int(mm.group(1))):
                        sel["season"] = _season(int(mm.group(1)))
        if sel:
            out[actor] = sel
        if str(v.get("notes") or "").strip():
            notes[actor] = str(v["notes"]).strip()
    if out:
        print(f"metadata.json: {len(out)} actor có địa điểm/thời tiết/mùa. Địa điểm (số actor): "
              f"{Counter(v.get('location') for v in out.values()).most_common(15)}")
        print(f"  thời tiết: {Counter(v.get('weather') for v in out.values()).most_common(8)}; "
              f"mùa: {Counter(v.get('season') for v in out.values()).most_common()}")
        who = {a: t for a, t in notes.items() if "actor" in t.lower()}  # ghi chú về người khác trong khung hình
        if who:
            print(f"  ghi chú về người khác trong khung hình (xử lý bằng quy tắc actor_mix, multi_person, ambiguous_ignore): "
                  + "; ".join(f"actor {a}: {t}" for a, t in sorted(who.items())))
    else:
        print("metadata.json: chưa nhận ra cấu trúc (bỏ qua, không ảnh hưởng stage). Đầu file:", json.dumps(d, ensure_ascii=False)[:300])
    return out


def _dir_bytes(root: Path) -> int:
    return sum(f.stat().st_size for f in Path(root).rglob("*") if f.is_file())


def nomad_stage(source, out_root, *, actors=None, max_side: int = IMG_SIDE, quality: int = 90, seed: int = 0,
                folds_json: str | None = None, include_tn: bool = True, sahi_per_distance: int = 100,
                vis_field: str | None = None, cat_id_to_pct=None, max_hours: float = 11.0, max_output_gb: float = 18.0,
                t_start: float | None = None, workers: int | None = None, single_actor: bool = True, progress=None) -> dict:
    """Stage NOMAD: gộp nhãn, đọc actor/độ cao từ tên file, ánh xạ 10 mức -> 4 nhóm, chia theo actor, thu nhỏ ảnh.

    source: thư mục NOMAD gốc (đường dẫn) hoặc DriveSource (tải thẳng từ Drive của tác giả, không cần ổ lớn).
    actors: actor cần làm trong lần chạy này ("1-50", [1, 2], None = tất cả). Ảnh được làm lần lượt theo actor và
      dừng gọn trước max_hours giờ (tính từ t_start) hoặc trước max_output_gb GiB (output Kaggle tối đa 20 GB).
      Actor còn lại chạy ở lần sau (notebook mới); output các lần chạy được notebook 01a gộp thành dataset fa26-nomad
      (find_staged đọc các phần trong đó).
    sahi_per_distance: giữ thêm ảnh gốc (5472x3078) của tối đa N ảnh test mỗi độ cao cho phần SAHI (0 = bỏ).
    single_actor: mỗi khung hình NOMAD có đúng một người (bài báo) -> dùng thêm quy tắc một-người khi sửa nhãn.
    progress: hàm nhận một dict sau mỗi actor (vd. DataRun.log để vẽ biểu đồ trên wandb); lỗi của nó không làm dừng stage.
    Nhãn được đổi sang bộ trường chung (giống ForestPersons, che khuất 4 mức theo NOMAD_VIS_MAIN; khi đọc nhãn, Staged
    tính lại vis/vis_alt từ vis_raw theo code hiện tại) và sửa lỗi bằng clean_labels(); nhãn gốc giữ ở
    annotations/raw_*.json, nhật ký sửa ở label_fix_log.json.
    """
    t_start = t_start or time.time()
    source, out_root = as_source(source), Path(out_root)
    merged, ann_local = nomad_collect(source, cat_id_to_pct)
    ann_md5 = {rel: hashlib.md5(Path(p).read_bytes()).hexdigest() for rel, p in sorted(ann_local.items())}
    bad = []
    for im in merged["images"]:
        actor, dist, tn = nomad_parse(im["file_name"])
        im.update(actor=actor, distance_m=dist, tn=tn, seq=f"actor{actor:03d}" if actor is not None else None)
        if actor is None or dist is None:
            bad.append(im["file_name"])
    if bad:
        print(f"{len(bad)} ảnh không đọc được actor/độ cao, ví dụ: {bad[:5]}")
        raise RuntimeError("Sửa nomad_parse() (ACTOR_RE / DIST_RES) cho đúng quy tắc tên file rồi chạy lại.")
    if not include_tn:
        merged["images"] = [im for im in merged["images"] if not im["tn"]]
    to_pct, how = nomad_vis_mapper(merged["annotations"], vis_field)
    print(f"Mức che khuất đọc từ: {how}")
    n_bad_vis = 0
    for a in merged["annotations"]:
        p = to_pct(a)
        if p not in NOMAD_VIS_MAIN:  # thiếu hoặc lạ: giữ box, vis = None (đếm ở vis_missing), không dừng cả lần chạy
            n_bad_vis += 1
            p = None
        a["vis_pct"] = p
    if n_bad_vis > max(5, 0.01 * len(merged["annotations"])):
        raise RuntimeError(f"{n_bad_vis}/{len(merged['annotations'])} box không đọc được mức che khuất (ví dụ "
                           f"{[a for a in merged['annotations'] if a['vis_pct'] is None][:2]}). Truyền vis_field=... hoặc "
                           f"cat_id_to_pct=... cho đúng.")
    if n_bad_vis:
        print(f"  {n_bad_vis} box thiếu hoặc sai mức che khuất: giữ box, không tính vào AP theo mức che khuất (vis_missing).")
    print("Số box theo mức NOMAD (% cơ thể nhìn thấy, cận trên):", dict(sorted(Counter(a["vis_pct"] for a in merged["annotations"]).items(), key=lambda t: str(t[0]))))
    print("Đổi sang 4 mức chung của ForestPersons (20 che nặng, 40 che một phần, 70 che ít, 100 không che):",
          dict(sorted(Counter(NOMAD_VIS_MAIN.get(a["vis_pct"]) for a in merged["annotations"]).items(), key=lambda t: str(t[0]))),
          "| cách ngưỡng số (vis_alt, để kiểm tra độ nhạy):",
          dict(sorted(Counter(NOMAD_VIS_ALT.get(a["vis_pct"]) for a in merged["annotations"]).items(), key=lambda t: str(t[0]))))
    actor_meta = nomad_actor_meta(ann_local)
    for im in merged["images"]:
        im.update(actor_meta.get(im["actor"], {}))
    raw_meta = out_root / "raw_meta"  # metadata.json, activityLabels*.json: nhỏ, giữ lại để phân tích sau
    for rel, p in ann_local.items():
        if Path(p).stat().st_size < 20 * 2**20:
            raw_meta.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, raw_meta / rel.rsplit("/", 1)[-1])
    if source.kind == "drive":
        save_json(source.files, raw_meta / "drive_listing.json")

    all_actors = sorted({im["actor"] for im in merged["images"]})
    dists = Counter(im["distance_m"] for im in merged["images"])
    print(f"{len(all_actors)} actor (bài báo: 100); số ảnh theo độ cao: {dict(sorted(dists.items()))}")
    for d in NOMAD_DISTANCES:
        assert dists.get(d), f"Không có ảnh nào ở {d} m — kiểm tra lại nomad_parse()"
    split = nomad_actor_split(all_actors, seed, folds_json)
    save_json(split, out_root / "splits" / "nomad_actor_split.json")
    actor_split = {a: s for s in ("train", "val", "test") for a in split[s]}

    def nomad_common(sz: dict, actors_ok=None) -> tuple[dict, list]:
        """Nhãn NOMAD -> bộ trường chung, toạ độ gốc. sz: image_id -> (orig_w, orig_h, new_w, new_h).
        Trả về (splits, nhật ký rescale/size_mismatch)."""
        out = {s: {"images": [], "annotations": [], "categories": CATEGORIES} for s in ("train", "val", "test")}
        where = {}
        mine_ims = [im for im in merged["images"] if im["id"] in sz and (actors_ok is None or im["actor"] in actors_ok)]
        scale, ev, drop = _size_events(mine_ims, lambda im: sz[im["id"]], lambda im: actor_split[im["actor"]],
                                       lambda im: im["file_name"])
        for im in mine_ims:
            if im["id"] in drop:
                continue
            s = actor_split[im["actor"]]
            ow, oh, nw, nh = sz[im["id"]]
            out[s]["images"].append({"id": im["id"], "file_name": im["file_name"], "width": nw, "height": nh,
                                     "orig_width": ow, "orig_height": oh, "source": "nomad", "seq": im["seq"], "split": s,
                                     "distance_m": im["distance_m"], "actor": im["actor"], "tn": bool(im["tn"]),
                                     "location": im.get("location"), "weather": im.get("weather"), "season": im.get("season")})
            where[im["id"]] = s
        for a in merged["annotations"]:
            s = where.get(a["image_id"])
            if s is None:
                continue
            p = a["vis_pct"]
            bb = list(a["bbox"]) if isinstance(a.get("bbox"), (list, tuple)) else a.get("bbox")
            if a["image_id"] in scale and _box_ok(bb):
                sx, sy = scale[a["image_id"]]
                bb = [bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy]
            out[s]["annotations"].append({"id": a["id"], "image_id": a["image_id"], "category_id": PERSON_ID, "bbox": bb,
                                          "area": None, "iscrowd": 1 if a.get("iscrowd") else 0, "vis": NOMAD_VIS_MAIN.get(p),
                                          "vis_alt": NOMAD_VIS_ALT.get(p), "vis_raw": p, "pose": None, "src_id": a["id"], "fix": []})
        return out, ev

    sz_json = {im["id"]: (int(im["width"]), int(im["height"]), *new_size(int(im["width"]), int(im["height"]), max_side))
               for im in merged["images"] if isinstance(im.get("width"), (int, float)) and isinstance(im.get("height"), (int, float))
               and im["width"] > 0 and im["height"] > 0}
    # xem trước trên cả bộ, theo kích thước ghi trong nhãn, kèm hậu kiểm: lỗi code lộ ra trước khi tải ảnh
    prev_clean, _, prev = clean_labels(nomad_common(sz_json)[0], source="nomad", single_actor=single_actor)
    validate_labels(prev_clean, source="nomad", single_actor=single_actor)
    print_label_summary(prev, "Xem trước nhãn NOMAD cần sửa (cả bộ, theo kích thước trong file nhãn)")
    want = parse_actor_spec(actors, all_actors)
    if not want:
        raise RuntimeError(f"ACTORS = {actors!r} không khớp actor nào trong nhãn ({ranges_str(all_actors)})")
    want_seq = {f"actor{a:03d}" for a in want}
    for t in sorted((out_root / "images_tar").glob("*.tar")):
        if t.stem not in want_seq:  # tar của lần chạy khác còn sót trong cùng thư mục output
            print(f"  xoá {t.name} (không thuộc ACTORS lần này)")
            t.unlink()

    # Tập con SAHI chọn trên TOÀN BỘ ảnh test (như nhau ở mọi lần chạy), mỗi lần chạy chỉ ghi ảnh của actor mình làm.
    sahi_ids = set()
    if sahi_per_distance:
        by_d = defaultdict(list)
        for im in sorted(merged["images"], key=lambda im: im["id"]):
            if actor_split[im["actor"]] == "test":
                by_d[im["distance_m"]].append(im)
        for d, lst in sorted(by_d.items()):
            random.Random(seed).shuffle(lst)
            sahi_ids |= {im["id"] for im in lst[:sahi_per_distance]}

    by_seq = defaultdict(list)
    for im in merged["images"]:
        by_seq[im["seq"]].append(im)
    tmp_out = SCRATCH / "nomad_stage_out"
    orig_tar = out_root / "images_orig.tar"
    prog_path = out_root / "stage_progress.json"  # chạy lại trong cùng thư mục output sẽ bỏ qua actor đã xong
    prog = load_json(prog_path) if prog_path.exists() else {}
    if not prog and orig_tar.exists():
        orig_tar.unlink()
    n_want_imgs = sum(len(by_seq[f"actor{a:03d}"]) for a in want)
    print(f"Lần chạy này: {len(want)} actor ({ranges_str(want)}), {n_want_imgs} ảnh; dừng gọn trước {max_hours:g} giờ "
          f"hoặc {max_output_gb:g} GB output. Thu nhỏ về cạnh dài {max_side}.")
    sizes, done, stopped, skipped = {}, [], None, []
    t_loop, n_new, bytes_new, n_img_done, n_img_new = time.time(), 0, 0, 0, 0  # n_img_new: chỉ ảnh của lần chạy này
    _progress(progress, actors_done=0, actors_total=len(want), images_done=0, images_total=n_want_imgs,
              output_gb=_dir_bytes(out_root) / 2**30, hours=(time.time() - t_start) / 3600, skipped_images=0)
    if source.kind == "drive":  # chốt cứng: actor đang tải mà quá max_hours + 0,5 giờ thì bỏ dở, vẫn kịp ghi STAGED.json
        source.deadline = t_start + (max_hours + 0.5) * 3600
    for actor in want:
        seq = f"actor{actor:03d}"
        ims = by_seq[seq]
        tar_path = out_root / "images_tar" / f"{seq}.tar"
        dp = prog.get(seq)
        if dp and tar_path.exists() and all(im["file_name"] in dp for im in ims):
            for im in ims:
                v = dp[im["file_name"]]
                if isinstance(v, list):
                    sizes[im["id"]] = tuple(v)
                else:  # ảnh đã bị bỏ ở lần chạy trước
                    skipped.append({"actor": actor, "id": im["id"], "file": im["src_rel"], "reason": str(v)})
            done.append(actor)
            n_img_done += len(ims)
            continue
        if n_new:  # còn đủ giờ và đủ chỗ cho thêm một actor (dự phòng 30 %)?
            per_t, per_b = (time.time() - t_loop) / n_new, bytes_new / n_new
            if time.time() - t_start + 1.3 * per_t > max_hours * 3600:
                stopped = "hết giờ"
                break
            if _dir_bytes(out_root) + 1.3 * per_b > max_output_gb * 2**30:
                stopped = "đầy output"
                break
        rels = sorted({im["src_rel"] for im in ims})  # một file chỉ tải một lần, kể cả khi nhãn ghi trùng
        try:
            local = source.fetch(rels)
        except Exception as e:  # lỗi tải không tự khỏi (hết lượt tải, mạng): giữ các actor đã xong, vẫn ghi STAGED.json
            source.release(rels)
            if source.kind == "drive":
                shutil.rmtree(source.cache, ignore_errors=True)
            stopped = f"lỗi khi tải actor {actor}: {str(e)[:300]}"
            print("  " + stopped)
            break
        # Lỗi bất kỳ khi xử lý actor này (ảnh hỏng hàng loạt, đầy ổ, ...): bỏ actor này, giữ các actor đã xong, vẫn ghi STAGED.json.
        try:
            miss = getattr(source, "last_failed", {})
            bad = {im["id"]: miss.get(im["src_rel"], "không tải được") for im in ims if im["src_rel"] not in local}
            jobs = list({im["file_name"]: (str(local[im["src_rel"]]), str(tmp_out / im["file_name"]), max_side, quality)
                         for im in ims if im["id"] not in bad}.values())
            res = {r[0]: r for r in resize_many(jobs, workers=workers or max(8, os.cpu_count() or 1))} if jobs else {}
            a_sizes, a_prog, nb = {}, {}, 0
            for im in ims:
                if im["id"] in bad:
                    continue
                _, ow, oh, nw, nh, b, err = res[str(tmp_out / im["file_name"])]
                if err:
                    bad[im["id"]] = f"không đọc được ảnh ({err})"
                    continue
                a_sizes[im["id"]] = (ow, oh, nw, nh)
                a_prog[im["file_name"]] = [ow, oh, nw, nh]
            if len(bad) > max(3, MAX_SKIP_FRAC * len(ims)):
                raise RuntimeError(f"{len(bad)}/{len(ims)} ảnh hỏng hoặc không tải được (ví dụ: {next(iter(bad.values()))}) — "
                                   f"có thể là lỗi Drive hoặc mạng, không phải lỗi từng ảnh. Chạy lại actor này sau")
            ok = [im for im in ims if im["id"] not in bad]
            nb += tar_folder(tmp_out, sorted({im["file_name"] for im in ok}), tar_path)
            sahi_here = sorted({im["file_name"]: im for im in ok if im["id"] in sahi_ids}.values(), key=lambda im: im["file_name"])
            if sahi_here:
                nb += tar_append(orig_tar, [(local[im["src_rel"]], im["file_name"]) for im in sahi_here])
        except Exception as e:
            tar_path.unlink(missing_ok=True)
            shutil.rmtree(tmp_out, ignore_errors=True)
            source.release(rels)
            if prog.pop(seq, None) is not None:
                save_json(prog, prog_path)
            stopped = f"lỗi ở actor {actor}: {type(e).__name__}: {str(e)[:300]}"
            print("  " + stopped)
            break
        for im in ims:
            if im["id"] in bad:
                print(f"  BỎ ẢNH {im['src_rel']}: {bad[im['id']]}")
                skipped.append({"actor": actor, "id": im["id"], "file": im["src_rel"], "reason": bad[im["id"]]})
                a_prog[im["file_name"]] = f"BỎ: {bad[im['id']]}"
        sizes.update(a_sizes)
        prog[seq] = a_prog
        shutil.rmtree(tmp_out, ignore_errors=True)
        source.release(rels)
        save_json(prog, prog_path)
        done.append(actor)
        n_new += 1
        n_img_done += len(ims)
        n_img_new += len(ims)
        bytes_new += nb
        el = time.time() - t_start
        left = [a for a in want if a not in done]
        speed = f", Drive {source.speed_mb_s():.0f} MB/s" if source.kind == "drive" else ""
        gb, eta = _dir_bytes(out_root) / 2**30, len(left) * (time.time() - t_loop) / n_new / 3600
        print(f"  [{len(done)}/{len(want)}] actor {actor}: {len(ims)} ảnh; đã chạy {el / 3600:.2f} giờ, output "
              f"{gb:.1f} GB{speed}; còn {len(left)} actor ≈ {eta:.1f} giờ")
        _progress(progress, actors_done=len(done), actors_total=len(want), actor=actor, images_done=n_img_done,
                  images_total=n_want_imgs, output_gb=gb, hours=el / 3600, skipped_images=len(skipped), eta_hours=eta,
                  drive_mb_s=source.speed_mb_s() if source.kind == "drive" else None,
                  images_per_min=n_img_new / max(1e-9, (time.time() - t_loop) / 60))

    remaining = [a for a in want if a not in done]
    if sahi_per_distance:
        save_json({"image_ids": sorted(i for i in sahi_ids if i in sizes)}, out_root / "annotations" / "sahi_subset.json")
    if skipped:
        print(f"Đã bỏ {len(skipped)} ảnh hỏng hoặc không tải được (ghi trong STAGED.json, mục skipped_images; ghi vào báo cáo).")
    meta = {"dataset": "nomad", "stage_version": STAGE_VERSION, "code_md5": code_md5(), "ann_md5": ann_md5,
            "skipped_images": skipped, "split_by": "actor", "actors_done": done, "remaining": remaining, "all_actors": all_actors,
            "folds": split["folds"], "seed": seed, "max_side": max_side, "quality": quality, "vis_how": how,
            "box_convention": "unknown", "vis_scheme": NOMAD_VIS_SCHEME,
            "vis_map_main": {str(k): v for k, v in NOMAD_VIS_MAIN.items()},
            "vis_map_alt": {str(k): v for k, v in NOMAD_VIS_ALT.items()},
            "source": source.kind, "transfer": source.stats, "stopped": stopped,
            "n_parts": None, "part_index": None, "created": time.strftime("%Y-%m-%d %H:%M"),
            "dataset_name": f"fa26-nomad-a{min(done):03d}-{max(done):03d}" if done else None}
    by_id = {im["id"]: im for im in merged["images"]}
    bad_log = [{"rule": "bad_image", "split": actor_split[k["actor"]], "file": by_id[k["id"]]["file_name"], "image_id": k["id"],
                "note": k["reason"]} for k in skipped if k["actor"] in set(done) and k["id"] in by_id]
    # ảnh trong nhãn không có file: mỗi lần chạy ghi ảnh của actor mình làm; không đọc được actor -> lần chạy có actor nhỏ nhất
    for e in merged.get("missing", []):
        actor = nomad_parse(e["file"])[0]
        if actor in set(done) or (actor not in actor_split and min(all_actors) in set(done)):
            bad_log.append({**e, "split": actor_split.get(actor), "image_id": None})
    raw_common, size_log = nomad_common(sizes, set(done))
    finalize_labels(out_root, raw_common, source="nomad", single_actor=single_actor, meta=meta, pre_log=bad_log + size_log)
    others = sorted(set(all_actors) - set(want))
    print(f"Lần chạy này xong {len(done)} actor: {ranges_str(done) or '(không có)'}"
          + (f" — dừng sớm vì {stopped}." if stopped else "."))
    if remaining:
        print(f"CÒN {len(remaining)} actor chưa làm: chạy tiếp với ACTORS = \"{ranges_str(remaining)}\" (cách làm ở dòng 2) cuối notebook)")
    elif others:
        print(f"Các actor không thuộc lần chạy này: {ranges_str(others)} (cần có ở một lần chạy khác).")
    return meta


def draw_boxes_sample(coco: dict, image_path, out_png, n: int = 12, by: str = "vis", seed: int = 0) -> Path:
    """Vẽ n ảnh có box, trải đều theo trường `by` — dùng để kiểm tra bằng mắt quy ước box (Bước 11)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rng = random.Random(seed)
    per = defaultdict(list)
    for a in coco["annotations"]:
        per[a.get(by)].append(a)
    imgs = {im["id"]: im for im in coco["images"]}
    picks = []
    keys = sorted(per, key=str)
    while len(picks) < n and any(per.values()):
        for k in keys:
            if per[k] and len(picks) < n:
                picks.append(per[k].pop(rng.randrange(len(per[k]))))
    if not picks:
        print("Không có box nào để vẽ.")
        return None
    cols = 4
    rows = math.ceil(len(picks) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    for ax, a in zip(np.array(axes).ravel(), picks):
        im = imgs[a["image_id"]]
        x, y, w, h = a["bbox"]
        pad = max(w, h) * 0.6
        with Image.open(image_path(im)) as I:
            crop = I.crop((max(0, x - pad), max(0, y - pad), min(I.width, x + w + pad), min(I.height, y + h + pad)))
            ax.imshow(crop)
        ox, oy = max(0, x - pad), max(0, y - pad)
        ax.add_patch(plt.Rectangle((x - ox, y - oy), w, h, fill=False, color="lime", lw=2))
        ax.set_title(f"{by}={a.get(by)}  {im.get('distance_m', '')}", fontsize=9)
    for ax in np.array(axes).ravel():
        ax.axis("off")
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=90)
    plt.close(fig)
    return Path(out_png)


# ============================================================================ 3. Đọc dữ liệu đã stage

DATA_USED: dict[str, list[str]] = {}  # bộ -> tên các dataset đang dùng (Staged ghi lại), để run đánh giá ghi lineage wandb


SEARCH_DEPTH = 8  # số cấp thư mục dưới /kaggle/input được tìm: .../datasets/<chủ>/<slug>/<thư mục zip>/<phần>/STAGED.json
MERGED_FILE = "MERGED.json"  # ở gốc dataset đã gộp (notebook 01a): tên dataset, danh sách các phần
_SKIP_DIRS = {"images_tar", "images_orig", "label_review", "annotations", "raw_meta", "splits", "wandb", "__pycache__",
              ".ipynb_checkpoints"}


def _walk_inputs(root):
    """(thư mục, tên các file) dưới root, tới SEARCH_DEPTH cấp, đi theo symlink. Không đi vào trong một phần đã stage (thư mục
    có STAGED.json/JOINT.json) và các thư mục ảnh, nên vẫn nhanh khi Kaggle đã giải nén ảnh."""
    root = Path(root)
    if not root.is_dir():
        return
    base = len(root.parts)
    for d, subdirs, files in os.walk(root, followlinks=True):
        yield Path(d), files
        if len(Path(d).parts) - base >= SEARCH_DEPTH - 1 or "STAGED.json" in files or "JOINT.json" in files:
            subdirs[:] = []
        else:
            subdirs[:] = sorted(x for x in subdirs if x not in _SKIP_DIRS and not x.endswith(".tar"))


def input_hits(root, name: str) -> list[Path]:
    """Mọi file `name` (STAGED.json, JOINT.json, MERGED.json) dưới root (xem _walk_inputs)."""
    return sorted({d / name for d, files in _walk_inputs(root) if name in files})


def _zip_markers(zp: Path, with_names: bool = False) -> list:
    """Nội dung các STAGED.json/JOINT.json trong một file zip (chỉ đọc mục lục và mấy file nhỏ, không giải nén ảnh).
    with_names: trả về (tên trong zip, nội dung)."""
    try:
        with zipfile.ZipFile(zp) as zf:
            hits = [n for n in zf.namelist() if n.rsplit("/", 1)[-1] in ("STAGED.json", "JOINT.json")]
            return [(n, zf.read(n)) if with_names else zf.read(n) for n in hits]
    except (zipfile.BadZipFile, OSError):
        return []


def _marker_dataset(name: str, data: bytes) -> str | None:
    """Bộ dữ liệu của một file đánh dấu: 'joint' cho JOINT.json, trường dataset ('fp'/'nomad') cho STAGED.json."""
    if name.rsplit("/", 1)[-1] == "JOINT.json":
        return "joint"
    try:
        return json.loads(data).get("dataset")
    except Exception:
        return None


def unzip_inputs(root, dataset: str | None = None) -> list[Path]:
    """Phòng khi dữ liệu trong Input còn nằm trong file .zip (Kaggle không tự giải nén file zip của dataset, hoặc output
    notebook được lưu thành _output_.zip): zip nào chứa STAGED.json/JOINT.json mà bản giải nén chưa có trong Input thì giải
    nén vào SCRATCH/unzipped/ (kiểm tra ổ trống trước). dataset ('fp', 'nomad', 'joint'): chỉ giải nén zip của bộ đó. Không
    có zip như vậy thì không làm gì. Trả về các thư mục đã giải nén."""
    root = Path(root)
    zips = sorted({d / f for d, files in _walk_inputs(root) for f in files if f.lower().endswith(".zip")})
    if not zips:
        return []
    have = {hashlib.md5(p.read_bytes()).hexdigest() for n in ("STAGED.json", "JOINT.json") for p in input_hits(root, n)}
    out = []
    for z in zips:
        named = _zip_markers(z, with_names=True)
        if dataset and not any(_marker_dataset(n, b) == dataset for n, b in named):
            continue  # zip của bộ khác: không giải nén (đỡ tốn ổ)
        marks = [b for _, b in named]
        if not marks or all(hashlib.md5(m).hexdigest() in have for m in marks):
            continue  # không phải dữ liệu đã stage, hoặc Kaggle đã giải nén (có cả bản giải nén)
        dst = SCRATCH / "unzipped" / hashlib.md5(str(z.resolve()).encode()).hexdigest()[:10]
        if not (dst / ".done").exists():
            with zipfile.ZipFile(z) as zf:
                need = sum(i.file_size for i in zf.infolist())
                free = shutil.disk_usage(SCRATCH).free
                print(f"Giải nén {z} ({need / 2**30:.1f} GB; ổ còn trống {free / 2**30:.1f} GB) vì Kaggle chưa giải nén file này")
                if need > 0.95 * free:
                    raise RuntimeError(f"Không đủ ổ đĩa để giải nén {z} ({need / 2**30:.1f} GB, ổ còn trống {free / 2**30:.1f} GB). "
                                       f"Ghi lại hai số này, báo nhóm.")
                shutil.rmtree(dst, ignore_errors=True)
                zf.extractall(dst)
            if (z.parent / MERGED_FILE).is_file():  # giữ tên dataset đã gộp cho lineage wandb (data_names)
                shutil.copy(z.parent / MERGED_FILE, dst / MERGED_FILE)
            (dst / ".done").touch()
        (dst / ".source").write_text(str(z))   # file zip gốc trong Input (temp_part_datasets cần biết nó thuộc dataset nào)
        out.append(dst)
    return out


def search_roots(root, dataset: str | None = None) -> list[Path]:
    """Nơi tìm dữ liệu: Input, cộng các thư mục giải nén từ zip còn nằm nguyên trong Input (unzip_inputs; chỉ zip của bộ
    `dataset` nếu có)."""
    return [Path(root), *unzip_inputs(root, dataset)]


def list_inputs(root, datasets=("fp", "nomad")) -> list[tuple[str, str, str]]:
    """Liệt kê các phần trong Input mà không giải nén gì: (bộ, tên phần, chỗ chứa). Phần còn nằm trong file zip thì đọc
    STAGED.json ngay trong zip."""
    root = Path(root)
    out = []
    for p in input_hits(root, "STAGED.json"):
        try:
            m = load_json(p)
        except Exception:
            continue
        if m.get("dataset") in datasets:
            out.append((m["dataset"], part_name(m) or p.parent.name, str(p.parent)))
    for z in sorted({d / f for d, files in _walk_inputs(root) for f in files if f.lower().endswith(".zip")}):
        for n, b in _zip_markers(z, with_names=True):
            if n.rsplit("/", 1)[-1] != "STAGED.json":
                continue
            try:
                m = json.loads(b)
            except Exception:
                continue
            if m.get("dataset") in datasets:
                out.append((m["dataset"], part_name(m) or z.stem, f"{z} (còn nén, notebook tự giải nén)"))
    return out


def merged_of(root) -> dict | None:
    """MERGED.json của dataset đã gộp chứa phần `root` (tìm ở vài cấp thư mục cha), hoặc None nếu phần này là một dataset
    hay output notebook riêng."""
    r = Path(root)
    for up in list(r.parents)[:4]:
        p = up / MERGED_FILE
        if p.is_file():
            try:
                m = load_json(p)
            except Exception:
                return None
            if r.name in {x.get("name") for x in m.get("parts", [])}:
                return m
    return None


def data_names(roots) -> list[str]:
    """Tên dataset của từng phần (một tên mỗi phần), để ghi lineage wandb: tên dataset đã gộp (MERGED.json, vd.
    fa26-forestpersons) nếu phần nằm trong dataset gộp; không thì tên ghi lúc stage (STAGED.json, cũng là tên artifact
    dataset-meta trên wandb), không có nữa thì tên thư mục trong Input."""
    out = []
    for r in roots:
        m = merged_of(r)
        if m and m.get("slug"):
            out.append(m["slug"])
            continue
        try:
            out.append(part_name(load_json(Path(r) / "STAGED.json")) or Path(r).name)
        except Exception:
            out.append(Path(r).name)
    return out


def input_label(root, base=None) -> str:
    """Tên dễ đọc của chỗ chứa một phần trong Input, để báo lỗi: "dataset gộp fa26-forestpersons, phần ..." hoặc
    "fa26-forestpersons-p0 (notebooks/<chủ>/<notebook>/...)" với đường dẫn tính từ thư mục Input."""
    r = Path(root)
    m = merged_of(r)
    name = (part_names([r]) or [r.name])[0]
    if m and m.get("slug"):
        return f"dataset gộp {m['slug']}, phần {name}"
    try:
        rel = r.relative_to(base) if base else r
    except ValueError:
        rel = r
    return f"{name} ({rel})"


def part_name(m: dict) -> str | None:
    """Tên phần ghi lúc stage (STAGED.json, dataset_name), vd. fa26-forestpersons-p1-v001-004. Phần stage bằng bản code
    trước chưa ghi tên: NOMAD fa26-nomad-a<actor đầu>-<actor cuối>, ForestPersons fa26-forestpersons-p<PART_INDEX>."""
    if m.get("dataset_name"):
        return m["dataset_name"]
    if m.get("dataset") == "nomad" and m.get("actors_done"):
        a = m["actors_done"]
        return f"fa26-nomad-a{min(a):03d}-{max(a):03d}"
    if m.get("dataset") == "fp" and m.get("part_index") is not None:
        return f"fa26-forestpersons-p{m['part_index']}"
    return None


def part_names(roots) -> list[str]:
    """Tên lúc stage của từng phần (part_name), vd. fa26-forestpersons-p0; không có thì tên thư mục."""
    out = []
    for r in roots:
        try:
            out.append(part_name(load_json(Path(r) / "STAGED.json")) or Path(r).name)
        except Exception:
            out.append(Path(r).name)
    return out


def find_staged(dataset: str, search_root: str | None = None) -> list[Path]:
    """Tìm mọi thư mục có STAGED.json của dataset ('fp' hoặc 'nomad') trong /kaggle/input (hoặc search_root)."""
    root = Path(search_root or os.environ.get("FA26_INPUT") or ("/kaggle/input" if IS_KAGGLE else WORK_DIR))
    found = []
    hits = [h for r in search_roots(root, dataset) for h in input_hits(r, "STAGED.json")]
    for p in hits:
        try:
            if load_json(p).get("dataset") == dataset:
                found.append(p.parent)
        except Exception:
            pass
    found = sorted(set(found), key=lambda p: (merged_of(p) is None, str(p)))  # bản trong dataset gộp đứng trước
    seen, uniq = {}, []
    for p in found:  # cùng một phần có ở dataset gộp và ở output notebook stage (hoặc thêm hai lần): giữ một bản
        h = _file_md5(p / "STAGED.json")
        if h in seen:
            print(f"Bỏ bản trùng y hệt: {input_label(p, root)} (đã có ở {input_label(seen[h], root)}).")
            continue
        seen[h] = p
        uniq.append(p)
    found = sorted(uniq)
    if not found:
        raise FileNotFoundError(f"Không thấy dữ liệu đã stage cho '{dataset}' trong {root}. Bấm Add Input và thêm dataset "
                                f"{FINAL[dataset]['slug']} (notebook 01a: output các notebook stage của bộ này).")
    metas = [load_json(p / "STAGED.json") for p in found]
    old = sorted({str(m.get("stage_version")) for m in metas if m.get("stage_version") != STAGE_VERSION})
    if old:
        raise RuntimeError(f"Dữ liệu {dataset} được stage bằng bản code cũ (stage_version {old}, bản hiện tại {STAGE_VERSION}): "
                           f"nhãn chưa theo bộ trường chung và chưa sửa lỗi. Stage lại bằng notebook 00/01 với fa26_common.py mới.")
    for k in ("stage_version", "max_side", "quality", "hf_revision", "n_parts", "all_actors", "folds", "seed", "vis_map",
              "vis_how", "ann_md5", "label_schema", "single_actor"):
        vals = {json.dumps(m.get(k), sort_keys=True) for m in metas}
        if len(vals) > 1:
            raise RuntimeError(f"Các phần dữ liệu {dataset} không cùng cấu hình ({k} khác nhau: {sorted(vals)[:3]}). "
                               f"Chỉ thêm các dataset tạo cùng một cấu hình.")
    if any("actors_done" in m for m in metas):  # NOMAD: mỗi lần chạy một nhóm actor
        cnt = Counter(a for m in metas for a in m.get("actors_done", []))
        dup = sorted(a for a, c in cnt.items() if c > 1)
        if dup:
            dd = set(dup)
            holders = [input_label(p, root) for p, m in zip(found, metas) if dd & set(m.get("actors_done", []))]
            raise RuntimeError(f"Actor NOMAD {ranges_str(dup)} có ở nhiều chỗ trong Input: {'; '.join(holders)}. "
                               + DUP_HINT)
        miss = sorted(set(metas[0]["all_actors"]) - set(cnt))
        if miss:
            msg = (f"Thiếu {len(miss)}/{len(metas[0]['all_actors'])} actor NOMAD: {ranges_str(miss)}. "
                   f"Chạy notebook 01 với ACTORS = \"{ranges_str(miss)}\", rồi " + MISS_HINT.format(slug=FINAL["nomad"]["slug"]))
            if os.environ.get("FA26_ALLOW_PARTIAL") != "1":
                raise RuntimeError(msg + " (Chỉ để thử code trên dữ liệu thiếu, không dùng khi tạo dataset thật: FA26_ALLOW_PARTIAL=1.)")
            print("CẢNH BÁO:", msg)
    elif any("folders_done" in m for m in metas):  # ForestPersons, có lần chạy chỉ làm một đoạn video (VIDEOS)
        fp_coverage(found, metas, root)
    else:
        n = metas[0]["n_parts"]
        got = sorted(m["part_index"] for m in metas)
        if got != list(range(n)):
            raise RuntimeError(f"Thiếu phần dữ liệu: có {got}, cần {list(range(n))}")
    if metas[0].get("max_side") != IMG_SIDE:
        raise RuntimeError(f"Dữ liệu {dataset} được thu nhỏ về cạnh dài {metas[0].get('max_side')}, khác {IMG_SIDE} của bộ còn lại: "
                           f"hai bộ phải cùng cỡ ảnh. Stage lại với MAX_SIDE = C.IMG_SIDE.")
    if len({m.get("code_md5") for m in metas}) > 1:
        print(f"CẢNH BÁO: các phần {dataset} được stage bằng bản code khác nhau (cùng cấu hình nên vẫn gộp được).")
    n_skip = sum(len(m.get("skipped_images") or []) for m in metas)
    if n_skip:
        print(f"{dataset}: {n_skip} ảnh bị bỏ khi stage (hỏng hoặc không tải được; mục skipped_images trong STAGED.json). "
              f"Ghi số này vào báo cáo.")
    print(f"Dữ liệu {dataset}: {[str(p) for p in found]}")
    return found


def fp_coverage(roots: list[Path], metas: list[dict], base=None) -> dict[str, str]:
    """ForestPersons: mọi video phải có ở đúng một dataset. Dataset tạo bằng bản code trước (không có folders_done) là
    một phần đầy đủ. Thiếu video thì báo đúng N_PARTS / PART_INDEX / VIDEOS cần chạy thêm. Trả về {video: tên dataset}."""
    ref = next(m for m in metas if "folders_all" in m)
    allf, n = ref["folders_all"], ref["n_parts"]
    if any("folders_all" in m and m["folders_all"] != allf for m in metas):
        raise RuntimeError("Các dataset ForestPersons thấy danh sách video khác nhau (khác REVISION hoặc file nhãn): báo nhóm.")
    where = defaultdict(list)
    for r, m in zip(roots, metas):
        done = m.get("folders_done")
        if done is None:
            done = [f for f in allf if stable_bucket(f, n) == m["part_index"]]
        for f in done:
            where[f].append(input_label(r, base))
    dup = {f: v for f, v in where.items() if len(v) > 1}
    if dup:
        pairs = sorted({tuple(v) for v in dup.values()})
        raise RuntimeError(f"{len(dup)} video ForestPersons có ở nhiều chỗ trong Input ({'; '.join(' và '.join(p) for p in pairs[:3])}). "
                           + DUP_HINT)
    miss = [f for f in allf if f not in where]
    if miss:
        todo = []
        for p in range(n):
            pf = [f for f in allf if stable_bucket(f, n) == p]
            idx = [i + 1 for i, f in enumerate(pf) if f not in where]
            if idx:
                todo.append(f'PART_INDEX = {p}, VIDEOS = "{ranges_str(idx)}"')
        msg = (f"Thiếu {len(miss)}/{len(allf)} video ForestPersons. Chạy notebook 00 ở notebook mới với N_PARTS = {n} và "
               + "; ".join(todo) + ", rồi " + MISS_HINT.format(slug=FINAL["fp"]["slug"]))
        if os.environ.get("FA26_ALLOW_PARTIAL") != "1":
            raise RuntimeError(msg + " (Chỉ để thử code trên dữ liệu thiếu, không dùng khi tạo dataset thật: FA26_ALLOW_PARTIAL=1.)")
        print("CẢNH BÁO:", msg)
    return {f: v[0] for f, v in where.items()}


# ---------------------------------------------------------------- Nhãn sạch dựng sẵn trên CPU (notebook 02c)

LABEL_CACHE_VERSION = 1
LABEL_CACHE_DIR = "fa26_labels_v4"   # thư mục output của notebook 02c


def label_cache_name(dataset: str) -> str:
    return f"fa26_labels_{dataset}.json.gz"


def _label_code_md5() -> str:
    """md5 phần code quyết định nhãn sạch: từ đầu mục 1 (Môi trường) tới hết mục 3b (bộ gộp), tức stage, quy tắc sửa nhãn,
    đọc dữ liệu. Sửa code train/đánh giá không làm cũ nhãn dựng sẵn; sửa phần này thì có."""
    src = Path(__file__).read_text(encoding="utf-8")
    a = re.search(r"^# =+ 1\. ", src, re.M)
    b = re.search(r"^# =+ 3b\. Gộp các phần", src, re.M)
    return hashlib.md5(src[a.start() if a else 0:b.start() if b else len(src)].encode()).hexdigest()


def label_cache_key(dataset: str, roots, fixes_md5: str | None) -> str:
    """Khoá của nhãn sạch: đủ mọi thứ labels() đọc (nhãn gốc, nhật ký sửa lúc stage, file hoạt động NOMAD, STAGED.json của
    từng phần, theo đúng thứ tự phần), md5 file sửa tay và md5 phần code sửa nhãn. Khác một chút là tính lại."""
    h = hashlib.md5(f"v{LABEL_CACHE_VERSION}|{dataset}|{fixes_md5}|{_label_code_md5()}".encode())
    for r in roots:
        r = Path(r)
        for rel in ("STAGED.json", "label_fix_log.json", "annotations/raw_train.json", "annotations/raw_val.json",
                    "annotations/raw_test.json", "raw_meta/activityLabels.json", "raw_meta/activityLabels_waterRoutine.json"):
            f = r / rel
            h.update(f"|{r.name}/{rel}:".encode() + (_file_md5(f).encode() if f.is_file() else b"-"))
    return h.hexdigest()


def find_label_cache(dataset: str, key: str, search_root: str | None = None) -> tuple[dict | None, list[str]]:
    """Nhãn dựng sẵn của `dataset` trong Input có đúng khoá `key`. Trả về (dữ liệu hoặc None, đường dẫn các bản không khớp)."""
    import gzip

    if os.environ.get("FA26_NO_LABEL_CACHE") == "1":
        return None, []
    root = Path(search_root or os.environ.get("FA26_INPUT") or ("/kaggle/input" if IS_KAGGLE else WORK_DIR))
    name = label_cache_name(dataset)
    names = (name, name[:-3])   # Kaggle có thể đã tự giải nén .gz khi tạo dataset
    stale = []
    for p in sorted({d / n for d, files in _walk_inputs(root) for n in names if n in files}):
        try:
            opener = gzip.open if p.name.endswith(".gz") else open   # gzip kiểm CRC: file hỏng/thiếu thì lỗi, không đọc nhầm
            with opener(p, "rt", encoding="utf-8") as f:
                d = json.load(f)
        except Exception as e:
            stale.append(f"{p} (đọc lỗi: {type(e).__name__})")
            continue
        if d.get("key") == key and d.get("dataset") == dataset:
            d["_path"] = str(p)
            return d, stale
        stale.append(str(p))
    return None, stale


def save_label_cache(st, out_dir) -> Path:
    """Ghi nhãn sạch đã tính của st (Staged fp/nomad) để notebook train đọc lại thay vì tính. Đọc lại ngay để chắc chắn
    giống hệt bản trong bộ nhớ (JSON đổi tuple thành list, khoá số thành chuỗi: nếu có thì dừng, không ghi bản sai)."""
    import gzip

    lab = st.labels()
    assert getattr(st, "_label_key", None), "st.labels() chưa tính khoá nhãn"
    data = {"key": st._label_key, "dataset": st.dataset, "version": LABEL_CACHE_VERSION, "lab": lab,
            "fix_counts": {s: dict(c) for s, c in st.fix_counts.items()}, "fix_log": st.fix_log,
            "unused_fixes": st.unused_fixes, "fixes_md5": st.fixes_md5, "parts": [Path(r).name for r in st.roots],
            "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    text = json.dumps(data, ensure_ascii=False)
    back = json.loads(text)
    for k in ("lab", "fix_counts", "fix_log", "unused_fixes"):
        if back[k] != data[k]:   # so sánh sâu: tuple khác list, khoá số khác khoá chuỗi
            raise RuntimeError(f"Nhãn {st.dataset}: '{k}' không giữ nguyên khi ghi JSON — không ghi nhãn dựng sẵn")
    out = Path(out_dir) / label_cache_name(st.dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        f.write(text)
    os.replace(tmp, out)
    return out


def _is_remote(p: Path) -> bool:
    """Ảnh nằm trên ổ mạng của Kaggle (/kaggle/input): đọc ngẫu nhiên từng ảnh rất chậm (log nomad: 0,5 MB/s mỗi luồng)."""
    return str(p).startswith("/kaggle/input") or os.environ.get("FA26_LOCAL_COPY") == "force"


def place_images(pairs: list, what: str = "") -> None:
    """Đặt ảnh vào thư mục làm việc. Ảnh trên ổ mạng (Kaggle đã tự giải nén tar thành thư mục) được CHÉP về ổ cục bộ bằng nhiều
    luồng cùng lúc thay vì symlink: train đọc mỗi ảnh nhiều lần (mỗi epoch, mosaic), qua symlink thì GPU ngồi chờ ổ mạng
    (log nomad v4: 2,3 ảnh/s, GPU 16–56 %, CPU 5 %, 2 epoch trong 9,6 giờ). Chép xong mới đổi tên nên ảnh dở dang không bao giờ
    được dùng. FA26_LOCAL_COPY=0: chỉ symlink như cũ. Chép quá chậm (dự kiến > FA26_COPY_MAX_MIN phút, mặc định 120) thì phần
    còn lại dùng symlink, notebook vẫn chạy."""
    if not pairs:
        return
    for _, dst in pairs:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
    want = os.environ.get("FA26_LOCAL_COPY", "1") != "0"
    todo = []
    for s, d in pairs:
        if Path(d).exists() or Path(d).is_symlink():
            continue
        if want and _is_remote(Path(s)):
            todo.append((s, d))
        else:
            _link(s, d)
    if not todo:
        return
    size = sum(Path(s).stat().st_size for s, _ in todo[:200]) / min(200, len(todo)) * len(todo)
    free = shutil.disk_usage(Path(todo[0][1]).parent).free
    if size > 0.9 * free:
        print(f"Ổ cục bộ không đủ chỗ chép ảnh {what} (~{size / 2**30:.1f} GB, còn {free / 2**30:.1f} GB): dùng symlink.")
        for s, d in todo:
            _link(s, d)
        return
    n_thr = int(os.environ.get("FA26_COPY_THREADS", "48"))
    max_s = float(os.environ.get("FA26_COPY_MAX_MIN", "120")) * 60
    print(f"Chép {len(todo)} ảnh {what} (~{size / 2**30:.1f} GB) từ ổ mạng về {Path(todo[0][1]).parents[1]} bằng {n_thr} luồng"
          f" (đọc ảnh ở ổ cục bộ nhanh hơn nhiều lúc train)")
    t0, done, nbytes, gave_up = time.time(), 0, 0, threading.Event()
    lock = threading.Lock()

    def one(sd):
        nonlocal done, nbytes
        s, d = sd
        if gave_up.is_set():
            _link(s, d)
            return
        if Path(d).exists() or Path(d).is_symlink():
            return
        tmp = Path(str(d) + ".part")
        shutil.copyfile(s, tmp)
        os.replace(tmp, d)
        with lock:
            done += 1
            nbytes += Path(d).stat().st_size
            el = time.time() - t0
            if done % 2000 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} ảnh, {nbytes / 2**20 / max(el, 1e-6):.0f} MB/s, {el / 60:.1f} phút")
            if done == 300 and el / done * len(todo) > max_s and not gave_up.is_set():
                gave_up.set()
                print(f"  ổ mạng quá chậm (dự kiến {el / done * len(todo) / 60:.0f} phút > {max_s / 60:.0f}): phần còn lại "
                      f"dùng symlink")

    with ThreadPoolExecutor(n_thr) as ex:
        list(ex.map(one, todo))
    el = time.time() - t0
    print(f"  xong sau {el / 60:.1f} phút ({nbytes / 2**30:.1f} GB, {nbytes / 2**20 / max(el, 1e-6):.0f} MB/s)")


class Staged:
    """Gộp các phần đã stage; giải nén ảnh cần dùng ra ổ cục bộ; cho file nhãn đã gộp (ghi ra SCRATCH).
    Staged("joint") trả về JointStaged (bộ gộp FP + NOMAD)."""

    def __getnewargs__(self):  # pickle (DataLoader với spawn/forkserver) gọi __new__ với đúng tham số dataset
        return (self.dataset,)

    def __new__(cls, dataset: str, *a, **k):
        if dataset == "joint" and cls is Staged:
            return JointStaged(*a, **k)
        return super().__new__(cls)

    def __init__(self, dataset: str, roots: list[Path] | None = None, splits=("train", "val", "test")):
        self.dataset = dataset
        self.roots = [Path(r) for r in (roots or find_staged(dataset))]
        self.meta = load_json(self.roots[0] / "STAGED.json")
        DATA_USED[dataset] = data_names(self.roots)
        self.dir = SCRATCH / f"staged_{dataset}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.img_dir = self.dir / "images"
        self._cache: dict[str, dict] = {}
        self._lab: dict | None = None
        self.fix_counts: dict = {}
        self.fix_log: list = []
        self.fixes_md5: str | None = None
        self.unused_fixes: list = []
        self.hr = NomadHR() if dataset == "nomad" and hr_enabled() else None   # 27/10: ảnh NOMAD nét (bước D)
        if splits:
            self.extract(splits)

    def extract(self, splits) -> None:
        """Giải nén các file .tar chứa ảnh của các split cần dùng (chỉ làm một lần mỗi phiên), rồi kiểm tra đủ ảnh."""
        if getattr(self, "hr", None) is not None:   # 27/10: chỉ giải nén ảnh nét, không cần ảnh 1920 của NOMAD
            names = []
            for s in splits:
                ims = self.coco(s)["images"]
                if s == "train":
                    ims = [im for im in ims if self.hr.has(im["file_name"])]
                else:
                    self.hr.require(ims, f"NOMAD {s}")
                names += [im["file_name"] for im in ims]
            self.hr.extract(names)
            return
        need = {safe_name(im["seq"]) for s in splits for im in self.coco(s)["images"]}
        tars = [t for r in self.roots for t in sorted((r / "images_tar").glob("*.tar")) if t.stem in need and t.is_file()]
        (self.dir / "extracted").mkdir(exist_ok=True)
        # Phòng khi Kaggle đã tự giải nén file tar thành thư mục (images_tar/<seq>.tar/ hoặc images_tar/<seq>/):
        # dùng thẳng ảnh trong đó bằng symlink, không cần giải nén.
        # Chỉ lấy ảnh cần dùng; thư mục giải nén tại chỗ (images_tar/<file_name>) không khớp tên ở đây, để _check_present lo.
        names = {im["file_name"] for s in splits for im in self.coco(s)["images"]}
        pairs, stems = [], []
        for r in self.roots:
            for d in sorted((r / "images_tar").glob("*")):
                stem = d.name[:-4] if d.name.endswith(".tar") else d.name
                if d.is_dir() and stem in need and not (self.dir / "extracted" / stem).exists():
                    pairs += [(f, self.img_dir / rel) for f in d.rglob("*")
                              if (rel := f.relative_to(d).as_posix()) in names and f.is_file()]
                    stems.append(stem)
        if pairs:
            place_images(pairs, f"{self.dataset} ({len(stems)} video/actor)")
        for stem in stems:
            (self.dir / "extracted" / stem).touch()
        todo = [t for t in tars if not (self.dir / "extracted" / t.stem).exists()]
        if todo:
            self._untar(todo)
        self._check_present(splits)

    def _check_present(self, splits) -> None:
        """Mọi ảnh của các split cần dùng phải có trong img_dir. Kaggle giải nén tar ngay tại chỗ (không có thư mục bọc)
        thì lấy ảnh ở <dataset>/images_tar/<file_name>. Còn thiếu thì dừng, không âm thầm train/đánh giá trên dữ liệu thiếu."""
        miss, pairs = Counter(), {}
        for s in splits:
            for im in self.coco(s)["images"]:
                dst = self.img_dir / im["file_name"]
                if dst.exists() or dst in pairs:
                    continue
                sq = safe_name(im["seq"])   # tại chỗ, hoặc thư mục bọc <seq>.tar/ hay <seq>/ (video/actor đã đánh dấu ở lượt trước)
                src = next((c for r in self.roots for c in (r / "images_tar" / im["file_name"],
                                                            r / "images_tar" / f"{sq}.tar" / im["file_name"],
                                                            r / "images_tar" / sq / im["file_name"]) if c.is_file()), None)
                if src is None:
                    miss[im["seq"]] += 1
                    continue
                if dst.is_symlink():  # symlink hỏng còn sót
                    dst.unlink()
                pairs[dst] = src
        if pairs:
            place_images([(src, dst) for dst, src in pairs.items()], self.dataset)
        if miss:
            raise RuntimeError(f"Thiếu {sum(miss.values())} ảnh sau khi giải nén ({len(miss)} video/actor, ví dụ "
                               f"{dict(miss.most_common(5))}). Dataset trên Kaggle thiếu file hoặc chưa xử lý xong: chạy 01b, báo nhóm.")

    def verify_images(self, splits=("train", "val", "test")) -> dict[str, int]:
        """Không giải nén: đọc danh sách file trong tar (hoặc thư mục Kaggle đã giải nén) và đếm ảnh thiếu theo video/actor."""
        import tarfile

        have = set()
        for r in self.roots:
            d = r / "images_tar"
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.is_file() and p.name.endswith(".tar"):
                    with tarfile.open(p) as tf:
                        have.update(m.name for m in tf if m.isfile())
                elif p.is_file():  # giải nén tại chỗ, tên ảnh không có thư mục (ForestPersons)
                    have.add(p.name)
                elif p.is_dir():  # thư mục bọc (X.tar/, X/) hoặc giải nén tại chỗ (images_tar/<file_name>)
                    for f in p.rglob("*"):
                        if f.is_file():
                            have.add(f.relative_to(p).as_posix())
                            have.add(f.relative_to(d).as_posix())
        miss = Counter(im["seq"] for s in splits for im in self.coco(s)["images"] if im["file_name"] not in have)
        return dict(miss)

    def _untar(self, todo) -> None:
        import tarfile

        size = sum(t.stat().st_size for t in todo)
        free = shutil.disk_usage(self.dir).free
        print(f"Giải nén {len(todo)} file tar ({size / 2**30:.1f} GB) vào {self.img_dir} — ổ còn trống {free / 2**30:.1f} GB")
        if size > free * 0.95:
            raise RuntimeError(f"Không đủ ổ đĩa để giải nén {size / 2**30:.1f} GB ảnh {self.dataset} (ổ còn trống "
                               f"{free / 2**30:.1f} GB). Ghi lại hai số này, báo nhóm.")
        t0 = time.time()
        self.img_dir.mkdir(parents=True, exist_ok=True)  # tạo trước: 4 luồng giải nén cùng lúc không tranh nhau tạo thư mục

        def one(t):
            with tarfile.open(t) as tf:
                tf.extractall(self.img_dir, filter="data") if sys.version_info >= (3, 12) else tf.extractall(self.img_dir)
            (self.dir / "extracted" / t.stem).touch()

        with ThreadPoolExecutor(4) as ex:
            list(ex.map(one, todo))
        print(f"  xong sau {(time.time() - t0) / 60:.1f} phút")

    def extract_orig(self) -> Path | None:
        """Ảnh gốc của tập con SAHI (NOMAD), gộp từ mọi phần."""
        import tarfile

        d = self.dir / "images_orig"
        for r in self.roots:
            t = r / "images_orig.tar"
            if not t.exists() and (r / "images_orig").is_dir():  # Kaggle giải nén và bỏ đuôi .tar
                t = r / "images_orig"
            mark = self.dir / "extracted" / f"orig_{hashlib.md5(str(r).encode()).hexdigest()[:8]}"
            if t.is_file() and not mark.exists():
                with tarfile.open(t) as tf:
                    tf.extractall(d, filter="data") if sys.version_info >= (3, 12) else tf.extractall(d)
                mark.parent.mkdir(parents=True, exist_ok=True)
                mark.touch()
            elif t.is_dir() and not mark.exists():  # Kaggle đã tự giải nén tar thành thư mục
                for f in t.rglob("*"):
                    if f.is_file():
                        dst = d / f.relative_to(t)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        _link(f, dst)
                mark.parent.mkdir(parents=True, exist_ok=True)
                mark.touch()
        ids = self.sahi_ids()
        if not ids:  # lần stage không giữ ảnh gốc nào (SAHI_PER_DISTANCE = 0 hoặc không có actor test)
            return d if d.exists() else None
        miss = []
        for im in self.coco("test_eval")["images"]:
            if im["id"] not in ids or (d / im["file_name"]).exists():
                continue
            # Kaggle giải nén images_orig.tar tại chỗ (không có thư mục bọc): ảnh gốc nằm ở <dataset>/<file_name>
            src = next((r / im["file_name"] for r in self.roots if (r / im["file_name"]).is_file()), None)
            if src is None:
                miss.append(im["file_name"])
                continue
            dst = d / im["file_name"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink():
                dst.unlink()
            _link(src, dst)
        if miss:
            raise RuntimeError(f"Thiếu {len(miss)}/{len(ids)} ảnh gốc SAHI (ví dụ {miss[:3]}): dataset NOMAD thiếu "
                               f"images_orig.tar hoặc chưa xử lý xong. Chạy 01b, báo nhóm.")
        return d if d.exists() else None

    def verify_orig(self) -> tuple[int, int]:
        """(số ảnh gốc SAHI cần, số ảnh thiếu): đọc tên file trong images_orig.tar hoặc thư mục, không giải nén."""
        import tarfile

        have = set()
        for r in self.roots:
            for t in (r / "images_orig.tar", r / "images_orig"):
                if t.is_file():
                    with tarfile.open(t) as tf:
                        have.update(m.name for m in tf if m.isfile())
                elif t.is_dir():
                    have.update(f.relative_to(t).as_posix() for f in t.rglob("*") if f.is_file())
        ids = self.sahi_ids()
        need = [im["file_name"] for im in self.coco("test_eval")["images"] if im["id"] in ids]
        miss = [fn for fn in need if fn not in have and not any((r / fn).is_file() for r in self.roots)]
        return len(need), len(miss)

    def sahi_ids(self) -> set[int]:
        """image_id của tập con SAHI (NOMAD), gộp từ mọi phần."""
        out = set()
        for r in self.roots:
            p = r / "annotations" / "sahi_subset.json"
            if p.exists():
                out |= set(load_json(p)["image_ids"])
        return out

    def labels(self) -> dict:
        """Nhãn sạch của mọi split, TÍNH LẠI từ annotations/raw_*.json của mọi phần bằng code hiện tại: quy tắc tự động
        (clean_labels) rồi sửa tay (fa26_label_fixes.json), hậu kiểm (validate_labels). Nhờ vậy mọi phần, mọi notebook
        dùng đúng một bộ quy tắc, và sửa quy tắc hay sửa tay không cần stage lại."""
        if self._lab is None:
            t0 = time.time()
            self._label_key = label_cache_key(self.dataset, self.roots, load_label_fixes()[1])
            hit, stale = find_label_cache(self.dataset, self._label_key)
            for p in stale:
                print(f"  {self.dataset}: nhãn dựng sẵn {p} không khớp dữ liệu/sửa tay/code hiện tại -> bỏ qua, tính lại "
                      f"(chạy lại notebook 02c để có bản mới)")
            if hit:
                self._lab, self.fixes_md5, self.unused_fixes = hit["lab"], hit["fixes_md5"], hit["unused_fixes"]
                self.fix_counts = {s: Counter(c) for s, c in hit["fix_counts"].items()}
                self.fix_log = hit["fix_log"]
                n_fix = sum(1 for f in load_label_fixes()[0] if f.get("source") == self.dataset)
                print(f"Nhãn {self.dataset}: dùng nhãn dựng sẵn {hit['_path']} (tạo {hit.get('made')}, khớp dữ liệu, sửa tay "
                      f"{n_fix} mục md5 {str(self.fixes_md5)[:8]} và code) trong {time.time() - t0:.0f} giây"
                      + (f"; {len(self.unused_fixes)} mục sửa tay không khớp ảnh/box nào: {self.unused_fixes[:3]}"
                         if self.unused_fixes else ""))
                return self._lab
            raw = {s: {"images": [], "annotations": [], "categories": CATEGORIES} for s in ("train", "val", "test")}
            for r in self.roots:
                for s in raw:
                    d = load_json(r / "annotations" / f"raw_{s}.json")
                    raw[s]["images"] += d["images"]
                    raw[s]["annotations"] += d["annotations"]
            if self.dataset == "nomad":  # mức chung luôn theo cách gộp của code hiện tại, kể cả dữ liệu stage bằng bản trước
                n = remap_nomad_vis(raw)
                if n:
                    print(f"  NOMAD: {n} box được tính lại mức che khuất chung từ vis_raw theo cách gộp hiện tại "
                          f"(dữ liệu stage bằng bản code trước; không cần stage lại).")
            single = bool(self.meta.get("single_actor"))
            fixes, self.fixes_md5, fpath = load_label_fixes()
            keep = {(f["file"], f["src_id"]) for f in fixes if f.get("source") == self.dataset and f["action"] == "keep"}
            clean, log, cnt = clean_labels(raw, source=self.dataset, single_actor=single, keep=keep)
            pre = []  # sửa đổi lúc stage (id trùng, lớp khác, ảnh thiếu/hỏng): đã nằm trong raw_*.json, lấy từ nhật ký từng phần
            for r in self.roots:
                p = r / "label_fix_log.json"
                if p.exists():
                    pre += [e for e in load_json(p).get("events", []) if e.get("rule") in PRE_RULES]
            for s, c in pre_counts(pre).items():
                cnt.setdefault(s, Counter()).update(c)
            log = pre + log
            unused = apply_label_fixes(clean, fixes, source=self.dataset, log=log, cnt=cnt)
            self.unused_fixes = unused
            if fpath and any(f.get("source") == self.dataset for f in fixes):
                print(f"Sửa tay {self.dataset}: {sum(1 for f in fixes if f.get('source') == self.dataset)} mục từ {fpath} "
                      f"(md5 {self.fixes_md5[:8]})" + (f"; {len(unused)} mục không khớp ảnh/box nào: {unused[:3]}" if unused else ""))
            validate_labels(clean, source=self.dataset, single_actor=single)
            lab = {s: to_staged(d) for s, d in clean.items()}
            lab["test_eval"] = to_eval(clean["test"])
            # Nhãn gốc chưa sửa của cùng các ảnh test: để đo thêm một số AP so được với bài báo gốc. Box của mục ảnh trùng
            # (cùng file) gắn về mục được giữ, như trong file nhãn gốc mỗi file ảnh là một ảnh.
            fn_raw = {im["id"]: im["file_name"] for im in raw["test"]["images"]}
            kept_by_fn = {im["file_name"]: im["id"] for im in clean["test"]["images"]}
            lab["test_eval"]["raw_annotations"] = [
                {**a, "image_id": kept_by_fn[fn_raw.get(a["image_id"])], "area": a["bbox"][2] * a["bbox"][3]}
                for a in raw["test"]["annotations"]
                if fn_raw.get(a["image_id"]) in kept_by_fn and _box_ok(a.get("bbox")) and a["bbox"][2] > 0 and a["bbox"][3] > 0]
            validate_labels({"test_eval": lab["test_eval"]}, source=self.dataset, coords="eval", single_actor=single)
            if self.dataset == "nomad":  # hoạt động của actor ở từng khung (chỉ thêm trường ảnh, không đổi nhãn hay md5 nhãn)
                idx = nomad_activity_index(self.roots)
                if idx:
                    for d in lab.values():
                        for im in d["images"]:
                            im["activity"] = nomad_activity(idx, im.get("actor"), im.get("distance_m"), im["file_name"])
            self._lab, self.fix_counts, self.fix_log = lab, cnt, log
            print(f"Nhãn {self.dataset}: tính lại từ nhãn gốc trong {time.time() - t0:.0f} giây")
        return self._lab

    def check_stored(self) -> list[str]:
        """So nhãn sạch tính lại (labels()) với nhãn sạch đã lưu khi stage ({split}.json, test_eval.json của mọi phần).
        Chỉ so khi không có sửa tay và mọi phần cùng LABEL_FIX_VERSIONS của bộ này với code hiện tại (không so thì in lý do).
        Trả về danh sách khác biệt."""
        lab = self.labels()
        metas = [load_json(r / "STAGED.json") for r in self.roots]
        if any(f.get("source") == self.dataset for f in load_label_fixes()[0]):
            print(f"  {self.dataset}: có sửa tay trong fa26_label_fixes.json -> nhãn sạch khác nhãn lưu lúc stage là đúng; không so.")
            return []
        cur = LABEL_FIX_VERSIONS[self.dataset]
        old = sorted({str(m.get("label_fix_version")) for m in metas if m.get("label_fix_version") != cur})
        if old:
            print(f"  {self.dataset}: có phần stage bằng quy tắc sửa nhãn phiên bản {old} (code hiện tại: {cur}) -> nhãn sạch luôn "
                  f"tính lại bằng quy tắc hiện tại từ nhãn gốc; không so với nhãn sạch đã lưu, không cần stage lại.")
            return []
        not_ok = [r.name for r, m in zip(self.roots, metas) if not m.get("labels_ok")]
        if not_ok:  # lần stage gặp lỗi ở bước sửa nhãn: chỉ có nhãn gốc, nhãn sạch luôn tính lại bằng code hiện tại
            print(f"  {self.dataset}: {not_ok} chưa có nhãn sạch lưu lúc stage ({[m.get('label_clean_error') for m in metas if not m.get('labels_ok')][:2]}); "
                  f"dùng nhãn tính lại, không so.")
            return []

        def key(d):
            return ({im["id"] for im in d["images"]},
                    {(a["id"], a["image_id"], tuple(round(v, 2) for v in a["bbox"]), a["iscrowd"], a["vis"], a["vis_alt"],
                      a["pose"]) for a in d["annotations"]})

        diffs = []
        for s in ("train", "val", "test", "test_eval"):
            st = {"images": [], "annotations": []}
            for r in self.roots:
                d = load_json(r / "annotations" / f"{s}.json")
                st["images"] += d["images"]
                st["annotations"] += d["annotations"]
            if self.dataset == "nomad":
                remap_nomad_vis({s: st})
            a, b = key(st), key(lab[s])
            if a != b:
                diffs.append(f"{s}: ảnh {len(a[0] ^ b[0])} khác, box {len(a[1] ^ b[1])} khác")
        return diffs

    def coco(self, split: str) -> dict:
        """split: train | val | test | test_eval (nhãn sạch); tên khác: đọc thẳng annotations/<split>.json của mọi phần."""
        if split in ("train", "val", "test", "test_eval"):
            return self.labels()[split]
        if split not in self._cache:
            merged = {"images": [], "annotations": [], "categories": None}
            for r in self.roots:
                d = load_json(r / "annotations" / f"{split}.json")
                merged["images"] += d["images"]
                merged["annotations"] += d["annotations"]
                merged["categories"] = d["categories"]
            self._cache[split] = merged
        return self._cache[split]

    def json_path(self, split: str) -> Path:
        p = self.dir / f"{split}.json"
        if split in ("train", "val", "test", "test_eval") or not p.exists():  # nhãn sạch: luôn ghi lại theo lần tính mới nhất
            save_json(self.coco(split), p)
        return p

    def image_path(self, im: dict) -> Path:
        if getattr(self, "hr", None) is not None:
            return self.hr.path(im["file_name"])
        return self.img_dir / im["file_name"]

    def file_shape(self, im: dict) -> tuple[int, int]:
        """(cao, rộng) của file ảnh thật: ảnh nét lớn hơn width/height của mục ảnh (nhãn vẫn theo mục ảnh)."""
        if getattr(self, "hr", None) is not None:
            return self.hr.shape(im["file_name"])
        return int(im["height"]), int(im["width"])

    def orig_image_path(self, im: dict) -> Path | None:
        p = self.dir / "images_orig" / im["file_name"]
        return p if p.exists() else None

    def trainable(self, split: str = "train") -> dict:
        """Nhãn để HỌC hoặc chọn checkpoint: bỏ ảnh có vùng "bỏ qua khi đo" (iscrowd = 1). Cả 3 model không có khái niệm
        vùng bỏ qua khi train: giữ ảnh thì vùng đó thành nền, model bị dạy rằng người ở đó không phải người.
        27/10: dùng ảnh NOMAD nét thì train chỉ gồm các khung có ảnh nét."""
        d = self.coco(split)
        if split == "train" and getattr(self, "hr", None) is not None:
            d = hr_train_filter(d, self.hr.has)
        bad = {a["image_id"] for a in d["annotations"] if a.get("iscrowd")}
        if not bad:
            return d
        n = len(d["images"])
        print(f"  {self.dataset} {split}: bỏ {len(bad)}/{n} ảnh ({100 * len(bad) / max(1, n):.1f} %) có vùng bỏ qua khi đo "
              f"khỏi tập học/chọn checkpoint")
        if len(bad) > 0.03 * n:
            print(f"  CẢNH BÁO: hơn 3 % ảnh {split} có vùng bỏ qua — xem label_review/ (quy tắc nested_ignore, dup_conflict, "
                  f"ambiguous_ignore) trước khi train, ghi số này vào báo cáo.")
        return {"images": [im for im in d["images"] if im["id"] not in bad],
                "annotations": [a for a in d["annotations"] if a["image_id"] not in bad], "categories": d["categories"]}

    def label_md5(self, split: str = "test_eval") -> str:
        """Dấu vân tay của nhãn sạch một split (ghi kèm mọi kết quả: mọi bảng phải dùng cùng một bộ nhãn)."""
        return gt_md5(self.coco(split))

    def subset(self, split: str, n: int | None, seed: int = 0, no_ignore: bool = False) -> dict:
        """Lấy ngẫu nhiên n ảnh (cố định theo seed) — dùng cho val khi chọn checkpoint để tiết kiệm GPU.
        no_ignore=True: chỉ lấy trong các ảnh không có vùng bỏ qua (như tập học)."""
        d = self.trainable(split) if no_ignore else self.coco(split)
        if not n or n >= len(d["images"]):
            return d
        ims = sorted(d["images"], key=lambda im: im["id"])
        random.Random(seed).shuffle(ims)
        keep = {im["id"] for im in ims[:n]}
        return {"images": [im for im in d["images"] if im["id"] in keep],
                "annotations": [a for a in d["annotations"] if a["image_id"] in keep], "categories": d["categories"]}


# ============================================================================ 3b. Bộ gộp FP + NOMAD (train chung, đo riêng)

JOINT_SOURCES = ("fp", "nomad")
# Quy ước box của NOMAD có giống FP (chỉ phần nhìn thấy) không: diện tích box che nhiều / box không che, cùng độ cao
# (label_quality). Ngưỡng của nhóm, không phải số từ bài báo: <= 0,8 ở mọi độ cao chính = chỉ phần nhìn thấy; >= 0,9 = cả người.
JOINT_GATE = {"visible_max": 0.8, "full_min": 0.9, "min_boxes": 30}


def test_sets(dataset: str) -> list[str]:
    """Các tập test phải đo cho model train trên `dataset`: bộ gộp đo riêng FP và NOMAD, không bao giờ gộp test."""
    return list(JOINT_SOURCES) if dataset == "joint" else [dataset]


def split_by_source(coco: dict, sources=JOINT_SOURCES) -> dict:
    """Tách một tập COCO của bộ gộp theo nguồn ảnh (trường 'source'): {nguồn: tập con}."""
    out = {}
    for src in sources:
        ids = {im["id"] for im in coco["images"] if im.get("source") == src}
        out[src] = {**coco, "images": [im for im in coco["images"] if im["id"] in ids],
                    "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}
    return out


def val_sets(st, dataset: str, n: int, seed: int = 0) -> dict:
    """{tập test: ảnh val NGUYÊN để chọn cách suy luận và ngưỡng vận hành cho tập test đó}. Bộ đơn: n ảnh val của chính nó.
    Bộ gộp: n ảnh val MỖI nguồn, chọn riêng cho FP và cho NOMAD (camera mặt đất và drone cần cỡ ảnh, ngưỡng khác nhau;
    vẫn chỉ nhìn val, không nhìn test)."""
    if dataset != "joint":
        return {dataset: st.subset("val", n, seed, no_ignore=True)}
    parts = split_by_source(st.subset("val", n * len(JOINT_SOURCES), seed, no_ignore=True))
    for src, d in parts.items():
        assert d["images"], f"val của bộ gộp không có ảnh nguồn {src}"
    return parts


def joint_box_gate(q_fp: dict, q_nomad: dict) -> dict:
    """Từ label_quality của hai bộ: NOMAD vẽ box chỉ phần nhìn thấy (giống FP) hay cả người."""
    fp_r = (q_fp.get("box_convention", {}).get("all") or {}).get("area_ratio_low_vs_full")
    nm = {d: g["area_ratio_low_vs_full"] for d, g in q_nomad.get("box_convention", {}).items()
          if d.isdigit() and int(d) in NOMAD_MAIN_DISTANCES and g.get("area_ratio_low_vs_full") is not None
          and min(g["n_low"], g["n_full"]) >= JOINT_GATE["min_boxes"]}
    if not nm:
        status = "unknown"
    elif max(nm.values()) <= JOINT_GATE["visible_max"]:
        status = "visible"
    elif min(nm.values()) >= JOINT_GATE["full_min"]:
        status = "full"
    else:
        status = "unclear"
    return {"status": status, "fp_ratio": fp_r, "nomad_ratio_by_distance": nm, **JOINT_GATE}


def joint_labels(parts: dict) -> dict:
    """Nhãn train/val gộp từ {nguồn: Staged}: id ảnh và id box mới (tuần tự theo nguồn rồi id gốc; id gốc ở orig_id),
    file_name "<nguồn>/<file_name gốc>", giữ trường source. Không có test gộp."""
    out = {}
    for s in ("train", "val"):
        ims, anns, nid, aid = [], [], 1, 1
        for src in JOINT_SOURCES:
            d = parts[src].coco(s)
            idmap = {}
            for im in sorted(d["images"], key=lambda x: x["id"]):
                idmap[im["id"]] = nid
                ims.append({**im, "id": nid, "orig_id": im["id"], "file_name": f"{src}/{im['file_name']}", "source": src})
                nid += 1
            for a in sorted(d["annotations"], key=lambda x: x["id"]):
                anns.append({**a, "id": aid, "orig_id": a["id"], "image_id": idmap[a["image_id"]]})
                aid += 1
        out[s] = {"images": ims, "annotations": anns, "categories": CATEGORIES}
    return out


JOINT_NAME = "fa26-joint"  # tên dataset Kaggle và artifact wandb của bộ gộp


def find_joint(search_root: str | None = None) -> Path:
    root = Path(search_root or os.environ.get("FA26_INPUT") or ("/kaggle/input" if IS_KAGGLE else WORK_DIR))
    hits = sorted({h.parent for r in search_roots(root, "joint") for h in input_hits(r, "JOINT.json")})
    if not hits:
        raise FileNotFoundError(f"Không thấy dataset bộ gộp (JOINT.json) trong {root}: chạy notebook 01c (tạo dataset fa26-joint) "
                                f"rồi thêm fa26-joint làm Input, cùng fa26-forestpersons và fa26-nomad.")
    md5s = {json.dumps(load_json(h / "JOINT.json").get("label_md5"), sort_keys=True) for h in hits}
    if len(md5s) > 1:
        raise RuntimeError(f"Input có {len(hits)} bản bộ gộp khác nhau ({[h.name for h in hits]}): chỉ thêm bản mới nhất.")
    return hits[0]


def build_joint(out_root, search_root: str | None = None) -> dict:
    """Notebook 01c: tạo dataset bộ gộp (chỉ nhãn, không chép ảnh): JOINT.json (nguồn, md5 nhãn từng nguồn, md5 nhãn gộp,
    kiểm tra quy ước box) + annotations/train.json, val.json gộp. Ảnh vẫn lấy từ các dataset FP và NOMAD khi train."""
    out_root = Path(out_root)
    parts = {src: Staged(src, find_staged(src, search_root), splits=()) for src in JOINT_SOURCES}
    lab = joint_labels(parts)
    q = {}
    for src in JOINT_SOURCES:
        q[src] = label_quality(parts[src])
        print_label_quality(q[src], src)
    gate = joint_box_gate(q["fp"], q["nomad"])
    n = {s: Counter(im["source"] for im in lab[s]["images"]) for s in ("train", "val")}
    meta = {"dataset": "joint", "sources": {}, "label_md5": {s: gt_md5(lab[s]) for s in ("train", "val")},
            "geom_md5": {s: geom_md5(lab[s]) for s in ("train", "val")},
            "label_schema": LABEL_SCHEMA, "img_side": IMG_SIDE, "code_md5": code_md5(), "box_gate": gate,
            "n_images": {s: dict(c) for s, c in n.items()}, "sampling": "tỉ lệ tự nhiên (mỗi ảnh một lần mỗi epoch)",
            "created": time.strftime("%Y-%m-%d %H:%M")}
    for src, st in parts.items():
        meta["sources"][src] = {"datasets": [r.name for r in st.roots], "fixes_md5": st.fixes_md5,
                                "label_md5": {s: st.label_md5(s) for s in ("train", "val", "test_eval")},
                                "box_convention": q[src]["box_convention"]}
    for s in ("train", "val"):
        save_json(lab[s], out_root / "annotations" / f"{s}.json")
    save_json(meta, out_root / "JOINT.json")
    tot = {s: sum(c.values()) for s, c in n.items()}
    print(f"Bộ gộp: train {dict(n['train'])} (FP chiếm {100 * n['train']['fp'] / max(1, tot['train']):.0f} %), val {dict(n['val'])}")
    print(f"Test KHÔNG gộp: model train trên bộ gộp được đo riêng trên test FP và test NOMAD (nhãn test md5 "
          f"fp {meta['sources']['fp']['label_md5']['test_eval'][:8]}, nomad {meta['sources']['nomad']['label_md5']['test_eval'][:8]}).")
    _print_gate(gate)
    return meta


def _print_gate(gate: dict) -> None:
    say = {"visible": "NOMAD vẽ box chỉ phần nhìn thấy, giống FP: train chung được.",
           "full": "NOMAD vẽ box cả người kể cả phần bị che, KHÁC FP: train chung sẽ dạy model hai kiểu box. Báo nhóm trước khi train.",
           "unclear": "chưa rõ NOMAD vẽ box kiểu nào: xem ảnh minh hoạ theo mức che khuất (notebook 01, cell 7) trước khi train.",
           "unknown": "không đủ box để kết luận quy ước box của NOMAD: xem ảnh minh hoạ trước khi train."}
    print(f"Quy ước box: tỉ lệ diện tích box che nhiều / không che: FP {gate['fp_ratio']}, NOMAD theo độ cao "
          f"{gate['nomad_ratio_by_distance']} -> {gate['status']}: {say[gate['status']]}")


class JointStaged:
    """Bộ gộp FP + NOMAD cho notebook 03–05 với DATASET = "joint": nhãn train/val gộp (tính lại từ hai bộ đã stage, phải khớp
    JOINT.json của dataset fa26-joint), ảnh lấy từ thư mục giải nén của từng bộ. coco("test") trả về val gộp (chỉ để thư viện
    train có thư mục test); bộ gộp không có test chung: kết quả luôn đo riêng bằng Staged("fp") / Staged("nomad")."""

    dataset = "joint"

    def __init__(self, roots: list[Path] | None = None, splits=("train", "val")):
        self.root = Path(roots[0]) if roots else find_joint()
        self.meta = load_json(self.root / "JOINT.json")
        self.parts = {src: Staged(src, splits=()) for src in JOINT_SOURCES}
        self.roots = [r for st in self.parts.values() for r in st.roots]
        DATA_USED["joint"] = [JOINT_NAME]
        self.dir = SCRATCH / "staged_joint"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lab: dict | None = None
        sp = tuple(x for x in splits if x in ("train", "val"))
        if sp:
            self.extract(sp)

    def extract(self, splits) -> None:
        need = 0
        for src, st in self.parts.items():  # cả test: phần đo cuối phiên giải nén test của từng bộ trên cùng ổ
            if getattr(st, "hr", None) is not None:   # 27/10: NOMAD lấy ảnh nét
                need += st.hr.pending_bytes(st.hr.files)
                continue
            seqs = {safe_name(im["seq"]) for s in (*splits, "test") for im in st.coco(s)["images"]}
            need += sum(t.stat().st_size for r in st.roots for t in (r / "images_tar").glob("*.tar")
                        if t.is_file() and t.stem in seqs and not (st.dir / "extracted" / t.stem).exists())
        free = shutil.disk_usage(SCRATCH).free
        print(f"Bộ gộp: cần giải nén {need / 2**30:.1f} GB ảnh của hai bộ (train/val, và test để đo sau khi train), "
              f"ổ còn trống {free / 2**30:.1f} GB")
        if need > 0.95 * free:
            raise RuntimeError("Không đủ ổ đĩa để giải nén ảnh train/val của cả hai bộ trong một phiên (tính cả ảnh test để đo "
                               "sau khi train). Ghi lại số GB ở trên, báo nhóm (bộ gộp chưa train được trên máy này).")
        for st in self.parts.values():
            st.extract(splits)

    def labels(self) -> dict:
        if self._lab is None:
            lab = joint_labels(self.parts)
            got = {s: gt_md5(lab[s]) for s in ("train", "val")}
            want = self.meta.get("label_md5") or {}
            gw = self.meta.get("geom_md5")
            if got != want and gw and {s: geom_md5(lab[s]) for s in ("train", "val")} == gw:
                print("CẢNH BÁO: nhãn FP/NOMAD chỉ đổi mức che khuất hoặc tư thế sau khi tạo bộ gộp; box không đổi nên phần "
                      "model học không đổi. Nên chạy lại 01c (kiểm tra quy ước box dùng mức che khuất) và tạo version mới.")
            elif got != want:
                msg = (f"Nhãn FP/NOMAD đã đổi sau khi tạo dataset bộ gộp (md5 train/val {[v[:8] for v in want.values()]} -> "
                       f"{[v[:8] for v in got.values()]}; ví dụ thêm sửa tay hoặc thay dataset). Chạy lại notebook 01c, tạo "
                       f"version mới của fa26-joint rồi dùng bản đó.")
                if os.environ.get("FA26_ALLOW_JOINT_STALE") != "1":
                    raise RuntimeError(msg + " (Chạy thử: đặt FA26_ALLOW_JOINT_STALE=1.)")
                print("CẢNH BÁO:", msg)
            gate = self.meta.get("box_gate") or {}
            if gate:
                _print_gate(gate)
            if gate.get("status") != "visible" and os.environ.get("FA26_JOINT_ACCEPT") != "1":
                raise RuntimeError(f"Quy ước box của NOMAD là '{gate.get('status')}', chưa chắc giống FP (chỉ phần nhìn thấy). Xem "
                                   f"ảnh minh hoạ, cả nhóm thống nhất; đã chấp nhận thì đặt os.environ['FA26_JOINT_ACCEPT'] = '1' "
                                   f"ở cell cấu hình và ghi vào báo cáo.")
            lab["test"] = lab["val"]
            self._lab = lab
        return self._lab

    def coco(self, split: str) -> dict:
        if split not in ("train", "val", "test"):
            raise RuntimeError(f"Bộ gộp không có '{split}': đo test riêng từng nguồn bằng Staged('fp') và Staged('nomad').")
        return self.labels()[split]

    def image_path(self, im: dict) -> Path:
        src = im["source"]
        st, fn = self.parts[src], im["file_name"][len(src) + 1:]
        return st.hr.path(fn) if getattr(st, "hr", None) is not None else st.img_dir / fn

    def file_shape(self, im: dict) -> tuple[int, int]:
        src = im["source"]
        st = self.parts[src]
        if getattr(st, "hr", None) is not None:
            return st.hr.shape(im["file_name"][len(src) + 1:])
        return int(im["height"]), int(im["width"])

    def json_path(self, split: str) -> Path:
        return save_json(self.coco(split), self.dir / f"{split}.json")

    def trainable(self, split: str = "train") -> dict:
        d = Staged.trainable(self, split)
        hr = getattr(self.parts["nomad"], "hr", None)
        if split == "train" and hr is not None:   # 27/10: ảnh NOMAD train chỉ gồm các khung có ảnh nét
            n0 = sum(1 for im in d["images"] if im["source"] == "nomad")
            d = hr_train_filter(d, hr.has, prefix="nomad/")   # tên ảnh bộ gộp: "<nguồn>/<file_name gốc>" (joint_labels)
            if not getattr(self, "_hr_said", False):
                print(f"  bộ gộp train: NOMAD dùng {sum(1 for im in d['images'] if im['source'] == 'nomad')}/{n0} khung có ảnh "
                      f"nét {hr.side}")
                self._hr_said = True
        return d

    def label_md5(self, split: str = "train") -> str:
        return gt_md5(self.coco(split))

    def subset(self, split: str, n: int | None, seed: int = 0, no_ignore: bool = False) -> dict:
        """n ảnh cố định theo seed, chia đều cho hai nguồn (nguồn nào thiếu thì nguồn kia bù): chọn checkpoint theo val của
        cả hai bộ, không để FP (nhiều ảnh hơn) lấn át."""
        d = self.trainable(split) if no_ignore else self.coco(split)
        if not n or n >= len(d["images"]):
            return d
        by = {src: sorted((im for im in d["images"] if im["source"] == src), key=lambda im: im["id"]) for src in JOINT_SOURCES}
        quota = {src: n // len(by) for src in by}
        short = sum(max(0, quota[x] - len(v)) for x, v in by.items())
        for x in by:
            quota[x] = min(len(by[x]), quota[x] + (short if len(by[x]) > quota[x] else 0))
        keep = set()
        for x, ims in by.items():
            ims = list(ims)
            random.Random(seed).shuffle(ims)
            keep |= {im["id"] for im in ims[:quota[x]]}
        return {"images": [im for im in d["images"] if im["id"] in keep],
                "annotations": [a for a in d["annotations"] if a["image_id"] in keep], "categories": d["categories"]}


# ============================================================================ 3b. Gộp các phần thành dataset cuối trên Kaggle

# Ba dataset dữ liệu cuối cùng trên Kaggle (thêm dataset mã nguồn fa26ai71-code, không phải dữ liệu). Mọi dataset Private.
# ------------------------------------------------------------------ 3b'') Thông tin dataset Kaggle (data card đầy đủ)
def _fa26_code_md5_safe() -> str:
    try:
        return code_md5()
    except Exception:
        return "unknown"


def _fa26_label_fixes_md5_safe() -> str:
    try:
        _, md5, _ = load_label_fixes()
        return md5 or "không có file"
    except Exception:
        return "không đọc được"


def _fa26_dataset_card(kind: str) -> str:
    code_md5_full = _fa26_code_md5_safe()
    fixes_md5_full = _fa26_label_fixes_md5_safe()

    code_md5_short = code_md5_full[:12] if len(code_md5_full) >= 12 else code_md5_full
    fixes_md5_short = fixes_md5_full[:12] if len(fixes_md5_full) == 32 else fixes_md5_full

    common = (
        "Private FA26AI71 / GFA26AI34 staged dataset.\n"
        f"Generated by fa26_common.py, code md5: {code_md5_short}.\n"
        f"Stage version: {STAGE_VERSION}; label schema: {LABEL_SCHEMA}; image side: {IMG_SIDE}px long edge.\n"
        f"Manual label-fix md5: {fixes_md5_short}.\n"
        "Non-commercial research/course use only. Keep private. Do not redistribute raw images outside the group.\n\n"
    )

    if kind == "fp":
        return common + f"""ForestPersons person detection dataset staged for FA26AI71.

Source
- Hugging Face dataset: {FP_REPO}
- Revision: {FP_REVISION}
- Original license: CC-BY-NC-SA-4.0

Construction
- Images are resized to long side {IMG_SIDE}px, aspect ratio preserved, JPEG quality 90.
- Labels are normalized to the FA26AI71 common COCO-like schema.
- Original uncorrected labels are kept as annotations/raw_*.json.
- Automatic/manual label corrections are logged in label_fix_log.json and label_review/events.csv.
- Label-fix version: fp={LABEL_FIX_VERSIONS['fp']}.

Splits
- Original ForestPersons train/val/test splits are used.
- Expected original counts: train 67,686 images / 145,816 boxes; val 18,243 / 37,395; test 10,553 / 20,867.
- Final counts may differ slightly after cleaning; see annotations/*.json and STAGED.json.

Coordinates and classes
- train.json / val.json / test.json: boxes in resized image coordinates.
- test_eval.json: boxes in original image coordinates, used for official test metrics.
- category_id = {PERSON_ID} (person).
- Visibility levels: {VIS_LEVELS}.
- Pose values: standing / sitting / lying.

Important files
- images_tar/*.tar: staged images grouped by video.
- annotations/train.json, val.json, test.json, test_eval.json, raw_*.json.
- label_fix_log.json, label_review/events.csv, STAGED.json.

Usage
- Add this dataset as Kaggle Input together with fa26ai71-code.
- In training/evaluation notebooks, set DATASET = "fp".
"""

    if kind == "nomad":
        return common + f"""NOMAD aerial person detection dataset staged for FA26AI71.

Source
- NOMAD: A Natural, Occluded, Multi-scale Aerial Dataset for Emergency Response Scenarios.
- GitHub: https://github.com/ArtRuss/NOMAD
- Public Google Drive folder id used by pipeline: {NOMAD_DRIVE_FOLDER}
- License/permission: other; used under permission from NOMAD authors for non-commercial research.

Construction
- Images are resized to long side {IMG_SIDE}px, aspect ratio preserved, JPEG quality 90.
- Labels are normalized to the FA26AI71 common COCO-like schema.
- Original uncorrected labels are kept as annotations/raw_*.json.
- Automatic/manual label corrections are logged in label_fix_log.json and label_review/events.csv.
- Label-fix version: nomad={LABEL_FIX_VERSIONS['nomad']}.
- Actor 6 frames at 90m that contain a different actor are removed by rule actor_mix.
- Extremely small actor boxes are kept as ignored regions by rule tiny_ignore instead of being deleted.

Splits
- Split by actor to avoid identity leakage.
- 100 actors are shuffled with seed 0 into 10 folds.
- Folds 1-7: train, fold 8: val, folds 9-10: test.
- Exact actor split: splits/nomad_actor_split.json.

Distances
- All distances: {NOMAD_DISTANCES} m.
- Main distances: {NOMAD_MAIN_DISTANCES} m.
- 70 m and 90 m are stress/test distances.

Coordinates and classes
- train.json / val.json / test.json: boxes in resized image coordinates.
- test_eval.json: boxes in original image coordinates, used for official test metrics.
- category_id = {PERSON_ID} (person).
- vis_raw stores original NOMAD 10-level visibility.
- vis and vis_alt store the common 4-level mapping computed by fa26_common.py.
- Image field activity (Walking, Laying, Hiding, Hiding (Laying), Swimming, Drowning) is read from raw_meta/activityLabels*.json when labels are loaded.

SAHI subset
- annotations/sahi_subset.json and images_orig.tar contain a small original-resolution test subset.
- This subset is only for auxiliary sliced-inference experiments, not the official test set.

Important files
- images_tar/actor###.tar: staged images grouped by actor.
- images_orig.tar: original-resolution SAHI subset.
- annotations/train.json, val.json, test.json, test_eval.json, raw_*.json, sahi_subset.json.
- splits/nomad_actor_split.json, raw_meta/, STAGED.json.

Usage
- Add this dataset as Kaggle Input together with fa26ai71-code.
- In training/evaluation notebooks, set DATASET = "nomad".
"""

    if kind == "joint":
        return common + f"""Joint labels for ForestPersons + NOMAD.

Purpose
- Annotation-only dataset used to train a single model on both ForestPersons and NOMAD.
- It does NOT contain images.
- Images must be loaded from fa26-forestpersons and fa26-nomad.

Contents
- JOINT.json: metadata, label md5s, geometry md5s, source datasets, box-convention gate.
- joint_train.json and joint_val.json: merged train/val labels.

Rules
- Train/val labels are merged; test labels are NOT merged.
- A joint-trained model must be evaluated separately on ForestPersons test and NOMAD test.
- Image file_name is prefixed with source, e.g. fp/... or nomad/....
- category_id = {PERSON_ID} (person).

Usage
- Add fa26-joint, fa26-forestpersons, fa26-nomad and fa26ai71-code as Kaggle Inputs.
- In training notebooks, set DATASET = "joint".
"""

    if kind == "code":
        return common + """Shared code and manual label corrections for FA26AI71.

Contents
- fa26_common.py: shared library for staging, loading, training utilities, prediction, evaluation, checkpointing and Kaggle publishing.
- fa26_label_fixes.json: manual label corrections applied by Staged.labels().
- Optional: fa26_fp_audit.json: ForestPersons audit reconciliation file.

Important
- All notebooks must use the same fa26_common.py and fa26_label_fixes.json versions.
- Record the md5 of fa26_common.py and fa26_label_fixes.json in reports and dataset version notes.
- This dataset is private/internal unless the group decides otherwise.

Usage
- Add fa26ai71-code as Kaggle Input to every FA26AI71 notebook.
"""

    raise ValueError(f"Unknown dataset kind: {kind}")


FINAL = {
    "fp": {
        "slug": "fa26-forestpersons",
        "title": f"FA26AI71 ForestPersons {IMG_SIDE}",
        "license": "CC-BY-NC-SA-4.0",
        "description": _fa26_dataset_card("fp"),
    },
    "nomad": {
        "slug": "fa26-nomad",
        "title": f"FA26AI71 NOMAD {IMG_SIDE}",
        "license": "other",
        "description": _fa26_dataset_card("nomad"),
    },
    "joint": {
        "slug": JOINT_NAME,
        "title": f"FA26AI71 ForestPersons + NOMAD joint labels ({IMG_SIDE})",
        "license": "other",
        "description": _fa26_dataset_card("joint"),
    },
    "labels": {   # notebook 02c: nhãn sạch dựng sẵn cho 03-05 (xem find_label_cache)
        "slug": "fa26-labels-v4",
        "title": "FA26AI71 prebuilt clean labels v4",
        "license": "other",
        "description": ("Nhãn sạch fp và nomad tính lại từ nhãn gốc bằng fa26_common.py v4 và fa26_label_fixes.json "
                        "(notebook 02c). Notebook 03-05 chỉ dùng khi khoá khớp nhãn gốc, sửa tay và code hiện tại; "
                        "SUMMARY.json ghi số ảnh, số box và md5 nhãn train/val của từng bộ."),
    },
    "code": {
        "slug": "fa26ai71-code",
        "title": "FA26AI71 shared code",
        "license": "other",
        "description": _fa26_dataset_card("code"),
    },
}


# Thông tin gợi ý để điền thêm trên giao diện Kaggle UI.
# Kaggle CLI/API có thể không tự động nhận đủ các trường này, nên phần này dùng để copy tay vào UI khi cần.
KAGGLE_UI_EXTRA = {
    "fa26-forestpersons": {
        "subtitle": f"Staged ForestPersons person detection images/labels, long side {IMG_SIDE}px",
        "tags": [
            "object detection",
            "person detection",
            "forest",
            "remote sensing",
            "COCO",
            "YOLO",
            "RF-DETR",
            "Faster R-CNN",
            "computer vision",
        ],
        "categories": [
            "Computer Vision",
            "Object Detection",
            "Images",
        ],
    },
    "fa26-nomad": {
        "subtitle": f"Staged NOMAD aerial/drone person detection images/labels, long side {IMG_SIDE}px",
        "tags": [
            "object detection",
            "person detection",
            "aerial imagery",
            "drone",
            "emergency response",
            "search and rescue",
            "small object detection",
            "COCO",
            "YOLO",
            "RF-DETR",
            "Faster R-CNN",
            "computer vision",
        ],
        "categories": [
            "Computer Vision",
            "Object Detection",
            "Images",
        ],
    },
    "fa26-joint": {
        "subtitle": "Joint FP+NOMAD train/val labels for multi-dataset training",
        "tags": [
            "object detection",
            "person detection",
            "joint training",
            "COCO",
            "YOLO",
            "RF-DETR",
            "Faster R-CNN",
            "computer vision",
        ],
        "categories": [
            "Computer Vision",
            "Object Detection",
            "Annotations",
        ],
    },
    "fa26ai71-code": {
        "subtitle": "Shared FA26AI71 pipeline code and manual label-fix file",
        "tags": [
            "pipeline",
            "shared code",
            "data staging",
            "evaluation",
            "wandb",
        ],
        "categories": [
            "Code",
            "Data Processing",
        ],
    },
}
KAGGLE_CLI_VERSION = "2.2.4"  # bản kaggle CLI đã đọc mã và chạy thử với bản giả lập; notebook 01a, 01c cài đúng bản này
_PACK_SKIP = {"wandb", "__pycache__", ".ipynb_checkpoints"}


def _part_files(root: Path) -> list[tuple[Path, str]]:
    """(file, tên trong zip) của một phần đã stage, bỏ thư mục log wandb và các file Kaggle tự thêm vào output notebook
    (__notebook__.ipynb, __results__.html, custom.css, ...)."""
    out = []
    for d, subdirs, files in os.walk(root, followlinks=True):
        subdirs[:] = sorted(x for x in subdirs if x not in _PACK_SKIP)
        top = Path(d) == root
        for f in sorted(files):
            if top and (f.startswith("__") or f in ("custom.css", MERGED_FILE, "dataset-metadata.json", ".done", ".source")):
                continue
            out.append((Path(d) / f, (Path(d) / f).relative_to(root).as_posix()))
    return out


def publish_tmp(need: int) -> Path:
    """Thư mục tạm (ngoài /kaggle/working, không vào output) có nhiều chỗ trống nhất để đóng gói trước khi tải lên.
    Dừng nếu không đủ `need` byte (cộng 2 GB dự phòng)."""
    cands = [Path(os.environ["FA26_PUBLISH_TMP"])] if os.environ.get("FA26_PUBLISH_TMP") else \
        ([Path("/kaggle/tmp")] if IS_KAGGLE else []) + [Path("/tmp"), SCRATCH]
    best = None
    for c in cands:
        try:
            c.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(c).free
        except OSError:
            continue
        if best is None or free > best[1]:
            best = (c, free)
    if best is None:
        raise RuntimeError("Không tạo được thư mục tạm để đóng gói dataset.")
    print(f"Ổ tạm để đóng gói: {best[0]} còn trống {best[1] / 2**30:.1f} GB; cần {need / 2**30:.1f} GB")
    if need + 2 * 2**30 > best[1]:
        raise RuntimeError(f"Ổ tạm của phiên chỉ còn {best[1] / 2**30:.1f} GB, cần {need / 2**30:.1f} GB để đóng gói. Notebook "
                           f"đã làm từng bộ một và xoá file tạm trước bộ sau, nên chạy riêng từng bộ không giúp: dùng cách dự "
                           f"phòng ở README mục 5.9 cho bộ này: mỗi output notebook stage của bộ này thành một dataset phần, "
                           f"các notebook sau dùng thẳng đủ mọi dataset phần đó, và không xoá chúng.")
    return best[0]


def pack_parts(dataset: str, roots: list[Path], out_dir) -> dict:
    """Đóng gói mỗi phần đã stage thành một file <tên phần>.zip (không nén lại: ảnh đã là JPEG trong .tar), mọi mục trong zip
    nằm dưới thư mục <tên phần>/, và ghi MERGED.json (tên dataset, danh sách phần) vào out_dir. Kaggle giải nén zip ở gốc
    dataset hay trong thư mục mang tên zip thì các notebook sau đều tìm được (find_staged tìm sâu SEARCH_DEPTH cấp); không giải
    nén thì unzip_inputs giải nén giúp. Phần không có video/actor nào xong thì bỏ qua; phần stage bằng bản code trước (chưa
    ghi tên) thì đặt tên theo part_name. Cuối cùng đọc lại STAGED.json trong từng zip: phải khớp đúng các phần đã kiểm tra."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    unit = "video" if dataset == "fp" else "actor"
    parts, skipped = [], []
    for r in roots:
        m = load_json(r / "STAGED.json")
        done = m.get("folders_done") if dataset == "fp" else m.get("actors_done")
        if done is not None and not done:
            skipped.append(r.name)
            print(f"  bỏ qua {r}: không {unit} nào xong")
            continue
        name = part_name(m)
        if not name:
            raise RuntimeError(f"{r}: STAGED.json không có tên phần (dataset_name, part_index hay actors_done). Báo nhóm.")
        if not m.get("dataset_name"):
            print(f"  {r}: phần stage bằng bản code trước, đặt tên {name}")
        parts.append((r, {**m, "dataset_name": name}))
    names = [m["dataset_name"] for _, m in parts]
    dup = sorted(n for n, c in Counter(names).items() if c > 1)
    if dup:
        raise RuntimeError(f"Hai phần cùng tên {dup}: Input có cùng một output hai lần. Bỏ bớt một.")
    if not parts:
        raise RuntimeError(f"Không có phần {dataset} nào có dữ liệu để gộp.")
    lists = {m["dataset_name"]: _part_files(r) for r, m in parts}
    total = sum(f.stat().st_size for v in lists.values() for f, _ in v)
    print(f"Đóng gói {len(parts)} phần {dataset} ({total / 2**30:.1f} GB) vào {out_dir}")
    t0, done_b, last = time.time(), 0, time.time()
    rows = []
    for (r, m), name in zip(parts, names):
        zp = out_dir / f"{name}.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for f, arc in lists[name]:
                zf.write(f, f"{name}/{arc}")
                done_b += f.stat().st_size
                if time.time() - last > 60:
                    last = time.time()
                    rate = done_b / max(1e-6, last - t0)
                    print(f"  {done_b / 2**30:.1f}/{total / 2**30:.1f} GB, {rate / 2**20:.0f} MB/s, còn khoảng "
                          f"{(total - done_b) / max(1.0, rate) / 60:.0f} phút")
        if dataset == "nomad":
            rng = ranges_str(m.get("actors_done") or [])
        elif m.get("part_folders") and m.get("folders_done") is not None:
            rng = ranges_str(m["part_folders"].index(f) + 1 for f in m["folders_done"])
        else:
            rng = "cả phần"
        rows.append({"name": name, "zip": zp.name, "bytes": zp.stat().st_size, "n_files": len(lists[name]),
                     "staged_md5": _file_md5(r / "STAGED.json"), "input_dir": str(r), "part_index": m.get("part_index"),
                     "n_parts": m.get("n_parts"), unit + "s": rng, "stopped": m.get("stopped")})
        print(f"  {zp.name}: {rows[-1]['bytes'] / 2**30:.2f} GB, {len(lists[name])} file ({unit} {rng})")
    meta = {"dataset": dataset, "slug": FINAL[dataset]["slug"], "parts": rows, "skipped_inputs": skipped,
            "total_bytes": sum(x["bytes"] for x in rows), "stage_version": parts[0][1].get("stage_version"),
            "max_side": parts[0][1].get("max_side"), "label_schema": parts[0][1].get("label_schema"),
            "stage_code_md5": sorted({m.get("code_md5") for _, m in parts if m.get("code_md5")}), "code_md5": code_md5(),
            "created": time.strftime("%Y-%m-%d %H:%M")}
    want = sorted(_file_md5(r / "STAGED.json") for r, _ in parts)
    got = sorted(hashlib.md5(b).hexdigest() for x in rows for n, b in _zip_markers(out_dir / x["zip"], with_names=True)
                 if n.rsplit("/", 1)[-1] == "STAGED.json")
    if got != want or len(parts) + len(skipped) != len(roots):
        raise RuntimeError(f"Đóng gói {dataset} không khớp các phần đã kiểm tra ({len(got)} STAGED.json trong zip, cần {len(want)}): "
                           f"không đăng gì. Báo nhóm, gửi kèm log.")
    save_json(meta, out_dir / MERGED_FILE)
    print(f"  xong sau {(time.time() - t0) / 60:.1f} phút; đọc lại {len(got)} zip: đúng các phần đã kiểm tra")
    return meta


# ---- Kaggle API (kaggle CLI chạy ở tiến trình con, với token cá nhân trong secret KAGGLE_API_TOKEN)

def kaggle_cmd() -> list[str]:
    import shlex

    return shlex.split(os.environ.get("FA26_KAGGLE_CMD") or f"{shlex.quote(sys.executable)} -m kaggle")


def kaggle_run(args: list[str], env: dict, live: bool = False, timeout: float | None = 600) -> tuple[int, str]:
    """Chạy `kaggle -W <args>` (-W: không in cảnh báo phiên bản); trả về (mã thoát, toàn bộ output). live: in từng dòng (thanh
    tiến độ tải lên tối đa 1 dòng/phút)."""
    args = ["-W", *args]
    if not live:
        try:
            r = subprocess.run(kaggle_cmd() + args, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, f"kaggle {' '.join(args)}: quá {timeout:g} giây không trả lời"
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    p = subprocess.Popen(kaggle_cmd() + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    out, last = [], 0.0
    for line in p.stdout:  # text=True: cả "\r" của thanh tiến độ cũng tách dòng
        line = line.rstrip("\n")
        if not line.strip():
            continue
        out.append(line)
        if "%|" in line or "it/s]" in line or "B/s]" in line:
            if time.time() - last < 60:
                continue
            last = time.time()
        print("   ", line[:300])
    return p.wait(), "\n".join(out)


def _safe_rel(name: str) -> str | None:
    """Đường dẫn tương đối an toàn trong archive (bỏ tên tuyệt đối hoặc có '..')."""
    parts = [x for x in name.replace("\\", "/").split("/") if x not in ("", ".")]
    return "/".join(parts) if parts and ".." not in parts else None


def _extract_archive(zpath: Path, dest: Path) -> dict:
    """Giải nén zip vào dest. File .tar bên trong được giải nén thẳng (đọc tuần tự, không ghi file tar ra đĩa) thành thư mục
    cùng tên bỏ đuôi .tar, đúng bố cục images_tar/<seq>/ mà Staged dùng; zip lồng bên trong thì giải nén tiếp."""
    import tarfile
    import zipfile

    n = {"files": 0, "tars": 0, "zips": 0}
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            rel = _safe_rel(info.filename)
            if not rel or info.is_dir():
                continue
            if rel.endswith(".tar"):
                out = dest / rel[:-4]
                out.mkdir(parents=True, exist_ok=True)
                with z.open(info) as f, tarfile.open(fileobj=f, mode="r|*") as tf:
                    if sys.version_info >= (3, 12):
                        tf.extractall(out, filter="data")
                    else:
                        for m in tf:
                            if m.isfile() and _safe_rel(m.name):
                                tf.extract(m, out)
                n["tars"] += 1
            elif rel.endswith(".zip"):
                tmp = dest / (rel + ".part")
                tmp.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as f, open(tmp, "wb") as g:
                    shutil.copyfileobj(f, g, 1 << 22)
                sub = _extract_archive(tmp, dest / rel[:-4])
                tmp.unlink()
                n = {k: n[k] + sub[k] for k in n}
                n["zips"] += 1
            else:
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as f, open(out, "wb") as g:
                    shutil.copyfileobj(f, g, 1 << 22)
                n["files"] += 1
    return n


def kaggle_fetch_dataset(ref: str, env: dict, root, required: bool = True) -> Path | None:
    """Ngoài Kaggle (Colab...): tải dataset owner/slug (bản mới nhất) về root/datasets/owner/slug/ — cùng bố cục với
    /kaggle/input/datasets/... nên find_staged, find_joint, nhãn dựng sẵn tìm được như trên Kaggle (đặt FA26_INPUT = root).
    Tải xong một lần mỗi máy (file đánh dấu .fa26_done); zip tải về được xoá ngay sau khi giải nén. Cần chỗ trống khoảng
    2 lần dung lượng dataset trong lúc giải nén."""
    owner, slug = ref.split("/", 1)
    dest = Path(root) / "datasets" / owner / slug
    done = dest / ".fa26_done"
    if done.exists():
        print(f"{ref}: đã có ở {dest}")
        return dest
    dl = Path(root) / "_download" / slug
    shutil.rmtree(dl, ignore_errors=True)
    dl.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dl).free
    print(f"Tải {ref} từ Kaggle về {dest} (ổ còn trống {free / 2**30:.0f} GB)")
    t0 = time.time()
    rc, out = kaggle_run(["datasets", "download", "-d", ref, "-p", str(dl)], env, live=True, timeout=None)
    zips = sorted(dl.glob("*.zip"))
    if rc or not zips:
        shutil.rmtree(dl, ignore_errors=True)
        if not required:
            print(f"  bỏ qua {ref}: không tải được ({out.strip()[-200:]})")
            return None
        raise RuntimeError(f"Không tải được dataset {ref}: kiểm tra tên chủ dataset (KAGGLE_OWNER), token Kaggle có quyền xem "
                           f"dataset này (dataset Private chỉ chủ hoặc người được chia sẻ tải được). Output: {out.strip()[-300:]}")
    size = sum(z.stat().st_size for z in zips)
    free = shutil.disk_usage(dl).free
    print(f"  tải xong {size / 2**30:.1f} GB sau {(time.time() - t0) / 60:.1f} phút; ổ còn trống {free / 2**30:.0f} GB")
    if size * 1.05 > free:
        raise RuntimeError(f"Không đủ ổ đĩa để giải nén {ref} ({size / 2**30:.1f} GB, còn {free / 2**30:.0f} GB). Runtime Colab "
                           f"có ổ lớn hơn (Colab Pro), hoặc train bộ nhỏ hơn.")
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    t1, n = time.time(), {"files": 0, "tars": 0, "zips": 0}
    for z in zips:
        sub = _extract_archive(z, dest)
        n = {k: n[k] + sub[k] for k in n}
        z.unlink()
    shutil.rmtree(dl, ignore_errors=True)
    done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"  giải nén xong sau {(time.time() - t1) / 60:.1f} phút: {n['files']} file, {n['tars']} tar, {n['zips']} zip lồng")
    return dest


def kaggle_login() -> tuple[dict, str]:
    """Môi trường cho kaggle CLI dùng token cá nhân (secret KAGGLE_API_TOKEN; hoặc khoá cũ KAGGLE_USERNAME + KAGGLE_KEY), và
    tên tài khoản của token. Bỏ token tự cấp của notebook (KAGGLE_API_V1_TOKEN), vì token đó được ưu tiên trước nhưng có báo
    cáo không tải lên được."""
    tok = get_secret("KAGGLE_API_TOKEN", required=False)
    user, key = get_secret("KAGGLE_USERNAME", required=False), get_secret("KAGGLE_KEY", required=False)
    if not tok and not (user and key):
        raise RuntimeError("Thiếu secret KAGGLE_API_TOKEN. Tạo token: kaggle.com > ảnh đại diện > Settings > mục API > Generate New "
                           "Token, chép chuỗi token; rồi trong notebook: Add-ons > Secrets > Add Secret, Label KAGGLE_API_TOKEN, Value "
                           "là token, bật Attached cho notebook này. Không dán token vào code hay chat.")
    env = {k: v for k, v in os.environ.items() if k not in ("KAGGLE_API_V1_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")}
    if tok:
        env["KAGGLE_API_TOKEN"] = tok.strip()
    else:
        env["KAGGLE_USERNAME"], env["KAGGLE_KEY"] = user.strip(), key.strip()
    cfg = SCRATCH / "kaggle_cfg"  # không đọc kaggle.json nào khác có sẵn trên máy
    cfg.mkdir(parents=True, exist_ok=True)
    env["KAGGLE_CONFIG_DIR"] = str(cfg)
    rc, out = kaggle_run(["config", "view"], env, timeout=180)
    m = re.search(r"^- username: (\S+)", out, re.M)
    if not rc and m and m.group(1) != "None":  # khoá cũ (KAGGLE_KEY) không được kiểm tra ở bước trên: gọi API thật
        rc, out2 = kaggle_run(["datasets", "list", "--mine", "--page-size", "1"], env, timeout=180)
        if re.search(r"Authentication required|\b40[13] Client Error|Unauthorized", out2):
            rc = rc or 1
        out = out + "\n" + out2
    if rc or not m or m.group(1) == "None":
        raise RuntimeError("Token Kaggle không dùng được (sai, hết hạn hoặc thiếu Internet). Tạo token mới ở kaggle.com > Settings > "
                           f"API > Generate New Token, cập nhật secret KAGGLE_API_TOKEN, bật Internet. Output: {out.strip()[-300:]}")
    print(f"Kaggle API: đăng nhập bằng token của tài khoản {m.group(1)}")
    return env, m.group(1)


def kaggle_status(ref: str, env: dict) -> str | None:
    """Trạng thái dataset owner/slug (ready, failed, blobs_received, ...), None nếu chưa có (hoặc không đọc được)."""
    rc, out = kaggle_run(["datasets", "status", ref], env, timeout=180)
    words = [x.strip() for x in out.splitlines() if re.fullmatch(r"[a-z_]+", x.strip())]
    return words[-1] if words and not rc else None


def kaggle_wait(ref: str, env: dict, hours: float, every: float = 30.0) -> str:
    """Chờ Kaggle xử lý xong (giải nén, chép) dataset: trả về 'ready', 'failed' hoặc 'timeout'."""
    t0, last, s = time.time(), 0.0, None
    every = float(os.environ.get("FA26_KAGGLE_POLL", every))
    while True:
        s = kaggle_status(ref, env)
        if s in ("ready", "failed", "deleted"):
            print(f"  Kaggle: {ref} {s} sau {(time.time() - t0) / 60:.0f} phút")
            return s
        if time.time() - t0 > hours * 3600:
            print(f"  Kaggle vẫn đang xử lý {ref} ({s}) sau {hours:g} giờ")
            return "timeout"
        if time.time() - last > 300:
            last = time.time()
            print(f"  Kaggle đang xử lý {ref}: {s} ({(time.time() - t0) / 60:.0f} phút)")
        time.sleep(every)


def kaggle_files(ref: str, env: dict, pages: int = 10) -> list[str]:
    """Tên file trong bản mới nhất của dataset (tối đa pages x 200 tên)."""
    import csv

    names, tok = [], None
    for _ in range(pages):
        rc, out = kaggle_run(["datasets", "files", ref, "--page-size", "200", "-v"] + (["--page-token", tok] if tok else []), env,
                             timeout=180)
        if rc:
            break
        lines = out.splitlines()
        tok = next((x.split("=", 1)[1].strip() for x in lines if x.startswith("Next Page Token")), None)
        rows = list(csv.reader(x for x in lines if not x.startswith("Next Page Token")))
        if rows and rows[0][:1] == ["name"]:
            names += [r[0] for r in rows[1:] if r]
        if not tok:
            break
    return names


def kaggle_publish(src_dir, kind: str, *, env: dict, user: str, notes: str, wait_hours: float = 3.0) -> dict:
    """Đăng mọi file ở gốc src_dir (tối đa 50 file, không thư mục) thành dataset Private FINAL[kind] của tài khoản `user`: tạo
    mới nếu chưa có, có rồi thì tạo version mới (version mới thay toàn bộ file). Tự động sinh file README_{slug}.md trước khi upload.
    Dừng nếu file nào tải lên không thành công (kaggle CLI 2.2.4 chỉ in "Upload unsuccessful" rồi vẫn tạo version thiếu file),
    rồi chờ Kaggle xử lý xong. Không bao giờ xoá version cũ (cờ -d của CLI xoá ngay trong lần tải lên, kể cả khi version mới thiếu file)."""
    src_dir = Path(src_dir)
    if not src_dir.is_dir():
        raise RuntimeError(f"Thư mục không tồn tại: {src_dir}")

    info = FINAL[kind]
    slug = info["slug"]
    ref = f"{user}/{slug}"
    readme_name = f"README_{slug}.md"

    # 1. Kiểm tra thư mục con TRƯỚC khi ghi bất kỳ file nào
    if any(p.is_dir() for p in src_dir.iterdir()):
        raise RuntimeError(f"{src_dir}: cần 1–50 file và không có thư mục con.")

    # 2. Quét danh sách file dữ liệu (loại trừ metadata.json và các file README_*)
    data_files = [
        p for p in src_dir.iterdir()
        if p.is_file() and p.name != "dataset-metadata.json" and not p.name.startswith("README_")
    ]

    if not data_files:
        raise RuntimeError(f"{src_dir}: không có file dữ liệu nào để tải lên.")

    # 3. Kiểm tra giới hạn 50 file trước khi tạo file README
    if len(data_files) >= 50:
        raise RuntimeError(
            f"{src_dir}: đã có {len(data_files)} file dữ liệu. "
            f"Thêm file {readme_name} sẽ vượt quá giới hạn 50 file của Kaggle CLI."
        )

    # 4. Tự động sinh file README_{slug}.md
    file_list_md = "\n".join(
        f"- `{p.name}` ({p.stat().st_size / 2**20:.2f} MB)"
        for p in sorted(data_files, key=lambda x: x.name)
    )

    readme_content = f"""# {info['title']}

{info['description']}

---

## File Structure in this Dataset
{file_list_md}

---
*Auto-generated during dataset publish.*
"""
    (src_dir / readme_name).write_text(readme_content, encoding="utf-8")

    # 5. Quét danh sách toàn bộ file cần upload (bao gồm README vừa tạo)
    files = sorted(p.name for p in src_dir.iterdir() if p.is_file() and p.name != "dataset-metadata.json")
    if not files or len(files) > 50:
        raise RuntimeError(f"{src_dir}: cần 1–50 file và không có thư mục con (có {len(files)} file).")

    # 6. Ghi metadata và tiến hành đăng/cập nhật dataset qua Kaggle CLI
    save_json({"title": info["title"], "id": ref, "licenses": [{"name": info["license"]}], "description": info["description"]},
              src_dir / "dataset-metadata.json")
    st = kaggle_status(ref, env)
    if st and st not in ("ready", "failed"):
        print(f"Bản trước của {ref} đang được xử lý ({st}): chờ xong mới tạo version mới (Kaggle không cho tạo khi đang xử lý).")
        st = kaggle_wait(ref, env, wait_hours)
        if st == "timeout":
            raise RuntimeError(f"Bản trước của {ref} vẫn đang xử lý: chạy lại notebook này sau.")
    mode = "version" if st else "create"
    gb = sum((src_dir / f).stat().st_size for f in files) / 2**30
    print(f"{'Tạo version mới cho' if st else 'Tạo dataset'} {ref} (Private): {len(files)} file, {gb:.1f} GB")

    def run(m):
        args = (["datasets", "create", "-p", str(src_dir), "-r", "skip"] if m == "create" else
                ["datasets", "version", "-p", str(src_dir), "-m", notes, "-r", "skip"])
        return kaggle_run(args, env, live=True, timeout=None)

    t0 = time.time()
    rc, out = run(mode)
    if mode == "create" and "already in use" in out:
        mode = "version"
        rc, out = run(mode)
    ok = set(re.findall(r"^\s*Upload successful: (.+?) \(", out, re.M))
    bad = re.findall(r"^\s*Upload unsuccessful: (.+)$", out, re.M)
    if rc or bad or set(files) - ok or "is being created" not in out:
        tail = "\n".join(out.strip().splitlines()[-8:])
        raise RuntimeError(f"Đăng {ref} chưa thành công (mã {rc}; file lỗi {bad or sorted(set(files) - ok)}). kaggle CLI vẫn có thể "
                           f"đã tạo một version THIẾU các file lỗi và đó đang là version mới nhất: chưa dùng dataset này (chưa chạy "
                           f"01b/01c). Thường do mạng: chạy lại notebook ngay với đúng Input như lần này, tới khi in XONG. Lặp lại với lỗi "
                           f"quyền của Kaggle (401, 403, permission) dù đã tạo token mới: README mục 5.9. Dòng cuối "
                           f"của kaggle:\n{tail}")
    print(f"  tải lên xong sau {(time.time() - t0) / 60:.0f} phút ({gb * 1024 / max(1.0, time.time() - t0):.0f} MB/s)")
    url = (re.findall(r"(https://www\.kaggle\.com/\S+)", out) or [f"https://www.kaggle.com/datasets/{ref}"])[-1]
    status = kaggle_wait(ref, env, wait_hours)
    if status in ("failed", "deleted"):
        raise RuntimeError(f"Kaggle báo xử lý {ref} lỗi ({status}). Mở {url}, đọc thông báo; chạy lại notebook này.")
    listing = kaggle_files(ref, env) if status == "ready" else []
    return {"ref": ref, "url": url, "mode": mode, "status": status, "files": files, "gb": round(gb, 3),
            "listing": listing, "listing_head": listing[:30], "n_listed": len(listing)}

def merge_and_publish(dataset: str, search_root=None, *, env: dict | None, user: str | None, wait_hours: float = 3.0,
                      dry_run: bool = False) -> dict:
    """Notebook 01a: kiểm tra các phần `dataset` trong Input (output các notebook stage: đủ, không trùng video/actor, cùng cấu
    hình, đủ file ảnh), đóng gói mỗi phần thành một zip, đăng thành MỘT dataset FINAL[dataset] (Private), ghi lên wandb (run
    merge-<bộ>, artifact mang tên dataset gộp, nối với artifact của từng phần). Xoá file tạm sau khi đăng. Trả về thêm
    temp_parts: các phần đọc từ dataset phần tạm (README 5.9, 5.10), để nhắc xoá sau khi 01b đạt."""
    if os.environ.get("FA26_ALLOW_PARTIAL") == "1" and not dry_run and os.environ.get("FA26_ALLOW_PARTIAL_PUBLISH") != "1":
        raise RuntimeError("FA26_ALLOW_PARTIAL=1 chỉ để thử code: 01a không đăng dataset thiếu phần. Bỏ biến này (chạy phần còn "
                           "thiếu rồi chạy lại 01a), hoặc đặt DRY_RUN = True để chỉ kiểm tra và đóng gói thử.")
    roots = find_staged(dataset, search_root)
    st = Staged(dataset, roots, splits=())
    miss = st.verify_images(("train", "val", "test"))
    if miss:
        raise RuntimeError(f"{dataset}: thiếu {sum(miss.values())} ảnh trong Input ({len(miss)} video/actor, ví dụ "
                           f"{dict(sorted(miss.items())[:5])}): output notebook stage chưa đủ file. Báo nhóm.")
    if dataset == "nomad":
        n_need, n_miss = st.verify_orig()
        if n_miss:
            raise RuntimeError(f"nomad: thiếu {n_miss}/{n_need} ảnh gốc SAHI (images_orig.tar) trong Input. Báo nhóm.")
    names = part_names(roots)
    slug = FINAL[dataset]["slug"]
    print(f"{dataset}: {len(roots)} phần đủ và không trùng: {names}")
    wb = DataRun(f"merge-{dataset}", job_type="merge", group=f"{dataset}-data", tags=[dataset, "merge"],
                 config={"dataset": dataset, "slug": slug, "parts": names, "dry_run": dry_run, "code_md5": code_md5()})
    tmp = None
    try:
        need = sum(f.stat().st_size for r in roots for f, _ in _part_files(r))
        tmp = publish_tmp(need) / f"fa26_publish_{slug}"
        shutil.rmtree(tmp, ignore_errors=True)
        meta = pack_parts(dataset, roots, tmp)
        shutil.copy(tmp / MERGED_FILE, WORK_DIR / f"MERGED_{dataset}.json")  # bằng chứng trong output của 01a
        res = {"status": "dry_run", "ref": f"{user or '<tài khoản>'}/{slug}", "url": ""} if dry_run else \
            kaggle_publish(tmp, dataset, env=env, user=user, wait_hours=wait_hours,
                           notes=f"Gộp {len(meta['parts'])} phần: {', '.join(x['name'] for x in meta['parts'])}")
    except BaseException as e:
        wb.fail(e)
        raise
    finally:
        if tmp is not None and not os.environ.get("FA26_KEEP_PUBLISH"):
            shutil.rmtree(tmp, ignore_errors=True)
    listed = res.get("listing") or []
    if res["status"] == "ready":
        seen = [x["name"] for x in meta["parts"] if any(x["name"] in n for n in listed)]
        print(f"  Kaggle liệt kê {len(listed)} file, ví dụ {listed[:6]}; thấy {len(seen)}/{len(meta['parts'])} phần trong danh "
              f"sách (kiểm tra chắc chắn ở notebook 01b)")
        if len(seen) < len(meta["parts"]) and len(listed) < 2000:
            print(f"  CẢNH BÁO: Kaggle chưa liệt kê phần {sorted(set(x['name'] for x in meta['parts']) - set(seen))}: mở trang dataset "
                  f"xem đủ file chưa; thiếu thì chạy lại notebook này.")
    temp = temp_part_datasets(roots, search_root)
    unit = "videos" if dataset == "fp" else "actors"
    wb.finish(summary={"status": res["status"], "ref": res["ref"], "url": res.get("url"), "n_parts": len(meta["parts"]),
                       "total_gb": round(meta["total_bytes"] / 2**30, 3), "skipped_inputs": len(meta["skipped_inputs"])},
              tables={"parts": (["phần", "file zip", "GB", "số file", unit], [[x["name"], x["zip"], round(x["bytes"] / 2**30, 3),
                                                                             x["n_files"], x.get(unit)] for x in meta["parts"]])},
              files=[(WORK_DIR / f"MERGED_{dataset}.json", MERGED_FILE)], artifact=slug, artifact_type="dataset-meta",
              metadata={"ref": res["ref"], "status": res["status"], "parts": [x["name"] for x in meta["parts"]],
                        "code_md5": code_md5()}, uses=[x["name"] for x in meta["parts"]],
              ok=res["status"] in ("ready", "dry_run", "timeout"))
    return {**res, "merged": meta, "temp_parts": temp}



def _input_origin(root) -> Path:
    """Thư mục giải nén từ zip (unzip_inputs, SCRATCH/unzipped/<mã>/...) -> file zip gốc trong Input; còn lại giữ nguyên."""
    r = Path(root)
    for p in (r, *r.parents):
        if p.parent == SCRATCH / "unzipped" and (p / ".source").is_file():
            return Path((p / ".source").read_text().strip())
    return r


def temp_part_datasets(roots, search_root=None) -> list[str]:
    """Các phần trong Input là một dataset riêng (dataset phần tạo từ Output theo README 5.9, hoặc dataset tạm của Colab theo
    5.10), kể cả khi Kaggle giữ nguyên file zip của dataset đó: không nằm trong dataset đã gộp, và nằm ở thư mục
    datasets/<chủ>/<tên>/ của Input (output notebook nằm ở notebooks/...), hoặc ở bố cục cũ /kaggle/input/<tên>/ với tên
    bắt đầu bằng fa26-forestpersons-/fa26-nomad- (README 5.9, 5.10 đặt tên dataset đúng tên phần; notebook stage tên khác,
    vd. nomad-1-34). Không bao giờ trả về fa26-forestpersons, fa26-nomad, fa26-joint. Trả về "<chủ>/<tên>" (bố cục cũ:
    "<tên>") để 01a nhắc xoá sau khi 01b đạt trên dataset gộp."""
    base = Path(search_root or os.environ.get("FA26_INPUT") or ("/kaggle/input" if IS_KAGGLE else WORK_DIR))
    finals = {v["slug"] for v in FINAL.values()} | {"fa26-joint"}
    out = set()

    def add(q):
        try:
            rel = Path(q).relative_to(base).parts
        except ValueError:
            return
        if not rel or rel[0] == "notebooks":
            return
        if len(rel) >= 3 and rel[0] == "datasets":
            if rel[2] not in finals:
                out.add(f"{rel[1]}/{rel[2]}")
        elif rel[0] != "datasets" and rel[0].startswith(("fa26-forestpersons-", "fa26-nomad-")):   # bố cục cũ
            out.add(rel[0])

    want = set()
    for r in roots:
        try:
            want.add(hashlib.md5((Path(r) / "STAGED.json").read_bytes()).hexdigest())
        except OSError:
            pass
        if merged_of(r):
            continue
        o = _input_origin(r)
        if o != Path(r) and (o.parent / MERGED_FILE).is_file():
            continue   # zip của dataset đã gộp mà Kaggle chưa giải nén
        add(o)
    # bản y hệt của một phần đã gộp nằm ở một dataset riêng mà không được dùng (đã có bản ở chỗ khác trong Input), kể cả khi
    # Kaggle giữ nguyên file zip của dataset đó: cũng là dataset phần tạm cần xoá
    for d, files in _walk_inputs(base):
        if (d / MERGED_FILE).is_file():
            continue
        if "STAGED.json" in files and not merged_of(d):
            try:
                if hashlib.md5((d / "STAGED.json").read_bytes()).hexdigest() in want:
                    add(d)
            except OSError:
                pass
        for f in files:
            if f.lower().endswith(".zip") and any(n.rsplit("/", 1)[-1] == "STAGED.json" and hashlib.md5(b).hexdigest() in want
                                                  for n, b in _zip_markers(d / f, with_names=True)):
                add(d / f)
    return sorted(out)


def publish_joint(out_root, *, env: dict, user: str, wait_hours: float = 1.0) -> dict:
    """Notebook 01c: đăng dataset fa26-joint (JOINT.json + nhãn train/val gộp, vài chục MB, không zip)."""
    if os.environ.get("FA26_ALLOW_PARTIAL") == "1" and os.environ.get("FA26_ALLOW_PARTIAL_PUBLISH") != "1":
        raise RuntimeError("FA26_ALLOW_PARTIAL=1 chỉ để thử code: không đăng fa26-joint từ dữ liệu có thể thiếu phần. Bỏ biến "
                           "này rồi chạy lại.")
    out_root = Path(out_root)
    meta = load_json(out_root / "JOINT.json")
    tmp = SCRATCH / "fa26_publish_joint"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy(out_root / "JOINT.json", tmp / "JOINT.json")
    for s in ("train", "val"):
        shutil.copy(out_root / "annotations" / f"{s}.json", tmp / f"joint_{s}.json")
    try:
        return kaggle_publish(tmp, "joint", env=env, user=user, wait_hours=wait_hours,
                              notes=f"Bộ gộp {meta.get('created')}, nhãn train md5 {(meta.get('label_md5') or {}).get('train', '')[:8]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


DUP_HINT = ("Mỗi phần chỉ được có một bản trong Input: bỏ bản cũ (output stage cũ, dataset phần cũ, hoặc dataset đã gộp còn "
            "chứa bản cũ; bỏ dataset đã gộp thì thêm lại output mọi lần stage). Notebook 01a: Input là output các notebook "
            "stage (hoặc các dataset phần, README 5.9). Notebook sau 01a: chỉ dataset đã gộp, hoặc chỉ đủ các dataset phần nếu "
            "nhóm dùng cách dự phòng README 5.9.")
MISS_HINT = ("thêm output lần chạy đó vào Input của notebook 01a (cùng output các lần stage trước, hoặc dataset {slug} "
             "đang có) và chạy lại 01a: dataset {slug} được thay bằng version mới đủ phần. Nếu nhóm dùng cách dự phòng "
             "README 5.9 (không có dataset gộp): kiểm tra đã thêm đủ mọi dataset phần chưa; thiếu thật thì tạo dataset phần từ "
             "output lần chạy mới và thêm vào Input.")


def _flat(file_name: str) -> str:
    return file_name.replace("/", "__")


def _link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        return
    os.symlink(src, dst)


def build_yolo_dataset(st: Staged, out_dir, val_subset: int | None = None, seed: int = 0, val_source: str | None = None) -> Path:
    """Ảnh symlink + nhãn YOLO (class 0 = person) + data.yaml. Trả về đường dẫn data.yaml.
    val_source (v5, bộ gộp): val chọn checkpoint chỉ lấy ảnh của nguồn này (vd. "nomad"), val_subset ảnh của nguồn đó."""
    out_dir = Path(out_dir)
    val = (st.subset("val", val_subset, seed, no_ignore=True) if not val_source else
           take_images(split_by_source(st.trainable("val"))[val_source], val_subset, seed))
    splits = {"train": st.trainable("train"), "val": val, "test": st.coco("test")}
    for name, d in splits.items():
        idir, ldir = out_dir / "images" / name, out_dir / "labels" / name
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        by_img = defaultdict(list)
        for a in d["annotations"]:
            if not a.get("iscrowd"):
                by_img[a["image_id"]].append(a)
        for im in d["images"]:
            stem = _flat(im["file_name"])
            _link(st.image_path(im), idir / stem)
            W, H = im["width"], im["height"]
            lines = []
            for a in by_img[im["id"]]:
                x, y, w, h = a["bbox"]
                x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    continue
                lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            (ldir / (Path(stem).stem + ".txt")).write_text("\n".join(lines))
        print(f"  YOLO {name}: {len(d['images'])} ảnh")
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(f"path: {out_dir}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n")
    _fs = getattr(st, "file_shape", None) or (lambda im: (int(im["height"]), int(im["width"])))   # 27/10: cỡ file thật
    _YOLO_SHAPES[str(yaml_path.resolve())] = {f'{name}/{_flat(im["file_name"])}': _fs(im)
                                              for name in ("train", "val") for im in splits[name]["images"]}
    return yaml_path


_YOLO_SHAPES: dict[str, dict] = {}   # data.yaml -> {"train/tên ảnh": (cao, rộng)} lấy từ COCO, cho yolo_prebuild_label_cache


def yolo_prebuild_label_cache(data_yaml, fraction: float = 1.0) -> None:
    """Dựng sẵn labels/{train,val}.cache của Ultralytics trong tiến trình notebook, lấy cỡ ảnh từ COCO thay vì mở từng ảnh.
    Ultralytics tự quét thì mở mọi ảnh (symlink sang /kaggle/input): khoảng 30 ảnh/giây, FP 67 nghìn ảnh mất 35–40 phút mỗi
    phiên. Dựng bằng chính hàm của Ultralytics (cùng danh sách ảnh, cùng fraction, cùng hash) nên tiến trình DDP thấy cache
    hợp lệ và chỉ việc đọc. Lỗi bất kỳ: in một dòng, Ultralytics tự quét như cũ. Gọi lại sau khi build_yolo_dataset."""
    shapes = _YOLO_SHAPES.get(str(Path(data_yaml).resolve()))
    if not shapes:
        return
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset as _byd
    from ultralytics.data import utils as _U
    from ultralytics.data.utils import check_det_dataset

    orig = _U.check_image

    def fast(im_file):
        p = Path(im_file)
        s = shapes.get(f"{p.parent.name}/{p.name}")
        return ("", s) if s else orig(im_file)

    t0 = time.time()
    _U.check_image = fast
    try:
        data = check_det_dataset(str(data_yaml))
        cfg = get_cfg(overrides={"task": "detect", "fraction": fraction})
        for mode in ("train", "val"):
            _byd(cfg, data[mode], 16, data, mode=mode, rect=mode == "val", stride=32)
        print(f"[yolo] dựng sẵn cache nhãn (fraction {fraction:g}) trong {time.time() - t0:.0f} giây")
    except Exception as e:
        print(f"[yolo] không dựng sẵn được cache nhãn ({type(e).__name__}: {str(e)[:160]}); Ultralytics sẽ tự quét")
    finally:
        _U.check_image = orig


def build_rfdetr_dataset(st: Staged, out_dir, val_subset: int | None = None, seed: int = 0) -> Path:
    """Bố cục Roboflow: train/ valid/ test/ mỗi thư mục có ảnh (symlink) và _annotations.coco.json."""
    out_dir = Path(out_dir)
    for name, d in (("train", st.trainable("train")), ("valid", st.subset("val", val_subset, seed, no_ignore=True)),
                    ("test", st.coco("test"))):
        sd = out_dir / name
        sd.mkdir(parents=True, exist_ok=True)
        ims = []
        for im in d["images"]:
            fn = _flat(im["file_name"])
            _link(st.image_path(im), sd / fn)
            ims.append({k: im[k] for k in ("id", "width", "height")} | {"file_name": fn})
        anns = [{k: a[k] for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")} for a in d["annotations"]
                if name == "test" or not a.get("iscrowd")]  # box "bỏ qua khi đo" không dùng làm mẫu khi train
        if name != "test":  # như YOLO và Faster R-CNN: cắt box theo khung ảnh, bỏ box nhỏ hơn 1 px
            size = {im["id"]: (im["width"], im["height"]) for im in d["images"]}
            kept = []
            for a in anns:
                W, H = size[a["image_id"]]
                x, y, w, h = a["bbox"]
                x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                if x1 - x0 >= 1 and y1 - y0 >= 1:
                    kept.append({**a, "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0)})
            anns = kept
        save_json({"images": ims, "annotations": anns, "categories": d["categories"]}, sd / "_annotations.coco.json")
        print(f"  RF-DETR {name}: {len(ims)} ảnh")
    return out_dir


# ============================================================================ 4. Dự đoán

def _to_coco_dets(image_id: int, xyxy: np.ndarray, scores: np.ndarray, scale: tuple[float, float], top: int = 100) -> list[dict]:
    if len(scores) == 0:
        return []
    order = np.argsort(-scores)[:top]
    sx, sy = scale
    out = []
    for i in order:
        x0, y0, x1, y1 = (float(v) for v in xyxy[i])
        out.append({"image_id": int(image_id), "category_id": PERSON_ID,
                    "bbox": [round(x0 * sx, 2), round(y0 * sy, 2), round((x1 - x0) * sx, 2), round((y1 - y0) * sy, 2)],
                    "score": round(float(scores[i]), 5)})
    return out


def _scale(im: dict, to_orig: bool = True) -> tuple[float, float]:
    """Hệ số đưa box từ ảnh đã thu nhỏ về ảnh gốc (to_orig=False: giữ toạ độ ảnh nhỏ, dùng khi đo trên val)."""
    if not to_orig:
        return 1.0, 1.0
    return im.get("orig_width", im["width"]) / im["width"], im.get("orig_height", im["height"]) / im["height"]


def _collate_list(b):
    return b


def _collate_pairs(b):
    return tuple(zip(*b))


class Timer:
    def __init__(self):
        self.n, self.t = 0, 0.0

    @property
    def ms_per_img(self) -> float:
        return 1000 * self.t / max(1, self.n)


def _float_out(out):
    """Ép mọi tensor số thực trong đầu ra (tensor, tuple, list, dict lồng nhau) về float32."""
    import torch

    if torch.is_tensor(out):
        return out.float() if out.is_floating_point() else out
    if isinstance(out, dict):
        return {k: _float_out(v) for k, v in out.items()}
    if isinstance(out, (tuple, list)):
        return type(out)(_float_out(v) for v in out)
    return out


def yolo_fp32_box_decode() -> None:
    """Suy luận FP16 (half): Ultralytics giải mã box trong FP16, cộng toạ độ ô lưới với khoảng cách rồi nhân bước. Ở ảnh vào
    2688–3840 px, FP16 chỉ biểu diễn được bước 2 px (từ 2048 trở lên), làm lệch box người 10–20 px của NOMAD tới 1 px ở ảnh
    gốc (IoU của box đúng tuyệt đối có thể dưới 0,75). Giải mã trong FP32; phần mạng vẫn chạy FP16 nên tốc độ gần như không đổi."""
    from ultralytics.nn.modules import head as H

    if getattr(H.Detect.decode_bboxes, "_fa26", False):
        return
    orig = H.Detect.decode_bboxes

    def decode_bboxes(self, bboxes, anchors, angle=None):
        return orig(self, bboxes.float(), anchors.float(), angle)   # kết quả FP32; nhân với self.strides (FP16) vẫn ra FP32

    decode_bboxes._fa26 = True
    H.Detect.decode_bboxes = decode_bboxes


def yolo_prec(half: bool) -> dict:
    """Tham số FP16 cho Ultralytics: bản mới dùng quantize=16 (half đã bị bỏ), bản cũ dùng half=True."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16} if half else {}
    except Exception:
        pass
    return {"half": half}


def predict_yolo(weights, images: list[dict], paths: list[Path], *, imgsz: int, person_cls: int | None = 0,
                 batch: int = 16, half: bool = True, device=0, conf: float = 0.001, to_orig: bool = True) -> tuple[list[dict], Timer]:
    """person_cls=0 cho model COCO (lọc lớp person trước khi lấy top-100); model đã fine-tune 1 lớp cũng là 0."""
    from ultralytics import YOLO

    yolo_fp32_box_decode()
    model = YOLO(str(weights))
    by_path = {os.path.abspath(str(p)): im for p, im in zip(paths, images)}
    dets, tm = [], Timer()
    t0 = time.time()
    # Ultralytics (8.4) bỏ qua batch= khi source là list đường dẫn: cả list chạy thành MỘT batch (1024 ảnh 1920 -> OOM).
    # Vì vậy mỗi lần chỉ đưa đúng `batch` ảnh; model vẫn nạp một lần.
    batch = max(1, int(batch))
    for i in range(0, len(paths), batch):
        chunk = [os.path.abspath(str(p)) for p in paths[i:i + batch]]
        for r in model.predict(source=chunk, stream=True, conf=conf, max_det=100, imgsz=imgsz, **yolo_prec(half),
                               classes=None if person_cls is None else [person_cls], device=device, batch=batch,
                               verbose=False):
            im = by_path[os.path.abspath(r.path)]
            b = r.boxes
            dets += _to_coco_dets(im["id"], b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), _file_scale(im, to_orig, r.orig_shape))
            tm.n += 1
        done = min(i + batch, len(paths))
        if done == len(paths) or done // 1000 > i // 1000:
            print(f"  YOLO {done}/{len(paths)}")
    tm.t = time.time() - t0
    return dets, tm


RFDETR_SIZES = {"s": "RFDETRSmall", "m": "RFDETRMedium", "l": "RFDETRLarge"}


def load_rfdetr(weights: str | None = None, resolution: int | None = None, fp16: bool = False, size: str = "s"):
    """RF-DETR (mặc định S, bắt buộc theo hướng dẫn môn; M/L cho nhánh model mạnh hơn: cùng bộ mã hoá DINOv2-S, thêm một tầng
    giải mã, tiền huấn luyện ở 576/704 thay vì 512). weights=None -> trọng số COCO; hoặc checkpoint_best_total.pth sau
    fine-tune. fp16=True (chỉ để suy luận trên GPU): ép kiểu FP16, nhanh hơn nhiều trên T4."""
    import rfdetr

    kw = {}
    if weights:
        kw["pretrain_weights"] = str(weights)
    if resolution:
        kw["resolution"] = int(resolution)
    m = getattr(rfdetr, RFDETR_SIZES[size])(**kw)
    if fp16:
        import torch

        try:
            m.inference(compile=False, dtype=torch.float16)
            # Đầu ra về FP32 trước bước đổi toạ độ chuẩn hoá ra pixel (postprocess nhân theo kiểu của box): ở ảnh 1920, FP16
            # chỉ có bước 1 px. Toạ độ chuẩn hoá vẫn ra từ mạng FP16 (sai số còn lại ±0,47 px ở ảnh 1920, ±0,12 px ở ô 480).
            m.model.inference_model.register_forward_hook(lambda mod, inp, out: _float_out(out))
            print("RF-DETR: suy luận FP16 (đổi toạ độ ra pixel bằng FP32)")
        except Exception as e:
            print(f"RF-DETR: không bật được FP16 ({str(e)[:100]}), dùng FP32")
    return m


RFDETR_COCO_PERSON = 1  # RF-DETR trả class_id theo mã COCO-91 (person = 1); kiểm tra bằng rfdetr_check_person_id()


def rfdetr_check_person_id(model, img_path) -> None:
    """Chạy trên ảnh mẫu bus.jpg của Ultralytics (4 người + 1 xe buýt) để xác nhận person = 1, bus = 6."""
    from PIL import Image

    det = model.predict(Image.open(img_path), threshold=0.5)
    ids = Counter(det.class_id.tolist())
    print("class_id trên bus.jpg (conf>0,5):", dict(ids))
    assert ids.get(RFDETR_COCO_PERSON, 0) >= 3 and ids.get(6, 0) >= 1, \
        "class_id của person không phải 1 — sửa RFDETR_COCO_PERSON theo kết quả trên"


def rfdetr_trained_class(model, paths: list[Path], n: int = 30) -> int:
    """Model RF-DETR đã fine-tune 1 lớp vẫn có thêm một ô lớp không dùng. Lấy class_id có điểm cao nhất trên vài ảnh val
    (theo tài liệu RF-DETR, model fine-tune trả class_id là chỉ số 0 trong class_names; hàm này kiểm tra lại)."""
    from PIL import Image

    tot = Counter()
    for p in paths[:n]:
        d = model.predict(Image.open(p).convert("RGB"), threshold=0.001)
        for c in set(d.class_id.tolist()):
            sc = np.sort(d.confidence[d.class_id == c])[::-1][:10]
            tot[int(c)] += float(sc.sum())
    best = max(tot, key=tot.get) if tot else 0
    if os.environ.get("FA26_PERSON_CLS"):
        cls = int(os.environ["FA26_PERSON_CLS"])
    elif len(model.class_names) == 1:   # ô cắt dạng Roboflow: RF-DETR đánh lại id lớp từ 0, nhãn person luôn là ô 0
        cls = 0
    else:
        cls = best
    print(f"Tổng điểm top-10 theo class_id: {dict(tot)} -> person = {cls} (class_names={model.class_names})")
    if best != cls:
        print(f"CẢNH BÁO: ô lớp {best} có điểm cao hơn ô person {cls}: model có thể chưa train đủ (ô {best} còn là đầu lớp COCO "
              "chưa học lại). Vẫn đánh giá trên ô person.")
    return cls


def predict_rfdetr(model, images: list[dict], paths: list[Path], *, person_ids: set[int] | None,
                   batch: int = 8, threshold: float = 0.001, to_orig: bool = True) -> tuple[list[dict], Timer]:
    """person_ids=None: giữ mọi box (model đã fine-tune chỉ có lớp person)."""
    from PIL import Image

    dets, tm = [], Timer()
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(paths), batch):
            pil = list(ex.map(lambda p: Image.open(p).convert("RGB"), paths[i:i + batch]))
            out = model.predict(pil, threshold=threshold)
            out = out if isinstance(out, list) else [out]
            for im, d in zip(images[i:i + batch], out):
                keep = np.ones(len(d), bool) if person_ids is None else np.isin(d.class_id, list(person_ids))
                dets += _to_coco_dets(im["id"], d.xyxy[keep], d.confidence[keep], _scale(im, to_orig))
            tm.n += len(pil)
            if len(paths) > 1 and (i // batch) % 200 == 0:
                print(f"  RF-DETR {min(i + batch, len(paths))}/{len(paths)}")
    tm.t = time.time() - t0
    return dets, tm


def load_frcnn(weights: str | None = "COCO_V1", min_size: int = 800, max_size: int = 1333, device="cuda",
               anchor_sizes=None):
    """weights='COCO_V1' (baseline) hoặc đường dẫn best.pth (result). Giữ đầu ra 91 lớp; person = 1.
    v3: anchor_sizes (5 cỡ, một cho mỗi tầng FPN) đổi anchor của RPN; checkpoint v3 ghi sẵn anchor_sizes nên khi nạp
    best.pth không cần truyền lại."""
    import torch
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    w = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if weights == "COCO_V1" else None
    if w is not None:
        assert w.meta["categories"][PERSON_ID] == "person"
    m = fasterrcnn_resnet50_fpn_v2(weights=w, weights_backbone=None, num_classes=91, min_size=min_size,
                                   max_size=max_size, box_score_thresh=0.001, box_detections_per_img=300)
    sd = None
    if weights not in (None, "COCO_V1"):
        sd = torch.load(weights, map_location="cpu", weights_only=False)
        if anchor_sizes is None and isinstance(sd, dict) and sd.get("anchor_sizes"):
            anchor_sizes = sd["anchor_sizes"]
    if anchor_sizes and tuple(anchor_sizes) != FRCNN_DEFAULT_ANCHORS:
        frcnn_set_anchors(m, anchor_sizes)
        print(f"Faster R-CNN: anchor RPN {tuple(anchor_sizes)}")
    if sd is not None:
        m.load_state_dict(sd.get("model", sd))
    return m.eval().to(device)


class _ImgDS:
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return _uint8_chw(self.paths[i])  # v3: uint8 (nhẹ hơn 4 lần qua hàng đợi worker), đổi sang float/255 trên GPU


def predict_frcnn(model, images: list[dict], paths: list[Path], *, batch: int = 8, workers: int = 4,
                  amp: bool = True, to_orig: bool = True) -> tuple[list[dict], Timer]:
    import torch

    dev = next(model.parameters()).device
    dl = torch.utils.data.DataLoader(_ImgDS(paths), batch_size=batch, num_workers=workers, collate_fn=_collate_list)
    dets, tm, k = [], Timer(), 0
    t0 = time.time()
    hooks = frcnn_fp32_boxes(model)
    try:
        with torch.inference_mode(), torch.autocast(dev.type, enabled=amp and dev.type == "cuda"):
            for bi, xs in enumerate(dl):
                outs = model([x.to(dev, non_blocking=True).float().div_(255) for x in xs])
                for o in outs:
                    im = images[k]
                    k += 1
                    keep = (o["labels"] == PERSON_ID).cpu().numpy()
                    dets += _to_coco_dets(im["id"], o["boxes"].float().cpu().numpy()[keep],
                                          o["scores"].float().cpu().numpy()[keep], _scale(im, to_orig))
                tm.n += len(xs)
                if bi % 200 == 0:
                    print(f"  Faster R-CNN {k}/{len(paths)}")
    finally:
        for h in hooks:
            h.remove()
    tm.t = time.time() - t0
    return dets, tm


def frcnn_fp32_boxes(model) -> list:
    """Dưới autocast, torchvision giải mã box theo kiểu của đầu ra hồi quy (FP16): ở cỡ suy luận 1440x2560, FP16 chỉ có bước 2 px.
    Hook ép anchor, đầu ra của đầu RPN và đầu box về FP32 nên proposal và box cuối được giải mã bằng FP32 (không đổi state_dict).
    Trả về các handle để gỡ hook (vòng val lúc train dùng chung model đang train)."""
    import torch

    hook = lambda mod, inp, out: _float_out(out)

    def anchors_fp32(mod, args):   # anchor lấy kiểu của feature map (FP16): đưa tensor FP32 rỗng cùng cỡ để anchor là FP32
        images, feats = args
        return images, [torch.zeros((), dtype=torch.float32, device=f.device).expand(f.shape) for f in feats]

    return [model.rpn.head.register_forward_hook(hook), model.roi_heads.box_predictor.register_forward_hook(hook),
            model.rpn.anchor_generator.register_forward_pre_hook(anchors_fp32)]


SAHI_POSTPROCESS = {"postprocess_type": "NMS", "postprocess_match_metric": "IOU", "postprocess_match_threshold": 0.5}


def predict_sahi_yolo(weights, images_orig: list[dict], orig_paths: list[Path], *, slice_px: int = 1024,
                      overlap: float = 0.2, device: str = "cuda:0") -> tuple[list[dict], Timer]:
    """Phần phụ NOMAD (chỉ YOLO26s): suy luận theo ô cắt 1024 px trên ảnh gốc 5472x3078. Box trả về theo toạ độ gốc.
    Gộp kết quả các ô bằng NMS theo IoU 0,5 (SAHI_POSTPROCESS), ghi rõ thay vì để SAHI tự chọn: SAHI tự đổi GREEDYNMM/IOS
    thành NMS/IoU khi ngưỡng điểm < 0,1 (ở đây 0,001 để đo AP), vì gộp box điểm thấp làm box phình to. Box nửa người ở mép
    ô cắt còn sót được đếm ở info.det_check (inside_rate)."""
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    dm = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(weights), confidence_threshold=0.001,
                                            device=device)
    dets, tm = [], Timer()
    t0 = time.time()
    for k, (im, p) in enumerate(zip(images_orig, orig_paths)):
        r = get_sliced_prediction(str(p), dm, slice_height=slice_px, slice_width=slice_px, overlap_height_ratio=overlap,
                                  overlap_width_ratio=overlap, verbose=0, **SAHI_POSTPROCESS)
        ps = [o for o in r.object_prediction_list if o.category.id == 0]
        xyxy = np.array([o.bbox.to_xyxy() for o in ps]).reshape(-1, 4)
        sc = np.array([o.score.value for o in ps])
        dets += _to_coco_dets(im["id"], xyxy, sc, (1.0, 1.0))
        tm.n += 1
        if k % 50 == 0:
            print(f"  SAHI {k + 1}/{len(orig_paths)}")
    tm.t = time.time() - t0
    return dets, tm


def measure_latency(predict_fn, paths: list[Path], n: int = 100, warmup: int = 10) -> float:
    """ms/ảnh với batch = 1 (đồng bộ GPU). predict_fn(path) chạy một ảnh."""
    import torch

    seq = [paths[i % len(paths)] for i in range(warmup + n)] if paths else []  # v3: luôn đúng n ảnh (lặp lại nếu thiếu)
    for p in seq[:warmup]:
        predict_fn(p)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    sync()
    t0 = time.time()
    for p in seq[warmup:]:
        predict_fn(p)
    sync()
    return 1000 * (time.time() - t0) / max(1, len(seq[warmup:]))


# ============================================================================ 5. Đánh giá (pycocotools)

def _coco_from_dict(d: dict):
    from pycocotools.coco import COCO

    c = COCO()
    c.dataset = d
    with _quiet():
        c.createIndex()
    return c


def _with_ignore(gt: dict, ignore) -> dict:
    """Bản sao GT, đặt iscrowd = 1 cho box ignore(a) == True (pycocotools coi là vùng bỏ qua)."""
    d = {"images": gt["images"], "categories": gt["categories"], "annotations": []}
    for a in gt["annotations"]:
        b = dict(a)
        if "area" not in b or not b["area"]:
            b["area"] = b["bbox"][2] * b["bbox"][3]
        if ignore is not None and ignore(a):
            b["iscrowd"] = 1
        d["annotations"].append(b)
    return d


def _evaluator(gt: dict, dets: list[dict], img_ids=None, ignore=None):
    from pycocotools.cocoeval import COCOeval

    g = _coco_from_dict(_with_ignore(gt, ignore))
    ids = set(img_ids) if img_ids is not None else {im["id"] for im in gt["images"]}
    dd = [d for d in dets if d["image_id"] in ids]
    if not dd:
        return None
    with _quiet():
        dt = g.loadRes([dict(d) for d in dd])   # loadRes thêm segmentation/area/id vào dict: chép để preds.json không phình
        E = COCOeval(g, dt, "bbox")
        E.params.imgIds = sorted(ids)
        E.params.catIds = [PERSON_ID]
    return E


def coco_metrics(gt: dict, dets: list[dict], img_ids=None, ignore=None, skip_empty: bool = False,
                 area_rng: tuple[float, float] | None = None) -> dict:
    """AP (=AP50:95), AP50, AP75, AR100 + số box GT được tính. Đúng như COCOeval.summarize() (stats[0], [1], [2], [8]),
    cộng R50 (v3): recall lớn nhất ở IoU 0,5 với tối đa 100 dự đoán/ảnh, mọi ngưỡng điểm (trần recall của model).
    nhưng chỉ chấm vùng diện tích 'all' (4 số này chỉ dùng vùng đó): nhanh gần 4 lần.
    skip_empty: không có box GT nào -> trả AP = None ngay, không chạy COCOeval (ô bảng phụ rỗng).
    area_rng: (diện tích nhỏ nhất, lớn nhất) theo toạ độ của gt, như vùng small/medium/large của pycocotools: box GT ngoài
    khoảng là vùng bỏ qua, dự đoán ngoài khoảng không khớp box nào thì không tính là sai."""
    ids = None if img_ids is None else set(img_ids)
    n_gt = sum(1 for a in gt["annotations"] if (ids is None or a["image_id"] in ids)
               and not a.get("iscrowd") and not (ignore and ignore(a))
               and (area_rng is None or area_rng[0] <= a["bbox"][2] * a["bbox"][3] < area_rng[1]))
    if skip_empty and n_gt == 0:
        return {"AP": None, "AP50": None, "AP75": None, "AR100": None, "R50": None, "n_gt": 0}
    E = _evaluator(gt, dets, img_ids, ignore)
    if E is None:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0, "R50": 0.0, "n_gt": n_gt}
    E.params.areaRng, E.params.areaRngLbl = [list(area_rng) if area_rng else [0 ** 2, 1e5 ** 2]], ["all"]  # mặc định: vùng 'all' của pycocotools
    with _quiet():
        E.evaluate()
        E.accumulate()
    p = E.params
    m = len(p.maxDets) - 1  # maxDets 100
    pr = E.eval["precision"][:, :, 0, 0, m]  # [iou, recall], lớp person, vùng all
    rc = E.eval["recall"][:, 0, 0, m]  # [iou]

    def mean(x) -> float:
        v = x[x > -1]
        return float(np.mean(v)) if v.size else -1.0

    t50, t75 = (int(np.where(np.isclose(p.iouThrs, t))[0][0]) for t in (0.5, 0.75))
    return {"AP": round(100 * mean(pr), 2), "AP50": round(100 * mean(pr[t50]), 2), "AP75": round(100 * mean(pr[t75]), 2),
            "AR100": round(100 * mean(rc), 2), "R50": round(100 * mean(rc[t50:t50 + 1]), 2), "n_gt": n_gt}


def img_md5(d: dict) -> str:
    """md5 của danh sách ảnh (id, file): dự đoán đã lưu chỉ dùng lại được khi bộ ảnh và id giữ nguyên."""
    return hashlib.md5(json.dumps(sorted((im["id"], im["file_name"]) for im in d["images"])).encode()).hexdigest()


def check_dets(gt: dict, dets: list[dict], conf: float = 0.25, near_iou: float = 0.7, inside_ioa: float = 0.8) -> dict:
    """Kiểm dự đoán trước khi đo (dừng nếu sai, vì sai ở đây làm hỏng mọi số):
    - image_id phải có trong nhãn test (khác = dự đoán cũ hoặc nhầm bộ);
    - một ảnh tối đa 100 box (các hàm dự đoán lấy top-100; nhiều hơn = ảnh bị dự đoán hai lần, ví dụ gom kết quả 2 GPU);
    - box trùng y hệt (cùng ảnh, toạ độ, điểm): bỏ bản lặp nếu rất ít, dừng nếu nhiều (lỗi gom kết quả).
    Trả thêm tỉ lệ box gần trùng của chính model (IoU ≥ near_iou với box điểm cao hơn, xét box điểm ≥ conf) và tỉ lệ box
    nằm gọn trong box điểm cao hơn (≥ inside_ioa diện tích, vd. nửa người ở mép ô cắt SAHI): chỉ báo cáo, không sửa dự
    đoán, vì đó là hành vi thật của model (YOLO26 và RF-DETR không dùng NMS)."""
    ids = {im["id"] for im in gt["images"]}
    bad = sum(1 for d in dets if d["image_id"] not in ids)
    if bad:
        raise ValueError(f"{bad}/{len(dets)} dự đoán có image_id không có trong nhãn test: dự đoán cũ hoặc nhầm dataset — "
                         "chạy lại bước dự đoán")
    per = Counter(d["image_id"] for d in dets)
    over = [i for i, n in per.items() if n > 100]
    if over:
        raise ValueError(f"{len(over)} ảnh có hơn 100 dự đoán (ví dụ image_id {over[0]}: {per[over[0]]}): ảnh bị dự đoán "
                         "nhiều lần — kiểm tra danh sách ảnh đưa vào dự đoán")
    keys = Counter((d["image_id"], tuple(round(float(v), 1) for v in d["bbox"]), round(float(d["score"]), 4)) for d in dets)
    exact = sum(n - 1 for n in keys.values() if n > 1)
    if exact > max(5, 0.001 * len(dets)):
        raise ValueError(f"{exact} dự đoán lặp y hệt (cùng ảnh, box, điểm): lỗi gom kết quả, không phải hành vi model")
    if exact:
        seen, keep = set(), []
        for d in dets:
            k = (d["image_id"], tuple(round(float(v), 1) for v in d["bbox"]), round(float(d["score"]), 4))
            if k not in seen:
                seen.add(k)
                keep.append(d)
        print(f"Bỏ {exact} dự đoán lặp y hệt (ghi trong info.det_check)")
        dets[:] = keep
    by = defaultdict(list)
    for d in dets:
        if d["score"] >= conf:
            by[d["image_id"]].append(d)
    n_conf = n_near = n_inside = 0
    for lst in by.values():
        lst.sort(key=lambda d: -d["score"])
        b = np.array([d["bbox"] for d in lst], float).reshape(-1, 4)
        for k in range(len(lst)):
            n_conf += 1
            if k:
                x0 = np.maximum(b[:k, 0], b[k, 0]); y0 = np.maximum(b[:k, 1], b[k, 1])
                x1 = np.minimum(b[:k, 0] + b[:k, 2], b[k, 0] + b[k, 2]); y1 = np.minimum(b[:k, 1] + b[:k, 3], b[k, 1] + b[k, 3])
                inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
                iou = inter / (b[:k, 2] * b[:k, 3] + b[k, 2] * b[k, 3] - inter + 1e-9)
                n_near += bool((iou >= near_iou).any())
                n_inside += bool((iou < near_iou).all() and (inter / (b[k, 2] * b[k, 3] + 1e-9) >= inside_ioa).any())
    return {"n_dets": len(dets), "exact_dups_removed": exact, "n_conf": n_conf, "near_dup_conf": n_near,
            "near_dup_rate": round(n_near / n_conf, 4) if n_conf else 0.0, "inside_conf": n_inside,
            "inside_rate": round(n_inside / n_conf, 4) if n_conf else 0.0, "conf": conf, "near_iou": near_iou,
            "inside_ioa": inside_ioa}


def rescore_if_stale(rep: dict, preds_path, gt: dict, dataset: str) -> tuple[dict, str]:
    """Kết quả đã lưu đo trên nhãn test khác nhãn hiện tại (gt_md5 lệch, ví dụ sau khi thêm sửa tay): tính lại mọi metric từ
    file dự đoán đã lưu. Chỉ làm được khi bộ ảnh test và id ảnh giữ nguyên; nếu không thì dừng (phải dự đoán lại)."""
    info = rep.get("info", {})
    cur = gt_md5(gt)
    if info.get("gt_md5") == cur:
        return rep, "khớp"
    if info.get("img_md5") != img_md5(gt) or info.get("n_images") != len(gt["images"]):
        raise ValueError(f"{info.get('dataset')} {info.get('model')} {info.get('phase')}: bộ ảnh test đã đổi so với lúc "
                         "dự đoán — chạy lại notebook tạo kết quả này")
    dets = load_json(preds_path)
    det_check = check_dets(gt, dets)
    new = json.loads(json.dumps(full_report(gt, dets, dataset)))  # khoá số -> chuỗi, như kết quả đọc từ file
    new["info"] = {**info, "gt_md5": cur, "det_check": det_check, "rescored_from_gt_md5": info.get("gt_md5")}
    return new, f"tính lại trên nhãn test hiện tại (md5 {str(info.get('gt_md5'))[:8]} -> {cur[:8]}), AP {rep['overall']['AP']} -> {new['overall']['AP']}"


def full_report(gt: dict, dets: list[dict], dataset: str) -> dict:
    """Mọi metric cần cho Bảng 1/Bảng 2: tổng, theo mức che khuất, tư thế (FP), độ cao và độ cao x che khuất (NOMAD)."""
    rep = {"overall": coco_metrics(gt, dets), "by_vis": {}, "by_vis_alt": {}, "by_vis_raw": {}, "by_pose": {},
           "by_distance": {}, "by_distance_vis": {}, "by_distance_vis_raw": {}, "by_location": {},
           "by_activity": {}, "by_size": {}, "overall_raw_labels": None}  # cùng bộ khoá ở mọi dataset

    def cell(*args, **kw):  # ô bảng phụ không có box GT: AP = None ("không có dữ liệu"), không phải -100 hay 0
        return coco_metrics(gt, dets, *args, skip_empty=True, **kw)

    for L in VIS_LEVELS:
        rep["by_vis"][L] = cell(ignore=lambda a, L=L: a.get("vis") != L)
    if any(a.get("vis_alt") != a.get("vis") for a in gt["annotations"]):  # NOMAD: cách ánh xạ che khuất thứ hai
        for L in VIS_LEVELS:
            rep["by_vis_alt"][L] = cell(ignore=lambda a, L=L: a.get("vis_alt") != L)
    if gt.get("raw_annotations") is not None:  # cùng ảnh, nhãn gốc chưa sửa: so được với bài báo, thấy tác động của việc sửa
        rep["overall_raw_labels"] = coco_metrics({**gt, "annotations": gt["raw_annotations"]}, dets)
    if dataset == "fp":
        poses = sorted({a.get("pose") for a in gt["annotations"] if a.get("pose")})
        for p in poses:
            rep["by_pose"][p] = cell(ignore=lambda a, p=p: a.get("pose") != p)
    if dataset == "nomad":
        by_d = defaultdict(list)
        for im in gt["images"]:
            by_d[im["distance_m"]].append(im["id"])
        # 10 mức gốc của NOMAD (như Hình 8 bài NOMAD: 5 độ cao x 10 mức): không phụ thuộc cách gộp 4 mức
        raw_levels = sorted(NOMAD_VIS_MAIN)
        for L in raw_levels:
            rep["by_vis_raw"][L] = cell(ignore=lambda a, L=L: a.get("vis_raw") != L)
        for d in sorted(by_d):
            rep["by_distance"][d] = coco_metrics(gt, dets, img_ids=by_d[d])
            rep["by_distance_vis"][d] = {L: cell(img_ids=by_d[d], ignore=lambda a, L=L: a.get("vis") != L) for L in VIS_LEVELS}
            rep["by_distance_vis_raw"][d] = {L: cell(img_ids=by_d[d], ignore=lambda a, L=L: a.get("vis_raw") != L)
                                             for L in raw_levels}
        main = [i for d in NOMAD_MAIN_DISTANCES for i in by_d.get(d, [])]
        rep["by_distance"]["10-50"] = coco_metrics(gt, dets, img_ids=main)
        by_loc = defaultdict(list)  # địa điểm quay (metadata.json), nếu đọc được: tách riêng địa điểm rừng
        for im in gt["images"]:
            if im.get("location"):
                by_loc[str(im["location"])].append(im["id"])
        if len(by_loc) >= 2:
            rep["by_location"] = {L: cell(img_ids=ids) for L, ids in sorted(by_loc.items())}
        by_act = defaultdict(list)  # hoạt động của actor (activityLabels*.json): như AP theo tư thế của ForestPersons
        for im in gt["images"]:
            if im.get("activity"):
                by_act[im["activity"]].append(im["id"])
        order = {a: k for k, a in enumerate(NOMAD_ACTIVITIES)}
        rep["by_activity"] = {a: cell(img_ids=ids) for a, ids in sorted(by_act.items(), key=lambda t: order.get(t[0], 99))}
        # theo cỡ người trên ảnh đã stage: thấy phần AP mất ở 50–90 m là do người quá nhỏ hay do che khuất
        # hệ số từ toạ độ của gt (ảnh gốc ở test_eval, ảnh đã stage ở val) sang ảnh đã stage; cùng một hệ số cho mọi ảnh
        ks = {round(min(1.0, IMG_SIDE / max(im["width"], im["height"])), 6) for im in gt["images"]}
        if len(ks) == 1:
            k = ks.pop()
            rep["by_size"] = {lbl: cell(area_rng=((lo / k) ** 2, (hi / k) ** 2)) for lbl, lo, hi in SIZE_BINS}
    return rep


def sanity_check_evaluator(gt: dict) -> dict:
    """Bước 3: đưa chính nhãn thật vào làm dự đoán (score = 1) — AP phải ≈ 100."""
    dets = [{"image_id": a["image_id"], "category_id": PERSON_ID, "bbox": a["bbox"], "score": 1.0}
            for a in gt["annotations"] if not a.get("iscrowd")]
    m = coco_metrics(gt, dets)
    print("Kiểm tra script đánh giá bằng nhãn thật:", m)
    assert m["AP"] > 99.0, "Script đánh giá sai: AP với nhãn thật phải ≈ 100"
    return m


def bootstrap_ci(gt: dict, dets: list[dict], n: int = 1000, seed: int = 0, ignore=None, alpha: float = 0.05) -> dict:
    """Khoảng tin cậy 95% cho AP và AP50, lấy mẫu lại theo nhóm `seq` (video ForestPersons / actor NOMAD).

    Chỉ chạy evaluate() một lần, mỗi lần lấy mẫu chỉ ghép lại kết quả từng ảnh rồi accumulate (nhanh).
    """
    E = _evaluator(gt, dets, ignore=ignore)
    if E is None:
        return {}
    E.params.areaRng, E.params.areaRngLbl = [[0, 1e10]], ["all"]
    with _quiet():
        E.evaluate()
    evals = list(E.evalImgs)  # thứ tự theo E.params.imgIds (1 lớp, 1 vùng diện tích)
    pos = {iid: k for k, iid in enumerate(E.params.imgIds)}
    groups = defaultdict(list)
    for im in gt["images"]:
        groups[im.get("seq", im["id"])].append(pos[im["id"]])
    keys = list(groups)
    rng = np.random.default_rng(seed)
    aps, ap50s = [], []
    P = E.params
    for _ in range(n):
        idx = [i for g in rng.choice(len(keys), len(keys), replace=True) for i in groups[keys[g]]]
        E.evalImgs = [evals[i] for i in idx]
        E.params = copy.copy(P)
        E.params.imgIds = list(range(len(idx)))
        E._paramsEval = copy.copy(E.params)
        with _quiet():
            E.accumulate()
        pr = E.eval["precision"][:, :, 0, 0, -1]
        aps.append(100 * pr[pr > -1].mean() if (pr > -1).any() else 0.0)
        p50 = pr[0]
        ap50s.append(100 * p50[p50 > -1].mean() if (p50 > -1).any() else 0.0)
    E.params = P
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"AP_ci": [round(float(x), 2) for x in np.percentile(aps, q)],
            "AP50_ci": [round(float(x), 2) for x in np.percentile(ap50s, q)], "n_boot": n, "n_groups": len(keys)}


def flat_metrics(rep: dict) -> dict:
    """Làm phẳng báo cáo thành dict key/value để ghi vào wandb summary."""
    out = {f"test/{k}": v for k, v in rep["overall"].items()}
    for k, v in (rep.get("overall_raw_labels") or {}).items():
        out[f"test/raw_labels/{k}"] = v
    for L, m in rep["by_vis"].items():
        out[f"test/vis{L}/AP50"], out[f"test/vis{L}/AP"], out[f"test/vis{L}/R50"] = m["AP50"], m["AP"], m.get("R50")
    for L, m in (rep.get("by_vis_alt") or {}).items():
        out[f"test/vis_alt{L}/AP50"], out[f"test/vis_alt{L}/AP"] = m["AP50"], m["AP"]
    for L, m in (rep.get("by_vis_raw") or {}).items():
        out[f"test/visraw{L}/AP50"], out[f"test/visraw{L}/AP"] = m["AP50"], m["AP"]
    for d, per in (rep.get("by_distance_vis_raw") or {}).items():
        for L, m in per.items():
            out[f"test/{d}m/visraw{L}/AP50"], out[f"test/{d}m/visraw{L}/AP"] = m["AP50"], m["AP"]
    for p, m in rep["by_pose"].items():
        out[f"test/pose_{p}/AP50"] = m["AP50"]
    for d, m in rep["by_distance"].items():
        out[f"test/{d}m/AP50"], out[f"test/{d}m/AP"], out[f"test/{d}m/R50"] = m["AP50"], m["AP"], m.get("R50")
    for d, per in rep["by_distance_vis"].items():
        for L, m in per.items():
            out[f"test/{d}m/vis{L}/AP50"] = m["AP50"]
    for loc, m in rep.get("by_location", {}).items():
        out[f"test/location_{safe_name(loc)}/AP50"] = m["AP50"]
    for act, m in (rep.get("by_activity") or {}).items():
        out[f"test/activity_{safe_name(act)}/AP50"], out[f"test/activity_{safe_name(act)}/AP"] = m["AP50"], m["AP"]
    for b, m in (rep.get("by_size") or {}).items():
        out[f"test/size{b}/AP50"], out[f"test/size{b}/AP"], out[f"test/size{b}/R50"] = m["AP50"], m["AP"], m.get("R50")
    return {k: v for k, v in out.items() if v is not None}  # ô không có GT: không ghi


def print_report(rep: dict, title: str = "") -> None:
    o = rep["overall"]
    print(f"== {title}: AP={o['AP']}  AP50={o['AP50']}  AP75={o['AP75']}  AR100={o['AR100']}  R50={o.get('R50')}  "
          f"(GT={o['n_gt']})")
    print("   AP50 theo mức che khuất:", {L: m["AP50"] for L, m in rep["by_vis"].items()})
    if rep.get("by_vis_alt"):
        print("   AP50 theo che khuất, cách gộp thứ hai (vis_alt):", {L: m["AP50"] for L, m in rep["by_vis_alt"].items()})
    if rep.get("by_vis_raw"):
        print("   AP50 (số box) theo 10 mức gốc NOMAD:", {L: (m["AP50"], m["n_gt"]) for L, m in rep["by_vis_raw"].items()})
    if rep.get("overall_raw_labels"):
        r = rep["overall_raw_labels"]
        print(f"   Trên nhãn gốc chưa sửa (cùng ảnh): AP={r['AP']}  AP50={r['AP50']}  (GT={r['n_gt']})")
    if rep["by_pose"]:
        print("   AP50 theo tư thế:", {p: m["AP50"] for p, m in rep["by_pose"].items()})
    if rep["by_distance"]:
        print("   AP50 theo độ cao:", {d: m["AP50"] for d, m in rep["by_distance"].items()})
    if rep.get("by_location"):
        print("   AP50 theo địa điểm:", {k: (m["AP50"], m["n_gt"]) for k, m in rep["by_location"].items()})
    if rep.get("by_activity"):
        print("   AP50 (số box) theo hoạt động:", {k: (m["AP50"], m["n_gt"]) for k, m in rep["by_activity"].items()})
    if rep.get("by_size"):
        print("   AP50 (số box) theo cỡ người, px ảnh đã stage:", {k: (m["AP50"], m["n_gt"]) for k, m in rep["by_size"].items()})


# ============================================================================ 6. wandb
# Cách nhóm run trong project WANDB_PROJECT:
#   group     = dataset: "fp", "nomad" hoặc "joint". Run train theo bộ đã train; run đánh giá theo bộ test, trừ model train
#               trên bộ gộp (phase "joint") nằm ở group "joint" cùng run train của nó.
#   job_type  = train, baseline-eval, result-eval, joint-eval, fp2nomad-eval (nhóm con trong mỗi group).
#   config    = group, test_dataset, train_dataset ("coco" cho baseline), model, phase, img_side: mọi run đều có,
#               để Group by / lọc trên giao diện wandb theo cột bất kỳ.
#   tags      = group, model, phase (thêm test-<bộ> cho run đánh giá).

def run_group(dataset: str, phase: str = "train") -> str:
    """Group wandb của một run: model train trên bộ gộp vào "joint", còn lại theo dataset (bộ train hoặc bộ test)."""
    return "joint" if phase == "joint" else dataset


def _train_source(dataset: str, phase: str) -> str:
    """Bộ dữ liệu model đã học, theo phase của kết quả trên tập test `dataset`."""
    return {"baseline": "coco", "fp2nomad": "fp", "joint": "joint"}.get(phase, dataset)


def run_info(dataset: str, model: str, phase: str) -> dict:
    """Các trường config chung của mọi run (train và đánh giá); `dataset` là bộ train với run train, bộ test với run đánh giá."""
    train = phase == "train"
    return {"group": run_group(dataset, phase), "test_dataset": None if train else dataset,
            "train_dataset": dataset if train else _train_source(dataset, phase), "model": model, "phase": phase,
            "img_side": IMG_SIDE}


def eval_run(dataset: str, model: str, phase: str, tag: str = "", config: dict | None = None):
    """Run wandb cho một kết quả đánh giá trên tập test `dataset`, tên {dataset}-{model}-{phase}{tag}."""
    info = run_info(dataset, model, phase)
    cfg = {**info, **(config or {})}
    if cfg.get("dataset", dataset) != dataset:   # config của notebook có thể mang bộ train (bộ gộp): giữ riêng, không đè tập test
        cfg["train_dataset"] = cfg["dataset"]
    cfg["dataset"] = dataset
    return wandb_init(f"{dataset}-{model}-{phase}{tag}", job_type=f"{phase}-eval", group=info["group"],
                      config=cfg,
                      tags=list(dict.fromkeys([info["group"], model, phase, f"test-{dataset}"] + ([tag.strip("_")] if tag else []))))


def wandb_add_run_info() -> None:
    """Ghi run_info (set_wandb_env để sẵn trong FA26_RUN_INFO) vào config của run wandb do thư viện khác tạo (Ultralytics,
    Lightning). Gọi từ callback lúc bắt đầu train; không có run hoặc lỗi thì bỏ qua."""
    try:
        import wandb

        info = os.environ.get("FA26_RUN_INFO")
        if info and wandb.run is not None:
            wandb.run.config.update(json.loads(info), allow_val_change=True)
    except Exception as e:
        print(f"wandb: không ghi được thông tin run vào config ({type(e).__name__}: {str(e)[:120]})")


def wandb_init(name: str, *, job_type: str, group: str, config: dict | None = None, tags=(), resume_id: str | None = None):
    import wandb

    if not resume_id:  # tránh nối nhầm vào run train (biến môi trường dùng cho RF-DETR resume)
        os.environ.pop("WANDB_RUN_ID", None)
        os.environ.pop("WANDB_RESUME", None)

    return wandb.init(project=WANDB_PROJECT, entity=os.environ.get("WANDB_ENTITY") or None, name=name,
                      job_type=job_type, group=group, config=config or {}, tags=list(tags),
                      id=resume_id, resume="allow" if resume_id else None, dir=str(WORK_DIR))


def _data_keys(dataset: str, phase: str) -> list[str]:
    """Bộ dữ liệu một kết quả đã dùng: bộ test của nó, cộng bộ gộp khi model train trên bộ gộp."""
    return [dataset] + (["joint"] if phase == "joint" else [])


def artifact_safe(name: str) -> str:
    """Tên artifact wandb chỉ gồm chữ, số, '-', '_', '.'."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(name)).strip("-") or "unnamed"


def use_artifacts(run, names) -> list[str]:
    """Lineage trên wandb: ghi run này đã dùng các artifact (bản mới nhất) có tên trong names. Artifact chưa có (vd. lúc tạo
    dữ liệu chưa bật wandb) hoặc chạy offline thì bỏ qua, không báo lỗi. Trả về các tên đã nối được."""
    if run is None or os.environ.get("WANDB_MODE") in ("offline", "disabled"):
        return []
    ok = []
    for n in dict.fromkeys(artifact_safe(x) for x in names if x):
        try:
            run.use_artifact(f"{n}:latest")
            ok.append(n)
        except Exception:
            pass
    return ok


def wandb_wanted() -> bool:
    """Notebook tạo dữ liệu có ghi lên wandb không: có secret WANDB_API_KEY, hoặc WANDB_MODE đặt sẵn (chạy thử offline)."""
    if os.environ.get("WANDB_MODE") == "disabled":
        return False
    return bool(os.environ.get("WANDB_MODE") or get_secret("WANDB_API_KEY", required=False))


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


class DataRun:
    """Một run wandb cho notebook tạo hoặc kiểm tra dữ liệu (00, 01, 01b, 01c). Không bao giờ làm hỏng việc chính: wandb
    lỗi (key sai, mất mạng, hết hạn) thì in một dòng rồi tắt, dữ liệu vẫn tạo như khi không có wandb.
      log(row)  một điểm trên biểu đồ (fp_stage/nomad_stage gọi sau mỗi video/actor qua progress=run.log);
      fail(e)   lỗi làm notebook dừng: ghi dòng lỗi, run hiện "failed" trên wandb;
      finish()  ghi tóm tắt, bảng, ảnh và artifact bằng chứng, chờ đồng bộ tối đa wait_min phút rồi đi tiếp (mạng treo
                không giữ notebook tới hết 12 giờ: output của lần chạy vẫn được lưu).
    Kaggle dừng cứng phiên (quá 12 giờ) thì run hiện "crashed", biểu đồ giữ tới điểm cuối cùng đã ghi.
    File log của wandb để ở SCRATCH, không lọt vào output (dataset)."""

    def __init__(self, name: str, *, job_type: str, group: str, config: dict | None = None, tags=()):
        self.run, self.url, self.name = None, None, name
        if not wandb_wanted():
            print("wandb: chưa có secret WANDB_API_KEY -> không ghi lên wandb (dữ liệu vẫn tạo bình thường).")
            return
        try:
            import wandb

            wandb_login()
            os.environ.pop("WANDB_RUN_ID", None)
            os.environ.pop("WANDB_RESUME", None)
            d = SCRATCH / "wandb_data"
            d.mkdir(parents=True, exist_ok=True)
            self.run = wandb.init(project=WANDB_PROJECT, entity=os.environ.get("WANDB_ENTITY") or None, name=name,
                                  job_type=job_type, group=group, config=_jsonable(config or {}), tags=list(tags),
                                  dir=str(d), settings=wandb.Settings(init_timeout=180))
            self.run.define_metric("stage/hours")
            self.run.define_metric("stage/*", step_metric="stage/hours")  # biểu đồ tiến độ theo giờ đã chạy
            self.url = getattr(self.run, "url", None)
            print(f"wandb: run {name} ({job_type}) -> {self.url or 'offline'}")
        except Exception as e:
            self._off(e)

    def __bool__(self) -> bool:
        return self.run is not None

    def log(self, row: dict) -> None:
        if self.run is None:
            return
        try:
            self.run.log({f"stage/{k}": v for k, v in row.items()})
        except Exception as e:
            self._off(e)

    def fail(self, e: BaseException) -> None:
        if self.run is None:
            return
        try:
            self.run.summary.update({"status": "lỗi", "error": f"{type(e).__name__}: {str(e)[:500]}"})
        except Exception:
            pass
        self._finish(1, 3.0)

    def finish(self, *, summary: dict | None = None, tables: dict | None = None, images: dict | None = None,
               files: list | None = None, artifact: str | None = None, artifact_type: str = "dataset-meta",
               metadata: dict | None = None, uses=(), ok: bool = True, wait_min: float = 10.0, **_) -> None:
        """tables: {tên: (cột, dòng)}; images: {tên: đường dẫn}; files: [(đường dẫn, tên trong artifact)]."""
        if self.run is None:
            return
        try:
            import wandb

            got = use_artifacts(self.run, uses)
            if got:
                print(f"wandb: nối lineage với {len(got)} artifact: {got}")
            self.run.summary.update(_jsonable(summary or {}))
            log = {}
            for k, (cols, rows) in (tables or {}).items():
                if rows:
                    log[f"tables/{k}"] = wandb.Table(columns=list(cols), data=_jsonable([list(r) for r in rows[:5000]]))
            for k, p in (images or {}).items():
                if p and Path(p).is_file():
                    log[f"images/{k}"] = wandb.Image(str(p))
            if log:
                self.run.log(log)
            files = [(Path(f), n) for f, n in (files or []) if Path(f).is_file()]
            if artifact and files:
                art = wandb.Artifact(artifact_safe(artifact), type=artifact_type, metadata=_jsonable(metadata or {}))
                for f, n in files:
                    art.add_file(str(f), name=n)
                self.run.log_artifact(art)
                print(f"wandb: artifact {artifact_safe(artifact)} ({artifact_type}) gồm {len(files)} file")
        except Exception as e:
            self._off(e)
            return
        self._finish(0 if ok else 1, wait_min)

    def finish_stage(self, out_root, meta: dict) -> None:
        """Cuối notebook 00/01: gom bằng chứng (stage_evidence) rồi finish. Lỗi khi gom chỉ làm thiếu bằng chứng."""
        if self.run is None:
            return
        try:
            ev = stage_evidence(out_root, meta)
        except Exception as e:
            print(f"wandb: không gom được bằng chứng ({type(e).__name__}: {str(e)[:200]}); vẫn ghi phần đã có.")
            ev = {"summary": {"status": "không gom được bằng chứng"}}
        self.finish(**ev)

    def _finish(self, code: int, wait_min: float) -> None:
        import threading

        run, self.run, err = self.run, None, []

        def _t():
            try:
                run.finish(exit_code=code)
            except BaseException as e:  # lỗi trong thread không được in traceback và không được báo "đã ghi xong"
                err.append(e)

        th = threading.Thread(target=_t, daemon=True)
        th.start()
        th.join(wait_min * 60)
        if th.is_alive():
            print(f"wandb: chưa đồng bộ xong sau {wait_min:g} phút (mạng chậm?) -> đi tiếp; dữ liệu không bị ảnh hưởng, "
                  f"run trên wandb có thể thiếu phần cuối.")
        elif err:
            print(f"Bỏ qua wandb ({type(err[0]).__name__}: {str(err[0])[:200]}) khi kết thúc run; dữ liệu không bị ảnh "
                  f"hưởng, run trên wandb có thể thiếu phần cuối.")
        else:
            print(f"wandb: đã ghi xong run {self.name}" + (f" -> {self.url}" if self.url else ""))

    def _off(self, e: Exception) -> None:
        print(f"Bỏ qua wandb ({type(e).__name__}: {str(e)[:200]}); dữ liệu không bị ảnh hưởng.")
        if self.run is not None:
            try:
                self._finish(1, 2.0)
            except Exception:
                self.run = None


def _file_md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_evidence(out_root, meta: dict) -> dict:
    """Bằng chứng của một lần stage cho DataRun.finish: tóm tắt (số ảnh, box, lý do dừng, việc tiếp theo, md5 file nhãn),
    bảng (sửa nhãn, ảnh theo video/actor, ảnh bị bỏ), ảnh minh hoạ, và artifact dataset-meta mang tên dataset gồm
    STAGED.json, nhật ký sửa nhãn, events.csv, tiến độ. Ảnh chỉ có preview_*.png và tối đa 12 ảnh label_review (ảnh dữ
    liệu thu nhỏ có vẽ box, cùng license với dữ liệu: project wandb không để Open/Public, đặt Team hoặc Restricted); không tải bộ ảnh hay file nhãn lớn (chỉ md5)."""
    out_root = Path(out_root)
    ds = meta.get("dataset")
    fp = ds == "fp"
    unit = "video" if fp else "actor"
    n_done = len(meta.get("folders_done") or []) if fp else len(meta.get("actors_done") or [])
    rem = meta.get("remaining")
    rem_s = (rem or "") if fp else ranges_str(rem or [])
    name = part_name(meta) if (meta.get("dataset_name") or n_done) else None  # bản code trước chưa ghi tên
    if not n_done:
        status = f"không {unit} nào xong: output này không dùng được (01a tự bỏ qua)"
    elif rem_s:
        status = f"dừng sớm, còn {unit} {rem_s}"
    else:
        status = "xong"
    if n_done and meta.get("labels_ok") is False:  # dữ liệu vẫn dùng được (các notebook sau tính lại nhãn) nhưng phải báo
        status += "; làm sạch nhãn bị lỗi lúc stage (xem label_clean_error)"
    nxt = (f'VIDEOS = "{rem_s}" (N_PARTS = {meta.get("n_parts")}, PART_INDEX = {meta.get("part_index")})' if fp
           else f'ACTORS = "{rem_s}"') if rem_s else ""
    ann = out_root / "annotations"
    summ = {"dataset_name": name or "", "status": status, "next_run": nxt, "stopped": meta.get("stopped") or "",
            "stop_kind": meta.get("stop_kind") or "", f"{unit}s_done": n_done, "output_gb": round(_dir_bytes(out_root) / 2**30, 3),
            "skipped_images": len(meta.get("skipped_images") or []), "labels_ok": meta.get("labels_ok"),
            "label_clean_error": meta.get("label_clean_error") or "", "code_md5": meta.get("code_md5"),
            "label_schema": meta.get("label_schema"), "max_side": meta.get("max_side")}
    per_seq = Counter()
    seq_split = {}
    for s in ("train", "val", "test"):
        p = ann / f"{s}.json" if (ann / f"{s}.json").is_file() else ann / f"raw_{s}.json"
        if not p.is_file():
            continue
        d = load_json(p)
        summ[f"n_images/{s}"], summ[f"n_boxes/{s}"] = len(d["images"]), len(d["annotations"])
        for im in d["images"]:
            per_seq[im.get("seq")] += 1
            seq_split[im.get("seq")] = s
    md5s = {p.name: _file_md5(p) for p in sorted(ann.glob("*.json"))} if ann.is_dir() else {}
    fixes = label_summary_table(meta.get("label_fix_counts") or {})
    tables = {"label_fix": (["quy tắc", "train", "val", "test", "ý nghĩa"], fixes),
              f"images_per_{unit}": ([unit, "split", "số ảnh"], [[k, seq_split[k], v] for k, v in sorted(per_seq.items(), key=lambda t: str(t[0]))]),
              "skipped_images": ([unit, "file", "lý do"], [[x["actor"] if "actor" in x else (str(x.get("file")).split("/")[-2:-1] or [""])[0],
                                                           x.get("file"), x.get("reason")] for x in meta.get("skipped_images") or []])}
    imgs = {p.stem: p for p in sorted(out_root.glob("preview_*.png"))}
    review = sorted((out_root / "label_review").glob("*.jpg"))[:12]
    imgs.update({f"label_review/{p.stem}": p for p in review})
    files = [(out_root / "STAGED.json", "STAGED.json"), (out_root / "label_fix_log.json", "label_fix_log.json"),
             (out_root / "stage_progress.json", "stage_progress.json"),
             (out_root / "label_review" / "events.csv", "label_review/events.csv"),
             (ann / "sahi_subset.json", "annotations/sahi_subset.json"),
             (out_root / "splits" / "nomad_actor_split.json", "splits/nomad_actor_split.json"),
             (out_root / "raw_meta" / "drive_listing.json", "raw_meta/drive_listing.json")]
    files += [(p, p.relative_to(out_root).as_posix()) for p in [*imgs.values()]]
    part = f"p{meta.get('part_index')}" if fp else ""
    art = name or (f"fa26-forestpersons-{part}-none" if fp else "fa26-nomad-none")
    md = {"status": status, "next_run": nxt, "annotations_md5": md5s, "code_md5": meta.get("code_md5"),
          "created": meta.get("created"), "stopped": meta.get("stopped"), f"{unit}s_done": n_done}
    return {"summary": {**summ, **{f"md5/{k}": v[:8] for k, v in md5s.items()}}, "tables": tables, "images": imgs,
            "files": files, "artifact": art, "artifact_type": "dataset-meta", "metadata": md, "ok": bool(n_done)}


def check_evidence(rep: dict, audit: dict, errors: dict, out_dir=None) -> dict:
    """Bằng chứng của notebook 01b cho DataRun.finish: trạng thái từng bộ, số ảnh, md5 nhãn test, bảng sửa nhãn, bảng đối
    chiếu báo cáo rà soát FP; artifact data-check gồm check_report.json và fp_audit_reconcile.csv; lineage tới các dataset."""
    out_dir = Path(out_dir or WORK_DIR)
    summ, tables, names = {"status": "TẤT CẢ ĐẠT" if not errors else "CHƯA ĐẠT"}, {}, []
    for ds, r in rep.items():
        summ[f"{ds}/status"] = r.get("status", "chưa kiểm tra")
        summ[f"{ds}/n_datasets"] = len(set(r.get("datasets") or []))
        summ[f"{ds}/n_parts"] = len(r.get("roots") or [])
        for sp, v in (r.get("n_images") or {}).items():
            summ[f"{ds}/n_images/{sp}"] = v
        if r.get("test_md5"):
            summ[f"{ds}/test_md5"] = r["test_md5"][:8]
        q = r.get("quality") or {}
        for k in ("loss_rate", "size_mismatch_rate", "ignore_images", "seq_in_many_splits"):
            if k in q:
                summ[f"{ds}/{k}"] = q[k]
        names += list(dict.fromkeys(r.get("datasets") or []))
        tables[f"{ds}_label_fix"] = (["quy tắc", "train", "val", "test", "ý nghĩa"], label_summary_table(r.get("label_fix") or {}))
        tables[f"{ds}_datasets"] = (["dataset Kaggle", "phần (tên lúc stage)", "thư mục Input", "phạm vi"],
                                    [[a, b, c, d] for a, b, c, d in zip(r.get("datasets") or [], r.get("parts") or r.get("datasets") or [],
                                                                        r.get("roots") or [], r.get("lines") or [])])
    if audit:
        summ["fp_audit/need_review"] = audit.get("need_review")
        summ["fp_audit/sha256"] = audit.get("sha256")
        summ["fp_audit/items"] = len(audit.get("rows") or [])
        tables["fp_audit_counts"] = (["mã lỗi", "kết quả", "số mục"],
                                     [[c, k, v] for c, d in sorted((audit.get("counts") or {}).items()) for k, v in sorted(d.items())])
        tables["fp_audit_items"] = (["mã lỗi", "split", "file", "ids", "kết quả", "lý do"],
                                    [[x.get("code"), x.get("split"), x.get("file"), " ".join(map(str, x.get("ids") or [])),
                                      x.get("result"), x.get("why")] for x in audit.get("rows") or []])
    report = save_json({"status": summ["status"], "errors": errors, "datasets": rep,
                        "fp_audit": {k: v for k, v in (audit or {}).items() if k != "rows"}, "code_md5": code_md5(),
                        "time": time.strftime("%Y-%m-%d %H:%M")}, out_dir / "check_report.json")
    files = [(report, "check_report.json"), (out_dir / "fp_audit_reconcile.csv", "fp_audit_reconcile.csv")]
    return {"summary": summ, "tables": tables, "files": files, "artifact": "data-check", "artifact_type": "data-check",
            "metadata": {"status": summ["status"], "errors": errors, "code_md5": code_md5()}, "uses": names, "ok": not errors}


def joint_evidence(out_root, meta: dict) -> dict:
    """Bằng chứng của notebook 01c cho DataRun.finish: số ảnh mỗi nguồn, kết quả kiểm tra quy ước box, md5 nhãn; artifact
    fa26-joint (dataset-meta) gồm JOINT.json; lineage tới các dataset FP và NOMAD đã dùng."""
    out_root = Path(out_root)
    gate = meta.get("box_gate") or {}
    summ = {"status": "xong" if gate.get("status") == "visible" else f"xong, quy ước box '{gate.get('status')}': báo nhóm trước khi train",
            "box_gate": gate.get("status"), "fp_ratio": gate.get("fp_ratio"), "code_md5": meta.get("code_md5")}
    for sp, c in (meta.get("n_images") or {}).items():
        for src, v in c.items():
            summ[f"n_images/{sp}/{src}"] = v
    for sp, v in (meta.get("label_md5") or {}).items():
        summ[f"label_md5/{sp}"] = v[:8]
    for src, d in (meta.get("sources") or {}).items():
        summ[f"{src}/test_md5"] = ((d.get("label_md5") or {}).get("test_eval") or "")[:8]
    rows = [[src, str(k), g.get("n_low"), g.get("n_full"), g.get("area_ratio_low_vs_full")]
            for src, d in (meta.get("sources") or {}).items() for k, g in (d.get("box_convention") or {}).items()]
    tables = {"box_convention": (["nguồn", "độ cao", "box che nhiều", "box không che", "tỉ lệ diện tích"], rows),
              "n_images": (["split", "nguồn", "số ảnh"], [[sp, src, v] for sp, c in (meta.get("n_images") or {}).items()
                                                          for src, v in c.items()])}
    names = [n for src in JOINT_SOURCES for n in DATA_USED.get(src, [])]
    return {"summary": summ, "tables": tables, "files": [(out_root / "JOINT.json", "JOINT.json")], "artifact": JOINT_NAME,
            "artifact_type": "dataset-meta", "metadata": {k: meta.get(k) for k in ("label_md5", "geom_md5", "box_gate",
                                                                                   "n_images", "code_md5", "created")},
            "uses": names, "ok": True}


def _nan(v) -> float:
    """None (ô không có GT) -> NaN để vẽ (matplotlib bỏ qua NaN)."""
    return float("nan") if v is None else float(v)


def _report_figures(rep: dict, title: str, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    fig, ax = plt.subplots(figsize=(6, 3.6))
    xs = [VIS_LABELS.get(int(L), str(L)) for L in rep["by_vis"]]
    ys = [_nan(m["AP50"]) for m in rep["by_vis"].values()]
    ax.bar(xs, ys, color="#4C72B0")
    for x, y in zip(xs, ys):
        ax.text(x, 1 if math.isnan(y) else y + 1, "không có GT" if math.isnan(y) else f"{y:.1f}", ha="center", fontsize=9)
    ax.set_xlabel("Mức che khuất (thang chung 4 mức)")
    ax.set_ylabel("AP50 (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"{title} — AP50 theo mức che khuất")
    fig.tight_layout()
    p = out_dir / "ap50_by_vis.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    figs.append(p)
    if rep["by_distance"]:
        ds = [d for d in rep["by_distance"] if d != "10-50"]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(ds, [rep["by_distance"][d]["AP50"] for d in ds], "o-", label="tất cả")
        for L in VIS_LEVELS:
            ax.plot(ds, [_nan(rep["by_distance_vis"][d][L]["AP50"]) for d in ds], ".--", alpha=0.7, label=f"vis {L}")
        ax.axvspan(60, 95, color="grey", alpha=0.12)
        ax.set_xlabel("Độ cao (m)")
        ax.set_ylabel("AP50 (%)")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=7)
        ax.set_title(f"{title} — AP50 theo độ cao (nền xám: kiểm tra chịu tải)")
        fig.tight_layout()
        p = out_dir / "ap50_by_distance.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        figs.append(p)
    if rep.get("by_distance_vis_raw"):  # NOMAD: AP50:95 theo 10 mức gốc, mỗi độ cao một đường (cùng dạng Hình 8 bài NOMAD)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for d, per in rep["by_distance_vis_raw"].items():
            ax.plot([int(L) for L in per], [_nan(m["AP"]) for m in per.values()], "o-", ms=3, label=f"{d} m")
        if rep.get("by_vis_raw"):
            ax.plot([int(L) for L in rep["by_vis_raw"]], [_nan(m["AP"]) for m in rep["by_vis_raw"].values()], "k--",
                    label="tất cả")
        ax.set_xticks(range(10, 101, 10))
        ax.set_xlabel("Mức nhìn thấy gốc NOMAD (10 = che nhiều nhất)")
        ax.set_ylabel("AP50:95 (%)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=7)
        ax.set_title(f"{title} — AP theo 10 mức gốc NOMAD")
        fig.tight_layout()
        p = out_dir / "ap_by_vis_raw.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        figs.append(p)
    return figs


def evaluate_and_log(*, dataset: str, model: str, phase: str, gt: dict, dets: list[dict], timer: Timer | None = None,
                     latency_bs1_ms: float | None = None, config: dict | None = None, run=None,
                     bootstrap_n: int = 0, tag: str = "", op_thr: float | None = None, calib: dict | None = None) -> dict:
    """Đánh giá, lưu file (dự đoán JSON, metric JSON, biểu đồ) vào /kaggle/working/results và ghi lên wandb.
    v3: luôn thêm rep["recall"] (recall theo FPPI, LAMR ở IoU 0,5 và 0,3); op_thr (ngưỡng chọn trên val bằng
    calibrate_threshold, kết quả đưa vào calib) -> thêm recall/precision/FPPI tại ngưỡng đó và recall theo nhóm.

    Tên chuẩn: {dataset}_{model}_{phase}{tag} — ví dụ fp_yolo26s_baseline, nomad_rfdetr_s_result.
    """
    import wandb

    key = f"{dataset}_{model}_{phase}{tag}"
    out = WORK_DIR / "results" / key
    out.mkdir(parents=True, exist_ok=True)
    dets = list(dets)
    det_check = check_dets(gt, dets)
    rep = full_report(gt, dets, dataset)
    if bootstrap_n:
        rep["bootstrap"] = bootstrap_ci(gt, dets, n=bootstrap_n)
    rep["recall"] = recall_report(gt, dets, thr=op_thr)
    if op_thr is not None:
        rep["recall_cells"] = recall_cells(gt, dets, dataset, op_thr)
    rep["info"] = {"dataset": dataset, "model": model, "phase": phase, "tag": tag, "n_images": len(gt["images"]),
                   "n_dets": len(dets), "gt_md5": gt_md5(gt), "img_md5": img_md5(gt), "label_schema": LABEL_SCHEMA,
                   "train_label_md5": os.environ.get("FA26_LABEL_MD5"),
                   "train_label_note": os.environ.get("FA26_LABEL_MD5_NOTE"), "det_check": det_check,
                   "ms_per_img_batched": timer.ms_per_img if timer else None,
                   "latency_bs1_ms": latency_bs1_ms, "config": config or {}, "time": time.strftime("%Y-%m-%d %H:%M"),
                   "data_sources": {k: DATA_USED[k] for k in _data_keys(dataset, phase) if k in DATA_USED},
                   "operating_point": calib}
    print_report(rep, key)
    print_recall(rep)
    print(f"   Nhãn test md5 {rep['info']['gt_md5'][:8]}; dự đoán điểm ≥ {det_check['conf']}: gần trùng box khác "
          f"{det_check['near_dup_conf']}/{det_check['n_conf']} = {100 * det_check['near_dup_rate']:.1f}%, nằm gọn trong box khác "
          f"{det_check['inside_conf']} = {100 * det_check['inside_rate']:.1f}%")
    save_json(dets, out / f"{key}_preds.json")
    save_json(rep, out / f"{key}_metrics.json")
    figs = _report_figures(rep, key, out)

    own = run is None
    if own:
        run = eval_run(dataset, model, phase, tag, config)
    use_artifacts(run, [n for k in _data_keys(dataset, phase) for n in DATA_USED.get(k, [])])
    flat = flat_metrics(rep)
    flat.update(flat_recall(rep))
    if timer:
        flat["test/ms_per_img_batched"] = round(timer.ms_per_img, 2)
    if latency_bs1_ms:
        flat["test/latency_bs1_ms"] = round(latency_bs1_ms, 2)
    if rep.get("bootstrap"):
        flat.update({f"test/{k}": v for k, v in rep["bootstrap"].items()})
    flat["test/near_dup_rate"], flat["test/inside_rate"] = det_check["near_dup_rate"], det_check["inside_rate"]
    flat["test/gt_md5"] = rep["info"]["gt_md5"]
    run.summary.update(flat)
    rows = [[str(L), m["AP50"], m["AP"], m["n_gt"]] for L, m in rep["by_vis"].items()]
    t = wandb.Table(columns=["vis", "AP50", "AP", "n_gt"], data=rows)
    log = {"tables/by_vis": t, "charts/ap50_by_vis": wandb.plot.bar(t, "vis", "AP50", title=f"{key} — AP50 theo che khuất")}
    if rep["by_pose"]:
        log["tables/by_pose"] = wandb.Table(columns=["pose", "AP50", "AP", "n_gt"],
                                            data=[[p, m["AP50"], m["AP"], m["n_gt"]] for p, m in rep["by_pose"].items()])
    if rep["by_distance"]:
        drows = [[str(d), m["AP50"], m["AP"], m["n_gt"]] for d, m in rep["by_distance"].items()]
        log["tables/by_distance"] = wandb.Table(columns=["distance_m", "AP50", "AP", "n_gt"], data=drows)
        log["tables/by_distance_vis"] = wandb.Table(
            columns=["distance_m", "vis", "AP50", "n_gt"],
            data=[[str(d), str(L), m["AP50"], m["n_gt"]] for d, per in rep["by_distance_vis"].items() for L, m in per.items()])
    if rep.get("by_vis_alt"):
        log["tables/by_vis_alt"] = wandb.Table(columns=["vis_alt", "AP50", "AP", "n_gt"],
                                               data=[[str(L), m["AP50"], m["AP"], m["n_gt"]] for L, m in rep["by_vis_alt"].items()])
    if rep.get("by_vis_raw"):
        log["tables/by_vis_raw"] = wandb.Table(columns=["vis_raw", "AP50", "AP", "n_gt"],
                                               data=[[str(L), m["AP50"], m["AP"], m["n_gt"]] for L, m in rep["by_vis_raw"].items()])
        log["tables/by_distance_vis_raw"] = wandb.Table(
            columns=["distance_m", "vis_raw", "AP50", "AP", "n_gt"],
            data=[[str(d), str(L), m["AP50"], m["AP"], m["n_gt"]] for d, per in rep["by_distance_vis_raw"].items()
                  for L, m in per.items()])
    if rep.get("by_location"):
        log["tables/by_location"] = wandb.Table(columns=["location", "AP50", "AP", "n_gt"],
                                                data=[[k, m["AP50"], m["AP"], m["n_gt"]] for k, m in rep["by_location"].items()])
    for p in figs:
        log[f"figures/{p.stem}"] = wandb.Image(str(p))
    run.log(log)
    art = wandb.Artifact(f"eval-{key}".replace("_", "-"), type="eval", metadata={"overall": rep["overall"], **rep["info"]})
    art.add_dir(str(out))
    run.log_artifact(art)
    if own:
        run.finish()
    return rep


# ---------------------------------------------------------------- checkpoint qua wandb (resume giữa các phiên)

def set_wandb_env(dataset: str, model: str, job_type: str = "train", run_id: str | None = None) -> None:
    """Group/job type/tags cho run do thư viện khác tạo (Ultralytics, Lightning); các tiến trình con DDP cũng đọc được.
    Group = dataset (xem mục 6); config chung (run_info) được callback ghi thêm lúc bắt đầu train (wandb_add_run_info)."""
    os.environ["WANDB_RUN_GROUP"] = run_group(dataset)
    os.environ["WANDB_JOB_TYPE"] = job_type
    os.environ["WANDB_TAGS"] = f"{run_group(dataset)},{model},{job_type}"
    os.environ["FA26_RUN_INFO"] = json.dumps(run_info(dataset, model, "train"))
    if run_id:
        os.environ["WANDB_RUN_ID"] = run_id
        os.environ["WANDB_RESUME"] = "allow"


def new_run_id() -> str:
    """Id run wandb mới (8 ký tự), dùng khi cần biết trước id để resume về sau."""
    import string

    return "".join(random.SystemRandom().choices(string.ascii_lowercase + string.digits, k=8))


def _api_path(name: str, alias: str = "latest") -> tuple:
    import wandb

    api = wandb.Api()
    return api, f"{os.environ.get('WANDB_ENTITY') or api.default_entity}/{WANDB_PROJECT}/{name}:{alias}"


def fetch_eval(dataset: str, model: str, phase: str, tag: str = "") -> tuple[dict, Path] | None:
    """Tải kết quả đánh giá (metric + file dự đoán) từ wandb. Trả về (metrics, đường dẫn preds.json) hoặc None."""
    key = f"{dataset}_{model}_{phase}{tag}"
    local = WORK_DIR / "results" / key
    if (local / f"{key}_metrics.json").exists():
        return load_json(local / f"{key}_metrics.json"), local / f"{key}_preds.json"
    if os.environ.get("WANDB_MODE") in ("offline", "disabled"):
        return None
    try:
        api, path = _api_path(f"eval-{key}".replace("_", "-"))
        art = api.artifact(path, type="eval")
    except Exception:
        return None
    d = Path(art.download(root=str(SCRATCH / "evals" / key)))
    return load_json(d / f"{key}_metrics.json"), d / f"{key}_preds.json"


def fetch_model(dataset: str, model: str, dst) -> Path | None:
    """Tải trọng số tốt nhất (artifact model-{dataset}-{model}:best)."""
    if os.environ.get("WANDB_MODE") in ("offline", "disabled"):
        return None
    try:
        api, path = _api_path(f"model-{dataset}-{model}".replace("_", "-"), "best")
        art = api.artifact(path, type="model")
    except Exception:
        print(f"Chưa có model {dataset}-{model} trên wandb.")
        return None
    return Path(_art_download(art, dst))


def run_live(cmd: list[str]) -> None:
    """Chạy lệnh (ví dụ torchrun) và in log ngay khi có."""
    print("$", " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"Lệnh lỗi (mã {p.returncode})")


def yolo_epoch_seconds(save_dir) -> float | None:
    """Thời gian trung bình một epoch (giây) từ results.csv của Ultralytics."""
    import csv

    f = Path(save_dir) / "results.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    t = [float(r[k]) for r in rows for k in r if k.strip() == "time"]
    return t[-1] / len(t) if t else None


def _art_add(art, path, name) -> None:
    """add_file không chép thêm vào cache wandb (~/.cache/wandb): mỗi checkpoint 0,4-0,8 GB, đẩy mỗi epoch sẽ đầy đĩa Kaggle.
    Bản tạm để tải lên (thư mục staging, policy 'mutable') vẫn được tạo và wandb tự xoá sau khi tải lên xong."""
    try:
        art.add_file(str(path), name=name, skip_cache=True)
    except TypeError:  # bản wandb cũ không có skip_cache
        art.add_file(str(path), name=name)


def _art_download(art, root) -> str:
    """download không qua cache wandb (tránh giữ hai bản checkpoint trên đĩa)."""
    try:
        return art.download(root=str(root), skip_cache=True)
    except TypeError:
        return art.download(root=str(root))


def ckpt_artifact_name(dataset: str, model: str) -> str:
    return f"ckpt-{dataset}-{model}".replace("_", "-")


def upload_failed_marker(name: str) -> Path:
    """File đánh dấu lần đẩy checkpoint CUỐI của phiên bị lỗi (do tiến trình train ghi, notebook đọc: finish_ckpt_upload)."""
    return WORK_DIR / f"UPLOAD_FAILED_{name}.json"


def _latest_ckpt_meta(name: str) -> dict | None:
    """Metadata bản 'latest' của checkpoint trên wandb; None nếu chưa có hoặc không đọc được (không chặn việc đẩy)."""
    try:
        api = _wandb_api()
        art = api.artifact(f"{os.environ.get('WANDB_ENTITY') or api.default_entity}/{WANDB_PROJECT}/{name}:latest",
                           type="checkpoint")
        return dict(art.metadata or {})
    except Exception:
        return None


def upload_ckpt(files: list[Path], name: str, metadata: dict, run=None, wait: bool = False, wait_budget_s: float = 2400) -> bool:
    """Đẩy checkpoint (last + best) lên wandb với alias 'latest', rồi xoá bớt bản cũ (prune_ckpt_versions, giữ 2).
    - Không bao giờ kéo 'latest' lùi: bản 'latest' trên wandb đã train NHIỀU epoch hơn (một phiên khác đang train cùng
      checkpoint) thì không đẩy.
    - wait=True (lần đẩy cuối của phiên, lúc hết giờ hoặc train xong): chờ wandb tải lên xong, lỗi thì thử lại (tổng tối đa
      wait_budget_s giây, Kaggle còn khoảng 1,5 giờ sau mốc dừng); vẫn lỗi thì ghi upload_failed_marker(name) để notebook thử
      đẩy lại và báo rõ (không im lặng coi như đã lưu).
    - Lần đẩy giữa chừng (wait=False) lỗi: in cảnh báo, train tiếp, lần sau đẩy lại. Trả về True nếu đã đẩy (hoặc xếp hàng)."""
    import wandb

    run = run or wandb.run
    files = [Path(f) for f in files if Path(f).exists()]
    if run is None or not files or os.environ.get("WANDB_MODE") == "disabled":  # disabled: add_file vẫn chép vào staging
        return False
    metadata = {**metadata, "label_md5": metadata.get("label_md5") or os.environ.get("FA26_LABEL_MD5"),
                "plan_id": metadata.get("plan_id") or os.environ.get("FA26_PLAN_ID"), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    marker = upload_failed_marker(name)

    def failed(msg: str) -> bool:
        print(f"  [ckpt] CẢNH BÁO: {msg}")
        if wait:
            save_json({"name": name, "files": [str(f) for f in files], "metadata": metadata, "run_id": run.id,
                       "project": WANDB_PROJECT, "error": msg[:500], "time": time.strftime("%Y-%m-%d %H:%M:%S")}, marker)
        return False

    cur = _latest_ckpt_meta(name)
    if cur and metadata.get("epoch") is not None and int(cur.get("epoch") or 0) > int(metadata["epoch"]):
        return failed(f"bản '{name}:latest' trên wandb đã train {cur.get('epoch')} epoch (run {cur.get('wandb_run_id')}), "
                      f"nhiều hơn bản của phiên này ({metadata['epoch']} epoch): KHÔNG đẩy để không kéo 'latest' lùi. Có một phiên "
                      "khác đang (hoặc đã) train cùng checkpoint này.")
    if wait and (os.environ.get("WANDB_MODE") == "offline" or getattr(getattr(run, "settings", None), "_offline", False)):
        wait = False   # offline: không có gì để chờ (Artifact.wait luôn lỗi), wandb sync sau
    t0, last = time.time(), ""
    for k in range(3 if wait else 1):
        try:
            art = wandb.Artifact(name, type="checkpoint", metadata=metadata)
            for f in files:
                _art_add(art, f, f.name)
            art = run.log_artifact(art, aliases=["latest"])
            if wait:
                art.wait(timeout=max(60, int(wait_budget_s - (time.time() - t0))))
            break
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"  [ckpt] đẩy checkpoint lỗi (lần {k + 1}): {last}")
            if not wait or k == 2 or time.time() - t0 + 60 * (k + 1) >= wait_budget_s:
                return failed(f"đẩy checkpoint {name} lỗi ({last}); " + ("lần đẩy sau sẽ thử lại" if not wait else
                              "đã thử lại nhiều lần"))
            time.sleep(60 * (k + 1))
    else:
        return failed(f"đẩy checkpoint {name} lỗi sau 3 lần ({last})")
    print(f"  [ckpt] đã {'đẩy xong' if wait else 'xếp hàng đẩy'} {[f.name for f in files]} lên wandb ({name}:latest), "
          f"epoch={metadata.get('epoch')}" + (f" sau {time.time() - t0:.0f} s" if wait else ""))
    if wait and marker.exists():
        marker.unlink()
    prune_ckpt_versions(name, keep=2)  # dung lượng wandb: không để các bản trong một phiên dài dồn lại
    return True


def finish_ckpt_upload(name: str) -> bool:
    """Gọi trong notebook sau ô train. Lần đẩy cuối trong tiến trình train lỗi (file upload_failed_marker) thì thử đẩy lại một
    lần từ notebook (cùng run wandb). True: không còn gì chưa lưu. False: checkpoint của phiên này CHƯA lên wandb; notebook
    không xoá bản cũ và báo lỗi ở cuối, để không ai tưởng đã lưu."""
    marker = upload_failed_marker(name)
    if not marker.exists() or os.environ.get("WANDB_MODE") in ("offline", "disabled"):
        return True
    import wandb

    info = load_json(marker)
    print(f"Lần đẩy checkpoint cuối trong lúc train bị lỗi ({info.get('error')}). Thử đẩy lại từ notebook...")
    ok = False
    try:
        if wandb.run is not None:
            wandb.run.finish()
        run = wandb.init(project=info.get("project") or WANDB_PROJECT, entity=os.environ.get("WANDB_ENTITY") or None,
                         id=info["run_id"], resume="allow", dir=str(WORK_DIR))
        ok = upload_ckpt([Path(f) for f in info["files"]], name, info["metadata"], run=run, wait=True)
        run.finish()
    except Exception as e:
        print(f"  [ckpt] đẩy lại lỗi: {type(e).__name__}: {str(e)[:200]}")
    if ok and marker.exists():
        marker.unlink()
    return ok and not marker.exists()


def upload_failed_message(name: str) -> str:
    info = load_json(upload_failed_marker(name)) if upload_failed_marker(name).exists() else {}
    return (f"Checkpoint cuối của phiên này CHƯA lên wandb ({info.get('error', '?')}). Bản cũ trên wandb được giữ nguyên (không "
            "xoá). Kiểm tra Internet của notebook và dung lượng wandb (gói Free chỉ 5 GB), rồi Save & Run All lần nữa: phiên "
            "sau train tiếp từ bản mới nhất ĐÃ lên wandb, phần train của phiên này phải làm lại.")


def log_model(files: list[Path], dataset: str, model: str, metadata: dict, run=None) -> None:
    """Lưu trọng số tốt nhất thành artifact 'model-{dataset}-{model}' (alias best) để mọi người tải về dùng lại."""
    import wandb

    run = run or wandb.run
    if run is None or os.environ.get("WANDB_MODE") == "disabled":
        return
    art = wandb.Artifact(f"model-{dataset}-{model}".replace("_", "-"), type="model", metadata=metadata)
    for f in files:
        if Path(f).exists():
            _art_add(art, f, Path(f).name)
    run.log_artifact(art, aliases=["best", "latest"])


def _wandb_api(timeout: int = 60):
    import wandb

    try:
        return wandb.Api(timeout=timeout)
    except TypeError:  # bản wandb cũ không có tham số timeout
        return wandb.Api()


def _ckpt_versions(name: str) -> list:
    api = _wandb_api()
    path = f"{os.environ.get('WANDB_ENTITY') or api.default_entity}/{WANDB_PROJECT}/{name}"
    return sorted(api.artifacts("checkpoint", path), key=lambda a: int(a.version.lstrip("v")))


def prune_ckpt_versions(name: str, keep: int = 2) -> None:
    """Xoá các bản checkpoint cũ trên wandb (mỗi bản RF-DETR khoảng 0,8 GB). Giữ: `keep` bản mới nhất, bản 'latest', và bản đã
    train nhiều epoch nhất (phòng trường hợp một lần chạy lỡ train lại từ đầu rồi đẩy bản epoch thấp hơn lên làm 'latest')."""
    if os.environ.get("WANDB_MODE") in ("offline", "disabled"):
        return
    try:
        vers = _ckpt_versions(name)
        if len(vers) <= keep:
            return
        most = max(vers, key=lambda a: (int((a.metadata or {}).get("epoch") or 0), int(a.version.lstrip("v"))))
        for a in vers[:-keep]:
            if "latest" not in a.aliases and a.id != most.id:
                a.delete(delete_aliases=True)
    except Exception as e:
        print(f"  [ckpt] không xoá được bản cũ: {str(e)[:120]}")


_NOT_FOUND_MARKERS = ("not found", "does not contain", "could not find", "no such", "not exist", "404")


def fetch_ckpt(name: str, dst, retries: int = 5) -> dict | None:
    """Tải checkpoint mới nhất (nếu có) về dst. Trả về metadata, hoặc None nếu wandb trả lời chắc chắn là CHƯA CÓ checkpoint.
    Lỗi mạng, hết thời gian chờ, lỗi máy chủ: thử lại (chờ 10, 20, 40, 80 s); vẫn lỗi thì DỪNG notebook. Không bao giờ coi lỗi
    mạng là "chưa có checkpoint": như vậy sẽ train lại từ đầu, đẩy bản mới lên làm 'latest' và mất tiến độ đã có."""
    import wandb

    if os.environ.get("WANDB_MODE") in ("offline", "disabled"):
        return None
    last = None
    for k in range(retries):
        try:
            api = _wandb_api()
            path = f"{os.environ.get('WANDB_ENTITY') or api.default_entity}/{WANDB_PROJECT}/{name}:latest"
            art = api.artifact(path, type="checkpoint")
            break
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            low = msg.lower()
            # wandb 0.31: "không có" là CommError bọc ValueError ("artifact membership ... not found in ...", "project ... not
            # found under entity ..."); lỗi máy chủ 500/429/treo cũng là CommError nhưng thông điệp "service process is busy";
            # mất mạng thì wandb.Api() báo AuthenticationError. Chỉ coi là chưa có checkpoint khi chắc chắn là "not found".
            if any(m in low for m in _NOT_FOUND_MARKERS) and not any(t in low for t in ("timeout", "timed out", "connection",
                                                                                         "busy")):
                print(f"Chưa có checkpoint {name} trên wandb (wandb trả lời: {msg[:160]}) — train từ đầu.")
                return None
            last = msg
            print(f"  [ckpt] đọc wandb lỗi (lần {k + 1}/{retries}): {msg[:200]}")
            if k + 1 < retries:
                time.sleep(10 * 2 ** k)
    else:
        raise RuntimeError(f"Không đọc được wandb sau {retries} lần ({last[:200]}). Dừng để không train lại từ đầu đè lên "
                           "checkpoint đang có: kiểm tra Internet của notebook và secret WANDB_API_KEY / WANDB_ENTITY rồi "
                           "chạy lại.")
    for k in range(retries):
        try:
            Path(dst).mkdir(parents=True, exist_ok=True)
            _art_download(art, dst)
            break
        except Exception as e:
            print(f"  [ckpt] tải checkpoint lỗi (lần {k + 1}/{retries}): {type(e).__name__}: {str(e)[:200]}")
            if k + 1 == retries:
                raise
            time.sleep(10 * 2 ** k)
    meta = dict(art.metadata)
    print(f"Đã tải checkpoint {name}:{art.version} về {dst} — metadata {meta}")
    try:  # cảnh báo nếu có bản cũ hơn đã train nhiều epoch hơn bản 'latest' (một lần chạy trước có thể đã train lại từ đầu)
        best = max(_ckpt_versions(name), key=lambda a: int((a.metadata or {}).get("epoch") or 0))
        if int((best.metadata or {}).get("epoch") or 0) > int(meta.get("epoch") or 0):
            print(f"CẢNH BÁO: bản {best.version} đã train {best.metadata.get('epoch')} epoch, nhiều hơn bản 'latest' "
                  f"({meta.get('epoch')} epoch). Nếu 'latest' là do lỡ train lại từ đầu: trên wandb, gán alias 'latest' cho "
                  f"{best.version} rồi chạy lại.")
    except Exception:
        pass
    return meta


def _heartbeat_age_min(r) -> float | None:
    import datetime as dt

    try:
        hb = (getattr(r, "_attrs", {}) or {}).get("heartbeatAt")
        t = dt.datetime.fromisoformat(str(hb).replace("Z", "+00:00"))
        t = t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
        return (dt.datetime.now(dt.timezone.utc) - t).total_seconds() / 60
    except Exception:
        return None


def _created_key(r) -> tuple:
    c = getattr(r, "created_at", None) or (getattr(r, "_attrs", {}) or {}).get("createdAt") or "9999"
    return (str(c), str(r.id))


def guard_parallel_session(run_id: str | None, name: str | None = None, fresh_min: float = 10.0, lock=None) -> None:
    """Dừng nếu checkpoint này đang được train ở một phiên khác (ví dụ cùng lúc mở trên GPU và TPU, hay bấm Save & Run All
    hai lần): hai phiên cùng train một checkpoint sẽ thay nhau đẩy 'latest' và trộn log. Dựa vào wandb, các run đang 'running'
    với nhịp tim gần đây:
    - run train cùng id (train tiếp) hoặc cùng tên run (name, kể cả lần train mới);
    - run khoá '{name}-lock' (session_lock) của phiên khác: phiên đang dựng dữ liệu, chưa tạo run train. Có lock (của phiên
      này) thì chỉ khoá TẠO TRƯỚC mới chặn: hai phiên mở cùng lúc thì phiên sau dừng, phiên trước train.
    Gọi trước khi dựng dữ liệu và gọi lại (kèm lock) ngay trước khi train. Vừa bị Kaggle cắt phiên thì wandb có thể còn báo
    'running' vài phút: đợi rồi chạy lại, hoặc đặt FA26_FORCE=1. Không đọc được wandb thì chỉ in cảnh báo (upload_ckpt vẫn
    không cho kéo 'latest' lùi). Bị chặn thì nhả lock của phiên này trước khi dừng."""
    if os.environ.get("WANDB_MODE") in ("offline", "disabled") or os.environ.get("FA26_FORCE") == "1" or not (run_id or name):
        return
    found, mine = [], None
    own = getattr(_ACTIVE_LOCK, "run_id", None)   # khoá của chính tiến trình này (chạy lại ô trong phiên tương tác)
    try:
        api = _wandb_api()
        base = f"{os.environ.get('WANDB_ENTITY') or api.default_entity}/{WANDB_PROJECT}"
        if run_id:
            try:
                found.append(api.run(f"{base}/{run_id}"))
            except Exception as e:
                if not any(m in str(e).lower() for m in _NOT_FOUND_MARKERS):
                    raise
        for dn in ([name, f"{name}-lock"] if name else []):
            for k, r in enumerate(api.runs(base, filters={"state": "running", "display_name": dn}, per_page=20)):
                found.append(r)
                if k >= 19:
                    break
        if lock is not None and getattr(lock, "run_id", None):
            mine = _created_key(api.run(f"{base}/{lock.run_id}"))
    except Exception as e:
        print(f"  [wandb] không kiểm được các run đang chạy ({type(e).__name__}: {str(e)[:120]}); bỏ qua bước kiểm này")
        return
    for r in found:
        is_lock = bool(name) and r.name == f"{name}-lock"
        if str(r.state or "").lower() != "running" or not (r.id == run_id or (name and r.name == name) or is_lock):
            continue
        if is_lock and (r.id == own or (lock is not None and (r.id == getattr(lock, "run_id", None) or
                                                              (mine and _created_key(r) > mine)))):
            continue   # khoá của chính phiên này, hoặc của phiên mở SAU (phiên đó sẽ tự dừng)
        age = _heartbeat_age_min(r)
        if age is None or age < fresh_min:
            if lock is not None:
                lock.release()
            what = "đang chuẩn bị train (dựng dữ liệu)" if is_lock else "đang chạy"
            raise RuntimeError(f"Run {r.id} ({r.name}) {what} ở một phiên khác (wandb: running, nhịp tim cách đây "
                               f"{'?' if age is None else round(age, 1)} phút). Không train song song cùng một checkpoint. "
                               f"Nếu phiên kia vừa bị cắt: đợi {fresh_min:.0f} phút rồi chạy lại, hoặc đặt "
                               "os.environ['FA26_FORCE']='1'.")


_ACTIVE_LOCK = None
_LOCK_SCRIPT = r"""
import json, os, sys, time
import wandb
a = json.loads(sys.argv[1])
ppid = os.getppid()
run = wandb.init(project=a["project"], entity=a.get("entity") or None, name=a["name"], job_type="lock", group="session-locks",
                 tags=["lock"], dir=a["dir"], settings=wandb.Settings(console="off", silent=True))
print(json.dumps({"id": run.id, "path": "/".join(run.path) if isinstance(run.path, (list, tuple)) else str(run.path)}),
      flush=True)
_null = os.open(os.devnull, os.O_WRONLY)
os.dup2(_null, 1)   # không ghi gì thêm vào ống stdout mà notebook đã thôi đọc
while not os.path.exists(a["stop"]) and os.getppid() == ppid:
    time.sleep(5)
run.finish()
"""


class SessionLock:
    """Run wandb '{name}-lock' sống suốt lúc phiên này dựng dữ liệu và train, chạy trong một tiến trình con riêng (không
    đụng wandb.run của notebook hay của Ultralytics/Lightning). Phiên khác thấy nó qua guard_parallel_session. Tiến trình
    con tự kết thúc khi notebook chết; Kaggle tắt hẳn máy thì nhịp tim của run khoá cũ đi sau vài phút."""

    def __init__(self, name: str, timeout: float = 120.0):
        import tempfile

        self.run_id = self.path = None
        self.stop = Path(tempfile.mkdtemp(prefix="fa26lock_")) / "stop"
        (WORK_DIR / "wandb_lock").mkdir(parents=True, exist_ok=True)
        arg = {"project": WANDB_PROJECT, "entity": os.environ.get("WANDB_ENTITY"), "name": f"{name}-lock",
               "dir": str(WORK_DIR / "wandb_lock"), "stop": str(self.stop)}
        # biến môi trường của run train (set_wandb_env) không được lọt vào: WANDB_RUN_ID sẽ làm run khoá nối vào run train
        env = {k: v for k, v in os.environ.items() if k not in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_NAME", "WANDB_RUN_GROUP",
                                                                "WANDB_JOB_TYPE", "WANDB_TAGS", "WANDB_NOTES", "WANDB_DIR")}
        self.proc = subprocess.Popen([sys.executable, "-c", _LOCK_SCRIPT, json.dumps(arg)], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, env=env)
        def first_json():   # wandb có thể in vài dòng trước: lấy dòng JSON có "id"
            for line in self.proc.stdout:
                if line.startswith('{"id"'):
                    return json.loads(line)
            return {}

        out = {}
        ex = ThreadPoolExecutor(1)
        try:
            out = ex.submit(first_json).result(timeout=timeout)
        except Exception as e:
            print(f"  [wandb] không tạo được run khoá phiên ({type(e).__name__}); chỉ dựa vào run train để chặn hai phiên")
            self.proc.kill()
        finally:
            ex.shutdown(wait=False)
        self.run_id, self.path = out.get("id"), out.get("path")
        if not self.run_id:
            self.release(delete=False)

    def release(self, delete: bool = True) -> None:
        if self.proc is None:
            return
        self.stop.touch()
        try:
            self.proc.wait(timeout=90)
        except Exception:
            self.proc.kill()
        self.proc = None
        if delete and self.path:   # run khoá không còn giá trị gì: xoá cho gọn project (lỗi thì để lại, không ảnh hưởng)
            try:
                _wandb_api().run(self.path).delete()
            except Exception:
                pass


def session_lock(name: str, settle_s: float = 20.0):
    """Tạo run khoá cho phiên này (None khi wandb tắt/offline, FA26_FORCE=1 hoặc tạo lỗi). Chờ settle_s giây để danh sách
    run của wandb kịp có nó trước khi gọi guard_parallel_session(..., lock=...)."""
    global _ACTIVE_LOCK
    if _ACTIVE_LOCK is not None:   # chạy lại trong cùng phiên: nhả khoá cũ
        _ACTIVE_LOCK.release()
        _ACTIVE_LOCK = None
    if os.environ.get("WANDB_MODE") in ("offline", "disabled") or os.environ.get("FA26_FORCE") == "1":
        return None
    lk = SessionLock(name)
    if not lk.run_id:
        return None
    _ACTIVE_LOCK = lk
    time.sleep(settle_s)
    return lk


def train_labels_md5(st) -> str:
    """md5 nhãn sạch train + val dùng để học và chọn checkpoint, chỉ phần model học (geom_md5: ảnh, box, iscrowd). Đổi cách
    gộp che khuất hay sửa mức che khuất không làm đổi số này, trừ khi nó làm đổi box hoặc vùng bỏ qua."""
    return hashlib.md5((geom_md5(st.coco("train")) + geom_md5(st.coco("val"))).encode()).hexdigest()


def joint_train_md5(parts: dict) -> str:
    """md5 nhãn train/val của bộ gộp tính từ hai bộ hiện tại, cùng cách với train_labels_md5 lúc train (notebook 06)."""
    lab = joint_labels(parts)
    return hashlib.md5((geom_md5(lab["train"]) + geom_md5(lab["val"])).encode()).hexdigest()


def pin_train_labels(st, meta: dict | None) -> str:
    """md5 nhãn train + val (sau sửa nhãn và sửa tay) dùng để train. Ghi vào mọi checkpoint (biến FA26_LABEL_MD5, các tiến
    trình DDP/torchrun thừa hưởng). Train tiếp một checkpoint thì nhãn phải đúng như lúc bắt đầu, nếu không là train trên hai
    bộ nhãn khác nhau: dừng, trừ khi đặt FA26_ALLOW_LABEL_CHANGE=1 (ghi rõ trong báo cáo)."""
    cur = train_labels_md5(st)
    old = (meta or {}).get("label_md5")
    os.environ.pop("FA26_LABEL_MD5_NOTE", None)
    done = bool(meta) and meta.get("epoch", 0) >= meta.get("epochs", 1)
    if old and old != cur:
        msg = (f"Nhãn train/val đã đổi so với lúc bắt đầu train checkpoint này (md5 {old[:8]} -> {cur[:8]}): "
               "có thể do stage lại hoặc thêm sửa tay vào fa26_label_fixes.json.")
        if done:  # không train thêm: kết quả ghi đúng md5 nhãn mà model đã học
            print("CẢNH BÁO:", msg, "Model đã train xong trên nhãn cũ; kết quả test vẫn đo trên nhãn hiện tại.")
            os.environ["FA26_LABEL_MD5"] = old
            os.environ["FA26_LABEL_MD5_NOTE"] = f"train xong trên nhãn cũ {old[:8]}; nhãn train/val hiện tại {cur[:8]}"
            return old
        elif os.environ.get("FA26_ALLOW_LABEL_CHANGE") != "1":
            raise RuntimeError(msg + " Muốn train lại từ đầu: xoá artifact checkpoint trên wandb. Chấp nhận train tiếp trên "
                               "nhãn mới: đặt os.environ['FA26_ALLOW_LABEL_CHANGE'] = '1' và ghi rõ trong báo cáo.")
        else:
            print("CẢNH BÁO:", msg, "Train tiếp trên nhãn mới vì FA26_ALLOW_LABEL_CHANGE=1.")
            os.environ["FA26_LABEL_MD5_NOTE"] = f"bắt đầu train trên nhãn {old[:8]}, train tiếp trên nhãn {cur[:8]}"
    os.environ["FA26_LABEL_MD5"] = cur
    print(f"Nhãn train/val md5 {cur[:8]}" + (" (khớp checkpoint)" if old == cur else ""))
    return cur


class UploadThrottle:
    """Đẩy checkpoint cách nhau ít nhất every_min phút. Chỉ lần đẩy THÀNH CÔNG mới tính lại khoảng cách (done()): lần lỗi thì
    epoch sau thử lại ngay."""

    def __init__(self, every_min: float):
        self.every, self.last = every_min * 60, 0.0

    def due(self, force: bool = False) -> bool:
        return force or time.time() - self.last >= self.every

    def done(self, ok: bool = True) -> None:
        if ok:
            self.last = time.time()


# ---------------------------------------------------------------- YOLO: callback cho resume và giới hạn thời gian

def yolo_callbacks(model, *, ckpt_name: str, upload_every_min: float = 30.0) -> None:
    """Gắn 2 callback vào model Ultralytics (chạy được cả khi DDP 2 GPU vì Ultralytics đóng gói callback):

    - on_model_save: đẩy last.pt + best.pt lên wandb (cách nhau ít nhất upload_every_min phút, luôn đẩy ở epoch cuối).
    - on_train_epoch_end: quá mốc FA26_DEADLINE thì dừng sau epoch này và ghi file STOPPED_BY_DEADLINE.
    """
    throttle = UploadThrottle(upload_every_min)

    def on_train_epoch_end(trainer):
        # v3: dừng khi epoch kế tiếp (ước theo thời gian epoch trước, gồm cả val) không kịp xong trước mốc. Chỉ rank 0 quyết
        # (Ultralytics gửi trainer.stop sang rank 1); rank 1 tự quyết có thể ghi cờ STOPPED_BY_DEADLINE sai.
        if int(os.environ.get("RANK", -1)) not in (-1, 0):
            return
        if past_deadline(margin_s=1.1 * float(trainer.epoch_time or 0)) and not trainer.stop and trainer.epoch + 1 < trainer.epochs:
            trainer.stop = True
            (Path(trainer.save_dir) / "STOPPED_BY_DEADLINE").write_text(str(trainer.epoch + 1))
            print(f"[deadline] dừng sau epoch {trainer.epoch + 1} để kịp lưu; chạy lại notebook để train tiếp.")

    def on_model_save(trainer):
        import wandb

        final = trainer.epoch + 1 >= trainer.epochs or trainer.stop
        if wandb.run is not None and throttle.due(force=final):
            sd = Path(trainer.save_dir)  # results.csv: để đường cong học của phiên sau nối tiếp, không bắt đầu lại từ epoch đang train
            throttle.done(upload_ckpt([trainer.last, trainer.best, sd / "results.csv", *sd.glob("fa26_*.json")], ckpt_name,
                                      {"epoch": trainer.epoch + 1, "epochs": trainer.epochs, "wandb_run_id": wandb.run.id,
                                       "best_fitness": float(trainer.best_fitness or 0), "batch": trainer.batch_size,
                                       "ngpu": int(getattr(trainer, "world_size", 1) or 1)}, wait=final))

    def on_train_start(trainer):
        wandb_add_run_info()  # Ultralytics tạo run wandb ở on_pretrain_routine_end, trước bước này

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_model_save", on_model_save)


def yolo_restore_wandb_link(save_dir: Path, run_id: str) -> None:
    """Để Ultralytics tiếp tục đúng run wandb cũ khi resume: nó lấy id từ save_dir/wandb/latest-run/run-<id>.wandb
    (Ultralytics 8.4; thiếu file này thì lỗi StopIteration lúc bắt đầu train tiếp)."""
    d = Path(save_dir) / "wandb"
    run_dir = d / f"run-{time.strftime('%Y%m%d_%H%M%S')}-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"run-{run_id}.wandb").touch()
    link = d / "latest-run"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(run_dir.name)


# ---------------------------------------------------------------- RF-DETR: callback qua build_trainer

SPEED_GUARD_STEPS = (30, 130)


def _rf_callback_class():
    """Lớp callback Lightning của nhóm, tạo một lần khi cần (Lightning chỉ import khi train RF-DETR). Phải là lớp cấp module
    (fa26_common.FA26RFCallback): trên TPU, Lightning gửi cả trainer (kèm callback) sang các tiến trình XLA bằng pickle, lớp
    định nghĩa bên trong hàm thì pickle lỗi "Can't get local object" (đã tái hiện trên XLA giả lập bằng CPU)."""
    cls = globals().get("_FA26RFCallback")
    if cls is not None:
        return cls
    import pytorch_lightning as pl

    class FA26RFCallback(pl.Callback):
        def __init__(self, output_dir, ckpt_name: str, upload_every_min: float):
            self.output_dir, self.ckpt_name = Path(output_dir), ckpt_name
            self.throttle = UploadThrottle(upload_every_min)
            self._t0 = time.time()

        def push(self, trainer, force=False):
            import wandb

            if trainer.global_rank == 0 and wandb.run is not None and self.throttle.due(force):
                o = self.output_dir
                files = [o / "last.ckpt", o / "checkpoint_best_total.pth", o / "checkpoint_best_ema.pth",
                         o / "checkpoint_best_regular.pth", o / "metrics.csv", o / "fa26_plan.json", o / "fa26_epoch_times.json",
                         o / "fa26_sessions.json"]
                self.throttle.done(upload_ckpt(files, self.ckpt_name,
                                               {"epoch": trainer.current_epoch, "epochs": trainer.max_epochs,
                                                "wandb_run_id": wandb.run.id, "platform": os.environ.get("FA26_PLATFORM")},
                                               wait=force))

        def on_train_start(self, trainer, pl_module):
            self._start_epoch = trainer.current_epoch  # train tiếp: epoch đã có trên wandb, không đẩy lại y nguyên bản vừa tải
            if trainer.global_rank == 0:
                wandb_add_run_info()

        def on_train_epoch_start(self, trainer, pl_module):
            self._t0 = time.time()
            if trainer.current_epoch > getattr(self, "_start_epoch", 0):
                self.push(trainer)  # last.ckpt của epoch trước đã ghi xong

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            # Kiểm tốc độ một lần ở epoch đầu của phiên (bước 30 -> 130, sau biên dịch XLA / khởi động cuDNN): ước thời gian
            # epoch trên máy này; epoch không kịp xong trước mốc dừng thì dừng NGAY (checkpoint chỉ ghi ở cuối epoch, nên
            # Kaggle cắt giữa epoch là mất trọn phiên) và báo dùng máy khác hoặc tăng giờ.
            a, b = SPEED_GUARD_STEPS
            nb = trainer.num_training_batches
            if getattr(self, "_guard_done", False) or not isinstance(nb, int) or nb < 2 * b:
                return
            if batch_idx == a:
                self._ta = time.time()
            elif batch_idx == b and hasattr(self, "_ta"):
                self._guard_done = True
                sec_b = (time.time() - self._ta) / (b - a)
                est = sec_b * nb * 1.15  # + khoảng 15 % cho val
                left = sec_b * (nb - b) * 1.15
                dl = os.environ.get("FA26_DEADLINE")
                room = float(dl) - time.time() if dl else float("inf")
                n_left = trainer.max_epochs - trainer.current_epoch
                if trainer.global_rank == 0:
                    save_json({"sec_per_batch": round(sec_b, 4), "batches": nb, "epoch_min_est": round(est / 60, 1),
                               "epochs_left": n_left, "hours_left_est": round(n_left * est / 3600, 2),
                               "platform": os.environ.get("FA26_PLATFORM"), "time": time.strftime("%H:%M:%S")},
                              self.output_dir / "fa26_speed.json")
                    print(f"[tốc độ] {1 / sec_b:.2f} bước/giây -> một epoch ≈ {est / 60:.0f} phút; còn {n_left} epoch ≈ "
                          f"{n_left * est / 3600:.1f} giờ trên máy này ({os.environ.get('FA26_PLATFORM')})", flush=True)
                too_slow = _rfdetr_sync_stop(trainer, left > room)
                if too_slow:
                    if trainer.global_rank == 0:
                        (self.output_dir / "TOO_SLOW").write_text(f"{est / 60:.0f}")
                    raise RuntimeError(f"Máy này quá chậm cho phiên còn lại: một epoch ≈ {est / 60:.0f} phút, chỉ còn "
                                       f"{room / 60:.0f} phút tới mốc dừng. Không train tiếp để khỏi mất trọn phiên; "
                                       "checkpoint cũ trên wandb vẫn nguyên.")

        def on_train_epoch_end(self, trainer, pl_module):
            # biên = thời gian epoch vừa xong (gồm val, Lightning chạy val trước hook này); quyết định chung cho mọi rank
            # (Lightning không tự đồng bộ should_stop, một rank dừng một mình là treo DDP/XLA)
            dur = time.time() - self._t0
            if trainer.global_rank == 0:
                f = self.output_dir / "fa26_epoch_times.json"
                hist = load_json(f) if f.exists() else []
                save_json(hist + [{"epoch": trainer.current_epoch + 1, "sec": round(dur, 1), "time": time.strftime("%H:%M:%S"),
                                   "platform": os.environ.get("FA26_PLATFORM")}], f)
            stop = _rfdetr_sync_stop(trainer, past_deadline(margin_s=1.1 * dur))
            if stop and trainer.current_epoch + 1 < trainer.max_epochs:
                trainer.should_stop = True
                if trainer.global_rank == 0:
                    (self.output_dir / "STOPPED_BY_DEADLINE").write_text(str(trainer.current_epoch + 1))
                    print(f"[deadline] dừng sau epoch {trainer.current_epoch + 1}")

        def on_fit_end(self, trainer, pl_module):
            self.push(trainer, force=True)

    FA26RFCallback.__module__ = __name__
    FA26RFCallback.__qualname__ = "FA26RFCallback"
    globals().update(_FA26RFCallback=FA26RFCallback, FA26RFCallback=FA26RFCallback)
    return FA26RFCallback


def rfdetr_install_callbacks(output_dir, *, ckpt_name: str, upload_every_min: float = 45.0) -> None:
    """RF-DETR (PyTorch Lightning) không nhận callback ngoài, nên bọc rfdetr.training.build_trainer để thêm FA26RFCallback:
    - dừng khi quá FA26_DEADLINE (sau khi xong epoch, last.ckpt vẫn được lưu);
    - đẩy last.ckpt + checkpoint_best_*.pth lên wandb định kỳ, lần cuối thì chờ tải lên xong.
    """
    import rfdetr.training as rt

    cls = _rf_callback_class()
    orig = getattr(rt.build_trainer, "_fa26_orig", rt.build_trainer)

    def build_trainer(*a, **k):
        tr = orig(*a, **k)
        if k.get("include_training_callbacks", True):
            tr.callbacks.append(cls(output_dir, ckpt_name, upload_every_min))
        return tr

    build_trainer._fa26_orig = orig
    rt.build_trainer = build_trainer


# ============================================================================ 7. Huấn luyện Faster R-CNN (torchrun)

FRCNN_DEFAULT_ANCHORS = (32, 64, 128, 256, 512)  # torchvision _default_anchorgen: 1 cỡ x 3 tỉ lệ (0,5/1/2) mỗi tầng FPN


def _uint8_chw(path):
    """Ảnh -> tensor uint8 CHW (rẻ hơn to_tensor float32: bộ nhớ chia sẻ giữa worker và tiến trình chính nhỏ đi 4 lần);
    đổi sang float/255 trên GPU, cho đúng giá trị như to_tensor."""
    import torch
    from PIL import Image

    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1)


class FRCNNTrainDS:
    """crop > 0: mỗi lần lấy ảnh là một ô crop x crop (cùng luật crop_windows/clip_boxes_to_window như YOLO và RF-DETR),
    chọn ngẫu nhiên lại ở mỗi lần gọi. zoom (lo, hi) hoặc {nguồn: (lo, hi)}: cửa sổ crop/z ở ảnh gốc phóng lên crop, z ngẫu
    nhiên theo log trong [lo, hi] (NOMAD 1–2 như YOLO, RF-DETR: người 8–16 px thành 8–32 px). Trả ảnh uint8; vòng train đổi
    sang float trên GPU."""

    def __init__(self, coco: dict, img_path_fn, train: bool, crop: int = 0, p_pos: float = 0.5, zoom=None):
        self.ims = coco["images"]
        self.by_img = defaultdict(list)
        for a in coco["annotations"]:
            if not a.get("iscrowd"):
                self.by_img[a["image_id"]].append(a)
        self.path = img_path_fn
        self.train = train
        self.crop, self.p_pos, self.zoom = int(crop), float(p_pos), zoom

    def __len__(self):
        return len(self.ims)

    def __getitem__(self, i):
        import torch

        im = self.ims[i]
        x = _uint8_chw(self.path(im))
        anns = self.by_img[im["id"]]
        if self.crop:
            H, W = x.shape[-2:]
            z = 1.0
            if self.zoom is not None:
                lo, hi = (float(v) for v in _per_source(self.zoom, im, "zoom"))
                z = lo if hi <= lo else math.exp(random.uniform(math.log(lo), math.log(hi)))
            side = max(1, int(round(self.crop / z)))
            cw, ch = min(side, W), min(side, H)
            boxes_xyxy = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
            x0, y0 = crop_windows(random, boxes_xyxy, W, H, cw, ch, self.p_pos)
            x = x[:, y0:y0 + ch, x0:x0 + cw]
            ow, oh = (min(self.crop, max(1, int(round(cw * z)))), min(self.crop, max(1, int(round(ch * z))))) if z != 1.0 else (cw, ch)
            if (ow, oh) != (cw, ch):
                x = torch.nn.functional.interpolate(x[None].float(), size=(oh, ow), mode="bilinear", align_corners=False)[0]
                x = x.round_().clamp_(0, 255).to(torch.uint8)
            fx, fy = ow / cw, oh / ch
            boxes = [[bx * fx, by * fy, (bx + bw) * fx, (by + bh) * fy]
                     for bx, by, bw, bh in clip_boxes_to_window(anns, x0, y0, cw, ch, fx=fx, fy=fy)]
        else:
            boxes = []
            for a in anns:
                bx, by, bw, bh = a["bbox"]
                x0, y0, x1, y1 = max(0, bx), max(0, by), min(im["width"], bx + bw), min(im["height"], by + bh)
                if x1 - x0 >= 1 and y1 - y0 >= 1:
                    boxes.append([x0, y0, x1, y1])
        b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.train and random.random() < 0.5:  # lật ngang như script torchvision (hflip)
            x = x.flip(-1)
            W = x.shape[-1]
            b = b[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([W, 0, W, 0])
        return x, {"boxes": b, "labels": torch.full((len(b),), PERSON_ID, dtype=torch.int64), "image_id": im["id"]}


def frcnn_set_anchors(model, sizes) -> None:
    """Đổi cỡ anchor của RPN (giữ 3 tỉ lệ mỗi vị trí nên đầu RPN giữ nguyên số kênh, trọng số COCO vẫn nạp được).
    Với người 5-15 px (NOMAD 50-90 m), anchor nhỏ nhất 32 px có IoU < 0,3 với box người, RPN chỉ còn quy tắc
    "anchor tốt nhất cho mỗi box" để có mẫu dương."""
    from torchvision.models.detection.anchor_utils import AnchorGenerator

    sizes = tuple(int(s) for s in sizes)
    assert len(sizes) == 5, "5 tầng FPN -> 5 cỡ anchor"
    model.rpn.anchor_generator = AnchorGenerator(tuple((s,) for s in sizes), ((0.5, 1.0, 2.0),) * 5)


def _frcnn_probe_batch(model, dev, start: int, hw: tuple[int, int], use_amp: bool, max_frac: float = 0.85) -> int:
    """Thử 1 bước forward+backward với ảnh giả cỡ hw ở batch start, start-2, ..., 2, 1 trên GPU này; lấy batch lớn nhất
    không hết bộ nhớ và dùng <= max_frac bộ nhớ. Chỉ để tránh OOM giữa chừng (DDP không tự giảm batch). Gọi khi transform
    của model đã đặt cỡ train LỚN NHẤT (cỡ ngẫu nhiên nhỏ hơn sẽ đo thiếu bộ nhớ)."""
    import torch

    if dev.type != "cuda":
        return start
    total = torch.cuda.get_device_properties(dev).total_memory
    cands = sorted({max(1, start), *range(max(1, start) - 2, 1, -2), 2, 1}, reverse=True)
    cands = [c for c in cands if c <= max(1, start)]
    for b in cands:
        ok = False
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            H, W = hw
            xs = [torch.rand(3, H, W, device=dev) for _ in range(b)]
            g = torch.Generator(device="cpu").manual_seed(0)
            ts = []
            for _ in range(b):
                xy = torch.rand(30, 2, generator=g) * torch.tensor([W - 40, H - 80])
                wh = 8 + torch.rand(30, 2, generator=g) * torch.tensor([30, 70])
                ts.append({"boxes": torch.cat([xy, xy + wh], 1).to(dev),
                           "labels": torch.full((30,), PERSON_ID, dtype=torch.int64, device=dev)})
            model.train()
            with torch.autocast(dev.type, enabled=use_amp):
                loss = sum(model(xs, ts).values())
            loss.backward()
            frac = torch.cuda.max_memory_reserved(dev) / total
            ok = frac <= max_frac
            print(f"[probe rank {dev.index}] batch/GPU {b}: dùng tối đa {100 * frac:.0f} % bộ nhớ -> {'OK' if ok else 'quá'}")
        except torch.cuda.OutOfMemoryError:
            print(f"[probe rank {dev.index}] batch/GPU {b}: hết bộ nhớ")
        finally:
            model.zero_grad(set_to_none=True)
            xs = ts = loss = None
            torch.cuda.empty_cache()
        if ok:
            return b
    raise RuntimeError("Faster R-CNN: batch 1 cũng không vừa GPU ở cỡ ảnh này")


def frcnn_main(argv=None) -> None:
    """Huấn luyện Faster R-CNN R50-FPN v2 từ trọng số COCO, theo công thức script torchvision:
    SGD momentum 0,9, weight decay 1e-4, warmup 1000 vòng, giảm lr x0,1 ở các mốc lr-steps, lr = 0,02 x batch/16, AMP.
    v3: chọn checkpoint theo --select-metric (mặc định AP50), tuỳ chọn anchor nhỏ (--anchor-sizes), ô cắt (--crop), thử
    batch trước để tránh hết bộ nhớ (--auto-batch), SyncBN giữa các GPU (--sync-bn).
    Chạy: torchrun --nproc_per_node=2 run_frcnn.py ...
    """
    import argparse

    import torch
    import torch.distributed as dist

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr-steps", type=int, nargs="+", default=[8, 11])
    ap.add_argument("--batch-per-gpu", type=int, default=2)
    ap.add_argument("--base-lr", type=float, default=0.02)
    ap.add_argument("--base-batch", type=int, default=16)
    ap.add_argument("--min-size", type=int, default=800, help="cỡ suy luận/val (cạnh ngắn)")
    ap.add_argument("--max-size", type=int, default=1333, help="cỡ suy luận/val (cạnh dài tối đa)")
    ap.add_argument("--train-min-size", type=int, nargs="+", default=None, help="mặc định = --min-size; nhiều giá trị = đa tỉ lệ")
    ap.add_argument("--train-max-size", type=int, default=None)
    ap.add_argument("--crop", type=int, default=0, help="train trên ô cắt crop x crop ở độ phân giải gốc (0 = ảnh nguyên)")
    ap.add_argument("--crop-pos", type=float, default=0.5)
    ap.add_argument("--zoom", default=None, help='JSON: [lo, hi] hoặc {"fp": [lo, hi], "nomad": [lo, hi]} (chỉ khi --crop)')
    ap.add_argument("--anchor-sizes", type=int, nargs=5, default=None)
    ap.add_argument("--select-metric", default="AP50", choices=["AP50", "AP", "R50"])
    ap.add_argument("--auto-batch", action="store_true")
    ap.add_argument("--sync-bn", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--val-subset", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--weights", default="COCO_V1")
    ap.add_argument("--ckpt-name", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--wandb-run-id", default=None)
    ap.add_argument("--upload-every-min", type=float, default=45)
    ap.add_argument("--max-iters", type=int, default=0, help="chỉ để chạy thử")
    ap.add_argument("--budget-hours", type=float, default=0.0,
                    help="> 0: đo tốc độ ở epoch đầu rồi chọn số epoch (<= --epochs) vừa ngân sách giờ này, mốc giảm lr theo "
                         "tỉ lệ của lịch 12 epoch [8, 11]; số đã chọn lưu trong checkpoint để các phiên sau dùng lại")
    ap.add_argument("--min-epochs", type=int, default=2)
    args = ap.parse_args(argv)

    ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if ddp:  # timeout 3 giờ (mặc định NCCL 10 phút): rank 1 chờ ở bước đồng bộ trong lúc rank 0 chờ đẩy checkpoint cuối lên wandb
        import datetime as dt

        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", timeout=dt.timedelta(hours=3))
        rank, world = dist.get_rank(), dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    set_seed(args.seed + rank)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    use_amp = not args.no_amp and dev.type == "cuda"
    tr_min = tuple(args.train_min_size or ([args.crop] if args.crop else [args.min_size]))
    tr_max = args.train_max_size or (args.crop if args.crop else args.max_size)

    st = Staged(args.dataset)
    train_ds = FRCNNTrainDS(st.trainable("train"), st.image_path, train=True, crop=args.crop, p_pos=args.crop_pos,
                            zoom=json.loads(args.zoom) if args.zoom else None)
    val_coco = st.subset("val", args.val_subset, args.seed, no_ignore=True)

    model = load_frcnn(args.weights if args.weights != "none" else None, args.min_size, args.max_size, device=dev,
                       anchor_sizes=args.anchor_sizes)
    model.roi_heads.detections_per_img = 100
    raw_model = model

    def set_sizes(train: bool) -> None:  # train trên ô cắt/cỡ train, val trên ảnh nguyên ở cỡ suy luận
        raw_model.transform.min_size = tr_min if train else (args.min_size,)
        raw_model.transform.max_size = tr_max if train else args.max_size

    set_sizes(True)
    bpg = args.batch_per_gpu
    prev = torch.load(out / "last.pth", map_location="cpu", weights_only=False) if (out / "last.pth").exists() else None
    if prev and prev.get("bpg") and prev.get("world") == world and not os.environ.get("FA26_BATCH"):
        bpg = int(prev["bpg"])  # train tiếp: giữ batch (và lr) của phiên đầu, không dò lại
        if rank == 0:
            print(f"Train tiếp với batch mỗi GPU {bpg} như phiên trước")
    elif args.auto_batch and dev.type == "cuda":
        hw = (args.crop, args.crop) if args.crop else (max(tr_min), tr_max)  # cạnh ngắn x dài sau resize, trường hợp lớn nhất
        snap = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        raw_model.transform.min_size = (max(tr_min),)  # đo ở cỡ lớn nhất, không phải cỡ ngẫu nhiên của đa tỉ lệ
        bpg = _frcnn_probe_batch(raw_model, dev, bpg, hw, use_amp)
        set_sizes(True)
        raw_model.load_state_dict(snap)  # bước thử chạy BatchNorm ở chế độ train trên ảnh giả: trả lại thống kê COCO
        del snap
        if ddp:
            t = torch.tensor([bpg], device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            bpg = int(t.item())
        if rank == 0 and bpg != args.batch_per_gpu:
            print(f"Giảm batch mỗi GPU {args.batch_per_gpu} -> {bpg} để không hết bộ nhớ (lr giảm theo cùng tỉ lệ)")
    if ddp and args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        raw_model = model
    model.train()
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if dev.type == "cuda" else None)
    sampler = torch.utils.data.DistributedSampler(train_ds, shuffle=True, seed=args.seed) if ddp else \
        torch.utils.data.RandomSampler(train_ds)
    dl = torch.utils.data.DataLoader(train_ds, batch_size=bpg, sampler=sampler, num_workers=args.workers,
                                     collate_fn=_collate_pairs, drop_last=True, persistent_workers=args.workers > 0,
                                     pin_memory=dev.type == "cuda")
    total_batch = bpg * world
    lr = args.base_lr * total_batch / args.base_batch
    params = [p for p in raw_model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_m, run_id = 0, -1.0, args.wandb_run_id
    n_epochs, lr_steps, planned = args.epochs, list(args.lr_steps), not args.budget_hours
    if prev is not None:
        ck = prev
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        for g in opt.param_groups:  # batch có thể khác phiên trước (auto-batch): lr theo batch hiện tại
            g["initial_lr"] = lr
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_m = ck["epoch"] + 1, ck.get("best_metric", ck.get("best_ap", -1.0))
        n_epochs, lr_steps = ck.get("n_epochs", n_epochs), list(ck.get("lr_steps", lr_steps))
        planned = True  # đã chọn số epoch ở phiên đầu: giữ nguyên để lịch lr không đổi giữa chừng
        run_id = run_id or ck.get("wandb_run_id")
        if rank == 0:
            print(f"Resume từ epoch {start_epoch} (best val {args.select_metric} {best_m:.2f})")

    run = None
    if rank == 0:
        cfg = vars(args) | {"lr": lr, "total_batch": total_batch, "batch_per_gpu_used": bpg, "world": world,
                            "train_min_size_used": list(tr_min), "train_max_size_used": tr_max} | \
            run_info(args.dataset, "frcnn", "train")
        run = wandb_init(args.run_name, job_type="train", group=run_group(args.dataset), config=cfg,
                         tags=[run_group(args.dataset), "frcnn", "train"], resume_id=run_id)
        # trục x là trainer/step (không log với step=: train lại một epoch sau khi sập thì bước nhỏ hơn bước đã ghi, wandb bỏ)
        run.define_metric("trainer/step")
        run.define_metric("*", step_metric="trainer/step")
    throttle = UploadThrottle(args.upload_every_min)
    warm = min(1000, len(dl) - 1)

    def lr_at(epoch: int, it: int) -> float:
        """Warmup tuyến tính 1000 vòng đầu (từ 0,001 x lr), rồi nhân 0,1 ở mỗi mốc lr-steps (theo epoch)."""
        f = 0.001 + (1 - 0.001) * it / warm if epoch == 0 and warm > 0 and it < warm else 1.0
        return lr * f * 0.1 ** sum(epoch >= s for s in lr_steps)

    def plan_epochs(sec_per_it: float, elapsed_s: float) -> None:
        """Ước thời gian một epoch (train + val) từ tốc độ đo được, chọn số epoch vừa ngân sách còn lại."""
        nonlocal n_epochs, lr_steps, planned
        tr_px = float(args.crop * args.crop) if args.crop else float(max(tr_min) * tr_max)
        va_px = float(args.min_size * args.max_size)
        val_s = len(val_coco["images"]) / world * (sec_per_it / bpg) * 0.4 * va_px / tr_px  # chỉ forward: ~1/3 train
        ep_s = sec_per_it * len(dl) + val_s
        n = int((args.budget_hours * 3600 - elapsed_s) // max(1.0, ep_s))
        n_epochs = max(args.min_epochs, min(args.epochs, n))
        lr_steps = sorted({max(1, round(n_epochs * 2 / 3)), max(1, int(n_epochs * 11 / 12))})
        planned = True
        print(f"[plan] {sec_per_it:.2f} s/vòng, epoch ≈ {ep_s / 60:.1f} phút (val ≈ {val_s / 60:.1f}) -> {n_epochs} epoch, "
              f"giảm lr ở {lr_steps}" + (" — CẢNH BÁO: ngân sách không đủ số epoch tối thiểu" if n < args.min_epochs else ""))
    it_global = start_epoch * len(dl)
    t_fit = time.time()
    stopped = False
    meta = {"anchor_sizes": list(args.anchor_sizes or FRCNN_DEFAULT_ANCHORS), "min_size": args.min_size,
            "max_size": args.max_size, "crop": args.crop}
    it_a = min(20, len(dl) // 4)  # bỏ các vòng đầu (khởi động worker, cudnn) khi đo tốc độ
    it_b = min(it_a + 200, len(dl) - 1)
    epoch = start_epoch
    while epoch < n_epochs:
        if ddp:
            sampler.set_epoch(epoch)
        model.train()
        set_sizes(True)
        t0, seen = time.time(), 0
        for it, (xs, ts) in enumerate(dl):
            if not planned and it == it_a:
                t_a = time.time()
            if not planned and it == it_b and it_b > it_a:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                spi = (time.time() - t_a) / (it_b - it_a)
                if ddp:  # tốc độ chậm nhất trong các GPU quyết định
                    t = torch.tensor([spi], device=dev)
                    dist.all_reduce(t, op=dist.ReduceOp.MAX)
                    spi = float(t.item())
                if rank == 0:
                    plan_epochs(spi, time.time() - t_fit)
                if ddp:
                    obj = [n_epochs, lr_steps]
                    dist.broadcast_object_list(obj, 0)
                    n_epochs, lr_steps = obj[0], obj[1]
                planned = True
                if rank == 0 and run is not None:
                    run.config.update({"n_epochs_planned": n_epochs, "lr_steps_planned": lr_steps}, allow_val_change=True)
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch, it)
            xs = [x.to(dev, non_blocking=True).float().div_(255) for x in xs]
            ts = [{k: (v.to(dev) if hasattr(v, "to") else v) for k, v in t.items()} for t in ts]
            with torch.autocast(dev.type, enabled=use_amp):
                losses = model(xs, ts)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            seen += len(xs) * world
            it_global += 1
            if rank == 0 and it % 50 == 0:
                log = {f"train/{k}": v.item() for k, v in losses.items()}
                log.update({"train/loss": loss.item(), "train/lr": opt.param_groups[0]["lr"], "epoch": epoch + it / len(dl),
                            "train/img_per_s": seen / (time.time() - t0)})
                if dev.type == "cuda":
                    log["train/gpu_mem_gb"] = torch.cuda.max_memory_reserved(dev) / 2**30
                run.log({**log, "trainer/step": it_global})
                if it % 500 == 0:
                    print(f"epoch {epoch} it {it}/{len(dl)} loss {loss.item():.3f} lr {opt.param_groups[0]['lr']:.5f} "
                          f"{seen / (time.time() - t0):.1f} ảnh/s")
            if args.max_iters and it + 1 >= args.max_iters:
                break
        # --- đánh giá trên val ở cỡ suy luận (chia ảnh cho các GPU rồi gộp)
        raw_model.eval()
        set_sizes(False)
        shard = val_coco["images"][rank::world]
        dets, _ = predict_frcnn(raw_model, shard, [st.image_path(im) for im in shard], batch=4, workers=args.workers,
                                amp=use_amp, to_orig=False)
        raw_model.train()
        if ddp:
            gathered = [None] * world
            dist.all_gather_object(gathered, dets)
            dets = [d for g in gathered for d in g]
        if rank == 0:
            m = coco_metrics(val_coco, dets)
            cur = m[args.select_metric]
            is_best = cur > best_m
            best_m = max(best_m, cur)
            ep_min = (time.time() - t0) / 60
            run.log({"val/AP": m["AP"], "val/AP50": m["AP50"], "val/AP75": m["AP75"], "val/AR100": m["AR100"],
                     "val/R50": m["R50"], f"val/best_{args.select_metric}": best_m, "epoch": epoch + 1,
                     "time/epoch_min": ep_min, "trainer/step": it_global})
            print(f"== epoch {epoch + 1}/{n_epochs}: val AP {m['AP']:.2f} AP50 {m['AP50']:.2f} R50 {m['R50']:.2f} "
                  f"(best {args.select_metric} {best_m:.2f}), {ep_min:.1f} phút")
            ck = {"model": raw_model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                  "best_metric": best_m, "select_metric": args.select_metric, "args": vars(args), "wandb_run_id": run.id,
                  "n_epochs": n_epochs, "lr_steps": lr_steps, "bpg": bpg, "world": world, "lr": lr, **meta}
            torch.save(ck, out / "last.pth")
            if is_best:
                torch.save({"model": raw_model.state_dict(), "epoch": epoch, "val": m, "val_AP": m["AP"], **meta},
                           out / "best.pth")
            stopped = past_deadline(margin_s=1.2 * ep_min * 60) and epoch + 1 < n_epochs
            if throttle.due(force=stopped or epoch + 1 == n_epochs):
                throttle.done(upload_ckpt([out / "last.pth", out / "best.pth"], args.ckpt_name,
                                          {"epoch": epoch + 1, "epochs": n_epochs, "wandb_run_id": run.id, "batch_per_gpu": bpg,
                                           f"best_val_{args.select_metric}": best_m}, run=run,
                                          wait=stopped or epoch + 1 == n_epochs))
        if ddp:
            flag = [stopped]
            dist.broadcast_object_list(flag, 0)
            stopped = flag[0]
        if stopped:
            if rank == 0:
                (out / "STOPPED_BY_DEADLINE").write_text(str(epoch + 1))
                print(f"[deadline] dừng sau epoch {epoch + 1} — epoch kế tiếp không kịp trong phiên này.")
            break
        epoch += 1
    if rank == 0:
        run.finish()
    if ddp:
        dist.destroy_process_group()


# ============================================================================ 8. Recall: thước đo chính cho bài toán cứu hộ (v3)
# AP gộp precision và recall trên mọi ngưỡng điểm. Với cứu hộ, câu hỏi thực tế là: ở một ngưỡng cố định chọn trên val,
# tìm được bao nhiêu % người trên test, và đổi lại có bao nhiêu báo động giả mỗi ảnh (FPPI). Mục này tính các số đó bằng
# chính phép ghép box của pycocotools (cùng luật iscrowd/vùng bỏ qua như AP), nên so được trực tiếp với AP50/R50.

FPPI_POINTS = (0.01, 0.1, 1.0)
RECALL_AT_PRECISION = 0.90  # "Recall tại precision 0,90" trong đề cương
PRECISION_AT_RECALL = 0.90
RECALL_IOUS = (0.5, 0.3)  # IoU 0,3: người tí hon lệch 2 px đã rớt IoU 0,5; với cứu hộ "đúng chỗ" là đủ


def _match_arrays(gt: dict, dets: list[dict], iou: float = 0.5, img_ids=None, ignore=None) -> dict:
    """Ghép dự đoán với GT một lần (pycocotools, maxDets 100, vùng diện tích 'all'). Trả về điểm của từng dự đoán (giảm dần),
    cờ TP/FP của dự đoán, và với từng box GT được tính: điểm cao nhất của dự đoán đã ghép với nó (-1 = không ghép được)."""
    ids = sorted(set(img_ids) if img_ids is not None else {im["id"] for im in gt["images"]})
    out = {"scores": np.zeros(0), "tp": np.zeros(0, bool), "fp": np.zeros(0, bool), "n_img": len(ids),
           "gt_ids": [], "gt_score": np.zeros(0)}
    E = _evaluator(gt, dets, img_ids, ignore)
    if E is None:
        g = _with_ignore(gt, ignore)
        keep = set(ids)
        out["gt_ids"] = [a["id"] for a in g["annotations"] if a["image_id"] in keep and not a.get("iscrowd")]
        out["gt_score"] = -np.ones(len(out["gt_ids"]))
        return out
    E.params.iouThrs = np.array([float(iou)])
    E.params.maxDets = [100]
    E.params.areaRng, E.params.areaRngLbl = [[0, 1e10]], ["all"]
    with _quiet():
        E.evaluate()
    sc, tp, fp, gid, gsc = [], [], [], [], []
    for e in E.evalImgs:
        if e is None:
            continue
        s = np.asarray(e["dtScores"], dtype=float)
        if s.size:
            m = np.asarray(e["dtMatches"])[0] > 0
            ig = np.asarray(e["dtIgnore"])[0].astype(bool)
            sc.append(s)
            tp.append(m & ~ig)
            fp.append(~m & ~ig)
        score_of = dict(zip(e["dtIds"], s.tolist()))
        for g_id, mt, gi in zip(e["gtIds"], np.asarray(e["gtMatches"]).reshape(1, -1)[0], e["gtIgnore"]):
            if not gi:
                gid.append(g_id)
                gsc.append(score_of.get(int(mt), -1.0) if mt > 0 else -1.0)
    if sc:
        s = np.concatenate(sc)
        order = np.argsort(-s, kind="mergesort")
        out.update(scores=s[order], tp=np.concatenate(tp)[order], fp=np.concatenate(fp)[order])
    out.update(gt_ids=gid, gt_score=np.asarray(gsc, dtype=float))
    return out


def _curve(m: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(recall, precision, fppi) sau mỗi dự đoán, theo điểm giảm dần (bỏ dự đoán rơi vào vùng bỏ qua)."""
    keep = m["tp"] | m["fp"]
    tp, fp = m["tp"][keep].cumsum(), m["fp"][keep].cumsum()
    n_pos = max(1, len(m["gt_ids"]))
    return tp / n_pos, tp / np.maximum(1, tp + fp), fp / max(1, m["n_img"])


def _lamr(rec: np.ndarray, fppi: np.ndarray) -> float:
    """Log-average miss rate trên 9 điểm FPPI từ 1e-2 đến 1 (cách đo của Caltech Pedestrian), càng thấp càng tốt."""
    mrs = []
    for r in np.logspace(-2.0, 0.0, 9):
        j = np.where(fppi <= r)[0]
        mrs.append(1.0 - rec[j[-1]] if j.size else 1.0)
    return float(np.exp(np.mean(np.log(np.maximum(1e-10, mrs)))))


def _at_thr(m: dict, thr: float) -> dict:
    keep = (m["tp"] | m["fp"]) & (m["scores"] >= thr)
    n_tp, n_fp, n_pos = int(m["tp"][keep].sum()), int(m["fp"][keep].sum()), len(m["gt_ids"])
    return {"recall": round(100 * n_tp / max(1, n_pos), 2), "precision": round(100 * n_tp / max(1, n_tp + n_fp), 2),
            "fppi": round(n_fp / max(1, m["n_img"]), 4), "n_tp": n_tp, "n_fp": n_fp, "n_miss": n_pos - n_tp, "n_gt": n_pos}


def recall_report(gt: dict, dets: list[dict], *, thr: float | None = None, ious=RECALL_IOUS, img_ids=None,
                  ignore=None) -> dict:
    """Theo từng IoU: recall lớn nhất (mọi ngưỡng), recall ở FPPI 0,01/0,1/1, LAMR; nếu có thr: recall, precision, FPPI
    tại đúng ngưỡng đó. Số phần trăm, trừ fppi (số báo động giả trung bình mỗi ảnh)."""
    out = {}
    for iou in ious:
        m = _match_arrays(gt, dets, iou, img_ids, ignore)
        rec, prec, fppi = _curve(m)
        d = {"max_recall": round(100 * float(rec[-1]), 2) if rec.size else 0.0, "n_gt": len(m["gt_ids"]),
             "n_img": m["n_img"]}
        # Recall tại precision 0,90 (đề cương nghiên cứu): recall lớn nhất trên mọi ngưỡng mà precision còn >= 0,90.
        # Ngược lại, precision khi đã tìm được 90 % người (0 nếu model không đạt recall 90 %).
        ok = np.where(prec >= RECALL_AT_PRECISION)[0]
        d[f"R@P{round(100 * RECALL_AT_PRECISION)}"] = round(100 * float(rec[ok].max()), 2) if ok.size else 0.0
        hit = np.where(rec >= PRECISION_AT_RECALL)[0]
        d[f"P@R{round(100 * PRECISION_AT_RECALL)}"] = round(100 * float(prec[hit[0]:].max()), 2) if hit.size else 0.0
        for f in FPPI_POINTS:
            j = np.where(fppi <= f)[0]
            d[f"R@FPPI{f:g}"] = round(100 * float(rec[j[-1]]), 2) if j.size else 0.0
        d["LAMR"] = round(100 * _lamr(rec, fppi), 2) if rec.size else 100.0
        if thr is not None:
            d["at_thr"] = {"thr": round(float(thr), 5), **_at_thr(m, thr)}
        out[f"iou{round(100 * iou)}"] = d
    return out


def calibrate_threshold(gt_val: dict, dets_val: list[dict], *, target_recall: float = 0.9, iou: float = 0.5,
                        beta: float = 2.0) -> dict:
    """Chọn ngưỡng điểm trên VAL (không nhìn test). Quy tắc: ngưỡng cao nhất còn đạt recall >= target_recall; nếu model không
    đạt nổi mức đó ở mọi ngưỡng thì lấy ngưỡng tối đa F2 (F-beta, beta 2: coi recall nặng gấp 4 lần precision).
    Áp nguyên ngưỡng này lên test để báo recall/precision/FPPI ở một điểm vận hành cố định."""
    m = _match_arrays(gt_val, dets_val, iou)
    keep = m["tp"] | m["fp"]
    s = m["scores"][keep]
    rec, prec, fppi = _curve(m)
    if not s.size:  # model không ra dự đoán nào trên val: vẫn trả đủ khoá để notebook in và ghi được
        z = _at_thr(m, 0.001)
        return {"thr_op": 0.001, "rule": "no_dets", "target_recall": target_recall, "iou": iou, "thr_f2": 0.001,
                "val_at_op": z, "val_at_f2": z, "val_max_recall": 0.0, "val_n_img": m["n_img"]}
    b2 = beta * beta
    fb = (1 + b2) * prec * rec / np.maximum(1e-12, b2 * prec + rec)
    i_fb = int(np.argmax(fb))
    hit = np.where(rec >= target_recall)[0]
    thr_fb = float(s[i_fb])
    if hit.size:
        thr_op, rule = float(s[hit[0]]), f"recall>={target_recall:g}"
    else:
        thr_op, rule = thr_fb, f"F{beta:g} max (val không đạt recall {target_recall:g}; tối đa {100 * rec[-1]:.1f}%)"
    return {"thr_op": round(thr_op, 5), "rule": rule, "target_recall": target_recall, "iou": iou,
            "thr_f2": round(thr_fb, 5), "val_at_op": _at_thr(m, thr_op), "val_at_f2": _at_thr(m, thr_fb),
            "val_max_recall": round(100 * float(rec[-1]), 2), "val_n_img": m["n_img"]}


def recall_cells(gt: dict, dets: list[dict], dataset: str, thr: float, iou: float = 0.5) -> dict:
    """Recall tại ngưỡng vận hành, tách theo mức che khuất, tư thế (FP), độ cao và cỡ người (NOMAD).
    Một người được tính là "tìm thấy" nếu có dự đoán điểm >= thr ghép được với họ (ghép một lần trên toàn tập, như AP)."""
    m = _match_arrays(gt, dets, iou)
    found = dict(zip(m["gt_ids"], m["gt_score"] >= thr))
    ann = {a["id"]: a for a in gt["annotations"]}
    img = {im["id"]: im for im in gt["images"]}

    def cell(pred) -> dict:
        ids = [i for i in found if pred(ann[i])]
        return {"recall": round(100 * float(np.mean([found[i] for i in ids])), 2) if ids else None, "n_gt": len(ids)}

    out = {"thr": thr, "iou": iou, "overall": cell(lambda a: True),
           "by_vis": {L: cell(lambda a, L=L: a.get("vis") == L) for L in VIS_LEVELS}}
    if dataset == "fp":
        poses = sorted({a.get("pose") for a in gt["annotations"] if a.get("pose")})
        out["by_pose"] = {p: cell(lambda a, p=p: a.get("pose") == p) for p in poses}
    if dataset == "nomad":
        dists = sorted({im.get("distance_m") for im in gt["images"] if im.get("distance_m") is not None})
        out["by_distance"] = {d: cell(lambda a, d=d: img[a["image_id"]].get("distance_m") == d) for d in dists}
        ks = {round(min(1.0, IMG_SIDE / max(im["width"], im["height"])), 6) for im in gt["images"]}
        if len(ks) == 1:
            k = ks.pop()
            out["by_size"] = {lbl: cell(lambda a, lo=lo, hi=hi: (lo / k) ** 2 <= a["bbox"][2] * a["bbox"][3] < (hi / k) ** 2)
                              for lbl, lo, hi in SIZE_BINS}
    return out


def print_recall(rep: dict) -> None:
    r = rep.get("recall") or {}
    for key, d in r.items():
        line = (f"   Recall IoU {key[3:]}: tối đa {d['max_recall']}%, " +
                ", ".join(f"{k} {d[k]}%" for k in d if k.startswith(("R@FPPI", "R@P", "P@R"))) + f", LAMR {d['LAMR']}%")
        if d.get("at_thr"):
            t = d["at_thr"]
            line += (f" | tại ngưỡng {t['thr']}: recall {t['recall']}%, precision {t['precision']}%, "
                     f"{t['fppi']} báo động giả/ảnh, bỏ sót {t['n_miss']}/{t['n_gt']} người")
        print(line)
    c = rep.get("recall_cells")
    if c:
        print(f"   Recall tại ngưỡng {c['thr']} theo che khuất:", {L: v["recall"] for L, v in c["by_vis"].items()})
        for k, lbl in (("by_pose", "tư thế"), ("by_distance", "độ cao"), ("by_size", "cỡ người (số box)")):
            if c.get(k):
                print(f"   Recall tại ngưỡng theo {lbl}:", {x: (v["recall"], v["n_gt"]) for x, v in c[k].items()})


def flat_recall(rep: dict) -> dict:
    out = {}
    for key, d in (rep.get("recall") or {}).items():
        for k, v in d.items():
            if k == "at_thr":
                out.update({f"test/{key}/op_{kk}": vv for kk, vv in v.items()})
            elif k not in ("n_gt", "n_img"):
                out[f"test/{key}/{k}"] = v
    c = rep.get("recall_cells") or {}
    for grp in ("by_vis", "by_pose", "by_distance", "by_size"):
        for x, v in (c.get(grp) or {}).items():
            if v["recall"] is not None:
                out[f"test/op_recall/{grp[3:]}_{safe_name(str(x))}"] = v["recall"]
    return out


# ============================================================================ 9. YOLO v3: cắt ô NOMAD, chọn checkpoint theo AP50, đo tốc độ và bộ nhớ
# Cấu hình truyền qua biến môi trường vì Ultralytics chạy DDP bằng một tiến trình con: lớp trainer được đóng gói theo tên
# (fa26_common.FA26DetectionTrainer) và các tiến trình con thừa hưởng biến môi trường, còn tham số lạ trong args bị từ chối.
#   FA26_FITNESS     ap50 (mặc định) | ap: metric chọn best.pt (Ultralytics mặc định chỉ dùng mAP50-95)
#   FA26_CROP        0 = tắt; N > 0: mỗi ảnh train là một ô N x N cắt ở độ phân giải gốc của ảnh đã stage (không thu nhỏ)
#   FA26_CROP_POS    xác suất ô cắt chứa trọn một người chọn ngẫu nhiên (còn lại cắt ngẫu nhiên, có thể là nền)
#   FA26_VAL_IMGSZ   cỡ ảnh val khi chọn checkpoint (crop: val trên ảnh nguyên ở cỡ suy luận thật)
#   FA26_PROBE       1 = lần chạy thử đo tốc độ/bộ nhớ: bỏ val và bước val cuối
#   FA26_HN_JSON     (v5) file mẫu âm khó NOMAD (mine_hard_negatives, mục 11); rỗng = tắt
#   FA26_HN_P        (v5) ảnh có mẫu âm khó: tỉ lệ ô cắt ngẫu nhiên (phần 1 - FA26_CROP_POS) được đặt trùm một mẫu âm
#   FA26_FP_FRAC     (v5) bộ gộp: mỗi epoch chỉ lấy tỉ lệ này ảnh FP (khác nhau mỗi epoch, xoay vòng hết ảnh FP), ảnh NOMAD
#                    lấy hết; 1 = như v4 (mọi ảnh mỗi epoch)
#   FA26_NWD         (28/10) JSON {"C": 16, "s_half": 16}: trộn NWD vào gán nhãn (TAL) và loss box, trọng số theo cỡ box GT
#                    (nwd_patch); rỗng = tắt, Ultralytics y nguyên

YOLO_FITNESS = {"ap50": (0.0, 0.0, 1.0, 0.0), "ap": (0.0, 0.0, 0.0, 1.0)}  # trọng số [P, R, mAP50, mAP50-95]
_ALT_RE = re.compile(r"_a(\d+)_")   # độ cao trong tên ảnh NOMAD (Actor001_a10_f0001.jpg)


def nwd_xyxy(b1, b2, C: float):
    """Normalized Gaussian Wasserstein Distance (Wang và cộng sự 2021, arXiv 2110.13389) giữa từng cặp box xyxy cùng hình
    dạng (..., 4), cùng đơn vị pixel: exp(-W2 / C), W2² = lệch tâm² + ((w1 - w2) / 2)² + ((h1 - h2) / 2)². Trong [0, 1]."""
    import torch

    b1, b2 = b1.float(), b2.float()   # FP32 kể cả khi train AMP (căn gần 0)
    c1, c2 = (b1[..., :2] + b1[..., 2:]) / 2, (b2[..., :2] + b2[..., 2:]) / 2
    wh1, wh2 = (b1[..., 2:] - b1[..., :2]).clamp(min=0), (b2[..., 2:] - b2[..., :2]).clamp(min=0)
    w2 = ((c1 - c2) ** 2).sum(-1) + (((wh1 - wh2) / 2) ** 2).sum(-1)
    return torch.exp(-torch.sqrt(w2 + 1e-7) / C)


def nwd_weight(gt_xyxy, s_half: float):
    """Tỉ lệ NWD khi trộn với CIoU, theo cỡ box GT s = căn(w*h) px: 0,5^(s / s_half). s_half 16: 8 px 0,71, 16 px 0,5,
    32 px 0,25, 64 px 0,06, 124 px (người FP trung vị) 0,005: box to gần như giữ CIoU như Ultralytics."""
    wh = (gt_xyxy[..., 2:] - gt_xyxy[..., :2]).float().clamp(min=0)
    return 0.5 ** (wh.prod(-1).sqrt() / s_half)


def nwd_patch(cfg: dict | None) -> bool:
    """28/10: trộn NWD vào Ultralytics cho box nhỏ (cfg {"C": px, "s_half": px}; None = trả lại nguyên bản).
    - Gán nhãn (TaskAlignedAssigner.iou_calculation, cả nhánh one-to-many và one-to-one của YOLO26): độ khớp
      (1 - r) * CIoU + r * NWD, r = nwd_weight(GT). Độ khớp này vào điểm align (score^a * khớp^6) và nhãn điểm mềm.
    - Loss box (BboxLoss): (1 - r) * (1 - CIoU) + r * (1 - NWD), cùng trọng số như CIoU của Ultralytics; DFL/L1 không đổi.
    r = 0 thì cho đúng số của Ultralytics (kiểm ở test_nwd). Vá theo lớp, trong mọi tiến trình train (trainer gọi lúc khởi tạo).
    Trả về True nếu đang bật."""
    from ultralytics.utils import loss as _L
    from ultralytics.utils import tal as _T
    from ultralytics.utils.metrics import bbox_iou

    A, B = _T.TaskAlignedAssigner, _L.BboxLoss
    if not hasattr(A, "_fa26_orig_iou"):
        A._fa26_orig_iou, B._fa26_orig_fwd = A.iou_calculation, B.forward
    if not cfg:
        A.iou_calculation, B.forward = A._fa26_orig_iou, B._fa26_orig_fwd
        return False
    C, s_half = float(cfg["C"]), float(cfg["s_half"])
    orig_iou, orig_fwd = A._fa26_orig_iou, B._fa26_orig_fwd

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        ov = orig_iou(self, gt_bboxes, pd_bboxes)
        r = nwd_weight(gt_bboxes, s_half).to(ov.dtype)
        return ((1 - r) * ov + r * nwd_xyxy(gt_bboxes, pd_bboxes, C).to(ov.dtype)).clamp_(0, 1)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask,
                imgsz, stride):
        loss_iou, loss_dfl = orig_fwd(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                      target_scores_sum, fg_mask, imgsz, stride)
        idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[idx].sum(-1)
        pb, tb = pred_bboxes[idx], target_bboxes[idx]   # đơn vị ô lưới của từng tầng
        st = stride[idx[1]].view(-1, 1)                 # stride_tensor (số anchor, 1) -> pixel
        ciou = bbox_iou(pb, tb, xywh=False, CIoU=True).squeeze(-1)
        r = nwd_weight(tb * st, s_half)
        extra = (r * (ciou - nwd_xyxy(pb * st, tb * st, C)) * weight).sum() / target_scores_sum
        return loss_iou + extra, loss_dfl

    A.iou_calculation, B.forward = iou_calculation, forward
    return True


def _env_int(k: str, d: int = 0) -> int:
    v = os.environ.get(k)
    return int(v) if v not in (None, "") else d


def _env_float(k: str, d: float = 0.0) -> float:
    v = os.environ.get(k)
    return float(v) if v not in (None, "") else d


def _yolo_stats_batch_end(trainer) -> None:
    st = trainer.__dict__.setdefault("_fa26", {"t": [], "n": 0})
    st["n"] += 1
    st["t"].append(time.time())


def _diverge_guard_batch_end(trainer) -> None:
    """28/10 (run S gãy ở bước ~3.300 epoch 1: cls 2,1 -> hàng trăm, không NaN): dừng train khi loss cls vọt lên, để không
    tốn GPU cho cả epoch hỏng và không đẩy checkpoint hỏng lên wandb. FA26_DIVERGE = {"window": W, "ratio": a, "add": b,
    "skip": k}: cls trung bình mỗi W bước (từng GPU); bỏ k cửa sổ đầu của mỗi phiên; cửa sổ nào > max(a * thấp nhất,
    thấp nhất + b) (hoặc quá nửa số bước không hữu hạn) thì ghi FA26_DIVERGED.json vào thư mục run và dừng hẳn (RuntimeError).
    Chẩn đoán (28/10): "max_steps": N thì tới bước N mà chưa phân kỳ, mỗi GPU ghi FA26_DIAG_OK_rank<r>.json rồi dừng (RuntimeError có
    "[FA26] DIAG"); cả hai file có "windows" = cls trung bình của mọi cửa sổ."""
    cfg = json.loads(os.environ.get("FA26_DIVERGE") or "null")
    li = trainer.loss_items
    if not cfg or li is None:
        return
    st = trainer.__dict__.setdefault("_fa26_dg", {"s": 0.0, "n": 0, "bad": 0, "k": 0, "w": 0, "best": None, "hist": [],
                                                  "all": []})
    names = list(li) if isinstance(li, dict) else []
    vals = list(li.values()) if isinstance(li, dict) else list(li)
    j = next((i for i, n in enumerate(names) if "cls" in str(n)), 1)
    v = float(vals[j])
    if math.isfinite(v):
        st["s"], st["n"] = st["s"] + v, st["n"] + 1
    else:
        st["bad"] += 1
    st["k"] += 1
    W = int(cfg.get("window", 300))
    if st["k"] % W:
        return
    m = st["s"] / st["n"] if st["n"] else float("inf")
    nonfinite = st["bad"] > W // 2
    st.update(s=0.0, n=0, bad=0, w=st["w"] + 1)
    st["hist"] = (st["hist"] + [round(m, 3)])[-12:]
    st["all"].append(round(m, 3))
    rank = int(os.environ.get("RANK", -1))
    if st["w"] <= int(cfg.get("skip", 2)):
        return
    best = m if st["best"] is None else min(st["best"], m)
    st["best"] = best
    lim = max(float(cfg.get("ratio", 2.5)) * best, best + float(cfg.get("add", 3.0)))
    if m > lim or nonfinite or (cfg.get("max_steps") and st["k"] >= int(cfg["max_steps"])):
        rec = {"epoch": trainer.epoch + 1, "rank": rank, "steps_this_session": st["k"], "window_mean_cls": m,
               "best_window_mean_cls": best, "limit": lim, "nonfinite": nonfinite, "last_windows": st["hist"],
               "lr": [round(float(g["lr"]), 6) for g in trainer.optimizer.param_groups], "time": time.strftime("%H:%M:%S"),
               "window": W, "windows": st["all"], "diverged": bool(m > lim or nonfinite)}
        fn = "FA26_DIVERGED.json" if rec["diverged"] else f"FA26_DIAG_OK_rank{max(rank, 0)}.json"
        try:
            (Path(trainer.save_dir) / fn).write_text(json.dumps(rec, indent=1))
        except OSError:
            pass
        if not rec["diverged"] and rank != -1:   # đủ bước: cả hai GPU tới cùng bước, chờ nhau ghi xong rồi mới dừng
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist.barrier()
        msg = (f"[FA26] LOSS PHÂN KỲ ở epoch {rec['epoch']} (GPU {rank}): cls trung bình {W} bước gần nhất {m:.3g}, thấp nhất "
               f"{best:.3g}, ngưỡng {lim:.3g}; các cửa sổ gần nhất {st['hist']}. Dừng train để không tốn GPU; checkpoint epoch "
               f"này KHÔNG được đẩy lên wandb.")
        if not rec["diverged"]:
            msg = f"[FA26] DIAG: đủ {st['k']} bước, chưa phân kỳ (cls thấp nhất {best:.3g}, gần nhất {m:.3g}); dừng biến thể này."
        print(msg, flush=True)
        raise RuntimeError(msg)


def _fp_subset_epoch_start(trainer) -> None:
    """Báo số epoch cho bộ lấy mẫu FP (1 GPU: Ultralytics chỉ gọi set_epoch khi chạy DDP)."""
    sm = getattr(getattr(trainer, "train_loader", None), "sampler", None)
    if hasattr(sm, "fa26_fp_frac"):
        sm.set_epoch(trainer.epoch)


def _yolo_stats_epoch_end(trainer) -> None:
    """Mỗi rank ghi fa26_stats_rank{r}.json: ảnh/giây (bỏ 20 batch đầu), bộ nhớ GPU lớn nhất, thời gian epoch."""
    import torch

    st = trainer.__dict__.get("_fa26") or {"t": [], "n": 0}
    t = st["t"][20:] if len(st["t"]) > 40 else st["t"]
    per_rank = max(1, trainer.batch_size // max(1, trainer.world_size))
    img_s = (len(t) - 1) * per_rank * max(1, trainer.world_size) / (t[-1] - t[0]) if len(t) > 1 else None
    rank = int(os.environ.get("RANK", -1))
    rec = {"epoch": trainer.epoch + 1, "batches": st["n"], "img_per_s_total": img_s, "batch_total": trainer.batch_size,
           "world": trainer.world_size, "imgsz": trainer.args.imgsz, "time": time.strftime("%H:%M:%S")}
    if torch.cuda.is_available():
        dev = torch.cuda.current_device()
        tot = torch.cuda.get_device_properties(dev).total_memory
        rec.update(max_reserved_gb=round(torch.cuda.max_memory_reserved(dev) / 2**30, 2),
                   max_alloc_gb=round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                   total_gb=round(tot / 2**30, 2), frac_reserved=round(torch.cuda.max_memory_reserved(dev) / tot, 3))
    f = Path(trainer.save_dir) / f"fa26_stats_rank{max(rank, 0)}.json"
    hist = load_json(f) if f.exists() else []
    save_json(hist + [rec], f)
    st["t"], st["n"] = [], 0


def _build_yolo_classes():
    from copy import copy as _copy
    from copy import deepcopy

    import cv2

    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import get_split_fraction
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import RANK as _RANK
    from ultralytics.utils import colorstr
    from ultralytics.utils.patches import imread
    from ultralytics.utils.torch_utils import torch_distributed_zero_first, unwrap_model
    import torch

    class SourceSubsetSampler(torch.utils.data.Sampler):
        """v5, bộ gộp: mỗi epoch = mọi ảnh NOMAD + `frac` ảnh FP, xáo trộn, chia đều cho các GPU (như DistributedSampler).
        Ảnh FP lấy lần lượt trên một chuỗi hoán vị nối tiếp nhau, nên sau khoảng 1/frac epoch mọi ảnh FP đều đã được dùng
        (không ảnh nào bị bỏ hay lặp sớm; ở chỗ nối hai hoán vị, ảnh đã có trong epoch đang lấy được dời sang epoch sau).
        Thứ tự chỉ phụ thuộc seed và số epoch, giống nhau ở mọi GPU và khi train tiếp ở phiên sau.
        repeat (27/10): mỗi ảnh có mẫu âm khó được duyệt thêm `repeat` lần mỗi epoch dưới chỉ số ảo i + N*r (N = số ảnh);
        CropYOLODataset hiểu chỉ số >= N là "lần duyệt thêm": cùng ảnh i, ô cắt đặt trùm một mẫu âm khó."""

        def __init__(self, dataset, frac: float, rank: int = -1, world: int = 1, seed: int = 0, src: str = "fp",
                     repeat: int = 0):
            names = [Path(f).name for f in dataset.im_files]
            self.sub = np.array([i for i, n in enumerate(names) if n.startswith(f"{src}__")], dtype=np.int64)
            self.rest = np.array([i for i, n in enumerate(names) if not n.startswith(f"{src}__")], dtype=np.int64)
            if not len(self.sub) and frac < 1:
                raise ValueError(f"FA26_FP_FRAC < 1 nhưng không có ảnh train tiền tố {src}__ (chỉ dùng cho bộ gộp)")
            self.fa26_fp_frac = float(frac)
            self.k = min(len(self.sub), max(1, int(round(frac * len(self.sub))))) if len(self.sub) else 0
            hn = getattr(dataset, "hn", None) or {}
            self.hn_idx = np.array([i for i, n in enumerate(names) if n in hn], dtype=np.int64)
            if repeat > 0 and not len(self.hn_idx):
                raise ValueError("FA26_HN_REPEAT > 0 nhưng không ảnh train nào có mẫu âm khó (thiếu FA26_HN_JSON?)")
            self.extra = np.concatenate([self.hn_idx + len(names) * r for r in range(1, int(repeat) + 1)]) if repeat > 0 \
                else np.zeros(0, dtype=np.int64)
            self.rank, self.world, self.seed, self.epoch = max(rank, 0), max(world, 1), int(seed), 0
            self.n = math.ceil((len(self.rest) + self.k + len(self.extra)) / self.world)
            self._hist, self._j, self._pos, self._pend, self._pj = [], 0, 0, [], (None, None)

        def set_epoch(self, epoch: int) -> None:
            # DataLoader tạo lượt duyệt của epoch sau trước khi trainer gọi set_epoch: giữ số lớn hơn để không lặp lượt
            self.epoch = max(self.epoch, int(epoch))

        def __len__(self) -> int:
            return self.n

        def _perm(self, j: int) -> np.ndarray:
            if self._pj[0] != j:
                self._pj = (j, np.random.default_rng([self.seed, 11, j]).permutation(len(self.sub)))
            return self._pj[1]

        def _take_sub(self, e: int) -> np.ndarray:
            while len(self._hist) <= e:   # dựng lần lượt từ epoch 0: kết quả của epoch e luôn như nhau
                out, seen = list(self._pend), set(self._pend)
                self._pend = []
                while len(out) < self.k:
                    if self._pos >= len(self.sub):
                        self._j, self._pos = self._j + 1, 0
                    x = int(self._perm(self._j)[self._pos])
                    self._pos += 1
                    if x in seen:
                        self._pend.append(x)
                    else:
                        out.append(x)
                        seen.add(x)
                self._hist.append(np.asarray(out, dtype=np.int64))
            return self.sub[self._hist[e]]

        def __iter__(self):
            e = self.epoch
            self.epoch += 1
            idx = np.concatenate([self.rest, self._take_sub(e) if self.k else np.zeros(0, dtype=np.int64), self.extra])
            np.random.default_rng([self.seed, 13, e]).shuffle(idx)
            total = self.n * self.world
            idx = np.concatenate([idx, idx[:total - len(idx)]])   # đệm cho chia hết số GPU (như DistributedSampler)
            return iter(idx[self.rank:total:self.world].tolist())

    def _subset_loader(dataset, batch: int, workers: int, rank: int, world: int, frac: float, seed: int, repeat: int = 0):
        """Như ultralytics.data.build_dataloader (train), thay bộ lấy mẫu bằng SourceSubsetSampler."""
        from ultralytics.data.build import InfiniteDataLoader, seed_worker

        sampler = SourceSubsetSampler(dataset, frac, rank=rank, world=world, seed=seed, repeat=repeat)
        nd = torch.cuda.device_count()
        nw = min(os.cpu_count() // max(nd, 1), workers)
        g = torch.Generator()
        g.manual_seed((6148914691236517205 + max(rank, 0) + seed) % (1 << 64))
        if rank in (-1, 0):
            print(f"[v5] mỗi epoch: {len(sampler.rest)} ảnh NOMAD + {sampler.k}/{len(sampler.sub)} ảnh FP "
                  f"(FA26_FP_FRAC {frac}) + {len(sampler.extra)} lượt thêm ảnh có mẫu âm khó ({len(sampler.hn_idx)} ảnh x "
                  f"FA26_HN_REPEAT {repeat}) = {len(sampler.rest) + sampler.k + len(sampler.extra)} lượt")
        return InfiniteDataLoader(dataset=dataset, batch_size=batch, shuffle=False, num_workers=nw, sampler=sampler,
                                  prefetch_factor=4 if nw > 0 else None, pin_memory=nd > 0,
                                  collate_fn=getattr(dataset, "collate_fn", None), worker_init_fn=seed_worker, generator=g,
                                  drop_last=False)

    class CropYOLODataset(YOLODataset):
        """Train: mỗi lần nạp ảnh lấy một ô crop x crop ở độ phân giải gốc (không thu nhỏ ảnh nguyên về imgsz như Ultralytics).
        Với xác suất p_pos ô chứa trọn một người chọn ngẫu nhiên, còn lại cắt ngẫu nhiên. Box bị mép ô cắt: giữ phần còn
        thấy theo keep_clipped_box (>= 10 % diện tích; cạnh >= 1 px sau khi phóng, cạnh bị cắt >= 2 px), như nhãn "chỉ phần
        nhìn thấy" của hai bộ. Mosaic/affine/HSV/lật của Ultralytics chạy bình thường trên các ô này.
        zoom = (lo, hi): phóng to ô cắt z lần (z log-đều trong [lo, hi]): cắt cửa sổ crop/z ở ảnh gốc rồi phóng lên cạnh crop,
        người tí hon của NOMAD to lên z lần. Bộ gộp: dict theo nguồn {"fp": (1, 1), "nomad": (1, 2)}, nguồn đọc từ tiền tố
        tên ảnh ("nomad__..." do build_yolo_dataset đặt). 28/10: thêm khoá "<nguồn>@<độ cao>" (vd. "nomad@10": (0.5, 1),
        độ cao đọc từ "_a10_" trong tên ảnh NOMAD) cho riêng ảnh ở độ cao đó; z < 1 là thu nhỏ (cửa sổ tối đa cả ảnh).
        hn (v5): {tên ảnh: [[x0, y0, x1, y1] chuẩn hoá 0..1, ...]} mẫu âm khó; ảnh có mẫu âm thì trong phần ô cắt ngẫu nhiên,
        tỉ lệ p_hn ô được đặt trùm một mẫu âm chọn ngẫu nhiên (model học rằng vật đó là nền). Ảnh không có mẫu âm: như v4.
        Chỉ số index >= N (SourceSubsetSampler, FA26_HN_REPEAT): lần duyệt thêm ảnh index % N, ô cắt luôn trùm một mẫu âm khó
        (cắt lại, không dùng ô còn trong bộ đệm mosaic). Mosaic vẫn chọn 3 ảnh còn lại như thường."""

        def __init__(self, *a, crop: int = 960, p_pos: float = 0.5, min_keep: float = 0.1, zoom=None, hn=None,
                     p_hn: float = 0.5, **k):
            self.crop, self.p_pos, self.min_keep = int(crop), float(p_pos), float(min_keep)
            self.zoom = zoom or (1.0, 1.0)
            self.hn, self.p_hn = hn or {}, float(p_hn)
            self._force_hn = False
            self._win: dict[int, tuple[int, int, int, int, int, int]] = {}
            super().__init__(*a, **k)
            if self.cache:
                raise ValueError("FA26_CROP cần cache=False: cache sẽ giữ cố định một ô cắt cho mỗi ảnh")
            if self.hn and _RANK in (-1, 0):
                n = sum(1 for f in self.im_files if Path(f).name in self.hn)
                print(f"[v5] mẫu âm khó: {n}/{len(self.im_files)} ảnh train có mẫu âm "
                      f"({sum(len(self.hn[Path(f).name]) for f in self.im_files if Path(f).name in self.hn)} box), p_hn {self.p_hn}")
                if not n:
                    raise ValueError("FA26_HN_JSON không khớp tên ảnh train nào: sai file mẫu âm hoặc sai bộ dữ liệu")

        @staticmethod
        def _cover(x0b: float, y0b: float, x1b: float, y1b: float, w0: int, h0: int, cw: int, ch: int) -> tuple[int, int]:
            """Góc ô cắt cw x ch ngẫu nhiên chứa trọn box (x0b..y1b, px); box to hơn ô thì đặt ô giữa box."""
            lo_x, hi_x = max(0.0, x1b - cw), min(x0b, float(w0 - cw))
            lo_y, hi_y = max(0.0, y1b - ch), min(y0b, float(h0 - ch))
            if lo_x > hi_x:  # người rộng hơn ô cắt: đặt giữa
                lo_x = hi_x = min(max(0.0, (x0b + x1b - cw) / 2), float(w0 - cw))
            if lo_y > hi_y:
                lo_y = hi_y = min(max(0.0, (y0b + y1b - ch) / 2), float(h0 - ch))
            return int(round(random.uniform(lo_x, hi_x))), int(round(random.uniform(lo_y, hi_y)))

        def _pick(self, i: int, w0: int, h0: int, cw: int, ch: int) -> tuple[int, int]:
            b = self.labels[i]["bboxes"]
            hn = self.hn.get(Path(self.im_files[i]).name) if self.hn else None
            if self._force_hn and hn:   # lần duyệt thêm (FA26_HN_REPEAT): ô cắt trùm một mẫu âm khó
                x0b, y0b, x1b, y1b = hn[random.randrange(len(hn))]
                x0, y0 = self._cover(x0b * w0, y0b * h0, x1b * w0, y1b * h0, w0, h0, cw, ch)
                return min(max(0, x0), w0 - cw), min(max(0, y0), h0 - ch)
            if len(b) and random.random() < self.p_pos:
                xc, yc, bw, bh = (float(v) for v in b[random.randrange(len(b))] * np.array([w0, h0, w0, h0]))
                x0, y0 = self._cover(xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2, w0, h0, cw, ch)
            else:
                if hn and random.random() < self.p_hn:
                    x0b, y0b, x1b, y1b = hn[random.randrange(len(hn))]
                    x0, y0 = self._cover(x0b * w0, y0b * h0, x1b * w0, y1b * h0, w0, h0, cw, ch)
                else:
                    x0, y0 = random.randint(0, w0 - cw), random.randint(0, h0 - ch)
            return min(max(0, x0), w0 - cw), min(max(0, y0), h0 - ch)

        def _zoom(self, i: int) -> float:
            z = self.zoom
            if isinstance(z, dict):
                name = Path(self.im_files[i]).name
                src = next((s for s in z if name.startswith(f"{s}__")), None)
                if src is None:
                    raise KeyError(f"FA26_CROP_ZOOM theo nguồn {sorted(z)} nhưng ảnh {name} không có tiền tố nguồn")
                m = _ALT_RE.search(name)   # 28/10: khoá "nomad@10" (độ cao trong tên ảnh, "_a10_") được ưu tiên hơn "nomad"
                z = z.get(f"{src}@{m.group(1)}", z[src]) if m else z[src]
            lo, hi = float(z[0]), float(z[1])
            return lo if hi <= lo else math.exp(random.uniform(math.log(lo), math.log(hi)))

        def load_image(self, i, rect_mode=True, resize_short=False):
            if self.ims[i] is not None:  # còn trong buffer của mosaic: dùng lại đúng ô đã cắt (offset trong self._win)
                return self.ims[i], self.im_hw0[i], self.im_hw[i]
            im = imread(self.im_files[i], flags=self.cv2_flag)
            if im is None:
                raise FileNotFoundError(f"Image Not Found {self.im_files[i]}")
            h0, w0 = im.shape[:2]
            z = self._zoom(i)
            side = max(2, int(round(self.crop / z)))
            cw, ch = min(side, w0), min(side, h0)
            x0, y0 = self._pick(i, w0, h0, cw, ch)
            im = np.ascontiguousarray(im[y0:y0 + ch, x0:x0 + cw])
            if abs(z - 1.0) > 1e-3:  # phóng (hoặc thu) ô cắt; nhãn chuẩn hoá theo cửa sổ nên không đổi
                im = cv2.resize(im, (max(1, int(round(cw * z))), max(1, int(round(ch * z)))),
                                interpolation=cv2.INTER_LINEAR if z > 1 else cv2.INTER_AREA)
            if im.ndim == 2:
                im = im[..., None]
            self._win[i] = (x0, y0, w0, h0, cw, ch)
            if self.augment:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
            return im, (h0, w0), im.shape[:2]

        def get_image_and_label(self, index):
            n = len(self.labels)
            force = index >= n
            index = index % n
            if force and self.ims[index] is not None:   # ô cũ còn trong bộ đệm mosaic: bỏ để cắt lại quanh mẫu âm
                self.ims[index], self.im_hw0[index], self.im_hw[index] = None, None, None
                if index in self.buffer:
                    self.buffer.remove(index)
            label = deepcopy(self.labels[index])
            label.pop("shape", None)
            self._force_hn = force
            try:
                img, _, hw = self.load_image(index)
            finally:
                self._force_hn = False
            x0, y0, w0, h0, cw, ch = self._win[index]   # cửa sổ ở ảnh gốc (trước khi phóng)
            assert label.get("normalized", True) and label.get("bbox_format", "xywh") == "xywh"
            b = np.asarray(label["bboxes"], dtype=np.float32).reshape(-1, 4)
            if len(b):
                bx0, by0 = (b[:, 0] - b[:, 2] / 2) * w0 - x0, (b[:, 1] - b[:, 3] / 2) * h0 - y0
                bx1, by1 = (b[:, 0] + b[:, 2] / 2) * w0 - x0, (b[:, 1] + b[:, 3] / 2) * h0 - y0
                # ngưỡng cạnh tính trên ô SAU khi phóng (hw), như RF-DETR; Ultralytics còn tự bỏ box < 2 px sau augment
                keep, (cx0, cy0, cx1, cy1) = keep_clipped_box(bx0, by0, bx1, by1, cw, ch, hw[1] / cw, hw[0] / ch, self.min_keep)
                b = np.stack([(cx0 + cx1) / 2 / cw, (cy0 + cy1) / 2 / ch, (cx1 - cx0) / cw, (cy1 - cy0) / ch], 1)[keep]
                label["cls"] = np.asarray(label["cls"]).reshape(-1, 1)[keep]
            label["bboxes"] = b.astype(np.float32)
            label["segments"] = []
            label["img"], label["ori_shape"], label["resized_shape"] = img, hw, hw
            label["ratio_pad"] = (1.0, 1.0)
            return self.update_labels_info(label)

    class FA26DetectionTrainer(DetectionTrainer):
        """DetectionTrainer + chọn best.pt theo AP50 (FA26_FITNESS), train trên ô cắt (FA26_CROP) nhưng val trên ảnh nguyên ở
        FA26_VAL_IMGSZ, ghi tốc độ/bộ nhớ mỗi epoch (fa26_stats_rank*.json), chế độ chạy thử FA26_PROBE."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            if nwd_patch(json.loads(os.environ.get("FA26_NWD") or "null")) and _RANK in (-1, 0):
                print(f"[28/10] NWD trộn vào gán nhãn và loss box: {os.environ['FA26_NWD']}")
            for ev, fn in (("on_train_batch_end", _yolo_stats_batch_end), ("on_train_epoch_end", _yolo_stats_epoch_end),
                           ("on_train_epoch_start", _fp_subset_epoch_start), ("on_train_batch_end", _diverge_guard_batch_end)):
                if fn not in self.callbacks[ev]:  # DDP: callback đã có sẵn trong danh sách gửi sang tiến trình con
                    self.add_callback(ev, fn)

        def build_dataset(self, img_path, mode="train", batch=None):
            gs = max(int(unwrap_model(self.model).stride.max()), 32)
            crop = _env_int("FA26_CROP")
            if mode == "train" and crop:
                return CropYOLODataset(
                    img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=True, hyp=self.args, rect=False,
                    cache=self.args.cache or None, single_cls=self.args.single_cls or False, stride=gs, pad=0.0,
                    prefix=colorstr("train: "), task=self.args.task, classes=self.args.classes, data=self.data,
                    fraction=get_split_fraction(self.args.fraction, "train"), crop=crop,
                    p_pos=_env_float("FA26_CROP_POS", 0.5), zoom=json.loads(os.environ.get("FA26_CROP_ZOOM") or "null"),
                    hn=load_hard_negatives(os.environ.get("FA26_HN_JSON")), p_hn=_env_float("FA26_HN_P", 0.5))
            vimg = _env_int("FA26_VAL_IMGSZ")
            if mode == "val" and vimg and vimg != self.args.imgsz:
                from ultralytics.data import build_yolo_dataset as _byd

                args = _copy(self.args)
                args.imgsz = vimg
                return _byd(args, img_path, batch, self.data, mode=mode, rect=True, stride=gs)
            return super().build_dataset(img_path, mode, batch)

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            frac, rep = _env_float("FA26_FP_FRAC", 1.0), _env_int("FA26_HN_REPEAT", 0)
            if mode == "train" and (0 < frac < 1 or rep > 0):
                with torch_distributed_zero_first(rank):
                    dataset = self.build_dataset(dataset_path, mode, batch_size)
                return _subset_loader(dataset, batch_size, self.args.workers, rank, self.world_size, frac,
                                      int(self.args.seed or 0), rep)
            vimg = _env_int("FA26_VAL_IMGSZ")
            if mode == "val" and vimg and vimg > self.args.imgsz:  # ảnh val to hơn ảnh train: giảm batch val theo diện tích
                batch_size = max(1, int(batch_size * (self.args.imgsz / vimg) ** 2))
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def validate(self):
            if os.environ.get("FA26_PROBE") == "1":
                return {}, 0.0
            import torch.distributed as dist

            if self.ema and self.world_size > 1:
                for buffer in self.ema.ema.buffers():
                    dist.broadcast(buffer, src=0)
            metrics = self.validator(self)
            if metrics is None:
                return None, None
            metrics.pop("fitness", None)
            w = YOLO_FITNESS[os.environ.get("FA26_FITNESS", "ap50")]
            keys = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
            fitness = float(sum(wi * float(metrics.get(k, 0.0)) for wi, k in zip(w, keys)))
            if self.best_fitness is None or self.best_fitness < fitness:
                self.best_fitness = fitness
            return metrics, fitness

        def final_eval(self):
            if os.environ.get("FA26_PROBE") == "1":
                return
            if (Path(self.save_dir) / "STOPPED_BY_DEADLINE").exists() and self.epoch + 1 < self.epochs:
                return  # dừng vì hết giờ: bước val cuối (ghi wandb ở bước epoch+2) để phiên sau, khi train xong
            return super().final_eval()

    for c in (CropYOLODataset, FA26DetectionTrainer, SourceSubsetSampler):  # cloudpickle (DDP) đóng gói theo tên
        c.__module__, c.__qualname__ = __name__, c.__name__
    globals()["SourceSubsetSampler"] = SourceSubsetSampler
    return CropYOLODataset, FA26DetectionTrainer


def __getattr__(name: str):
    """Tạo lớp YOLO / callback RF-DETR khi được dùng lần đầu (không bắt mọi notebook import Ultralytics, Lightning)."""
    if name in ("CropYOLODataset", "FA26DetectionTrainer", "SourceSubsetSampler"):
        ds, tr = _build_yolo_classes()
        globals().update(CropYOLODataset=ds, FA26DetectionTrainer=tr)
        return globals()[name]
    if name == "FA26RFCallback":  # pickle tìm lớp callback RF-DETR theo tên (tiến trình XLA, xem _rf_callback_class)
        return _rf_callback_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def yolo_env(*, crop: int = 0, crop_pos: float = 0.5, val_imgsz: int = 0, fitness: str = "ap50", zoom=None,
             hn_json=None, hn_p: float = 0.5, fp_frac: float = 1.0, hn_repeat: int = 0, nwd: dict | None = None,
             diverge: dict | None = None) -> dict:
    """Đặt các biến FA26_* cho trainer (phải gọi giống nhau ở mọi phiên, kể cả khi train tiếp).
    zoom: (lo, hi) hoặc dict theo nguồn (bộ gộp), xem CropYOLODataset. hn_json (v5): file mẫu âm khó, None = tắt.
    fp_frac (v5, bộ gộp): tỉ lệ ảnh FP mỗi epoch (SourceSubsetSampler), 1 = như v4.
    hn_repeat (27/10): mỗi ảnh có mẫu âm khó được duyệt thêm hn_repeat lần mỗi epoch, ô cắt trùm mẫu âm (cần hn_json).
    nwd (28/10): {"C": px, "s_half": px} trộn NWD vào gán nhãn và loss box (nwd_patch); None = tắt.
    diverge (28/10): {"window", "ratio", "add", "skip"} dừng train khi loss cls vọt lên (_diverge_guard_batch_end); None = tắt."""
    assert fitness in YOLO_FITNESS, fitness
    assert 0 < fp_frac <= 1, fp_frac
    assert hn_repeat >= 0 and (hn_repeat == 0 or hn_json), "hn_repeat > 0 cần file mẫu âm khó"
    env = {"FA26_CROP": str(int(crop)), "FA26_CROP_POS": str(crop_pos), "FA26_VAL_IMGSZ": str(int(val_imgsz or 0)),
           "FA26_FITNESS": fitness, "FA26_CROP_ZOOM": json.dumps(zoom), "FA26_HN_JSON": str(hn_json or ""),
           "FA26_HN_P": str(hn_p), "FA26_FP_FRAC": str(fp_frac), "FA26_HN_REPEAT": str(int(hn_repeat)),
           "FA26_NWD": json.dumps(nwd) if nwd else "", "FA26_DIVERGE": json.dumps(diverge) if diverge else ""}
    assert not nwd or {"C", "s_half"} <= set(nwd), nwd
    os.environ.update(env)
    return env


def read_yolo_stats(save_dir) -> dict:
    """Gộp fa26_stats_rank*.json của epoch gần nhất: ảnh/giây, bộ nhớ GPU lớn nhất (GB và tỉ lệ) của từng GPU."""
    recs = []
    for f in sorted(Path(save_dir).glob("fa26_stats_rank*.json")):
        h = load_json(f)
        if h:
            recs.append(h[-1])
    if not recs:
        return {}
    r0 = recs[0]
    return {"img_per_s": r0.get("img_per_s_total"), "batches": r0.get("batches"),
            "max_reserved_gb": [r.get("max_reserved_gb") for r in recs],
            "frac_reserved": [r.get("frac_reserved") for r in recs], "batch_total": r0.get("batch_total")}


def yolo_p2_init(base: str = "yolo26s.pt", out_dir=None) -> Path:
    """Tạo checkpoint khởi đầu cho YOLO26 có thêm đầu dò P2 (stride 4, cho người tí hon) từ trọng số base (yolo26s/m/l/x.pt).

    Ultralytics nạp theo đúng tên lớp, mà cấu hình P2 chèn 6 lớp vào giữa neck nên các lớp sau bị lệch số thứ tự: nạp thẳng chỉ
    giữ được 360/902 tham số (s). Ở đây đổi số thứ tự cho khớp (lớp 17–22 -> 23–28, đầu dò P3/P4/P5 -> nhánh 1–3) rồi nạp mọi
    tham số cùng hình dạng (s 546/902, m 606/962, x 930/1370; phần còn lại là nhánh P2 mới và vài lớp đổi số kênh, học từ đầu).
    Giữ 80 lớp COCO và tên lớp để Ultralytics tự lấy hàng "person" làm lớp duy nhất như khi train từ file .pt gốc."""
    import re as _re

    from ultralytics import YOLO

    out = Path(out_dir or WORK_DIR) / f"{Path(base).stem}-p2-init.pt"
    if out.exists():
        return out
    b = YOLO(base)
    p2 = YOLO(f"{Path(base).stem}-p2.yaml")
    src, tgt = b.model.state_dict(), p2.model.state_dict()
    n_det = len(b.model.yaml["backbone"]) + len(b.model.yaml["head"]) - 1   # chỉ số lớp Detect của bản gốc (23)

    def remap(k):
        m = _re.match(r"model\.(\d+)\.(.*)", k)
        if not m:
            return k
        i, rest = int(m.group(1)), m.group(2)
        if i < 17:
            return k
        if i < n_det:
            return f"model.{i + 6}.{rest}"
        rest = _re.sub(r"^((?:one2one_)?cv\d)\.(\d+)\.", lambda q: f"{q.group(1)}.{int(q.group(2)) + 1}.", rest)
        return f"model.{n_det + 6}.{rest}"

    new = {}
    for k, v in src.items():
        k2 = remap(k)
        if k2 in tgt and tgt[k2].shape == v.shape:
            new[k2] = v
    p2.model.load_state_dict(new, strict=False)
    p2.model.names = b.model.names
    p2.save(str(out))
    print(f"[P2] khởi tạo từ {base}: nạp {len(new)}/{len(tgt)} tham số (đầu P2 và vài lớp mới học từ đầu) -> {out}")
    return out


def yolo_probe(weights: str, *, data: str, train_kw: dict, batches: list[int], n_batches: int = 150, n_train: int,
               max_frac: float = 0.85, min_gain: float = 0.03, project: str, name: str, device) -> dict:
    """Chạy thử DDP thật (cùng dữ liệu, cùng augment) với từng tổng batch trong `batches`, TỪ NHỎ TỚI LỚN, mỗi lần khoảng
    n_batches bước, không val. Dừng khi lỗi (hết bộ nhớ), khi bộ nhớ GPU vượt max_frac, hoặc khi tăng batch không còn nhanh
    hơn quá min_gain. Chọn batch NHỎ NHẤT có tốc độ trong khoảng min_gain so với nhanh nhất: cùng tốc độ thì batch nhỏ hơn để
    dư bộ nhớ (Ultralytics tự tích luỹ gradient lên nbs=64 ảnh, nên batch không đổi công thức học).
    Ultralytics không tự giảm batch khi hết bộ nhớ trong DDP (engine/trainer.py: chỉ khi RANK == -1), nên phải thử trước.
    Một GPU: Ultralytics tự giảm batch khi hết bộ nhớ; lần thử đó bị coi là không đạt (batch thật khác batch đã thử)."""
    from ultralytics import YOLO

    old = {k: os.environ.get(k) for k in ("FA26_PROBE", "WANDB_MODE")}
    os.environ.update(FA26_PROBE="1", WANDB_MODE="disabled")
    caches = {p: p.read_bytes() for p in Path(data).parent.rglob("*.cache")}  # fraction ghi đè labels.cache: giữ bản đủ
    tried, ok_list = [], []
    try:
        for b in sorted(batches):
            frac = min(1.0, (n_batches * b) / max(1, n_train))
            save = Path(get_save_dir_safe(project, f"{name}-probe-b{b}"))
            shutil.rmtree(save, ignore_errors=True)
            t0 = time.time()
            try:
                yolo_prebuild_label_cache(data, fraction=frac)   # cache cho phần ảnh chạy thử; bản đủ được trả lại ở cuối
                m = YOLO(weights)
                kw = {**train_kw, "data": data, "epochs": 1, "batch": b, "fraction": frac, "val": False, "plots": False,
                      "close_mosaic": 0, "project": project, "name": save.name, "exist_ok": True, "device": device,
                      "trainer": yolo_trainer_cls()}
                m.train(**kw)
                st = read_yolo_stats(save)
                ok = (bool(st) and st.get("img_per_s") and all((f or 0) <= max_frac for f in st["frac_reserved"])
                      and int(st.get("batch_total") or b) == b)
                tried.append({"batch": b, "ok": bool(ok), **st, "probe_s": round(time.time() - t0)})
                print(f"[probe] batch {b}: {st.get('img_per_s') or 0:.1f} ảnh/s, GPU dùng tối đa {st.get('max_reserved_gb')} GB "
                      f"({st.get('frac_reserved')}) -> {'OK' if ok else 'không đạt (quá ' + str(max_frac) + ' hoặc tự giảm batch)'}")
            except Exception as e:  # DDP: lỗi hết bộ nhớ ở tiến trình con hiện ra thành CalledProcessError
                tried.append({"batch": b, "ok": False, "error": str(e)[:200], "probe_s": round(time.time() - t0)})
                print(f"[probe] batch {b}: lỗi ({str(e)[:160]})")
                ok = False
            finally:
                _free_cuda()
            if not ok:
                break
            if ok_list and st["img_per_s"] < (1 + min_gain) * max(r["img_per_s"] for r in ok_list):
                ok_list.append({"batch": b, "img_per_s": st["img_per_s"]})
                print(f"[probe] batch {b} không nhanh hơn rõ rệt (< {100 * min_gain:.0f} %): dừng dò")
                break
            ok_list.append({"batch": b, "img_per_s": st["img_per_s"]})
        if not ok_list:
            raise RuntimeError(f"Không batch nào chạy được (kể cả batch nhỏ nhất {min(batches)}): {tried}")
        top = max(r["img_per_s"] for r in ok_list)
        pick = min((r for r in ok_list if r["img_per_s"] >= (1 - min_gain) * top), key=lambda r: r["batch"])
        print(f"[probe] chọn batch {pick['batch']} ({pick['img_per_s']:.1f} ảnh/s; nhanh nhất {top:.1f})")
        return {"batch": pick["batch"], "img_per_s": pick["img_per_s"], "tried": tried}
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for p in Path(data).parent.rglob("*.cache"):
            if p not in caches:
                p.unlink(missing_ok=True)
        for p, b in caches.items():
            p.write_bytes(b)


def yolo_trainer_cls():
    """fa26_common.FA26DetectionTrainer (tạo lần đầu khi gọi)."""
    return getattr(sys.modules[__name__], "FA26DetectionTrainer")


def get_save_dir_safe(project: str, name: str) -> str:
    from types import SimpleNamespace

    from ultralytics.cfg import get_save_dir

    return str(get_save_dir(SimpleNamespace(project=project, name=name, task="detect", mode="train", exist_ok=True)))


def _free_cuda() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def epochs_for_budget(sec_per_epoch: float, hours: float, lo: int, hi: int) -> int:
    """Số epoch vừa ngân sách giờ (để lịch lr chạy trọn trong một phiên), kẹp trong [lo, hi]."""
    n = int(hours * 3600 // max(1.0, sec_per_epoch))
    if n < lo:
        print(f"CẢNH BÁO: ngân sách {hours:.1f} giờ chỉ đủ {n} epoch (< {lo}); dùng {lo} epoch, cần train tiếp ở phiên sau.")
    return max(lo, min(hi, n))


# ============================================================================ 10. Ô cắt (crop) dựng sẵn trên đĩa, RF-DETR v3 (DDP 2 GPU / TPU)

def crop_windows(rng: random.Random, boxes_xyxy: list, w0: int, h0: int, cw: int, ch: int, p_pos: float) -> tuple[int, int]:
    """Cùng luật với CropYOLODataset._pick: p_pos chứa trọn một người, còn lại ngẫu nhiên."""
    if boxes_xyxy and rng.random() < p_pos:
        x0b, y0b, x1b, y1b = boxes_xyxy[rng.randrange(len(boxes_xyxy))]
        lo_x, hi_x = max(0.0, x1b - cw), min(x0b, float(w0 - cw))
        lo_y, hi_y = max(0.0, y1b - ch), min(y0b, float(h0 - ch))
        if lo_x > hi_x:
            lo_x = hi_x = min(max(0.0, (x0b + x1b - cw) / 2), float(w0 - cw))
        if lo_y > hi_y:
            lo_y = hi_y = min(max(0.0, (y0b + y1b - ch) / 2), float(h0 - ch))
        x0, y0 = int(round(rng.uniform(lo_x, hi_x))), int(round(rng.uniform(lo_y, hi_y)))
    else:
        x0, y0 = rng.randint(0, w0 - cw), rng.randint(0, h0 - ch)
    return min(max(0, x0), w0 - cw), min(max(0, y0), h0 - ch)


def keep_clipped_box(bx0, by0, bx1, by1, cw, ch, fx=1.0, fy=1.0, min_keep: float = 0.1):
    """Luật giữ box sau khi cắt (dùng chung cho RF-DETR, YOLO, Faster R-CNN; nhận số hoặc mảng numpy). Box (bx0..by1, toạ độ
    cửa sổ cw x ch, có thể thò ra ngoài) được giữ nếu phần trong cửa sổ còn >= min_keep diện tích và, SAU khi đưa về cỡ ô ra
    (nhân fx, fy: phóng hoặc thu ô cắt), mỗi cạnh >= 1 px, riêng cạnh bị mép cửa sổ cắt ngang thì >= 2 px. Ngưỡng 1 px là
    ngưỡng của nhãn (người dưới 1 px ảnh stage đã thành vùng bỏ qua): người tí hon nằm trọn trong ô vẫn là người, không bị
    bỏ nhãn trong khi điểm ảnh của họ vẫn còn trong ô (model sẽ học họ là nền)."""
    cx0, cy0, cx1, cy1 = np.clip(bx0, 0, cw), np.clip(by0, 0, ch), np.clip(bx1, 0, cw), np.clip(by1, 0, ch)
    area = np.maximum(1e-6, (np.asarray(bx1) - bx0) * (np.asarray(by1) - by0))
    min_w = np.where((np.asarray(bx0) < 0) | (np.asarray(bx1) > cw), 2.0, 1.0)
    min_h = np.where((np.asarray(by0) < 0) | (np.asarray(by1) > ch), 2.0, 1.0)
    return (((cx1 - cx0) * (cy1 - cy0) >= min_keep * area) & ((cx1 - cx0) * fx >= min_w) & ((cy1 - cy0) * fy >= min_h)), \
        (cx0, cy0, cx1, cy1)


def clip_boxes_to_window(anns: list[dict], x0: int, y0: int, cw: int, ch: int, min_keep: float = 0.1, fx: float = 1.0,
                         fy: float = 1.0) -> list[list[float]]:
    """Box COCO [x, y, w, h] (toạ độ ảnh) -> box [x, y, w, h] trong cửa sổ (chưa nhân fx, fy), theo luật keep_clipped_box."""
    out = []
    for a in anns:
        x, y, w, h = a["bbox"]
        keep, (cx0, cy0, cx1, cy1) = keep_clipped_box(x - x0, y - y0, x + w - x0, y + h - y0, cw, ch, fx, fy, min_keep)
        if bool(keep):
            out.append([float(cx0), float(cy0), float(cx1 - cx0), float(cy1 - cy0)])
    return out


def _per_source(v, im, what: str):
    """Giá trị cấu hình cho ảnh im: v là một giá trị chung, hoặc dict theo nguồn ảnh ({"fp": ..., "nomad": ...}, bộ gộp)."""
    if not isinstance(v, dict):
        return v
    src = im.get("source")
    if src not in v:
        raise KeyError(f"{what}: không có giá trị cho nguồn ảnh {src!r} (có {sorted(v)})")
    return v[src]


def build_crop_dataset(st, out_dir, *, crop: int = 960, per_image=1, val_subset: int | None = None,
                       seed: int = 0, p_pos=0.7, quality: int = 95, max_train: int | None = None,
                       scale=(1.0, 1.0), train_seed=None) -> Path:
    """Dựng sẵn ô cắt cho train và val, ghi JPEG + COCO json. Mọi ô ra đúng crop x crop: ô thiếu chiều (ảnh 1920 x 906 với
    crop 960) được đệm đen ở dưới/phải, không kéo giãn (RF-DETR đưa ảnh về đúng resolution x resolution, ô không vuông sẽ bị
    bóp méo). Cỡ cố định cũng là điều TPU cần (đổi cỡ là biên dịch lại).
    scale = (lo, hi): thu phóng ngẫu nhiên khi dựng ô TRAIN (thay cho multi-scale của RF-DETR, vốn đổi cỡ ảnh nên không dùng
    được trên TPU): lấy cửa sổ cạnh crop*s ở ảnh gốc (s log-đều trong [lo, hi]) rồi đưa về cạnh crop/… tức người to lên khi
    s < 1, nhỏ đi khi s > 1. Val dùng một tỉ lệ cố định: điểm giữa (theo log) của khoảng train, ví dụ NOMAD (0,5; 1) ->
    0,71, tức phóng 1,41 lần: chọn checkpoint đúng tỉ lệ model học nhiều nhất (cách suy luận thật chọn sau trên ảnh val nguyên).
    scale, per_image, p_pos: một giá trị chung, hoặc dict theo nguồn ảnh cho bộ gộp ({"fp": ..., "nomad": ...}).
    Bố cục RF-DETR: train/ valid/ test/ (_annotations.coco.json); test/ chỉ là bản sao valid để thư viện đủ bố cục (đánh giá
    test thật luôn chạy trên ảnh nguyên). Ô cắt cố định theo seed (dựng lại cho ra y hệt, kể cả trên máy khác: GPU hay TPU).
    max_train: chỉ lấy ngẫu nhiên chừng ấy ảnh train (cố định theo seed), để chạy đo tốc độ.
    train_seed: seed riêng cho vị trí và tỉ lệ các ô TRAIN (mặc định = seed). Notebook 04 đổi nó theo epoch bắt đầu của
    phiên, để mỗi phiên train trên một bộ ô mới (RF-DETR không tự cắt lại mỗi epoch như YOLO, Faster R-CNN); ô VAL luôn
    theo seed để mọi epoch chọn checkpoint trên cùng một tập."""
    import cv2

    out_dir = Path(out_dir)
    done = out_dir / "DONE.json"
    def _rng(v):
        lo, hi = float(v[0]), float(v[1])
        assert 0 < lo <= hi, v
        return lo, hi

    scale = {k: _rng(v) for k, v in scale.items()} if isinstance(scale, dict) else _rng(scale)
    train_seed = seed if train_seed is None else train_seed
    want = {"crop": crop, "per_image": per_image, "val_subset": val_subset, "seed": seed, "train_seed": train_seed,
            "p_pos": p_pos, "max_train": max_train, "scale": scale, "val_scale": "logmid", "square_pad": True,
            "min_side": "post_zoom_1px", "label_md5": train_labels_md5(st)}
    want = json.loads(json.dumps(want))  # tuple -> list, như khi đọc lại DONE.json
    if done.exists() and load_json(done) == want:
        print(f"Ô cắt đã có sẵn ở {out_dir}")
        return out_dir
    shutil.rmtree(out_dir, ignore_errors=True)
    tr = st.trainable("train")
    if max_train and max_train < len(tr["images"]):
        keep = {im["id"] for im in random.Random(seed).sample(tr["images"], max_train)}
        tr = {**tr, "images": [im for im in tr["images"] if im["id"] in keep],
              "annotations": [a for a in tr["annotations"] if a["image_id"] in keep]}
    splits = {"train": tr, "valid": st.subset("val", val_subset, seed, no_ignore=True)}

    def plan(name, im):  # (số ô, khoảng thu phóng) cho ảnh im
        lo, hi = _per_source(scale, im, "scale")
        if name == "train":
            return int(_per_source(per_image, im, "per_image")), (lo, hi)
        mid = math.sqrt(lo * hi)
        return 1, (mid, mid)

    def render(job):   # ô cắt đã thu phóng, đệm thành ảnh vuông crop x crop
        im, j, x0, y0, cw, ch, ow, oh = job
        img = cv2.imread(str(st.image_path(im)))
        if img is None:
            raise FileNotFoundError(st.image_path(im))
        win = img[y0:y0 + ch, x0:x0 + cw]
        if (ow, oh) != (cw, ch):
            win = cv2.resize(win, (ow, oh), interpolation=cv2.INTER_AREA if ow < cw else cv2.INTER_LINEAR)
        canvas = np.zeros((crop, crop, 3), np.uint8)
        canvas[:oh, :ow] = win
        return canvas

    plans = {}
    for name, d in splits.items():
        by_img = defaultdict(list)
        for a in d["annotations"]:
            if not a.get("iscrowd"):
                by_img[a["image_id"]].append(a)
        jobs = []
        rng = random.Random(f"{train_seed if name == 'train' else seed}-{name}")
        for im in sorted(d["images"], key=lambda im: im["id"]):
            W, H = im["width"], im["height"]
            boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                     for a in by_img[im["id"]]]
            k, (slo, shi) = plan(name, im)
            pp = float(_per_source(p_pos, im, "p_pos"))
            for j in range(k):
                sc = math.exp(rng.uniform(math.log(slo), math.log(shi))) if shi > slo else slo
                side = max(1, int(round(crop * sc)))
                cw, ch = min(side, W), min(side, H)
                x0, y0 = crop_windows(rng, boxes, W, H, cw, ch, pp)
                ow, oh = min(crop, max(1, int(round(cw / sc)))), min(crop, max(1, int(round(ch / sc))))
                jobs.append((im, j, x0, y0, cw, ch, ow, oh))
        plans[name] = (d, by_img, jobs)

    # Dung lượng: mã hoá thật một mẫu ngẫu nhiên các ô (đúng nguồn, mức phóng và chất lượng JPEG), không đoán từ ảnh gốc.
    # Tập val được chép thêm thành test.
    n_out = sum(len(j) * (2 if n == "valid" else 1) for n, (_, _, j) in plans.items())
    allj = [j for _, _, js in plans.values() for j in js]
    sample = random.Random(f"{seed}-disk").sample(allj, min(64, len(allj)))
    avg = np.mean([len(cv2.imencode(".jpg", render(j), [cv2.IMWRITE_JPEG_QUALITY, quality])[1]) for j in sample])
    need = n_out * avg * 1.1
    free = shutil.disk_usage(SCRATCH).free
    print(f"Dựng {n_out} ô cắt {crop}x{crop} (thu phóng train {scale}): cần khoảng {need / 2**30:.1f} GB, "
          f"ổ còn {free / 2**30:.1f} GB")
    if need > 0.9 * free:
        raise RuntimeError(f"Không đủ ổ đĩa cho ô cắt ({need / 2**30:.1f} GB, còn {free / 2**30:.1f} GB ở {SCRATCH}): "
                           "giảm per_image hoặc val_subset")
    t0 = time.time()
    for name, (d, by_img, jobs) in plans.items():
        sd = out_dir / name
        sd.mkdir(parents=True, exist_ok=True)

        def one(job):
            im, j, x0, y0, cw, ch = job[:6]
            fn = f"{Path(_flat(im['file_name'])).stem}_c{j}_{x0}_{y0}_{cw}.jpg"
            if not cv2.imwrite(str(sd / fn), render(job), [cv2.IMWRITE_JPEG_QUALITY, quality]):
                raise OSError(f"Không ghi được {sd / fn} (ổ đầy?)")
            return fn

        # Đọc ảnh gốc từ /kaggle/input chậm ở lần đầu (mỗi file chờ mạng), không phải do CPU: dùng nhiều luồng hơn số CPU để
        # chờ đọc gối lên nhau (cv2 nhả GIL khi giải mã). Máy GPU Kaggle chỉ có 4 CPU.
        with ThreadPoolExecutor(max(16, min(64, 4 * n_cpus()))) as ex:
            names = list(ex.map(one, jobs))
        ims, anns = [], []
        for nid, ((im, j, x0, y0, cw, ch, ow, oh), fn) in enumerate(zip(jobs, names), start=1):
            ims.append({"id": nid, "file_name": fn, "width": crop, "height": crop, "src_image_id": im["id"], "x0": x0, "y0": y0,
                        "win_w": cw, "win_h": ch, "out_w": ow, "out_h": oh})
            fx, fy = ow / cw, oh / ch
            for b in clip_boxes_to_window(by_img[im["id"]], x0, y0, cw, ch, fx=fx, fy=fy):  # ngưỡng cạnh tính sau phóng/thu
                bb = [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]
                anns.append({"id": len(anns) + 1, "image_id": nid, "category_id": PERSON_ID, "bbox": [round(v, 2) for v in bb],
                             "area": round(bb[2] * bb[3], 2), "iscrowd": 0})
        save_json({"images": ims, "annotations": anns, "categories": d["categories"]}, sd / "_annotations.coco.json")
        n_pos = len({a["image_id"] for a in anns})
        print(f"  {name}: {len(ims)} ô cắt, {len(anns)} box, {n_pos} ô có người ({100 * n_pos / max(1, len(ims)):.0f} %)")
    shutil.copytree(out_dir / "valid", out_dir / "test", dirs_exist_ok=True)
    save_json(want, done)
    print(f"Xong ô cắt sau {(time.time() - t0) / 60:.1f} phút")
    return out_dir


def rfdetr_select_metric(metric: str = "ap50") -> None:
    """RF-DETR chọn checkpoint_best_* theo val/mAP_50_95 (best_model_metric='map'). Đổi khoá theo dõi sang val/mAP_50
    (khoá này có sẵn: training/callbacks/coco_eval.py ghi cả val/mAP_50 và val/ema_mAP_50). Phải gọi trong MỌI tiến trình
    (script DDP chạy lại toàn bộ file trên rank 1 nên gọi ở đầu script là đủ)."""
    import rfdetr.training.trainer as T

    keys = T._BEST_MODEL_MONITOR_KEYS
    if metric == "ap50":
        keys["map"] = ("keypoint_map_50_95", "segm_mAP_50", "mAP_50")
    elif metric != "ap":
        raise ValueError(metric)


def _rfdetr_sync_stop(trainer, stop: bool) -> bool:
    """DDP: mọi rank phải cùng dừng, nếu không rank còn lại treo ở bước đồng bộ gradient kế tiếp."""
    try:
        return bool(trainer.strategy.reduce_boolean_decision(stop, all=False))
    except Exception:
        return stop


def rfdetr_full_val_per_device() -> None:
    """TPU: mỗi chip đánh giá TRỌN tập val. Lightning (XLAStrategy) chia val cho 8 chip bằng DistributedSampler nhưng không tạo
    torch.distributed, nên RF-DETR không gộp kết quả giữa các chip (coco_map.merge_distributed_state bỏ qua khi
    dist chưa khởi tạo): mỗi chip tính mAP trên 1/8 val, rank 0 ghi số đó, và checkpoint_best chỉ được thay khi CẢ 8 mảnh cùng
    tốt hơn. Gắn sẵn DistributedSampler(num_replicas=1) thì Lightning để nguyên (data_connector._requires_distributed_sampler),
    mọi chip ra cùng một mAP trên cùng tập val như trên GPU. Tốn thêm thời gian val trên TPU, đổi lại chọn checkpoint đúng."""
    from torch.utils.data import DataLoader, DistributedSampler
    from rfdetr.training import module_data as md

    orig = getattr(md.RFDETRDataModule.val_dataloader, "_fa26_orig", md.RFDETRDataModule.val_dataloader)

    def val_dataloader(self):
        dl = orig(self)
        if not isinstance(dl, DataLoader) or isinstance(dl.sampler, DistributedSampler):
            return dl
        ds = dl.dataset
        return DataLoader(ds, batch_size=dl.batch_size, sampler=DistributedSampler(ds, num_replicas=1, rank=0, shuffle=False),
                          drop_last=False, collate_fn=dl.collate_fn, num_workers=dl.num_workers, pin_memory=dl.pin_memory,
                          persistent_workers=dl.persistent_workers,
                          prefetch_factor=dl.prefetch_factor if dl.num_workers > 0 else None, worker_init_fn=dl.worker_init_fn)

    val_dataloader._fa26_orig = orig
    md.RFDETRDataModule.val_dataloader = val_dataloader


def rfdetr_train_entry(cfg: dict) -> None:
    """Chạy trong script riêng (python run_rfdetr.py cfg.json): Lightning DDP chạy lại script này cho rank 1, nên mọi bước
    vá thư viện đều nằm ở đây. cfg: resolution, select, train_kw (tham số RFDETR.train), output_dir, ckpt_name, upload_every_min."""
    os.environ.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    rfdetr_select_metric(cfg.get("select", "ap50"))
    rfdetr_install_callbacks(cfg["output_dir"], ckpt_name=cfg["ckpt_name"], upload_every_min=cfg.get("upload_every_min", 45))
    if cfg["train_kw"].get("accelerator") == "tpu":
        rfdetr_full_val_per_device()
    if cfg["train_kw"].get("wandb") and os.environ.get("WANDB_MODE") not in ("offline", "disabled"):
        # TPU: Lightning tạo 8 tiến trình bằng fork rồi tiến trình rank 0 "gắn" vào run wandb của tiến trình mẹ qua dịch vụ
        # wandb-core (biến WANDB_SERVICE). Khởi động dịch vụ ở đây, trước khi fork, để việc gắn luôn tìm thấy nó.
        import wandb

        wandb.setup()
    m = load_rfdetr(resolution=cfg["resolution"], size=cfg.get("size", "s"))
    m.train(**cfg["train_kw"])


def rfdetr_probe_main(cfg_path: str) -> dict:
    """Chạy trong tiến trình con trên MỘT GPU (CUDA_VISIBLE_DEVICES=0), trước khi train DDP: tìm micro-batch lớn nhất còn an
    toàn bằng chính bộ dò của RF-DETR (training/auto_batch.py: tìm nhị phân tới khi hết bộ nhớ thật, có trạng thái AdamW), rồi
    đo thời gian bước train (fwd + loss + bwd + AdamW, ảnh giả, fp16 như trên T4) ở các micro-batch là luỹ thừa của 2 không vượt
    quá mức đó (micro phải chia hết tổng batch mỗi GPU để tổng batch giữ đúng 16). Chọn micro nhỏ nhất có tốc độ/ảnh trong
    khoảng 5 % so với nhanh nhất (cùng tốc độ thì dư bộ nhớ hơn). Kết quả ghi JSON ở cfg["out"].
    Không để mỗi rank DDP tự dò: hai GPU có thể ra hai batch/grad_accum khác nhau và treo ở bước đồng bộ."""
    import torch

    cfg = load_json(cfg_path)
    out = {"ok": False}
    try:
        from rfdetr.detr import _move_model_context_to_device
        from rfdetr.models import build_criterion_from_config
        from rfdetr.training.auto_batch import _make_synthetic_batch, resolve_auto_batch_config

        m = load_rfdetr(resolution=cfg["resolution"], size=cfg.get("size", "s"))
        tc = m.get_train_config(**{**cfg["train_kw"], "batch_size": "auto", "devices": 1, "strategy": "auto"})
        _move_model_context_to_device(m.model)
        res = resolve_auto_batch_config(model_context=m.model, model_config=m.model_config, train_config=tc,
                                        safety_margin=cfg.get("safety", 0.9), devices=1)
        cap = int(res.safe_micro_batch)
        per_gpu = int(cfg.get("per_gpu_batch", 8))
        cands = [b for b in (1, 2, 4, 8, 16) if b <= min(cap, per_gpu) and per_gpu % b == 0]
        out.update(ok=True, safe_micro_batch=cap, device=torch.cuda.get_device_name(0))
        dev = torch.device("cuda", 0)
        net = m.model.model.to(dev).train()
        crit = build_criterion_from_config(m.model_config, tc)[0].to(dev)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-5)
        scaler = torch.amp.GradScaler("cuda")
        res_t = int(cfg["resolution"])
        timing = {}
        for b in sorted(cands, reverse=True)[:3]:  # 3 mức lớn nhất (ví dụ 8, 4, 2)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            ts = []
            for it in range(20):
                samples, targets = _make_synthetic_batch(b, res_t, dev, m.model_config.num_classes, max_targets_per_image=5)
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.autocast("cuda", dtype=torch.float16):
                    o = net(samples, targets)
                    ld = crit(o, targets)
                    wd = crit.weight_dict
                    loss = sum(ld[k] * wd[k] for k in ld if k in wd)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                ts.append(time.time() - t0)
            timing[b] = {"sec_per_img": float(np.median(ts[5:])) / b,
                         "max_reserved_gb": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2)}
            print(f"[rfdetr probe] micro {b}: {1 / timing[b]['sec_per_img']:.2f} ảnh/s, {timing[b]['max_reserved_gb']} GB")
        best = min(v["sec_per_img"] for v in timing.values())
        pick = min(b for b, v in timing.items() if v["sec_per_img"] <= 1.05 * best)
        out.update(micro_batch=pick, sec_per_img_1gpu=timing[pick]["sec_per_img"],
                   max_reserved_gb=timing[pick]["max_reserved_gb"], timing={str(k): v for k, v in timing.items()},
                   total_gb=round(torch.cuda.get_device_properties(dev).total_memory / 2**30, 2))
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    save_json(out, cfg["out"])
    print("[rfdetr probe]", out)
    return out


def _write_script(path: Path, code_dir: str, call: str) -> Path:
    path.write_text(f"import sys\nsys.path.insert(0, {code_dir!r})\nimport fa26_common as C\n"
                    f"if __name__ == '__main__':\n    {call}\n")
    return path


def rfdetr_probe(cfg: dict, code_dir: str, work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    cfg = {**cfg, "out": str(work / "rfdetr_probe.json")}
    save_json(cfg, work / "rfdetr_probe_cfg.json")
    script = _write_script(work / "run_rfdetr_probe.py", code_dir, "C.rfdetr_probe_main(sys.argv[1])")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "WANDB_MODE": "disabled"}
    subprocess.run([sys.executable, str(script), str(work / "rfdetr_probe_cfg.json")], env=env, check=False)
    return load_json(work / "rfdetr_probe.json") if (work / "rfdetr_probe.json").exists() else {"ok": False}


def rfdetr_launch(cfg: dict, code_dir: str, work: Path) -> None:
    """Train RF-DETR trong tiến trình con: devices/strategy lấy từ cfg['train_kw'] (2 GPU: devices=2, strategy='ddp')."""
    work.mkdir(parents=True, exist_ok=True)
    save_json(cfg, work / "rfdetr_train_cfg.json")
    script = _write_script(work / "run_rfdetr.py", code_dir, "C.rfdetr_train_entry(C.load_json(sys.argv[1]))")
    run_live([sys.executable, str(script), str(work / "rfdetr_train_cfg.json")])


def tile_origins(size: int, tile: int, min_overlap: int) -> list[int]:
    if size <= tile:
        return [0]
    n = math.ceil((size - min_overlap) / (tile - min_overlap))
    return [round(i * (size - tile) / (n - 1)) for i in range(n)]


def merge_tile_dets(xyxy: np.ndarray, scores: np.ndarray, iou: float = 0.5, top: int = 100, tile_id: np.ndarray | None = None,
                    cut: np.ndarray | None = None, contain: float = 0.8, same_axis: float = 0.7):
    """Gộp box của các ô chồng nhau.
    - tile_id=None: NMS thường (IoU > iou).
    - tile_id: chỉ box của HAI Ô KHÁC NHAU mới loại nhau (RF-DETR không cần NMS trong một ô; NMS trong ô làm mất hai người
      đứng sát nhau).
    - cut: mặt nạ bit cạnh ô (nằm bên trong ảnh) mà box chạm vào: 1 trái, 2 phải, 4 trên, 8 dưới. Box bị cắt ngang như vậy là
      nửa người nếu ô khác có box không bị cắt, lớn hơn, chứa >= contain diện tích của nó và trùng >= same_axis theo chiều không
      bị cắt (cùng chiều cao khi bị cắt trái/phải). Khi đó bỏ nửa người TRƯỚC khi NMS, box đủ nhận điểm cao hơn của hai box
      (nếu NMS chạy trước, nửa người điểm cao có thể loại mất box đủ). Không có box đủ nào (người to bị cắt ở mọi ô): giữ."""
    import torch
    from torchvision.ops import nms

    if not len(scores):
        return np.asarray(xyxy, float).reshape(-1, 4), np.asarray(scores, float)
    xyxy, scores = np.asarray(xyxy, float).reshape(-1, 4), np.asarray(scores, float).copy()
    idx = np.arange(len(scores))
    if cut is not None and tile_id is not None:
        cut, tid = np.asarray(cut, int), np.asarray(tile_id)
        w, h = np.clip(xyxy[:, 2] - xyxy[:, 0], 0, None), np.clip(xyxy[:, 3] - xyxy[:, 1], 0, None)
        area = w * h
        drop = np.zeros(len(scores), bool)
        for i in np.flatnonzero(cut):
            iw = np.clip(np.minimum(xyxy[i, 2], xyxy[:, 2]) - np.maximum(xyxy[i, 0], xyxy[:, 0]), 0, None)
            ih = np.clip(np.minimum(xyxy[i, 3], xyxy[:, 3]) - np.maximum(xyxy[i, 1], xyxy[:, 1]), 0, None)
            ok = (cut == 0) & (tid != tid[i]) & (area > area[i]) & (iw * ih >= contain * max(area[i], 1e-6))
            if cut[i] & 3 and not cut[i] & 12:   # cắt trái/phải: chiều cao phải trùng
                ok &= ih / np.maximum(h[i] + h - ih, 1e-6) >= same_axis
            if cut[i] & 12 and not cut[i] & 3:   # cắt trên/dưới: chiều rộng phải trùng
                ok &= iw / np.maximum(w[i] + w - iw, 1e-6) >= same_axis
            if ok.any():
                j = np.flatnonzero(ok)[np.argmax(scores[ok])]   # box đủ điểm cao nhất, không phải box rác rộng hơn
                scores[j] = max(scores[j], scores[i])
                drop[i] = True
        idx = idx[~drop]
    if tile_id is None:
        keep = idx[nms(torch.as_tensor(xyxy[idx], dtype=torch.float32), torch.as_tensor(scores[idx], dtype=torch.float32),
                       iou).numpy()]
    else:
        # NMS tham lam theo điểm, chỉ IoU của box vừa giữ với các box còn lại (không dựng ma trận N x N: 15 ô x 300 box
        # mỗi ảnh), dừng khi đủ `top` box
        order = idx[np.argsort(-scores[idx], kind="stable")]
        b, t = xyxy[order], np.asarray(tile_id)[order]
        ar = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
        alive = np.ones(len(order), bool)
        keep = []
        for k in range(len(order)):
            if not alive[k]:
                continue
            keep.append(order[k])
            if len(keep) >= top:
                break
            iw = np.clip(np.minimum(b[k, 2], b[:, 2]) - np.maximum(b[k, 0], b[:, 0]), 0, None)
            ih = np.clip(np.minimum(b[k, 3], b[:, 3]) - np.maximum(b[k, 1], b[:, 1]), 0, None)
            inter = iw * ih
            alive &= ~((inter / np.maximum(ar[k] + ar - inter, 1e-12) > iou) & (t != t[k]))
        keep = np.asarray(keep, int)
    keep = keep[np.argsort(-scores[keep], kind="stable")][:top]
    return xyxy[keep], scores[keep]


def predict_rfdetr_v3(model, images: list[dict], paths: list[Path], *, person_ids: set[int] | None, mode: str = "plain",
                      batch: int = 8, threshold: float = 0.001, tile: int = 960, to_orig: bool = True) -> tuple[list[dict], Timer]:
    """mode: plain (như v2: thư viện bóp ảnh về resolution x resolution), pad (đệm đen thành ảnh vuông rồi đưa vào model có
    resolution = cạnh dài: không bóp méo, đúng tỉ lệ như ô cắt lúc train), tiles (ô tile x tile chồng nhau >= 20 %, gộp bằng
    merge_tile_dets: NMS 0,5 giữa các ô, bỏ nửa người ở mép ô; đúng hình học lúc train trên ô cắt, tốn khoảng 1,5 lần pad với
    ảnh 1920 x 1080)."""
    from PIL import Image

    if mode == "plain":
        return predict_rfdetr(model, images, paths, person_ids=person_ids, batch=batch, threshold=threshold, to_orig=to_orig)
    dets, tm = [], Timer()
    t0 = time.time()

    def keep_cls(d):
        return np.ones(len(d), bool) if person_ids is None else np.isin(d.class_id, list(person_ids))

    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(paths), batch):
            pil = list(ex.map(lambda p: Image.open(p).convert("RGB"), paths[i:i + batch]))
            if mode == "pad":  # cả batch một lần: ảnh vuông cạnh S, ảnh gốc ở góc trên trái (toạ độ box không đổi)
                canv = []
                for img in pil:
                    S = max(img.size)
                    c = Image.new("RGB", (S, S))
                    c.paste(img, (0, 0))
                    canv.append(c)
                outs = model.predict(canv, threshold=threshold)
                outs = outs if isinstance(outs, list) else [outs]
                for im, d in zip(images[i:i + batch], outs):
                    k = keep_cls(d)
                    dets += _to_coco_dets(im["id"], d.xyxy[k], d.confidence[k], _scale(im, to_orig))
                tm.n += len(pil)
                continue
            for im, img in zip(images[i:i + batch], pil):
                W, H = img.size
                if mode == "tiles":
                    xs, ys = tile_origins(W, tile, tile // 5), tile_origins(H, tile, tile // 5)
                    crops = [(x, y) for y in ys for x in xs]
                    outs = model.predict([img.crop((x, y, x + min(tile, W), y + min(tile, H))) for x, y in crops],
                                         threshold=threshold)
                    outs = outs if isinstance(outs, list) else [outs]
                    bx, sc_l, tid, cut = [], [], [], []
                    for t, ((x, y), d) in enumerate(zip(crops, outs)):
                        k = keep_cls(d)
                        b = np.asarray(d.xyxy[k], float).reshape(-1, 4)
                        tw, th = min(tile, W), min(tile, H)
                        # cạnh box sát cạnh ô (<= 3 px) mà cạnh ô đó không phải cạnh ảnh: người có thể bị ô cắt ngang
                        cut.append(((b[:, 0] <= 3) & (x > 0)) * 1 + ((b[:, 2] >= tw - 3) & (x + tw < W)) * 2 +
                                   ((b[:, 1] <= 3) & (y > 0)) * 4 + ((b[:, 3] >= th - 3) & (y + th < H)) * 8)
                        bx.append(b + np.array([x, y, x, y]))
                        sc_l.append(d.confidence[k])
                        tid.append(np.full(len(b), t))
                    xyxy, sc = merge_tile_dets(np.concatenate(bx).reshape(-1, 4), np.concatenate(sc_l),
                                               tile_id=np.concatenate(tid), cut=np.concatenate(cut))
                else:
                    raise ValueError(mode)
                dets += _to_coco_dets(im["id"], np.asarray(xyxy), np.asarray(sc), _scale(im, to_orig))
            tm.n += len(pil)
            if len(paths) > 1 and (i // batch) % 100 == 0:   # không in khi đo latency (từng ảnh một)
                print(f"  RF-DETR[{mode}] {min(i + batch, len(paths))}/{len(paths)}")
    tm.t = time.time() - t0
    return dets, tm


def select_on_val(candidates: dict, gt_val: dict, *, metric: str = "AP50") -> tuple[str, dict, dict]:
    """candidates: {tên: hàm() -> dets trên val}. Chọn cách suy luận (cỡ ảnh, pad/tiles...) theo metric trên VAL, không
    nhìn test. Trả về (tên tốt nhất, bảng metric từng cách, dets val của cách tốt nhất)."""
    table, all_dets = {}, {}
    for name, fn in candidates.items():
        t0 = time.time()
        d = fn()
        m = coco_metrics(gt_val, d)
        table[name] = {**m, "sec": round(time.time() - t0, 1)}
        all_dets[name] = d
        print(f"  val [{name}]: AP50 {m['AP50']}  R50 {m['R50']}  AP {m['AP']}  ({table[name]['sec']} s)")
    best = max(table, key=lambda k: (table[k][metric], table[k]["R50"]))
    print(f"-> chọn '{best}' theo {metric} trên val")
    select_on_val.last = all_dets   # v5: dự đoán val của mọi cách (so theo cặp)
    return best, table, all_dets[best]


class HwMonitor:
    """Ghi mức dùng GPU (nvidia-smi) và CPU mỗi `every` giây vào file; summary() cho trung bình. Dùng để kiểm tra trên
    Kaggle xem GPU hay CPU là nút thắt (GPU dưới khoảng 70 % trong khi CPU gần 100 % = dữ liệu không kịp)."""

    def __init__(self, path, every: float = 30.0):
        self.path, self.every, self._stop = Path(path), every, threading.Event()
        self.rows: list[dict] = []
        self.marks: dict[str, float] = {}
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()
        return self

    def _cpu(self):
        try:
            with open("/proc/stat") as f:
                v = [float(x) for x in f.readline().split()[1:]]
            return v[3] + v[4], sum(v)
        except Exception:
            return None

    def _run(self):
        last = self._cpu()
        while not self._stop.wait(self.every):
            row = {"t": round(time.time())}
            try:
                q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
                row["gpu"] = [[float(x) for x in ln.split(",")] for ln in q.strip().splitlines() if ln.strip()]
            except Exception:
                pass
            cur = self._cpu()
            if last and cur and cur[1] > last[1]:
                row["cpu_pct"] = round(100 * (1 - (cur[0] - last[0]) / (cur[1] - last[1])), 1)
            last = cur
            self.rows.append(row)
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def mark(self, name: str) -> None:
        """Đánh dấu mốc (train_start, train_end): summary() chỉ tính trong khoảng train, không lẫn lúc dựng dữ liệu/đánh giá."""
        self.marks[name] = time.time()

    def stop(self) -> dict:
        self._stop.set()
        return self.summary()

    def summary(self) -> dict:
        t0, t1 = self.marks.get("train_start", 0), self.marks.get("train_end", float("inf"))
        rows = [r for r in self.rows if t0 <= r["t"] <= t1] or self.rows
        g = [r["gpu"] for r in rows if r.get("gpu")]
        c = [r["cpu_pct"] for r in rows if "cpu_pct" in r]
        out = {"n": len(rows), "window": "train" if "train_start" in self.marks else "session"}
        if g:
            ng = len(g[0])
            out["gpu_util_mean"] = [round(float(np.mean([x[i][0] for x in g if len(x) > i])), 1) for i in range(ng)]
            out["gpu_mem_max_mb"] = [max(x[i][1] for x in g if len(x) > i) for i in range(ng)]
        if c:
            out["cpu_pct_mean"] = round(float(np.mean(c)), 1)
        msg = ""
        if g and c:
            gm = float(np.mean(out["gpu_util_mean"]))
            if gm < 70 and out["cpu_pct_mean"] > 85:
                msg = "GPU chờ dữ liệu: CPU là nút thắt"
            elif gm >= 85:
                msg = "GPU gần kín: GPU là nút thắt"
            elif gm < 70 and out["cpu_pct_mean"] < 50:
                msg = "GPU và CPU đều rảnh: đang chờ đọc ảnh từ ổ (I/O là nút thắt)"
        out["verdict"] = msg
        return out


# ============================================================================ 11. v5: val NOMAD 15 actor, mẫu âm khó, so hai run theo actor
# Phương án 26/10/2026 (Claude Doc "Phương án cải thiện NOMAD, ForestPersons và joint", bước A–C). Mục này không sửa phần
# code nhãn (mục 1–3b): nhãn sạch và nhãn dựng sẵn của 02c (fa26-labels-v4) vẫn y như v4. Split v5 chỉ chuyển ảnh NOMAD
# (cùng box của chúng) giữa train và val SAU khi tính nhãn; mọi quy tắc sửa nhãn chỉ xét từng ảnh nên không đổi gì khác.

# Val lúc stage (nomad_actor_split, seed 0): 10 actor, chỉ 1 actor Paintball trong khi test có 10/20 actor Paintball; chọn
# checkpoint và cỡ suy luận trên 1000 ảnh val từng xếp NOMAD v4 trên joint v4, ngược với test. Val v5: 15 actor trong 80
# actor không thuộc test, theo tỉ lệ địa điểm của 80 actor đó (School 4, Paintball 3, Forest 2, Golf Course 2, Lake 1,
# School (Nature) 1, Farm 1, Quarry 1), giữ val cũ nhiều nhất có thể. Actor chuyển chọn bằng
# random.Random(f"0-{địa điểm}").sample(danh sách actor đã sắp xếp, số cần): thêm 82 (Farm), 84 (Golf Course), 11 và 12
# (Paintball), 95 (Quarry), 92 (School); 69 (School (Nature)) về train. Train còn 65 actor. Test giữ nguyên 20 actor.
NOMAD_TEST_ACTORS = (6, 13, 18, 28, 33, 34, 37, 39, 46, 50, 52, 54, 62, 63, 65, 66, 75, 80, 86, 98)
NOMAD_VAL_ACTORS = {"v4": (10, 19, 40, 43, 61, 69, 72, 76, 78, 83),
                    "v5": (10, 11, 12, 19, 40, 43, 61, 72, 76, 78, 82, 83, 84, 92, 95)}


def nomad_split_version() -> str:
    """Split NOMAD đang dùng (biến FA26_NOMAD_SPLIT): "v5" (mặc định) hoặc "v4" (val lúc stage). Chỉ đặt "v4" để đo lại
    model v4: model v4 đã học 6 actor của val v5 (11, 12, 82, 84, 92, 95), đo chúng trên val v5 là đo trên ảnh đã học."""
    v = os.environ.get("FA26_NOMAD_SPLIT", "v5")
    if v not in NOMAD_VAL_ACTORS:
        raise ValueError(f"FA26_NOMAD_SPLIT = {v!r}: chỉ có {sorted(NOMAD_VAL_ACTORS)}")
    return v


def apply_nomad_split(lab: dict, version: str) -> dict:
    """Nhãn sạch NOMAD theo split lúc stage -> split `version`: ảnh train/val (cùng box) chia lại theo actor; test và
    test_eval giữ nguyên (cùng đối tượng, md5 test không đổi). Dừng nếu test hoặc val lúc stage khác danh sách cố định."""
    test_actors = {im["actor"] for im in lab["test"]["images"]}
    if test_actors != set(NOMAD_TEST_ACTORS):
        raise RuntimeError(f"Test NOMAD có actor {sorted(test_actors)}, khác 20 actor test cố định {NOMAD_TEST_ACTORS}: "
                           f"dataset fa26-nomad không phải bản nhóm đã stage. Báo nhóm, không train.")
    stage_val = {im["actor"] for im in lab["val"]["images"]}
    if stage_val != set(NOMAD_VAL_ACTORS["v4"]):
        raise RuntimeError(f"Val NOMAD lúc stage có actor {sorted(stage_val)}, khác val v4 {NOMAD_VAL_ACTORS['v4']}. Báo nhóm.")
    if version == "v4":
        return lab
    want = set(NOMAD_VAL_ACTORS[version])
    ims = lab["train"]["images"] + lab["val"]["images"]
    to = {im["id"]: ("val" if im["actor"] in want else "train") for im in ims}
    anns = lab["train"]["annotations"] + lab["val"]["annotations"]
    out = dict(lab)
    for s in ("train", "val"):
        out[s] = {"images": sorted(({**im, "split": s} for im in ims if to[im["id"]] == s), key=lambda im: im["id"]),
                  "annotations": sorted((a for a in anns if to[a["image_id"]] == s), key=lambda a: a["id"]),
                  "categories": lab[s]["categories"]}
    got = {im["actor"] for im in out["val"]["images"]}
    if got != want:
        raise RuntimeError(f"Val {version}: thiếu actor {sorted(want - got)} trong nhãn train/val")
    return out


_staged_base_labels = Staged.labels   # bản v4: nhãn sạch theo split lúc stage


def _staged_labels(self) -> dict:
    """Nhãn sạch dùng ở mọi notebook: như v4, riêng NOMAD chia lại train/val theo nomad_split_version()."""
    lab = _staged_base_labels(self)
    if self.dataset != "nomad":
        return lab
    return self.split_labels(self.__dict__.get("_force_split") or nomad_split_version())


def _staged_split_labels(self, version: str) -> dict:
    """Nhãn sạch theo một split NOMAD cụ thể ("v4" | "v5"), không phụ thuộc biến FA26_NOMAD_SPLIT."""
    lab = _staged_base_labels(self)
    if self.dataset != "nomad":
        return lab
    cache = self.__dict__.setdefault("_split_cache", {})
    if cache.get(version, (None,))[0] is not lab:
        cache[version] = (lab, apply_nomad_split(lab, version))
        if version != "v4":
            d = cache[version][1]
            print(f"NOMAD split {version}: val {len(NOMAD_VAL_ACTORS[version])} actor ({len(d['val']['images'])} ảnh), train "
                  f"{len({im['actor'] for im in d['train']['images']})} actor ({len(d['train']['images'])} ảnh), test giữ nguyên")
    return cache[version][1]


_staged_check_stored_v4 = Staged.check_stored


def _staged_check_stored(self) -> list[str]:
    """Như v4: so với nhãn lưu lúc stage, nên so theo split lúc stage."""
    old = self.__dict__.get("_force_split")
    self._force_split = "v4"
    try:
        return _staged_check_stored_v4(self)
    finally:
        self._force_split = old


Staged.base_labels = _staged_base_labels
Staged.labels = _staged_labels
Staged.split_labels = _staged_split_labels
Staged.check_stored = _staged_check_stored

_save_label_cache_v4 = save_label_cache


def save_label_cache(st, out_dir) -> Path:
    """Như v4. Nhãn dựng sẵn luôn theo split lúc stage, nên một bản dùng chung cho code v4 và v5."""
    old = st.__dict__.get("_force_split")
    st._force_split = "v4"
    try:
        return _save_label_cache_v4(st, out_dir)
    finally:
        st._force_split = old


_build_joint_v4 = build_joint


def build_joint(out_root, search_root: str | None = None) -> dict:
    """Như v4, ghi thêm split NOMAD (nomad_split, nomad_val_actors) vào JOINT.json: notebook train dừng nếu split của
    fa26-joint khác split của code."""
    meta = _build_joint_v4(out_root, search_root)
    meta["nomad_split"] = nomad_split_version()
    meta["nomad_val_actors"] = list(NOMAD_VAL_ACTORS[meta["nomad_split"]])
    save_json(meta, Path(out_root) / "JOINT.json")
    print(f"Split NOMAD của bộ gộp: {meta['nomad_split']} (val actor {meta['nomad_val_actors']})")
    return meta


_joint_labels_v4 = JointStaged.labels


def _joint_labels(self) -> dict:
    if self._lab is None:
        have, cur = self.meta.get("nomad_split", "v4"), nomad_split_version()
        if have != cur:
            msg = (f"Dataset fa26-joint trong Input tạo với split NOMAD {have}, notebook đang dùng split {cur}: chọn đúng version "
                   f"của fa26-joint (split v4: version cũ mà joint v4 đã train, dùng cho MODE = 'scratch4' (run S) và 'ft'; split v5: "
                   f"version tạo bằng 01c v5, dùng cho MODE = 'scratch').")
            if os.environ.get("FA26_ALLOW_JOINT_STALE") != "1":
                raise RuntimeError(msg)
            print("CẢNH BÁO:", msg)
    return _joint_labels_v4(self)


JointStaged.labels = _joint_labels


def take_images(d: dict, n, seed: int = 0) -> dict:
    """n ảnh ngẫu nhiên (cố định theo seed, cùng cách với Staged.subset) của một tập COCO; n None/0 hoặc đủ lớn: cả tập."""
    if not n or n >= len(d["images"]):
        return d
    ims = sorted(d["images"], key=lambda im: im["id"])
    random.Random(seed).shuffle(ims)
    keep = {im["id"] for im in ims[:n]}
    return {**d, "images": [im for im in d["images"] if im["id"] in keep],
            "annotations": [a for a in d["annotations"] if a["image_id"] in keep]}


def val_sets(st, dataset: str, n, seed: int = 0) -> dict:
    """{tập test: ảnh val để chọn cỡ suy luận và ngưỡng vận hành cho tập test đó}.
    n: số ảnh (như v4: ảnh không có vùng bỏ qua), hoặc dict theo nguồn ({"fp": 1000, "nomad": "all"}). "all" (v5): MỌI ảnh
    val của nguồn đó, kể cả ảnh có vùng bỏ qua, chấm như test (vùng bỏ qua không thưởng không phạt): số dùng để quyết định.
    Bộ gộp (v5): lấy riêng từng nguồn (v4 lấy n x 2 ảnh val gộp rồi tách)."""
    srcs = list(JOINT_SOURCES) if dataset == "joint" else [dataset]
    ns = n if isinstance(n, dict) else {s: n for s in srcs}
    out = {}
    for src in srcs:
        k = ns.get(src)
        d = st.coco("val") if k == "all" else st.trainable("val")
        if dataset == "joint":
            d = split_by_source(d)[src]
        out[src] = d if k == "all" else take_images(d, k, seed)
        assert out[src]["images"], f"val không có ảnh nguồn {src}"
    return out


# ---- AP50 theo cặp, lấy mẫu lại theo nhóm (actor NOMAD / video FP) ----

def _iou50_per_image(gt: dict, dets: list[dict], area_rng=None) -> dict:
    """{image_id: (điểm dự đoán, cờ đúng, số box GT được tính)} ở IoU 0,5, tối đa 100 dự đoán mỗi ảnh, đúng cách ghép của
    COCOeval (vùng bỏ qua và box ngoài khoảng cỡ area_rng không tính, dự đoán ghép vào chúng bỏ đi)."""
    out = {}
    E = _evaluator(gt, dets)
    if E is not None:
        E.params.iouThrs = np.array([0.5])
        E.params.maxDets = [100]
        E.params.areaRng, E.params.areaRngLbl = [list(area_rng) if area_rng else [0, 1e10]], ["all"]
        with _quiet():
            E.evaluate()
        for e in E.evalImgs:
            if e is None:
                continue
            s = np.asarray(e["dtScores"], dtype=float)
            m = np.asarray(e["dtMatches"]).reshape(1, -1)[0] > 0 if s.size else np.zeros(0, bool)
            ig = np.asarray(e["dtIgnore"]).reshape(1, -1)[0].astype(bool) if s.size else np.zeros(0, bool)
            out[e["image_id"]] = (s[~ig], m[~ig], int(np.sum(~np.asarray(e["gtIgnore"], dtype=bool))))
    if E is None:   # không ảnh nào có dự đoán: chỉ đếm GT
        lo, hi = area_rng or (0, 1e10)
        n_gt = Counter(a["image_id"] for a in gt["annotations"]
                       if not a.get("iscrowd") and lo <= a["bbox"][2] * a["bbox"][3] < hi)
        out = {i: (np.zeros(0), np.zeros(0, bool), k) for i, k in n_gt.items()}
    return out


def _ap50_from(parts: list) -> float:
    """AP50 (nội suy 101 điểm như COCOeval) từ các mảnh (điểm, cờ đúng, số GT)."""
    if not parts:
        return 0.0
    s = np.concatenate([p[0] for p in parts])
    tp = np.concatenate([p[1] for p in parts]).astype(float)
    n = sum(p[2] for p in parts)
    if n == 0:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    tp = tp[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rc, pc = ctp / n, ctp / np.maximum(ctp + cfp, np.spacing(1))
    pc = np.maximum.accumulate(pc[::-1])[::-1] if pc.size else pc
    idx = np.searchsorted(rc, np.linspace(0, 1, 101), side="left")
    q = np.append(pc, 0.0)[np.minimum(idx, len(pc))]
    return float(100 * q.mean())


def group_key(im: dict):
    """Nhóm lấy mẫu lại: actor (NOMAD), video (FP: trường seq)."""
    return im.get("seq", im["id"])


def paired_bootstrap(gt: dict, dets_a: list[dict], dets_b: list[dict], *, n: int = 2000, seed: int = 0, area_rng=None,
                     alpha: float = 0.05) -> dict:
    """AP50 của hai run trên CÙNG một tập ảnh, và hiệu b - a có khoảng tin cậy lấy mẫu lại theo nhóm (actor/video): mỗi
    lần lấy cùng một bộ nhóm cho cả hai run. Ít nhóm (val NOMAD 15 actor) thì khoảng rộng: đó là độ chắc thật của kết luận."""
    groups = defaultdict(list)
    for im in gt["images"]:
        groups[group_key(im)].append(im["id"])
    keys = sorted(groups, key=str)
    packs = []
    for dets in (dets_a, dets_b):
        R = _iou50_per_image(gt, dets, area_rng)
        packs.append([(np.concatenate([R[i][0] for i in groups[k] if i in R] or [np.zeros(0)]),
                       np.concatenate([R[i][1] for i in groups[k] if i in R] or [np.zeros(0, bool)]),
                       sum(R[i][2] for i in groups[k] if i in R)) for k in keys])
    a0, b0 = _ap50_from(packs[0]), _ap50_from(packs[1])
    rng = np.random.default_rng(seed)
    A, B = [], []
    for _ in range(n):
        idx = rng.integers(0, len(keys), len(keys))
        A.append(_ap50_from([packs[0][i] for i in idx]))
        B.append(_ap50_from([packs[1][i] for i in idx]))
    A, B = np.asarray(A), np.asarray(B)
    ok = ~(np.isnan(A) | np.isnan(B))
    d = (B - A)[ok]
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    r = lambda v: [round(float(x), 2) for x in np.percentile(v, q)]
    return {"a": round(a0, 2), "b": round(b0, 2), "diff": round(b0 - a0, 2), "diff_ci": r(d), "p_le0": round(float((d <= 0).mean()), 4),
            "a_ci": r(A[ok]), "b_ci": r(B[ok]), "n_groups": len(keys), "n_gt": int(sum(p[2] for p in packs[0])), "n_boot": int(ok.sum())}


def per_group_ap50(gt: dict, dets: list[dict], area_rng=None) -> dict:
    """AP50 từng nhóm (actor NOMAD / video FP)."""
    R = _iou50_per_image(gt, dets, area_rng)
    groups = defaultdict(list)
    for im in gt["images"]:
        groups[group_key(im)].append(im["id"])
    return {k: round(_ap50_from([R[i] for i in ids if i in R]), 2) for k, ids in sorted(groups.items(), key=lambda t: str(t[0]))}


def small_area_rng(gt: dict, px: float = 16.0) -> tuple[float, float]:
    """Khoảng diện tích (theo toạ độ của gt) của người cạnh căn diện tích < px ở ảnh đã stage (như SIZE_BINS)."""
    ks = {round(min(1.0, IMG_SIDE / max(im["width"], im["height"])), 6) for im in gt["images"]}
    assert len(ks) == 1, f"gt có nhiều tỉ lệ ảnh stage khác nhau: {ks}"
    return 0.0, (px / ks.pop()) ** 2


# ---- lưu kết quả val của một run để so hai run train ở hai tài khoản ----

_GT_IM_KEYS = ("id", "file_name", "width", "height", "orig_width", "orig_height", "seq", "actor", "location", "distance_m",
               "source", "split")


def save_val_eval(path, *, run: str, source: str, gt: dict, dets: list[dict], meta: dict | None = None) -> Path:
    """Ghi GT val (chỉ trường cần chấm) và dự đoán val của một run vào một file .json.gz: compare_val_runs so hai file mà
    không cần ảnh hay dataset, chạy được ở tài khoản nào cũng được."""
    import gzip

    data = {"run": run, "source": source, "gt_md5": gt_md5(gt), "code_md5": code_md5(), "made": time.strftime("%Y-%m-%d %H:%M"),
            "nomad_split": nomad_split_version(), "meta": meta or {},
            "gt": {"images": [{k: im[k] for k in _GT_IM_KEYS if k in im} for im in gt["images"]],
                   "annotations": [{k: a[k] for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd") if k in a}
                                   for a in gt["annotations"]], "categories": gt["categories"]},
            "dets": dets}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"Đã ghi kết quả val {source} của {run}: {path} ({len(gt['images'])} ảnh, {len(dets)} dự đoán)")
    return path


def load_val_eval(path) -> dict:
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def compare_val_runs(base, new, *, n: int = 2000, seed: int = 0, actors=None) -> dict:
    """So hai file save_val_eval của CÙNG một tập val (base: run gốc, new: run có thay đổi): AP50 toàn tập và người < 16 px,
    hiệu new - base với khoảng tin cậy 95 % theo actor/video. Dừng nếu hai file không cùng nhãn val.
    actors (27/10): chỉ so trên các actor này (vd. 9 actor val chung của split v4 và v5 khi so với joint v4)."""
    A, B = (load_val_eval(p) if not isinstance(p, dict) else p for p in (base, new))
    if A["gt_md5"] != B["gt_md5"]:
        raise RuntimeError(f"Hai run không chấm trên cùng nhãn val ({A['run']}: {A['gt_md5'][:8]}, {B['run']}: "
                           f"{B['gt_md5'][:8]}): khác split hoặc khác bản nhãn, không so được.")
    gt, da, db = A["gt"], A["dets"], B["dets"]
    if actors is not None:
        keep = {im["id"] for im in gt["images"] if im.get("actor") in set(actors)}
        miss = set(actors) - {im.get("actor") for im in gt["images"]}
        if not keep:
            raise RuntimeError(f"Val không có actor nào trong {sorted(actors)}: không lọc theo actor được")
        if miss:
            print(f"CẢNH BÁO: val không có actor {sorted(miss)} (chỉ so trên {len(set(actors)) - len(miss)} actor)")
        gt = {**gt, "images": [im for im in gt["images"] if im["id"] in keep],
              "annotations": [a for a in gt["annotations"] if a["image_id"] in keep]}
        da, db = ([d for d in D if d["image_id"] in keep] for D in (da, db))
    out = {"source": A["source"], "base": A["run"], "new": B["run"], "gt_md5": A["gt_md5"],
           "actors": sorted(actors) if actors is not None else None,
           "all": paired_bootstrap(gt, da, db, n=n, seed=seed)}
    if A["source"] == "nomad":
        out["lt16"] = paired_bootstrap(gt, da, db, n=n, seed=seed, area_rng=small_area_rng(gt))
        out["per_actor"] = {"base": per_group_ap50(gt, da), "new": per_group_ap50(gt, db)}
    for k in ("all", "lt16"):
        if k in out:
            r = out[k]
            print(f"[{A['source']}] {'mọi người' if k == 'all' else 'người < 16 px'}: AP50 {A['run']} {r['a']} -> {B['run']} "
                  f"{r['b']} (hiệu {r['diff']:+.2f}, CI95 {r['diff_ci'][0]:+.2f}..{r['diff_ci'][1]:+.2f}, "
                  f"P(hiệu <= 0) = {r['p_le0']}, {r['n_groups']} nhóm, {r['n_gt']} người)")
    return out


def val_breakdown(ve: dict) -> dict:
    """28/10: AP50 val của một file save_val_eval theo độ cao (NOMAD) và theo cỡ người (SIZE_BINS, cạnh căn diện tích ở
    ảnh đã stage): xem phần tăng/giảm của một run nằm ở đâu. Chỉ để đọc, luật quyết định vẫn là decide_change."""
    gt, dets = ve["gt"], ve["dets"]
    out = {"all": coco_metrics(gt, dets)["AP50"], "by_distance": {}, "by_size": {}}
    by_d = defaultdict(list)
    for im in gt["images"]:
        if im.get("distance_m") is not None:
            by_d[im["distance_m"]].append(im["id"])
    for d in sorted(by_d):
        out["by_distance"][d] = coco_metrics(gt, dets, img_ids=by_d[d], skip_empty=True)["AP50"]
    k = small_area_rng(gt, 1.0)[1] ** -0.5   # hệ số toạ độ gt -> ảnh đã stage
    for lbl, lo, hi in SIZE_BINS:
        r = coco_metrics(gt, dets, skip_empty=True, area_rng=((lo / k) ** 2, (hi / k) ** 2))
        out["by_size"][lbl] = {"AP50": r["AP50"], "n_gt": r["n_gt"]}
    return out


def decide_change(nomad_cmp: dict, fp_cmp: dict | None = None, fp_max_drop: float = 0.5) -> dict:
    """Luật nhận một thay đổi (phương án 26/10): AP50 val NOMAD tăng với CI95 theo actor nằm trên 0, và AP50 val FP không
    giảm quá fp_max_drop điểm (bộ gộp)."""
    up = nomad_cmp["all"]["diff_ci"][0] > 0
    fp_ok = fp_cmp is None or fp_cmp["all"]["diff"] >= -fp_max_drop
    why = []
    why.append(f"NOMAD val {nomad_cmp['all']['diff']:+.2f}, CI95 thấp nhất {nomad_cmp['all']['diff_ci'][0]:+.2f} "
               f"({'trên 0' if up else 'chưa trên 0'})")
    if fp_cmp is not None:
        why.append(f"FP val {fp_cmp['all']['diff']:+.2f} ({'đạt' if fp_ok else 'giảm quá'} ngưỡng -{fp_max_drop})")
    ok = bool(up and fp_ok)
    print(("NHẬN" if ok else "KHÔNG NHẬN") + " thay đổi: " + "; ".join(why))
    return {"accept": ok, "why": why}


# ---- trọng số run cũ, ảnh gốc val (bước A2), mẫu âm khó (bước A3) ----

def find_weights(file_name: str, wandb_models: list[tuple[str, str]] = (), dst=None) -> Path:
    """best.pt của một run cũ: ưu tiên file `file_name` (vd. "joint_v4_best.pt") ở bất kỳ đâu trong Input (tải best.pt từ
    wandb hoặc output của run đó, đổi tên, tạo dataset riêng); không có thì thử lần lượt artifact wandb
    model-{dataset}-{model}:best trong wandb_models [(dataset, model), ...]."""
    import glob as _glob

    root = os.environ.get("FA26_INPUT") or ("/kaggle/input" if IS_KAGGLE else str(WORK_DIR))
    hits = sorted(_glob.glob(f"{root}/**/{file_name}", recursive=True))
    if hits:
        print(f"{file_name}: dùng {hits[0]}")
        return Path(hits[0])
    for ds, model in wandb_models:
        d = fetch_model(ds, model, Path(dst or WORK_DIR) / f"model-{ds}-{model}")
        if d:
            p = next(iter(sorted(Path(d).rglob("best.pt"))), None)
            if p:
                print(f"{file_name}: tải từ wandb model-{ds}-{model}:best -> {p}")
                return p
    raise FileNotFoundError(f"Không thấy {file_name} trong Input, cũng không tải được từ wandb {list(wandb_models)}. Tải best.pt "
                            f"của run đó (wandb: artifact model-…:best, hoặc tab Output của notebook train), đổi tên thành "
                            f"{file_name}, tạo một dataset Private rồi thêm vào Input.")


def pick_val_orig(val: dict, actors, per: int = 10, seed: int = 0) -> list[dict]:
    """Bước A2: `per` ảnh mỗi actor mỗi độ cao, ngẫu nhiên cố định theo seed, trong các ảnh val không có vùng bỏ qua."""
    bad = {a["image_id"] for a in val["annotations"] if a.get("iscrowd")}
    by = defaultdict(list)
    for im in sorted(val["images"], key=lambda im: im["file_name"]):
        if im["actor"] in set(actors) and im["id"] not in bad:
            by[(im["actor"], im["distance_m"])].append(im)
    out = []
    for k in sorted(by):
        lst = list(by[k])
        random.Random(f"{seed}-{k[0]}-{k[1]}").shuffle(lst)
        out += lst[:per]
    return out


def mine_hard_negatives(gt: dict, dets: list[dict], *, thr: float = 0.5, margin: float = 4.0) -> dict:
    """Bước A3: dự đoán có điểm >= thr mà không chạm box GT nào (kể cả vùng bỏ qua) sau khi nới mỗi box GT `margin` px:
    {image_id: [[x0, y0, x1, y1, điểm], ...]} theo toạ độ của gt (ảnh đã stage)."""
    g = defaultdict(list)
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        g[a["image_id"]].append((x - margin, y - margin, x + w + margin, y + h + margin))
    ids = {im["id"] for im in gt["images"]}
    out = defaultdict(list)
    for d in dets:
        if d["score"] < thr or d["image_id"] not in ids:
            continue
        x, y, w, h = d["bbox"]
        x0, y0, x1, y1 = x, y, x + w, y + h
        if any(x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1 for bx0, by0, bx1, by1 in g[d["image_id"]]):
            continue
        out[d["image_id"]].append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1), round(float(d["score"]), 4)])
    return dict(out)


def write_hard_negatives(path, gt: dict, hn: dict, *, drop=(), meta: dict | None = None) -> Path:
    """Ghi mẫu âm khó cho notebook train: {"boxes": {file_name NOMAD: [[x0, y0, x1, y1] chuẩn hoá 0..1]}}. drop: các
    (image_id, chỉ số box) đã xem bằng mắt là người thật (người qua đường không có nhãn) -> bỏ."""
    ims = {im["id"]: im for im in gt["images"]}
    drop = {tuple(x) for x in drop}
    boxes, n = {}, 0
    for iid, bs in sorted(hn.items()):
        im = ims[iid]
        keep = [[round(b[0] / im["width"], 6), round(b[1] / im["height"], 6), round(b[2] / im["width"], 6),
                 round(b[3] / im["height"], 6)] for j, b in enumerate(bs) if (iid, j) not in drop]
        if keep:
            boxes[im["file_name"]] = keep
            n += len(keep)
    data = {"version": 1, "made": time.strftime("%Y-%m-%d %H:%M"), "code_md5": code_md5(), "nomad_split": nomad_split_version(),
            "n_images": len(boxes), "n_boxes": n, "n_dropped": len(drop), "meta": meta or {}, "boxes": boxes}
    save_json(data, path)
    print(f"Mẫu âm khó: {n} box trên {len(boxes)} ảnh (bỏ {len(drop)} box là người thật) -> {path}")
    return Path(path)


def load_hard_negatives(path) -> dict | None:
    """{tên ảnh YOLO: box chuẩn hoá} cho CropYOLODataset; tên ảnh của bộ NOMAD và của bộ gộp (tiền tố "nomad__")."""
    if not path:
        return None
    d = load_json(path)
    assert d.get("version") == 1 and "boxes" in d, f"{path} không phải file mẫu âm khó (write_hard_negatives)"
    out = {}
    for fn, bs in d["boxes"].items():
        bs = [list(map(float, b[:4])) for b in bs]
        out[_flat(fn)] = bs
        out[_flat(f"nomad/{fn}")] = bs
    return out


def hn_contact_sheet(st, gt: dict, items: list[tuple[int, int, list]], out_png, cols: int = 10, cell: int = 192,
                     context: float = 4.0) -> Path:
    """Ảnh lưới để xem bằng mắt các mẫu âm khó: items = [(image_id, chỉ số box, box px)], mỗi ô là vùng quanh box (cạnh
    `context` lần box, tối thiểu 48 px) phóng lên `cell` px, box vẽ đỏ, số thứ tự ở góc."""
    from PIL import Image, ImageDraw

    ims = {im["id"]: im for im in gt["images"]}
    rows = max(1, math.ceil(len(items) / cols))
    sheet = Image.new("RGB", (cols * cell, rows * cell), (40, 40, 40))
    dr = ImageDraw.Draw(sheet)
    for k, (iid, _, b) in enumerate(items):
        with Image.open(st.image_path(ims[iid])) as img:
            img = img.convert("RGB")
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            side = max(48.0, context * max(b[2] - b[0], b[3] - b[1]))
            x0, y0 = cx - side / 2, cy - side / 2
            crop = img.crop((int(x0), int(y0), int(x0 + side), int(y0 + side))).resize((cell, cell), Image.BILINEAR)
        f = cell / side   # khung đỏ vẽ lùi ra ngoài box 3 px để không che vật bên trong
        ImageDraw.Draw(crop).rectangle([(b[0] - int(x0)) * f - 3, (b[1] - int(y0)) * f - 3, (b[2] - int(x0)) * f + 3,
                                        (b[3] - int(y0)) * f + 3], outline=(255, 0, 0), width=2)
        sheet.paste(crop, ((k % cols) * cell, (k // cols) * cell))
        dr.text(((k % cols) * cell + 4, (k // cols) * cell + 2), str(k), fill=(255, 255, 0))
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, quality=90)
    return out_png


def predict_yolo_multi(weights, images: list[dict], paths: list[Path], *, imgsz: int, batch: int = 2, half: bool = True,
                       to_orig: bool = False, conf: float = 0.001) -> list[dict]:
    """predict_yolo chia đôi danh sách ảnh cho 2 GPU (mỗi GPU một bản model, chạy song song); 1 GPU hoặc CPU: như cũ."""
    import torch

    ng = torch.cuda.device_count()
    if ng < 2 or len(paths) < 2:
        return predict_yolo(weights, images, paths, imgsz=imgsz, batch=batch, half=half and ng > 0,
                            device=0 if ng else "cpu", to_orig=to_orig, conf=conf)[0]
    yolo_fp32_box_decode()
    k = (len(paths) + 1) // 2
    parts = [(images[:k], paths[:k], 0), (images[k:], paths[k:], 1)]
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda p: predict_yolo(weights, p[0], p[1], imgsz=imgsz, batch=batch, half=half, device=p[2],
                                                 to_orig=to_orig, conf=conf)[0], parts))
    return res[0] + res[1]


VAL_ORIG_MANIFEST = "A2_ORIG.json"   # dataset fa26-nomad-val-orig (notebook 01d trên Colab)


def find_val_orig(search_root: str | None = None) -> tuple[dict, dict]:
    """Ảnh gốc val của bước A2: (manifest, {file_name: đường dẫn ảnh gốc}). Đọc được cả khi Kaggle giữ images_orig.tar,
    tự giải nén nó thành thư mục, hay bỏ thư mục bọc."""
    import tarfile

    root = Path(search_root or os.environ.get("FA26_INPUT") or ("/kaggle/input" if IS_KAGGLE else WORK_DIR))
    hits = sorted({d / VAL_ORIG_MANIFEST for d, files in _walk_inputs(root) if VAL_ORIG_MANIFEST in files})
    if not hits:
        raise FileNotFoundError(f"Không thấy {VAL_ORIG_MANIFEST} trong Input: chạy notebook 01d (Colab) rồi thêm dataset "
                                f"fa26-nomad-val-orig vào Input.")
    base = hits[0].parent
    man = load_json(hits[0])
    tar = next((p for p in (base / "images_orig.tar",) if p.is_file()), None)
    out_dir = SCRATCH / "val_orig"
    if tar is not None and not (out_dir / ".done").exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as tf:
            tf.extractall(out_dir, filter="data") if sys.version_info >= (3, 12) else tf.extractall(out_dir)
        (out_dir / ".done").touch()
    paths, miss = {}, []
    for f in man["files"]:
        fn = f["file_name"]
        p = next((q for q in (out_dir / fn, base / "images_orig" / fn, base / "images_orig.tar" / fn, base / fn) if q.is_file()), None)
        if p is None:
            miss.append(fn)
        else:
            paths[fn] = p
    print(f"Ảnh gốc val (bước A2): {len(paths)}/{len(man['files'])} ảnh từ {base}" + (f"; thiếu {miss[:3]}" if miss else ""))
    if len(miss) > 0.05 * len(man["files"]):
        raise RuntimeError(f"Thiếu {len(miss)} ảnh gốc: dataset fa26-nomad-val-orig chưa đủ, chạy lại 01d.")
    return man, paths


# ============================================================================ 12. v5 (27/10): lật ảnh khi suy luận, ghép model, train tiếp
# Phân tích 27/10 trên dự đoán test của joint v4 (chỉ để chẩn đoán, không chọn gì theo test): phần mất lớn nhất là người tí
# hon không được tìm thấy (dưới 8 px: 8 %, 8–16 px: 27 % ở điểm >= 0,3); box tìm được không lệch cỡ hay tâm (chỉ 1–3 % người
# hụt vì IoU 0,3–0,5); báo động giả lặp lại ở khung kề gần như người thật (72 % so với 68 %), nên chấm lại theo khung kề làm
# AP50 giảm; ghép joint v4 + NOMAD v4 kiểu WBF tăng AP50 test 36,76 -> 38,25. Mục này thêm: lật ảnh khi suy luận và ghép
# model (fuse_views), lặp ảnh có mẫu âm khó (FA26_HN_REPEAT, mục 10), giữ cấu hình train giữa các phiên (guard_train_config).

FUSE_IOU = 0.55   # ngưỡng IoU gộp box giữa các lượt (ảnh thường + ảnh lật, hoặc nhiều model), như WBF gốc


def _iou_xyxy(b: np.ndarray, B: np.ndarray) -> np.ndarray:
    x0, y0 = np.maximum(b[0], B[:, 0]), np.maximum(b[1], B[:, 1])
    x1, y1 = np.minimum(b[2], B[:, 2]), np.minimum(b[3], B[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = (b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter
    return inter / np.maximum(union, 1e-9)


def fuse_views(views, *, iou_thr: float = FUSE_IOU, weights=None, top: int | None = 100) -> tuple[np.ndarray, np.ndarray]:
    """Gộp dự đoán nhiều lượt trên CÙNG một ảnh (ảnh thường + ảnh lật, hoặc nhiều model) kiểu Weighted Boxes Fusion
    (Solovyev và cộng sự, 2021). Duyệt box theo điểm giảm dần; box có IoU >= iou_thr với một cụm chưa có lượt của nó thì
    nhập cụm đó (cụm IoU cao nhất trước), không thì lập cụm mới. Box cụm = trung bình box thành viên theo điểm; điểm cụm =
    tổng điểm x trọng số / tổng trọng số, tức lượt nào không thấy thì tính 0: box chỉ một lượt thấy bị hạ điểm.
    views: [(xyxy (n, 4), điểm (n,)), ...]. Trả (xyxy, điểm) theo điểm giảm dần, tối đa `top` box."""
    w = np.asarray([1.0] * len(views) if weights is None else weights, dtype=np.float64)
    assert len(w) == len(views) and (w > 0).all(), weights
    items = []
    for v, (xy, sc) in enumerate(views):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 4)
        sc = np.asarray(sc, dtype=np.float64).reshape(-1)
        assert len(xy) == len(sc), (len(xy), len(sc))
        items += [(float(sc[j]) * w[v], v, xy[j]) for j in range(len(sc))]
    items.sort(key=lambda t: -t[0])
    F = np.zeros((0, 4))
    S, B, V = [], [], []
    for s, v, b in items:
        j = -1
        if len(F):
            io = _iou_xyxy(b, F)
            for k in np.argsort(-io, kind="stable"):
                if io[k] < iou_thr:
                    break
                if v not in V[k]:
                    j = int(k)
                    break
        if j < 0:
            S.append(s), B.append(b * s), V.append({v})
            F = np.vstack([F, b[None]])
        else:
            S[j] += s
            B[j] = B[j] + b * s
            V[j].add(v)
            if S[j] > 0:
                F[j] = B[j] / S[j]
    sc = np.asarray(S, dtype=np.float64) / float(w.sum())
    order = np.argsort(-sc, kind="stable")[: top or None]
    return F[order], sc[order]


def _xyxy_scores(dets: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    xy = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in dets],
                  dtype=np.float64).reshape(-1, 4)
    return xy, np.array([d["score"] for d in dets], dtype=np.float64)


def fuse_runs(runs: list[list[dict]], *, weights=None, iou_thr: float = FUSE_IOU, top: int = 100) -> list[dict]:
    """Ghép dự đoán COCO của nhiều model trên cùng các ảnh, cùng hệ toạ độ (fuse_views từng ảnh). Ảnh mà một model không
    có dự đoán nào vẫn được tính (lượt đó coi như không thấy gì)."""
    by = [defaultdict(list) for _ in runs]
    for r, D in zip(by, runs):
        for d in D:
            r[d["image_id"]].append(d)
    out = []
    for i in sorted(set().union(*[set(r) for r in by])):
        xy, sc = fuse_views([_xyxy_scores(r.get(i, [])) for r in by], iou_thr=iou_thr, weights=weights, top=top)
        out += _to_coco_dets(i, xy, sc, (1.0, 1.0), top=top)
    return out


_predict_yolo_v4 = predict_yolo


def predict_yolo(weights, images: list[dict], paths: list[Path], *, imgsz: int, person_cls: int | None = 0,
                 batch: int = 16, half: bool = True, device=0, conf: float = 0.001, to_orig: bool = True,
                 flip: bool = False) -> tuple[list[dict], Timer]:
    """Như v4. flip=True (27/10): chạy thêm trên ảnh lật ngang, đưa box của lượt lật về ảnh thường rồi gộp hai lượt bằng
    fuse_views (người thấy ở cả hai lượt giữ điểm, box chỉ một lượt thấy bị hạ nửa điểm). Thời gian gấp đôi."""
    if not flip:
        return _predict_yolo_v4(weights, images, paths, imgsz=imgsz, person_cls=person_cls, batch=batch, half=half,
                                device=device, conf=conf, to_orig=to_orig)
    import cv2
    from ultralytics import YOLO

    yolo_fp32_box_decode()
    model = YOLO(str(weights))
    kw = dict(stream=True, conf=conf, max_det=100, imgsz=imgsz, **yolo_prec(half),
              classes=None if person_cls is None else [person_cls], device=device, verbose=False)
    dets, tm = [], Timer()
    t0 = time.time()
    batch = max(1, int(batch))
    for i in range(0, len(paths), batch):
        arrs = []
        for p in paths[i:i + batch]:
            a = cv2.imread(str(p), cv2.IMREAD_COLOR)   # BGR, như Ultralytics tự đọc từ đường dẫn
            if a is None:
                raise FileNotFoundError(f"Không đọc được ảnh {p}")
            arrs.append(a)
        views = []
        for flipped in (False, True):
            src = [np.ascontiguousarray(a[:, ::-1]) for a in arrs] if flipped else arrs
            out = []
            for a, r in zip(src, model.predict(source=src, batch=len(src), **kw)):
                xy = r.boxes.xyxy.cpu().numpy().astype(np.float64).reshape(-1, 4)
                if flipped:
                    W = float(a.shape[1])
                    xy = np.stack([W - xy[:, 2], xy[:, 1], W - xy[:, 0], xy[:, 3]], 1)
                out.append((xy, r.boxes.conf.cpu().numpy().astype(np.float64)))
            assert len(out) == len(src), (len(out), len(src))
            views.append(out)
        for im, a, v0, v1 in zip(images[i:i + batch], arrs, views[0], views[1]):
            xy, sc = fuse_views([v0, v1])
            dets += _to_coco_dets(im["id"], xy, sc, _file_scale(im, to_orig, a.shape[:2]))
            tm.n += 1
        done = min(i + batch, len(paths))
        if done == len(paths) or done // 1000 > i // 1000:
            print(f"  YOLO (lật) {done}/{len(paths)}")
    tm.t = time.time() - t0
    return dets, tm


_predict_yolo_multi_v5 = predict_yolo_multi


def predict_yolo_multi(weights, images: list[dict], paths: list[Path], *, imgsz: int, batch: int = 2, half: bool = True,
                       to_orig: bool = False, conf: float = 0.001, flip: bool = False) -> list[dict]:
    """Như bản v5 (chia ảnh cho 2 GPU), thêm flip (xem predict_yolo)."""
    import torch

    if not flip:
        return _predict_yolo_multi_v5(weights, images, paths, imgsz=imgsz, batch=batch, half=half, to_orig=to_orig, conf=conf)
    ng = torch.cuda.device_count()
    if ng < 2 or len(paths) < 2:
        return predict_yolo(weights, images, paths, imgsz=imgsz, batch=batch, half=half and ng > 0,
                            device=0 if ng else "cpu", to_orig=to_orig, conf=conf, flip=True)[0]
    yolo_fp32_box_decode()
    k = (len(paths) + 1) // 2
    parts = [(images[:k], paths[:k], 0), (images[k:], paths[k:], 1)]
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda p: predict_yolo(weights, p[0], p[1], imgsz=imgsz, batch=batch, half=half, device=p[2],
                                                 to_orig=to_orig, conf=conf, flip=True)[0], parts))
    return res[0] + res[1]


def parse_infer(name: str) -> tuple[int, bool]:
    """Tên cách suy luận trong select_on_val: "imgsz3840" -> (3840, False); "imgsz3840f" (lật) -> (3840, True)."""
    m = re.fullmatch(r"imgsz(\d+)(f?)", name)
    if not m:
        raise ValueError(f"Tên cách suy luận lạ: {name!r}")
    return int(m.group(1)), bool(m.group(2))


def guard_train_config(save_dir, cfg: dict, *, resume: bool) -> dict:
    """Cấu hình train (điểm khởi đầu, tỉ lệ FP, mẫu âm khó, lr, số epoch...) ghi vào <save_dir>/fa26_train_config.json; file
    này được đẩy lên wandb cùng checkpoint (yolo_callbacks đẩy fa26_*.json) và tải về khi train tiếp. Train tiếp mà cấu hình
    khác lúc bắt đầu thì dừng: hai phiên của một run phải học theo cùng một cách."""
    cfg = json.loads(json.dumps(cfg))
    p = Path(save_dir) / "fa26_train_config.json"
    if resume and p.exists():
        old = load_json(p)
        diff = {k: [old.get(k), v] for k, v in cfg.items() if old.get(k) != v}
        if diff:
            raise RuntimeError(f"Cấu hình train khác lúc bắt đầu run này: {diff} (cũ -> mới). Giữ nguyên cấu hình như phiên "
                               f"đầu, hoặc đổi FA26_RUN_SUFFIX để bắt đầu một run mới.")
        print("Cấu hình train khớp phiên đầu:", cfg)
        return old
    if resume:
        print("Checkpoint chưa có fa26_train_config.json (bắt đầu bằng code cũ): ghi cấu hình hiện tại, không so được.")
    p.parent.mkdir(parents=True, exist_ok=True)
    save_json(cfg, p)
    return cfg


# ============================================================================ 13. v5 (27/10): ảnh NOMAD nét hơn (bước D)
# Ảnh NOMAD đã stage có cạnh dài 1920 (ảnh gốc 5472x3078 thu 2,85 lần): 12–14 % người dưới 16 px (20–31 % ở 70–90 m). Bước D stage lại một phần
# NOMAD từ ảnh gốc ở cạnh dài HR_SIDE (2736 = 1/2 ảnh gốc: chi tiết thật gấp 1,43 lần mỗi chiều) và CHỈ THAY ẢNH: nhãn, id ảnh,
# md5 nhãn train/val/test giữ nguyên của fa26-nomad. Nhãn YOLO chuẩn hoá theo cạnh ảnh nên dùng chung được; dự đoán được đưa
# về hệ toạ độ của mục ảnh theo cỡ file thật (_file_scale), nên val/test chấm trên đúng nhãn cũ và so theo cặp được với F0/F1.
HR_MANIFEST = "NOMAD_HR.json"   # ở gốc mỗi phần (dataset fa26-nomad-hr<cạnh>-p<k>of<n>, notebook 01e trên Colab)
HR_LIST = "hr_list.json"        # danh sách ảnh cần stage lại (thư mục code_v5), cố định trước khi chạy
HR_SIDE = 2736                  # 3840 không vừa ổ Kaggle khi train chung với FP (khoảng 60 GB ảnh NOMAD + 29,5 GB FP)


def hr_enabled() -> bool:
    """FA26_NOMAD_HR=1: Staged("nomad") lấy ảnh từ các phần ảnh nét trong Input thay cho ảnh 1920."""
    return os.environ.get("FA26_NOMAD_HR") == "1"


def _file_scale(im: dict, to_orig: bool, hw) -> tuple[float, float]:
    """Như _scale nhưng theo cỡ file ảnh thật đã đọc (hw = (cao, rộng)). Ảnh NOMAD nét lớn hơn width/height của mục ảnh: box
    vẫn ra theo toạ độ của mục ảnh (to_orig=False) hoặc ảnh gốc (to_orig=True). File đúng cỡ mục ảnh: y hệt _scale."""
    h, w = int(hw[0]), int(hw[1])
    if (w, h) == (int(im["width"]), int(im["height"])):
        return _scale(im, to_orig)
    W, H = ((im.get("orig_width", im["width"]), im.get("orig_height", im["height"])) if to_orig else (im["width"], im["height"]))
    return float(W) / w, float(H) / h


def make_hr_list(lab: dict, *, split: str = "v4", train_every: int = 2) -> dict:
    """Danh sách ảnh cho bước D từ nhãn sạch NOMAD (train/val/test của split NOMAD `split`): val và test lấy hết; train bỏ ảnh
    có vùng bỏ qua (không dùng để học), rồi trong mỗi (actor, độ cao) xếp theo tên file lấy 1 trên `train_every` khung (hai
    khung kề nhau người chỉ xê dịch khoảng 0,14 thân người). Cùng cách chọn khung với mẫu âm khó ở bước A3 (HN_STRIDE 2)."""
    files = []
    for s in ("val", "test", "train"):
        d = lab[s]
        bad = {a["image_id"] for a in d["annotations"] if a.get("iscrowd")} if s == "train" else set()
        by = defaultdict(list)
        for im in sorted(d["images"], key=lambda im: im["file_name"]):
            if im["id"] not in bad:
                by[(im["actor"], im["distance_m"])].append(im)
        for k in sorted(by):
            for j, im in enumerate(by[k]):
                if s != "train" or j % train_every == 0:
                    files.append({"file_name": im["file_name"], "src_rel": "images/" + im["file_name"], "split": s,
                                  "actor": int(im["actor"]), "seq": im["seq"], "distance_m": im["distance_m"],
                                  "orig_w": int(im["orig_width"]), "orig_h": int(im["orig_height"])})
    out = {"version": 1, "what": "Bước D: ảnh NOMAD stage lại ở độ phân giải cao hơn (val, test đủ; train 1/%d khung)" % train_every,
           "split": split, "train_every": train_every, "n": dict(Counter(f["split"] for f in files)), "files": files}
    out["list_md5"] = hashlib.md5(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return out


def hr_parts(lst: dict, n_parts: int) -> dict[int, list[int]]:
    """Chia actor của danh sách thành n_parts phần gần đều số ảnh (mỗi phần một lần chạy Colab, một dataset Kaggle), giữ thứ
    tự val, test, train; một actor chỉ ở một phần."""
    order, cnt = [], Counter()
    for f in lst["files"]:
        if f["actor"] not in cnt:
            order.append(f["actor"])
        cnt[f["actor"]] += 1
    total, parts, acc = sum(cnt.values()), {k: [] for k in range(1, n_parts + 1)}, 0
    for a in order:
        k = min(n_parts, 1 + int(n_parts * (acc + cnt[a] / 2) / total))
        parts[k].append(a)
        acc += cnt[a]
    return parts


def stage_nomad_hr(source, lst: dict, out_dir, *, part: int, n_parts: int, side: int = HR_SIDE, quality: int = 90,
                   max_hours: float = 11.0, t_start: float | None = None, workers: int | None = None) -> dict:
    """Notebook 01e (Colab): thu nhỏ ảnh gốc của phần `part` trong danh sách về cạnh dài `side` (cùng resize_many như lúc stage
    1920 và bước A2), mỗi actor một actorXXX.tar ở gốc out_dir (dataset Kaggle phẳng, như kaggle_publish cần), rồi ghi
    NOMAD_HR.json. Ảnh gốc phải đúng cỡ ghi trong nhãn (không
    thì dừng: sai file). Không đủ giờ cho actor tiếp theo thì dừng, trả về complete=False (không đăng phần dở dang: chạy lại
    phần này ở phiên mới)."""
    t_start = t_start or time.time()
    out_dir = Path(out_dir)
    actors = hr_parts(lst, n_parts)[part]
    want = [f for f in lst["files"] if f["actor"] in set(actors)]
    have = source.list_files()
    by_tail = {}
    for r in have:
        by_tail.setdefault(r.split("/", 1)[1] if r.startswith("images/") else r, r)
    rel = {f["file_name"]: (f["src_rel"] if f["src_rel"] in have else by_tail.get(f["file_name"])) for f in want}
    miss = [fn for fn, r in rel.items() if r is None]
    if miss:
        raise RuntimeError(f"Không thấy {len(miss)} ảnh gốc trong nguồn, ví dụ {miss[:3]}: sai thư mục nguồn hoặc nguồn thiếu ảnh")
    print(f"Phần {part}/{n_parts}: actor {ranges_str(actors)}, {len(want)} ảnh ({dict(Counter(f['split'] for f in want))}), "
          f"cạnh dài {side}, JPEG {quality}; dừng gọn trước {max_hours:g} giờ")
    tmp = SCRATCH / "nomad_hr_tmp"
    recs, done, t_loop, stopped = [], [], time.time(), None
    by_actor = defaultdict(list)
    for f in want:
        by_actor[f["actor"]].append(f)
    for a in actors:
        fs = by_actor[a]
        if done:
            per = (time.time() - t_loop) / len(done)
            if time.time() - t_start + 1.3 * per > max_hours * 3600:
                stopped = f"hết giờ trước actor {a}"
                break
        rels = sorted({rel[f["file_name"]] for f in fs})
        local = source.fetch(rels)
        try:
            jobs = [(str(local[rel[f["file_name"]]]), str(tmp / f["file_name"]), side, quality) for f in fs]
            res = {r[0]: r for r in resize_many(jobs, workers=workers)}
            bad = []
            for f, j in zip(fs, jobs):
                _, ow, oh, nw, nh, nbytes, err = res[j[1]]
                if err or (ow, oh) != (f["orig_w"], f["orig_h"]) or (nw, nh) != new_size(ow, oh, side):
                    bad.append((f["file_name"], err or f"cỡ {ow}x{oh} -> {nw}x{nh}, nhãn ghi {f['orig_w']}x{f['orig_h']}"))
                    continue
                recs.append({"file_name": f["file_name"], "seq": f["seq"], "split": f["split"], "w": nw, "h": nh,
                             "bytes": nbytes})
            if bad:
                raise RuntimeError(f"actor {a}: {len(bad)} ảnh gốc hỏng hoặc sai cỡ, ví dụ {bad[:2]} (bản 1920 đã stage được "
                                   f"mọi ảnh này: nguồn đang đọc khác bản gốc, kiểm lại thư mục nguồn)")
            tar_folder(tmp, [f["file_name"] for f in fs], out_dir / f"{fs[0]['seq']}.tar")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            source.release(rels)
        done.append(a)
        el = (time.time() - t_start) / 3600
        gb = sum(r["bytes"] for r in recs) / 2**30
        eta = (len(actors) - len(done)) * (time.time() - t_loop) / len(done) / 3600
        print(f"  [{len(done)}/{len(actors)}] actor {a}: {len(fs)} ảnh; {el:.2f} giờ, {gb:.1f} GB "
              f"({1024 * gb / max(1, len(recs)):.2f} MB/ảnh); còn khoảng {eta:.1f} giờ")
    complete = len(done) == len(actors)
    man = {"version": 1, "part": part, "n_parts": n_parts, "side": side, "quality": quality, "list_md5": lst["list_md5"],
           "split": lst["split"], "train_every": lst["train_every"], "actors": done, "actors_part": actors,
           "complete": complete, "stopped": stopped, "files": recs, "bytes": sum(r["bytes"] for r in recs),
           "code_md5": code_md5(), "source": getattr(source, "kind", None), "made": time.strftime("%Y-%m-%d %H:%M")}
    save_json(man, out_dir / (HR_MANIFEST if complete else "NOMAD_HR_chua_xong.json"))
    if not complete:
        print(f"CHƯA XONG phần {part}: {stopped}. Không đăng phần này; chạy lại PART = {part} ở một phiên Colab mới.")
    return man


class NomadHR:
    """Ảnh NOMAD nét (các phần fa26-nomad-hr<cạnh>-p<k>of<n> trong Input) dùng thay ảnh 1920 của fa26-nomad. Mọi phần phải
    cùng cạnh, cùng chất lượng, cùng danh sách (list_md5), đủ n phần, mỗi phần một bản. Train: chỉ các khung có ảnh nét; val,
    test: phải có đủ (require)."""

    def __init__(self, search_root: str | None = None):
        root = Path(search_root or os.environ.get("FA26_INPUT") or ("/kaggle/input" if IS_KAGGLE else WORK_DIR))
        hits = sorted({d / HR_MANIFEST for d, files in _walk_inputs(root) if HR_MANIFEST in files})
        if not hits:
            raise FileNotFoundError(f"FA26_NOMAD_HR=1 nhưng không thấy {HR_MANIFEST} trong {root}: thêm đủ các dataset "
                                    f"fa26-nomad-hr<cạnh>-p<k>of<n> (notebook 01e) vào Input.")
        mans = [(h.parent, load_json(h)) for h in hits]
        keys = {(m["side"], m["quality"], m["list_md5"], m["n_parts"]) for _, m in mans}
        if len(keys) > 1:
            raise RuntimeError(f"Các phần ảnh nét trong Input không cùng một lần stage (cạnh, chất lượng, danh sách, số phần): "
                               f"{sorted(keys)}. Chỉ thêm các phần của cùng một lần chạy 01e.")
        by_part = defaultdict(list)
        for d, m in mans:
            by_part[m["part"]].append(d)
        dup = {p: [d.name for d in v] for p, v in by_part.items() if len(v) > 1}
        if dup:
            raise RuntimeError(f"Input có hai bản của cùng một phần ảnh nét: {dup}. Mỗi phần chỉ thêm một bản.")
        self.side, self.quality, self.list_md5, self.n_parts = next(iter(keys))
        miss = sorted(set(range(1, self.n_parts + 1)) - set(by_part))
        if miss:
            raise RuntimeError(f"Thiếu phần ảnh nét {miss} (cần đủ {self.n_parts} phần): thêm các dataset "
                               f"fa26-nomad-hr{self.side}-p<k>of{self.n_parts} còn thiếu vào Input (chưa có thì chạy 01e với PARTS = {miss}).")
        self.roots = [d for d, _ in sorted(mans, key=lambda t: t[1]["part"])]
        self.files: dict[str, tuple[int, int]] = {}
        self._seq: dict[str, str] = {}
        self._root_of: dict[str, Path] = {}
        for d, m in mans:
            for f in m["files"]:
                self.files[f["file_name"]] = (int(f["h"]), int(f["w"]))
                self._seq[f["file_name"]] = f["seq"]
                self._root_of[f["seq"]] = d
        self.dir = SCRATCH / "nomad_hr"
        self.img_dir = self.dir / "images"
        print(f"Ảnh NOMAD nét: cạnh dài {self.side}, JPEG {self.quality}, {len(self.files)} ảnh trong {self.n_parts} phần "
              f"({dict(Counter(f['split'] for _, m in mans for f in m['files']))}), danh sách md5 {self.list_md5[:8]}")

    def info(self) -> dict:
        return {"side": self.side, "quality": self.quality, "list_md5": self.list_md5, "n_parts": self.n_parts,
                "datasets": [r.name for r in self.roots], "n_images": len(self.files)}

    def has(self, file_name: str) -> bool:
        return file_name in self.files

    def path(self, file_name: str) -> Path:
        if file_name not in self.files:
            raise KeyError(f"{file_name} không có trong ảnh NOMAD nét (train chỉ có 1 trên 2 khung; val/test phải đủ)")
        return self.img_dir / file_name

    def shape(self, file_name: str) -> tuple[int, int]:
        return self.files[file_name]

    def require(self, images: list[dict], what: str) -> None:
        miss = [im["file_name"] for im in images if im["file_name"] not in self.files]
        if miss:
            raise RuntimeError(f"Ảnh NOMAD nét thiếu {len(miss)}/{len(images)} ảnh {what} (ví dụ {miss[:2]}): danh sách ảnh nét "
                               f"làm cho split NOMAD v4 (val 10 actor), chỉ dùng được với MODE = 'ft' / split v4.")

    def _tar(self, seq: str) -> Path:
        return self._root_of[seq] / f"{seq}.tar"

    def pending_bytes(self, names) -> int:
        seqs = {self._seq[n] for n in names if n in self._seq}
        return sum(self._tar(s).stat().st_size for s in seqs
                   if self._tar(s).is_file() and not (self.dir / "extracted" / s).exists())

    def extract(self, names) -> None:
        """Giải nén (một lần mỗi phiên) tar của các actor chứa các ảnh `names`; Kaggle đã giải nén sẵn thành thư mục thì chép về
        ổ cục bộ (place_images). Xong thì kiểm mọi ảnh cần dùng đã có."""
        import tarfile

        names = sorted(set(names))
        seqs = sorted({self._seq[n] for n in names})
        (self.dir / "extracted").mkdir(parents=True, exist_ok=True)
        todo, pairs = [], []
        for s in seqs:
            if (self.dir / "extracted" / s).exists():
                continue
            t = self._tar(s)
            if t.is_file():
                todo.append((s, t))
                continue
            # Kaggle đã giải nén tar: thư mục <seq>.tar/ hoặc <seq>/, hoặc ngay tại gốc phần (<gốc>/<file_name>)
            d = next((x for x in (t, t.with_suffix(""), t.parent) if x.is_dir()), None)
            if d is None:
                raise RuntimeError(f"Phần ảnh nét {self._root_of[s].name} thiếu {t.name}: dataset chưa xử lý xong hoặc thiếu file")
            pairs += [(d / n, self.img_dir / n) for n in self.files if self._seq[n] == s and (d / n).is_file()]
        if todo:
            size = sum(t.stat().st_size for _, t in todo)
            self.img_dir.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(self.img_dir).free
            print(f"Giải nén {len(todo)} tar ảnh NOMAD nét ({size / 2**30:.1f} GB) vào {self.img_dir}, ổ còn trống "
                  f"{free / 2**30:.1f} GB")
            if size > 0.95 * free:
                raise RuntimeError(f"Không đủ ổ đĩa để giải nén {size / 2**30:.1f} GB ảnh NOMAD nét (còn {free / 2**30:.1f} GB).")
            t0 = time.time()

            def one(st):
                s, t = st
                with tarfile.open(t) as tf:
                    tf.extractall(self.img_dir, filter="data") if sys.version_info >= (3, 12) else tf.extractall(self.img_dir)
                (self.dir / "extracted" / s).touch()

            with ThreadPoolExecutor(4) as ex:
                list(ex.map(one, todo))
            print(f"  xong sau {(time.time() - t0) / 60:.1f} phút")
        if pairs:
            place_images(pairs, f"NOMAD nét ({len(pairs)} ảnh)")
        miss = [n for n in names if not (self.img_dir / n).exists()]
        if miss:
            raise RuntimeError(f"Thiếu {len(miss)} ảnh NOMAD nét sau khi giải nén (ví dụ {miss[:2]}): dataset thiếu file.")
        for s in seqs:
            (self.dir / "extracted" / s).touch()


def hr_train_filter(d: dict, has, prefix: str = "") -> dict:
    """Giữ ảnh train có ảnh nét (has(tên file)); ảnh không thuộc NOMAD (prefix khác) giữ nguyên."""
    keep = {im["id"] for im in d["images"]
            if (prefix and not im["file_name"].startswith(prefix)) or has(im["file_name"][len(prefix):])}
    return {"images": [im for im in d["images"] if im["id"] in keep],
            "annotations": [a for a in d["annotations"] if a["image_id"] in keep], "categories": d["categories"]}


def publish_hr_part(out_dir, *, part: int, n_parts: int, side: int, env: dict, user: str, wait_hours: float = 3.0) -> dict:
    """Notebook 01e: đăng một phần ảnh nét thành dataset Private fa26-nomad-hr<cạnh>-p<k>of<n> (kaggle_publish: kiểm từng file
    tải lên, chờ Kaggle xử lý xong). Chỉ đăng phần đã xong (có NOMAD_HR.json)."""
    out_dir = Path(out_dir)
    man = load_json(out_dir / HR_MANIFEST)
    assert man["complete"] and man["part"] == part and man["n_parts"] == n_parts and man["side"] == side, man.get("part")
    key = f"nomad_hr_p{part}"
    FINAL[key] = {"slug": f"fa26-nomad-hr{side}-p{part}of{n_parts}",
                  "title": f"FA26AI71 NOMAD {side} part {part} of {n_parts}", "license": "other",
                  "description": (f"NOMAD stage lại ở cạnh dài {side} từ ảnh gốc 5472x3078 (bước D, notebook 01e), phần {part}/{n_parts}: "
                                  f"actor {ranges_str(man['actors'])}, {len(man['files'])} ảnh, mỗi actor một tar. Nhãn dùng của "
                                  f"fa26-nomad (không đổi). Danh sách hr_list.json md5 {man['list_md5']}.")}
    return kaggle_publish(out_dir, key, env=env, user=user, notes=f"phần {part}/{n_parts}, cạnh {side}", wait_hours=wait_hours)
