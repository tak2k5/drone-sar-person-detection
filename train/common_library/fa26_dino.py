"""fa26_dino.py: DINO-DETR (Zhang và cộng sự, ICLR 2023; bản detrex) cho nhánh B, cùng dữ liệu và cùng cách chấm với YOLO26l-p2.

Model: DINO-R50 5 tầng (đầu vào encoder có thêm tầng stride 4, tương ứng nhánh P2 của yolo26l-p2), trọng số COCO 12 epoch của detrex
(dino_r50_5scale_12ep.pth, 49M tham số với 1 lớp). Không cần biên dịch: phép attention biến dạng đa tầng (MSDeformAttn) dùng bản CUDA nếu
biên dịch được trên máy, không thì dùng bản PyTorch thuần (grid_sample) của chính detrex. detectron2 và detrex chạy từ mã nguồn.

Hai chế độ:
- import trong notebook: build_model, load_init, predict_paths, dựng dữ liệu (dùng cho chạy thử trên CPU);
- tiến trình train: `python -m torch.distributed.run --nproc_per_node 2 fa26_dino.py cfg.json` (DDP 2 GPU): đo tốc độ, tự lập kế hoạch số
  bước vừa phiên, train, chấm val mỗi nửa epoch (EMA, cách tính mAP50 của Ultralytics như results.csv của YOLO, ghi wandb), lưu EMA cuối,
  SWA, rồi suy luận các tập chấm cuối (mỗi GPU nửa số ảnh) và ghi dự đoán thô cho notebook chấm bằng fa26_common.
"""
import json, math, os, random, sys, time, types, gzip
from pathlib import Path

import numpy as np

VERSION = "dino-2"
COCO_URL = "https://github.com/IDEA-Research/detrex-storage/releases/download/v0.2.1/dino_r50_{s}scale_12ep.pth"
COCO_MD5 = {5: "01181951e5dd3767cd0a5141842033c6"}
PIXEL_MEAN, PIXEL_STD = [123.675, 116.280, 103.530], [58.395, 57.120, 57.375]
AD_KEY = "fa26_ad"


# ------------------------------------------------------------------------------------------------ mã nguồn detrex, detectron2
def setup_paths(src_dirs, cuda_op: str | None = None) -> str:
    """Thêm detrex, detectron2 (mã nguồn) vào sys.path, thay vài phụ thuộc không cần (fairscale, pkg_resources), và chọn cách chạy
    MSDeformAttn: cuda_op = đường dẫn module đã biên dịch (.so) hoặc None (bản PyTorch thuần). Trả về tên cách đang dùng."""
    for d in reversed([str(x) for x in src_dirs]):
        if d not in sys.path:
            sys.path.insert(0, d)
    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        pr = types.ModuleType("pkg_resources")
        pr.resource_filename = lambda pkg, path: path
        sys.modules["pkg_resources"] = pr
    if "fairscale.nn.checkpoint" not in sys.modules:
        try:
            import fairscale.nn.checkpoint  # noqa: F401
        except Exception:
            fs, fsn, fsc = (types.ModuleType(n) for n in ("fairscale", "fairscale.nn", "fairscale.nn.checkpoint"))
            fsc.checkpoint_wrapper = lambda m, **k: m
            sys.modules.update({"fairscale": fs, "fairscale.nn": fsn, "fairscale.nn.checkpoint": fsc})
    how = "pytorch"
    if "detrex._C" not in sys.modules:
        mod = None
        if cuda_op:
            import importlib.util
            spec = importlib.util.spec_from_file_location("fa26_msda", cuda_op)   # tên phải trùng tên lúc biên dịch (PyInit_fa26_msda)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            how = "cuda"
        sys.modules["detrex._C"] = mod or types.ModuleType("detrex._C")
    import detrex.layers.multi_scale_deform_attn as MS
    if not hasattr(sys.modules["detrex._C"], "ms_deform_attn_forward"):
        class _PyFn:   # cùng chữ ký MultiScaleDeformableAttnFunction.apply, chạy bản PyTorch thuần (autograd thường)
            @staticmethod
            def apply(value, shapes, level_start_index, loc, attn, im2col_step):
                return MS.multi_scale_deformable_attn_pytorch(value, shapes, loc, attn)
        MS.MultiScaleDeformableAttnFunction = _PyFn
    else:
        how = "cuda"
        if not getattr(MS.MultiScaleDeformableAttnFunction, "_fa26", False):
            _orig = MS.MultiScaleDeformableAttnFunction

            class _CudaFn:   # bản CUDA của detrex chỉ nhận float32 (AT_DISPATCH_FLOATING_TYPES): ép cả 3 tensor về float32 khi train AMP
                _fa26 = True

                @staticmethod
                def apply(value, shapes, level_start_index, loc, attn, im2col_step):
                    return _orig.apply(value.float().contiguous(), shapes, level_start_index, loc.float().contiguous(),
                                       attn.float().contiguous(), im2col_step)
            MS.MultiScaleDeformableAttnFunction = _CudaFn
    return how


def use_pytorch_msda() -> None:
    """Chuyển MSDeformAttn sang bản PyTorch thuần (dùng khi bản CUDA lỗi lúc train)."""
    import detrex.layers.multi_scale_deform_attn as MS

    class _PyFn:
        @staticmethod
        def apply(value, shapes, level_start_index, loc, attn, im2col_step):
            return MS.multi_scale_deformable_attn_pytorch(value, shapes, loc, attn)
    MS.MultiScaleDeformableAttnFunction = _PyFn


def build_cuda_op(detrex_dir, out_dir) -> str | None:
    """Biên dịch MSDeformAttn (CUDA) của detrex bằng torch.utils.cpp_extension. Lỗi (không có nvcc, lệch phiên bản CUDA): None."""
    try:
        import torch
        from torch.utils.cpp_extension import load
        if not torch.cuda.is_available():
            return None
        cs = Path(detrex_dir) / "detrex" / "layers" / "csrc"
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        # chỉ gắn MSDeformAttn (vision.cpp của detrex gắn cả DCNv3, cần biên dịch thêm DCNv3 mới nạp được .so)
        bind = Path(out_dir) / "fa26_msda_bind.cpp"
        bind.write_text('#include <torch/extension.h>\n#include "MsDeformAttn/ms_deform_attn.h"\n'
                        'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n'
                        '  m.def("ms_deform_attn_forward", &detrex::ms_deform_attn_forward, "ms_deform_attn_forward");\n'
                        '  m.def("ms_deform_attn_backward", &detrex::ms_deform_attn_backward, "ms_deform_attn_backward");\n}\n')
        src = [bind, cs / "MsDeformAttn" / "ms_deform_attn_cpu.cpp", cs / "MsDeformAttn" / "ms_deform_attn_cuda.cu"]
        extra = []
        t = time.time()
        m = load(name="fa26_msda", sources=[str(p) for p in src + extra], extra_include_paths=[str(cs)],
                 extra_cflags=["-O3", "-DWITH_CUDA"], extra_cuda_cflags=["-O3", "-DWITH_CUDA", "-DCUDA_HAS_FP16=1",
                 "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"],
                 build_directory=str(out_dir), verbose=False)
        print(f"[dino] biên dịch MSDeformAttn CUDA xong ({time.time() - t:.0f} s)", flush=True)
        return m.__file__
    except Exception as e:   # noqa: BLE001
        print(f"[dino] không biên dịch được MSDeformAttn CUDA ({type(e).__name__}: {str(e)[:300]}): dùng bản PyTorch thuần", flush=True)
        return None


# ------------------------------------------------------------------------------------------------ model
def build_model(num_classes: int = 1, scales: int = 5, device: str = "cuda", num_queries: int = 900):
    """DINO-R50 đúng cấu hình detrex projects/dino/configs/dino-resnet/dino_r50_{4,5}scale_12ep.py, đổi số lớp."""
    import torch.nn as nn
    from detectron2.layers import ShapeSpec
    from detectron2.modeling.backbone import BasicStem, ResNet
    from detrex.layers import PositionEmbeddingSine
    from detrex.modeling.matcher import HungarianMatcher
    from detrex.modeling.neck import ChannelMapper
    from projects.dino.modeling import DINO, DINOCriterion, DINOTransformer, DINOTransformerDecoder, DINOTransformerEncoder

    feats = ["res2", "res3", "res4", "res5"] if scales == 5 else ["res3", "res4", "res5"]
    ch = {"res2": 256, "res3": 512, "res4": 1024, "res5": 2048}
    base = {"loss_class": 1, "loss_bbox": 5.0, "loss_giou": 2.0, "loss_class_dn": 1, "loss_bbox_dn": 5.0, "loss_giou_dn": 2.0}
    wd = dict(base)
    wd.update({k + "_enc": v for k, v in base.items()})
    for i in range(5):
        wd.update({k + f"_{i}": v for k, v in base.items()})
    return DINO(
        backbone=ResNet(stem=BasicStem(in_channels=3, out_channels=64, norm="FrozenBN"),
                        stages=ResNet.make_default_stages(depth=50, stride_in_1x1=False, norm="FrozenBN"),
                        out_features=feats, freeze_at=1),
        position_embedding=PositionEmbeddingSine(num_pos_feats=128, temperature=10000, normalize=True, offset=-0.5),
        neck=ChannelMapper(input_shapes={f: ShapeSpec(channels=ch[f]) for f in feats}, in_features=feats, out_channels=256,
                           num_outs=scales, kernel_size=1, norm_layer=nn.GroupNorm(num_groups=32, num_channels=256)),
        transformer=DINOTransformer(
            encoder=DINOTransformerEncoder(embed_dim=256, num_heads=8, feedforward_dim=2048, attn_dropout=0.0, ffn_dropout=0.0,
                                           num_layers=6, post_norm=False, num_feature_levels=scales, use_checkpoint=False),
            decoder=DINOTransformerDecoder(embed_dim=256, num_heads=8, feedforward_dim=2048, attn_dropout=0.0, ffn_dropout=0.0,
                                           num_layers=6, return_intermediate=True, num_feature_levels=scales, use_checkpoint=False),
            num_feature_levels=scales, two_stage_num_proposals=num_queries),
        embed_dim=256, num_classes=num_classes, num_queries=num_queries, aux_loss=True,
        criterion=DINOCriterion(num_classes=num_classes,
                                matcher=HungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, cost_class_type="focal_loss_cost",
                                                         alpha=0.25, gamma=2.0),
                                weight_dict=wd, loss_class_type="focal_loss", alpha=0.25, gamma=2.0, two_stage_binary_cls=False),
        dn_number=100, label_noise_ratio=0.5, box_noise_scale=1.0, pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD, vis_period=0,
        input_format="RGB", device=device)


def _ctx_adapter_cls():
    import torch.nn as nn

    class CtxAdapter(nn.Module):
        """Như CtxAdapter của fa26_t5 (tầng thích nghi ngữ cảnh của yolo26l-p2): 1×1 thu kênh 2 lần, hai conv 3×3 song song giãn 1 và 3,
        1×1 trả số kênh cũ khởi tạo 0 (lúc đầu model y như gốc). Conv của Ultralytics là Conv + BN + SiLU; ở đây BN thay bằng GroupNorm
        vì mỗi GPU chỉ có 1–2 ảnh (cùng loại chuẩn hoá với neck của DINO)."""

        def __init__(self, c: int, r: int = 2, d=(1, 3)):
            super().__init__()
            h = max(32, c // r)
            blk = lambda ci, co, k, dl: nn.Sequential(nn.Conv2d(ci, co, k, padding=dl * (k // 2), dilation=dl, bias=False),
                                                      nn.GroupNorm(32, co), nn.SiLU())
            self.cv1 = blk(c, h, 1, 1)
            self.ctx = nn.ModuleList([blk(h, h, 3, int(x)) for x in d])
            self.out = nn.Conv2d(h, c, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            y = self.cv1(x)
            z = self.ctx[0](y)
            for m in self.ctx[1:]:
                z = z + m(y)
            return self.out(z)

    return CtxAdapter


def _mixstyle(y, p: float, a: float):
    """MixStyle (Zhou và cộng sự, ICLR 2021), đúng như MsC3k2 của fa26_t5: chỉ khi train, xác suất p, Beta(a, a), trộn với ảnh khác trong lô."""
    import torch
    if y.shape[0] < 2 or float(torch.rand(())) >= p:
        return y
    B = y.shape[0]
    yf = y.float()
    mu = yf.mean(dim=(2, 3), keepdim=True).detach()
    sig = (yf.var(dim=(2, 3), keepdim=True) + 1e-6).sqrt().detach()
    lmda = torch.distributions.Beta(a, a).sample((B, 1, 1, 1)).to(y.device)
    perm = torch.randperm(B, device=y.device)
    out = (yf - mu) / sig * (sig * lmda + sig[perm] * (1 - lmda)) + (mu * lmda + mu[perm] * (1 - lmda))
    return out.to(y.dtype)


def apply_mod(model, sp: dict | None) -> dict | None:
    """Thay đổi model của V3 chuyển sang DINO. sp như FA26_T5_MOD của YOLO:
    "ad": tầng thích nghi ngữ cảnh ở đầu ra neck các tầng stride 4 (P2) và stride 8 (P3), tức hai tầng đặc trưng nhỏ nhất đưa vào encoder
          (yolo26l-p2: sau tầng 19 = P2/4 và 22 = P3/8 trước đầu dò); "ms": MixStyle sau stage res2 (P2/4) và res3 (P3/8) của backbone
          (yolo26l-p2: sau C3k2 số 2 và 4 của backbone). Gọi SAU khi nạp trọng số COCO (tầng mới giữ khởi tạo), TRƯỚC khi nạp checkpoint của run."""
    if not sp:
        return None
    import torch.nn as nn
    info = {"params_added": 0}
    if sp.get("ad"):
        Ctx = _ctx_adapter_cls()
        lv = [0, 1]   # tầng neck stride 4, stride 8 (5 tầng: 4, 8, 16, 32, 64)
        setattr(model, AD_KEY, nn.ModuleDict({str(i): Ctx(256, int(sp.get("r", 2)), sp.get("d", (1, 3))) for i in lv}))
        ads = getattr(model, AD_KEY)

        def _hook(mod, inp, out):
            out = list(out)
            for k, m in ads.items():
                out[int(k)] = out[int(k)] + m(out[int(k)])
            return tuple(out)

        model.neck.register_forward_hook(_hook)
        info["params_added"] = sum(p.numel() for p in ads.parameters())
        info["ad_levels"] = lv
    if sp.get("ms"):
        p, a = float(sp["p"]), float(sp["a"])
        model.fa26_ms_hits = 0

        def _ms(mod, inp, out):
            if not model.training:
                return out
            model.fa26_ms_hits += 1
            return _mixstyle(out, p, a)

        for st in ("res2", "res3"):
            getattr(model.backbone, st).register_forward_hook(_ms)
        info["ms_stages"] = ["res2", "res3"]
    model.fa26_mod = dict(sp)
    return info


def load_init(model, path, *, coco: bool) -> dict:
    """coco=True: trọng số COCO 80 lớp của detrex: nạp mọi tham số khớp tên và cỡ; đầu phân lớp (class_embed) và bảng nhãn khử nhiễu
    (label_enc) 80 lớp không nạp (khởi tạo mới cho 1 lớp, như đầu dò 80 lớp của YOLO COCO không nạp khi train 1 lớp).
    coco=False: checkpoint 1 lớp của một run DINO trước (khởi đầu tinh chỉnh): phải nạp đủ."""
    import torch
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ck.get("model", ck) if isinstance(ck, dict) else ck
    sd = {k: v for k, v in sd.items()}
    dst = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in dst and tuple(v.shape) == tuple(dst[k].shape)}
    skip = sorted(k for k in sd if k not in keep)
    r = model.load_state_dict({k: v.float() for k, v in keep.items()}, strict=False)
    miss = [k for k in r.missing_keys if not k.startswith(AD_KEY + ".")]
    if coco:
        bad = [k for k in skip if not (k.startswith("class_embed.") or k.startswith("label_enc.")
                                        or k.startswith("transformer.decoder.class_embed.") or k.startswith("transformer.encoder.class_embed."))]
        assert not bad, f"trọng số COCO: {len(bad)} tham số không nạp được ngoài đầu phân lớp: {bad[:5]}"
        assert all(k.startswith(("class_embed.", "label_enc.", "transformer.decoder.class_embed.", "transformer.encoder.class_embed."))
                   for k in miss), f"trọng số COCO: thiếu {miss[:5]}"
    else:
        assert not skip and not miss, f"checkpoint run trước: thiếu {miss[:5]}, thừa/lệch {skip[:5]}"
    return {"loaded": len(keep), "skipped": len(skip), "skipped_eg": skip[:4], "missing_new": len(r.missing_keys) - len(miss),
            "missing": miss[:8]}


# ------------------------------------------------------------------------------------------------ dữ liệu
def read_yolo_norm(txt: Path) -> list:
    """Nhãn YOLO chuẩn hoá (class cx cy w h) -> [[cx, cy, w, h], ...] (giữ chuẩn hoá)."""
    out = []
    if Path(txt).exists():
        for ln in Path(txt).read_text().split("\n"):
            v = ln.split()
            if len(v) >= 5:
                out.append([float(x) for x in v[1:5]])
    return out


def read_yolo_labels(txt: Path, h: int, w: int) -> np.ndarray:
    """Nhãn YOLO chuẩn hoá (class cx cy w h) -> box xyxy theo px của file ảnh (h, w)."""
    out = []
    if txt.exists():
        for ln in txt.read_text().split("\n"):
            v = ln.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return clean_boxes(np.asarray(out, dtype=np.float32).reshape(-1, 4), h, w)


def clean_boxes(b, h, w) -> np.ndarray:
    """Bỏ box không hữu hạn, cắt vào trong ảnh, bỏ box còn cạnh < 1 px (như Ultralytics khi đọc nhãn)."""
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    b = b[np.isfinite(b).all(1)]
    if len(b):
        b = np.stack([b[:, 0].clip(0, w), b[:, 1].clip(0, h), b[:, 2].clip(0, w), b[:, 3].clip(0, h)], 1)
        b = b[((b[:, 2] - b[:, 0]) >= 1) & ((b[:, 3] - b[:, 1]) >= 1)]
    return b.astype(np.float32).reshape(-1, 4)


def keep_clipped_box(bx0, by0, bx1, by1, cw, ch, fx=1.0, fy=1.0, min_keep: float = 0.1):
    """Bản sao đúng của fa26_common.keep_clipped_box (luật giữ box sau khi cắt ô, dùng chung với YOLO)."""
    cx0, cy0, cx1, cy1 = np.clip(bx0, 0, cw), np.clip(by0, 0, ch), np.clip(bx1, 0, cw), np.clip(by1, 0, ch)
    area = np.maximum(1e-6, (np.asarray(bx1) - bx0) * (np.asarray(by1) - by0))
    min_w = np.where((np.asarray(bx0) < 0) | (np.asarray(bx1) > cw), 2.0, 1.0)
    min_h = np.where((np.asarray(by0) < 0) | (np.asarray(by1) > ch), 2.0, 1.0)
    return (((cx1 - cx0) * (cy1 - cy0) >= min_keep * area) & ((cx1 - cx0) * fx >= min_w) & ((cy1 - cy0) * fy >= min_h)), \
        (cx0, cy0, cx1, cy1)


def _hsv(img, hgain, sgain, vgain, rng):
    """Như augment_hsv của Ultralytics (ảnh BGR uint8)."""
    import cv2
    if not (hgain or sgain or vgain):
        return img
    r = rng.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x * r[0]) % 180).astype(np.uint8)
    lut_sat = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_val = np.clip(x * r[2], 0, 255).astype(np.uint8)
    im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR)


class CropSet:
    """Ảnh train như CropYOLODataset của fa26_common (zoom 1): mỗi lượt cắt một ô crop × crop ở độ phân giải gốc, với xác suất p_pos ô
    chứa trọn một người chọn ngẫu nhiên, còn lại ngẫu nhiên; box ở mép giữ theo keep_clipped_box. Sau đó (thay cho mosaic/affine của
    Ultralytics, DINO không dùng mosaic): phóng ô theo hệ số ngẫu nhiên trong `scale`, HSV như Ultralytics, lật ngang 0,5.
    items: [(đường dẫn ảnh, cao, rộng, box xyxy px)]."""

    def __init__(self, items, crop=960, p_pos=0.6, scale=(0.8, 1.25), hsv=(0.015, 0.7, 0.4), fliplr=0.5, min_keep=0.1, seed=0):
        self.items, self.crop, self.p_pos, self.scale = items, int(crop), float(p_pos), tuple(scale)
        self.hsv, self.fliplr, self.min_keep, self.seed = tuple(hsv), float(fliplr), float(min_keep), int(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, ix):
        import cv2
        import torch
        from detectron2.structures import Boxes, Instances
        i, ep = (ix if isinstance(ix, tuple) else (ix, 0))
        rng = np.random.default_rng([self.seed, 29, int(ep), int(i), random.getrandbits(31)])
        path, h0, w0, b = self.items[i]
        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(path)
        b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
        if im.shape[:2] != (h0, w0):   # cỡ thật của file (nhãn chuẩn hoá theo file)
            b = b * np.array([im.shape[1] / w0, im.shape[0] / h0] * 2, dtype=np.float32)
            h0, w0 = im.shape[:2]
        b = clean_boxes(b, h0, w0)
        cw, ch = min(self.crop, w0), min(self.crop, h0)
        if len(b) and rng.random() < self.p_pos:
            x0b, y0b, x1b, y1b = (float(v) for v in b[rng.integers(len(b))])
            lo_x, hi_x = max(0.0, x1b - cw), min(x0b, float(w0 - cw))
            lo_y, hi_y = max(0.0, y1b - ch), min(y0b, float(h0 - ch))
            if lo_x > hi_x:
                lo_x = hi_x = min(max(0.0, (x0b + x1b - cw) / 2), float(w0 - cw))
            if lo_y > hi_y:
                lo_y = hi_y = min(max(0.0, (y0b + y1b - ch) / 2), float(h0 - ch))
            lo_x, hi_x = min(lo_x, hi_x), max(lo_x, hi_x)   # phòng sai số dấu phẩy động
            lo_y, hi_y = min(lo_y, hi_y), max(lo_y, hi_y)
            x0, y0 = int(round(rng.uniform(lo_x, hi_x))), int(round(rng.uniform(lo_y, hi_y)))
        else:
            x0, y0 = int(rng.integers(0, w0 - cw + 1)), int(rng.integers(0, h0 - ch + 1))
        x0, y0 = min(max(0, x0), w0 - cw), min(max(0, y0), h0 - ch)
        im = np.ascontiguousarray(im[y0:y0 + ch, x0:x0 + cw])
        s = float(rng.uniform(*self.scale)) if self.scale[1] > self.scale[0] else float(self.scale[0])
        nw, nh = max(1, int(round(cw * s))), max(1, int(round(ch * s)))
        if (nw, nh) != (cw, ch):
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
        bb = np.zeros((0, 4), np.float32)
        if len(b):
            keep, (cx0, cy0, cx1, cy1) = keep_clipped_box(b[:, 0] - x0, b[:, 1] - y0, b[:, 2] - x0, b[:, 3] - y0, cw, ch,
                                                          nw / cw, nh / ch, self.min_keep)
            bb = np.stack([cx0 * nw / cw, cy0 * nh / ch, cx1 * nw / cw, cy1 * nh / ch], 1)[keep].astype(np.float32)
            bb = bb[((bb[:, 2] - bb[:, 0]) >= 2) & ((bb[:, 3] - bb[:, 1]) >= 2)]   # như box_candidates của Ultralytics (cạnh >= 2 px)
        im = _hsv(im, *self.hsv, rng)
        if rng.random() < self.fliplr:
            im = np.ascontiguousarray(im[:, ::-1])
            if len(bb):
                bb = np.stack([nw - bb[:, 2], bb[:, 1], nw - bb[:, 0], bb[:, 3]], 1)
        img = torch.as_tensor(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)))   # RGB, uint8
        inst = Instances((nh, nw))
        inst.gt_boxes = Boxes(torch.as_tensor(bb, dtype=torch.float32).reshape(-1, 4))
        inst.gt_classes = torch.zeros(len(bb), dtype=torch.int64)
        return {"image": img, "instances": inst, "height": nh, "width": nw}


class ListSampler:
    def __init__(self, idx, ep):
        self.idx, self.ep = list(int(i) for i in idx), int(ep)

    def __iter__(self):
        return iter([(i, self.ep) for i in self.idx])

    def __len__(self):
        return len(self.idx)


# ------------------------------------------------------------------------------------------------ suy luận, chấm
def _read_rgb(path):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return im


def enable_encoder_checkpoint(model) -> int:
    """Tính lại kích hoạt (activation checkpointing) ở 6 tầng encoder khi train: bớt bộ nhớ GPU nhiều nhất (encoder chạy trên mọi điểm
    ảnh của 5 tầng), chậm hơn khoảng 20-30 %, kết quả như cũ (không dropout). Chỉ bật khi 1 ảnh/GPU vẫn hết bộ nhớ.
    (Cờ use_checkpoint của detrex không có tác dụng: vòng lặp gán lại biến cục bộ.)"""
    import torch.utils.checkpoint as cp
    n = 0
    for layer in model.transformer.encoder.layers:
        if getattr(layer, "_fa26_ck", False):
            continue
        f = layer.forward

        def g(*a, _f=f, **k):
            if not torch_is_grad():
                return _f(*a, **k)
            return cp.checkpoint(_f, *a, use_reentrant=False, **k)
        layer.forward = g
        layer._fa26_ck = True
        n += 1
    return n


def torch_is_grad() -> bool:
    import torch
    return torch.is_grad_enabled()


def predict_paths(model, paths, *, device, half=True, conf=0.001, top=100, log_every=1000, tag=""):
    """Suy luận từng ảnh ở cỡ gốc của file (ảnh 1920 -> 1920, như YOLO imgsz 1920), không lật. Trả {đường dẫn: (cao, rộng, xyxy, điểm)}
    theo toạ độ file ảnh; tối đa `top` box có điểm >= conf (YOLO: max_det 100, conf 0,001)."""
    import torch
    model.eval()
    out, t0 = {}, time.time()
    for j, p in enumerate(paths):
        im = _read_rgb(p)
        h, w = im.shape[:2]
        x = torch.as_tensor(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).float()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=bool(half) and str(device).startswith("cuda")):
            r = model([{"image": x, "height": h, "width": w}])[0]["instances"]
        sc = r.scores.float().cpu().numpy()
        xy = r.pred_boxes.tensor.float().cpu().numpy().reshape(-1, 4)
        k = np.argsort(-sc)[:top]
        k = k[sc[k] >= conf]
        out[str(p)] = (h, w, xy[k].astype(np.float32), sc[k].astype(np.float32))
        if log_every and (j + 1) % log_every == 0:
            print(f"  [dino{tag}] {j + 1}/{len(paths)} ảnh, {(time.time() - t0) / (j + 1):.2f} s/ảnh", flush=True)
    return out


def ultra_map50(gts, preds) -> float:
    """mAP50 theo đúng cách của Ultralytics DetectionValidator (match_predictions + ap_per_class), để so được với cột metrics/mAP50(B),
    val1050/mAP50(B), train_sub/mAP50(B) trong results.csv của YOLO. gts: {ảnh: box xyxy px}; preds: {ảnh: (xyxy, điểm)}."""
    import torch
    from types import SimpleNamespace
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class, box_iou
    v = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    tps, confs, pcls, tcls = [], [], [], []
    for k, g in gts.items():
        xy, sc = preds.get(k, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
        g = torch.as_tensor(np.asarray(g, np.float32).reshape(-1, 4))
        xy = torch.as_tensor(np.asarray(xy, np.float32).reshape(-1, 4))
        tcls.append(np.zeros(len(g)))
        if len(xy) == 0:
            continue
        if len(g) == 0:
            tp = np.zeros((len(xy), 10), bool)
        else:
            tp = BaseValidator.match_predictions(v, torch.zeros(len(xy)), torch.zeros(len(g)), box_iou(g, xy)).cpu().numpy()
        tps.append(tp), confs.append(np.asarray(sc)), pcls.append(np.zeros(len(xy)))
    if not tps:
        return 0.0
    r = ap_per_class(np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), np.concatenate(tcls))
    ap = r[5]
    return float(ap[:, 0].mean()) if len(ap) else 0.0


# ------------------------------------------------------------------------------------------------ EMA, SWA
class EMA:
    """Như ModelEMA của Ultralytics (YOLO chấm và lưu bản EMA): d = decay·(1 − e^(−bước/tau))."""

    def __init__(self, model, decay=0.9995, tau=2000):
        import copy
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = float(decay), float(tau), 0

    def update(self, model):
        import torch
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        with torch.no_grad():
            msd = model.state_dict()
            for k, v in self.m.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(msd[k].detach().to(v.dtype), alpha=1 - d)


def state_half(model) -> dict:
    return {k: (v.detach().half().cpu() if v.dtype.is_floating_point else v.detach().cpu()) for k, v in model.state_dict().items()}


# ------------------------------------------------------------------------------------------------ tiến trình train (DDP)
def _log(*a):
    print(*a, flush=True)


def train_main(cfg_path):
    import torch
    import torch.distributed as dist
    cfg = json.loads(Path(cfg_path).read_text())
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available() and not cfg.get("cpu")
    if cuda:   # gán GPU riêng cho tiến trình TRƯỚC mọi phép đồng bộ (NCCL: hai tiến trình không được cùng GPU 0)
        torch.cuda.set_device(lrank)
    if world > 1:
        if cuda:
            dist.init_process_group("nccl", device_id=torch.device(f"cuda:{lrank}"))
        else:
            dist.init_process_group("gloo")
    dev = f"cuda:{lrank}" if cuda else "cpu"
    # Ultralytics (dùng cho cách tính mAP50) khi import lần đầu gọi barrier nếu thấy biến RANK: import ở MỌI tiến trình ngay từ đầu,
    # không thì chỉ GPU 0 import lúc chấm val và cả hai tiến trình chờ nhau mãi
    import ultralytics.utils.metrics  # noqa: F401
    import ultralytics.engine.validator  # noqa: F401
    if not cuda:   # chỉ khi chạy thử trên CPU: mã detrex gọi .cuda() cứng ở phần khử nhiễu
        torch.Tensor.cuda = lambda self, *a, **k: self
        _to0 = torch.Tensor.to

        def _to(self, *a, **k):
            a = tuple("cpu" if isinstance(x, str) and x.startswith("cuda") else x for x in a)
            if isinstance(k.get("device"), str) and k["device"].startswith("cuda"):
                k["device"] = "cpu"
            return _to0(self, *a, **k)

        torch.Tensor.to = _to
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    how = setup_paths(cfg["src_dirs"], cfg.get("cuda_op"))
    seed = int(cfg["seed"])
    random.seed(seed * 100 + rank)
    np.random.seed(seed * 100 + rank)
    torch.manual_seed(seed * 100 + rank)
    t_start = time.time()
    deadline = float(cfg["deadline"])          # thời điểm (epoch giây) mọi việc của tiến trình này phải xong
    R0 = rank == 0

    def bcast(x):
        if world == 1:
            return x
        lst = [x]
        dist.broadcast_object_list(lst, src=0)
        return lst[0]

    def gather(x):
        if world == 1:
            return [x]
        lst = [None] * world
        dist.all_gather_object(lst, x)
        return lst

    # ---- model
    model = build_model(1, int(cfg["scales"]), device=dev if cuda else "cpu")
    init = cfg["init"]
    if init["kind"] == "coco":
        info_init = load_init(model, init["path"], coco=True)
        info_mod = apply_mod(model, cfg.get("mod"))
    else:
        info_mod = apply_mod(model, cfg.get("mod"))
        info_init = load_init(model, init["path"], coco=False)
    model.to(dev)
    if R0:
        _log(f"[dino] {VERSION} | MSDeformAttn {how} | {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M tham số | khởi đầu "
             f"{init['kind']} {Path(init['path']).name}: {info_init} | thay đổi model {info_mod}")

    # ---- dữ liệu
    items = [(p, int(h), int(w), np.asarray(b, np.float32).reshape(-1, 4)) for p, h, w, b in json.loads(gzip.open(cfg["train_items"], "rt").read())]
    E = np.load(cfg["epoch_idx"])
    epochs_idx = [E[f"e{e}"] for e in range(int(E["n"]))]
    aug = cfg["aug"]
    ds = CropSet(items, crop=aug["crop"], p_pos=aug["p_pos"], scale=aug["scale"], hsv=aug["hsv"], fliplr=aug["fliplr"],
                 min_keep=aug["min_keep"], seed=seed)
    vsets = {k: [(p, np.asarray(b, np.float32).reshape(-1, 4)) for p, b in v] for k, v in cfg["val_sets"].items()}

    # ---- tối ưu: AdamW như DINO (lr backbone × 0,1), tầng thích nghi lr × mod.lr
    o = cfg["optim"]
    g_bb, g_ad, g_rest = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (g_ad if n.startswith(AD_KEY + ".") else g_bb if n.startswith("backbone.") else g_rest).append(p)
    ad_mult = float((cfg.get("mod") or {}).get("lr", 1.0))
    groups = [{"params": g_rest, "lr_mult": 1.0}, {"params": g_bb, "lr_mult": float(o["backbone_mult"])}]
    if g_ad:
        groups.append({"params": g_ad, "lr_mult": ad_mult})
    opt = torch.optim.AdamW(groups, lr=float(o["lr"]), betas=(0.9, 0.999), weight_decay=float(o["wd"]))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and bool(cfg.get("amp", True)))
    if world > 1:
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[lrank] if cuda else None, broadcast_buffers=False,
                                                        find_unused_parameters=bool(cfg.get("find_unused", False)))
    else:
        ddp = model
    ema = EMA(model, decay=float(cfg["ema"]["decay"]), tau=float(cfg["ema"]["tau"]))

    def collate(b):
        return b

    def loader(idx_rank, ep, bs):
        return torch.utils.data.DataLoader(ds, batch_size=bs, sampler=ListSampler(idx_rank, ep), num_workers=int(cfg["workers"]),
                                           collate_fn=collate, pin_memory=False, persistent_workers=False,
                                           prefetch_factor=4 if int(cfg["workers"]) else None, drop_last=False)

    # ---- đo bộ nhớ ở ô lớn nhất (crop × scale tối đa): thử 2 ảnh/GPU, rồi 1 ảnh/GPU, rồi 1 ảnh/GPU + tính lại kích hoạt ở encoder
    tb = int(o["total_batch"])
    per = int(cfg.get("per_gpu", 2))
    use_ck = False
    if cuda:
        side = int(round(aug["crop"] * max(aug["scale"])))
        from detectron2.structures import Boxes, Instances
        if how == "cuda":   # thử bản CUDA một lượt train nhỏ (AMP); lỗi ở GPU nào thì mọi GPU cùng chuyển sang bản PyTorch
            err = None
            try:
                inst = Instances((256, 256))
                inst.gt_boxes, inst.gt_classes = Boxes(torch.tensor([[10., 10., 40., 90.]])), torch.zeros(1, dtype=torch.int64)
                with torch.autocast("cuda", dtype=torch.float16, enabled=bool(cfg.get("amp", True))):
                    ld = model([{"image": torch.randint(0, 255, (3, 256, 256), dtype=torch.uint8), "instances": inst}])
                sum(ld.values()).backward()
                del ld
            except Exception as e:   # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:200]}"
            opt.zero_grad(set_to_none=True)
            errs = [x for x in gather(err) if x]
            if errs:
                use_pytorch_msda()
                how = "pytorch (CUDA lỗi khi train)"
                if R0:
                    _log(f"[dino] MSDeformAttn CUDA lỗi khi train ({errs[0]}): chuyển sang bản PyTorch thuần")

        def probe(p):
            ok, mem = True, None
            try:
                fake = []
                for _ in range(p):
                    inst = Instances((side, side))
                    bx = torch.tensor([[10., 10., 40., 90.], [300., 300., 312., 330.]] * 20)
                    inst.gt_boxes, inst.gt_classes = Boxes(bx), torch.zeros(len(bx), dtype=torch.int64)
                    fake.append({"image": torch.randint(0, 255, (3, side, side), dtype=torch.uint8), "instances": inst})
                with torch.autocast("cuda", dtype=torch.float16, enabled=bool(cfg.get("amp", True))):
                    ld = model(fake)   # model gốc, không qua DDP: GPU này hết bộ nhớ thì không làm GPU kia chờ mãi
                sum(ld.values()).backward()
                mem = torch.cuda.max_memory_reserved(lrank) / 2**30
                del ld
            except torch.cuda.OutOfMemoryError:
                ok = False
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(lrank)
            return ok, mem

        stages = ([(per, False)] if per > 1 else []) + [(1, False), (1, True)]
        chosen = None
        for p, ck in stages:
            if ck:
                enable_encoder_checkpoint(model)
            ok, mem = probe(p)
            oks = gather(ok)
            if R0:
                _log(f"[dino] đo bộ nhớ ô {side}×{side}, {p} ảnh/GPU{' + tính lại kích hoạt encoder' if ck else ''}: "
                     + ("đủ" + (f" ({mem:.1f} GB)" if mem else "") if all(oks) else "hết bộ nhớ"))
            if all(oks):
                chosen = (p, ck)
                break
        if chosen is None:
            raise RuntimeError(f"hết bộ nhớ GPU cả khi 1 ảnh/GPU và tính lại kích hoạt ở ô {side}×{side}: gửi Claude log")
        per, use_ck = chosen
    accum = max(1, tb // (per * world))
    eff = per * world * accum

    # ---- đo tốc độ suy luận ở cỡ gốc (ảnh val), để giữ đủ giờ cho phần chấm cuối
    probe_paths = [p for p, _ in vsets["metrics"]][rank * 4:(rank + 1) * 4] or [p for p, _ in vsets["metrics"]][:4]
    predict_paths(ema.m, probe_paths[:1], device=dev, half=cuda, log_every=0)   # khởi động
    t = time.time()
    predict_paths(ema.m, probe_paths, device=dev, half=cuda, log_every=0)
    s_img = max(gather((time.time() - t) / max(1, len(probe_paths))))
    n_val = sum(len(v) for v in vsets.values())
    eval_s = n_val * s_img / world * 1.10                       # mỗi lần chấm val giữa chừng
    # chấm cuối: một bản trọng số (bản hệ dùng), job "full" lấy đủ ảnh, các job còn lại chia ngân sách giờ theo "share", lấy phần đầu
    # của danh sách đã xáo cố định (notebook xáo cùng một thứ tự cho mọi run DINO: các run cùng hệ chấm trên cùng tập ảnh đầu)
    jobs = json.loads(Path(cfg["final_jobs"]).read_text())
    per_img = s_img / world * 1.15
    budget = float(cfg.get("final_budget_h", 1.6)) * 3600
    alloc = {jb["name"]: len(jb["paths"]) for jb in jobs if jb.get("full")}
    rest = max(0.0, budget - sum(alloc.values()) * per_img)
    shares = {jb["name"]: float(jb.get("share", 0)) for jb in jobs if not jb.get("full")}
    tot_share = sum(shares.values()) or 1.0
    for jb in jobs:
        if not jb.get("full"):
            alloc[jb["name"]] = min(len(jb["paths"]), int(rest * shares[jb["name"]] / tot_share / per_img))
    alloc = bcast(alloc)
    final_s = sum(alloc.values()) * per_img + 300
    if R0:
        _log(f"[dino] suy luận {s_img:.2f} s/ảnh/GPU ở cỡ gốc -> mỗi lần chấm val {n_val} ảnh khoảng {eval_s / 60:.1f} phút, chấm cuối "
             f"{alloc} ảnh khoảng {final_s / 3600:.2f} giờ")

    # ---- kế hoạch: train vài chục bước để đo tốc độ, rồi chốt tổng số bước vừa phiên (lịch lr theo tổng đó)
    n_ep_views = len(epochs_idx[0])
    ipe = math.ceil(n_ep_views / eff)                           # số bước tối ưu mỗi epoch (lô hiệu dụng eff ảnh)
    E_max = int(cfg["epochs_max"])
    warm = int(o["warmup_steps"])
    every = max(1, int(round(ipe * float(cfg["eval_every_epoch"]))))
    total = None                                                 # chốt sau khi đo tốc độ
    lr0, lrf = float(o["lr"]), float(o["lrf"])

    def lr_at(s):
        a = min(1.0, (s + 1) / warm) if warm else 1.0
        T_ = total or (E_max * ipe)
        f = 1.0 - (1.0 - lrf) * min(1.0, max(0.0, (s - warm) / max(1, T_ - warm)))   # giảm tuyến tính như YOLO (lr0 -> lr0·lrf)
        return lr0 * a * f

    swa_at = []
    swa_sd, swa_got = None, []
    hist = []
    csv_rows = []
    wb = None
    wb_meta = {"wandb_id": None, "wandb_url": None}
    if R0 and cfg.get("wandb"):
        try:
            import wandb
            w = cfg["wandb"]
            wb = wandb.init(project=w["project"], entity=w.get("entity") or None, name=w["name"], group=w.get("group"),
                            job_type="dino-train", config=w.get("config", {}), tags=w.get("tags", []), dir=str(out))
            wb_meta = {"wandb_id": wb.id, "wandb_url": wb.url}
            wb.define_metric("epoch")
            for k in ("metrics/*", "val1050/*", "train_sub/*", "gap/*", "train/*", "lr/*"):
                wb.define_metric(k, step_metric="epoch")
        except Exception as e:   # noqa: BLE001
            _log(f"[dino] CẢNH BÁO: không mở được wandb ({type(e).__name__}: {str(e)[:200]})")
            wb = None

    def evaluate(step):
        """Chấm bản EMA trên 3 tập theo dõi (mỗi GPU nửa số ảnh), mAP50 kiểu Ultralytics; ghi results.csv, wandb."""
        t = time.time()
        res = {}
        for k, v in vsets.items():
            mine = v[rank::world]
            pr = predict_paths(ema.m, [p for p, _ in mine], device=dev, half=cuda, log_every=0)
            allp = {}
            for d in gather(pr):
                allp.update(d)
            if R0:   # nhãn chuẩn hoá (cx cy w h, như file nhãn YOLO) -> xyxy px theo cỡ file đã đọc
                gts = {}
                for p, bn in v:
                    h, w = allp[p][0], allp[p][1]
                    gts[p] = np.stack([(bn[:, 0] - bn[:, 2] / 2) * w, (bn[:, 1] - bn[:, 3] / 2) * h,
                                       (bn[:, 0] + bn[:, 2] / 2) * w, (bn[:, 1] + bn[:, 3] / 2) * h], 1) if len(bn) else bn
                res[k] = ultra_map50(gts, {p: (x[2], x[3]) for p, x in allp.items()})
        if R0:
            ep = step / ipe
            row = {"epoch": round(ep, 4), "step": step, "metrics/mAP50(B)": res.get("metrics"), "val1050/mAP50(B)": res.get("val1050"),
                   "train_sub/mAP50(B)": res.get("train_sub"), "min_eval": round((time.time() - t) / 60, 2),
                   "time_h": round((time.time() - t_start) / 3600, 3)}
            if res.get("metrics") is not None and res.get("train_sub") is not None:
                row["gap/AP50_train_minus_val"] = res["train_sub"] - res["metrics"]
            csv_rows.append(row)
            _log(f"[val] epoch {ep:.2f}: AP50 val 10–50 m {100 * (res.get('val1050') or 0):.1f} | val mọi độ cao "
                 f"{100 * (res.get('metrics') or 0):.1f} | train {100 * (res.get('train_sub') or 0):.1f} ({row['min_eval']} phút)")
            if wb:
                wb.log({k: v for k, v in row.items() if v is not None and k not in ("step",)})
            with open(out / "results.csv", "w") as f:
                keys = list(dict.fromkeys(k for r_ in csv_rows for k in r_))
                f.write(",".join(keys) + "\n")
                for r_ in csv_rows:
                    f.write(",".join("" if r_.get(k) is None else str(r_[k]) for k in keys) + "\n")

    # ---- vòng train
    step, seen, stop_reason, last_eval = 0, 0, None, 0
    P0, P1 = (int(x) for x in cfg.get("probe_steps", (10, 40)))   # đo tốc độ từ bước P0 đến P1 rồi chốt kế hoạch
    loss_win, t_probe, nonfinite = [], None, 0
    ddp.train()
    opt.zero_grad(set_to_none=True)
    t_train0 = time.time()
    done = False
    for ep in range(E_max):
        if done:
            break
        idx = np.asarray(epochs_idx[ep % len(epochs_idx)], dtype=np.int64)
        n = math.ceil(len(idx) / world) * world
        idx = np.concatenate([idx, idx[:n - len(idx)]])
        mine = idx[rank:n:world]
        dl = loader(mine, ep, per)
        micro = 0
        for batch in dl:
            micro += 1
            sync = micro % accum == 0
            import contextlib
            with (contextlib.nullcontext() if (sync or world == 1) else ddp.no_sync()):
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda and bool(cfg.get("amp", True))):
                    ld = ddp(batch)
                    loss = sum(ld.values())
                if not torch.isfinite(loss):
                    nonfinite += 1
                    loss = loss * 0.0
                scaler.scale(loss / accum).backward()
            parts = {k: float(v.detach()) for k, v in ld.items() if not k[-1].isdigit() and "_enc" not in k}
            seen += len(batch) * world
            if not sync:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step) * g["lr_mult"]
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(o["clip"]))
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            step += 1
            loss_win.append(float(loss.detach()))
            if step == P0:
                t_probe = time.time()
            if total is None and step == P1:   # chốt kế hoạch (mọi GPU cùng số, lấy từ GPU 0)
                sps = bcast((time.time() - t_probe) / (P1 - P0))
                left = deadline - time.time() - final_s - 600
                # chấm val: mỗi nửa epoch, nhưng ít nhất 3 lần trong cả quá trình (khi phiên chỉ vừa dưới 1,5 epoch)
                fit = int(max(0.0, left - 3 * eval_s) / sps) + step
                tot = max(step + 1, min(E_max * ipe, fit))
                if math.ceil(tot / every) > 3:
                    fit = int(max(0.0, left) / (sps * (1 + eval_s / max(1e-9, every * sps)))) + step
                    tot = max(step + 1, min(E_max * ipe, fit))
                else:
                    every = max(1, math.ceil(tot / 3))
                total = bcast(int(tot))
                every = bcast(int(every))
                swa_at = sorted({int(round(total * f)) for f in cfg["swa_fracs"]}) if cfg.get("swa_fracs") else []
                plan = {"s_per_step": round(sps, 3), "img_per_s": round(eff / sps, 2), "steps_per_epoch": ipe, "epoch_views": n_ep_views,
                        "total_steps": total, "epochs_planned": round(total / ipe, 3), "epochs_max": E_max, "per_gpu": per,
                        "accum": accum, "eff_batch": eff, "enc_checkpoint": use_ck, "eval_every_steps": every, "eval_min": round(eval_s / 60, 1),
                        "final_h": round(final_s / 3600, 2), "final_alloc": alloc, "swa_at_steps": swa_at, "msda": how}
                if R0:
                    _log(f"[dino] KẾ HOẠCH: {plan}")
                    (out / "plan.json").write_text(json.dumps(plan))
                    if wb:
                        wb.config.update({"plan": plan}, allow_val_change=True)
            if R0 and step % 200 == 0:
                lw = float(np.mean(loss_win[-200:]))
                _log(f"  bước {step}/{total or '?'} (epoch {step / ipe:.2f}) loss {lw:.3f} lr {lr_at(step):.2e} "
                     f"{(time.time() - t_train0) / 3600:.2f} giờ" + (f" | {nonfinite} lượt loss không hữu hạn" if nonfinite else ""))
                if wb:
                    wb.log({"epoch": step / ipe, "train/loss": lw, "lr/pg0": lr_at(step), **{f"train/{k}": v for k, v in parts.items()}})
            if step % 20 == 0 and (bool(bcast(nonfinite > 50)) if world > 1 else nonfinite > 50):   # mọi GPU dừng cùng lúc
                stop_reason = "loss không hữu hạn quá 50 lượt"
                done = True
                break
            if step in swa_at:
                sd = {k: v.detach().float().cpu() for k, v in ema.m.state_dict().items()}
                swa_sd = sd if swa_sd is None else {k: (swa_sd[k] + sd[k]) if sd[k].is_floating_point() else sd[k] for k in sd}
                swa_got.append(step)
            if step % every == 0 or (total and step >= total):
                evaluate(step)
                last_eval = step
                ddp.train()
            late = time.time() > deadline - final_s - 300
            late = bool(bcast(late)) if world > 1 and step % 20 == 0 else late
            if total and step >= total:
                done = True
                break
            if late and total and step % 20 == 0:
                stop_reason = "hết giờ dành cho train (dừng sớm, vẫn chấm)"
                done = True
                break
    if last_eval != step:   # dừng giữa hai mốc (hết giờ): chấm thêm một lần ở bước cuối (mọi GPU cùng gọi)
        evaluate(step)
    info = {"version": VERSION, "steps": step, "total_planned": total, "epochs_done": round(step / ipe, 4), "views_seen": seen,
            "train_h": round((time.time() - t_train0) / 3600, 3), "stop_reason": stop_reason, "nonfinite": nonfinite,
            "init": info_init, "mod": info_mod, "msda": how, "per_gpu": per, "accum": accum, "enc_checkpoint": use_ck,
            "max_mem_gb": [round(x, 2) for x in gather(torch.cuda.max_memory_reserved(lrank) / 2**30 if cuda else 0.0)]}
    info.update(wb_meta)
    if getattr(model, "fa26_ms_hits", None) is not None:
        info["ms_hits"] = gather(int(model.fa26_ms_hits))
    # ---- lưu EMA cuối, SWA
    W = {}
    if R0:
        import torch as _t
        _t.save({"model": state_half(ema.m), "meta": {**info, "kind": "ema_last"}}, out / "last.pth")
        W["last"] = str(out / "last.pth")
        if swa_sd is not None and len(swa_got) == len(swa_at) and len(swa_at) >= 2:
            avg = {k: (v / len(swa_got)).half() if v.is_floating_point() else v for k, v in swa_sd.items()}
            _t.save({"model": avg, "meta": {**info, "kind": "swa", "steps": swa_got}}, out / "swa.pth")
            W["swa"] = str(out / "swa.pth")
            info["swa_steps"] = swa_got
        elif cfg.get("swa_fracs"):
            info["swa_note"] = f"không đủ mốc SWA ({swa_got} / {swa_at}): bỏ SWA"
    W = bcast(W)
    # ---- suy luận cuối: mỗi job một tập ảnh, mỗi GPU nửa số ảnh, bản EMA cuối rồi SWA
    done_jobs = []
    tags = [t for t in cfg.get("final_tags", ["last"]) if t in W] or ["last"]
    info["final_tags"] = tags
    for tag in tags:
        if tag == "swa":
            ck = torch.load(W["swa"], map_location="cpu", weights_only=False)
            ema.m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
        for jb in jobs:
            n_job = int(alloc.get(jb["name"], 0))
            left = deadline - time.time()
            n_fit = int(max(0.0, left - 120) / per_img)
            n_job = int(bcast(min(n_job, n_fit)))   # mọi GPU cùng số (theo GPU 0), tránh lệch số lần barrier
            if n_job < int(alloc.get(jb["name"], 0)) and R0:
                _log(f"[dino] CẢNH BÁO: không đủ giờ, {jb['name']} chỉ chấm {n_job}/{alloc.get(jb['name'])} ảnh")
            if n_job <= 0:
                continue
            paths = jb["paths"][:n_job]
            t = time.time()
            mine = paths[rank::world]
            pr = predict_paths(ema.m, mine, device=dev, half=cuda, log_every=2000, tag=f" {jb['name']} {tag} r{rank}")
            rows = [[p, h, w, np.round(xy, 2).tolist(), np.round(sc, 5).tolist()] for p, (h, w, xy, sc) in pr.items()]
            with gzip.open(out / f"pred_{tag}_{jb['name']}_r{rank}.json.gz", "wt") as f:
                json.dump(rows, f)
            if world > 1:
                dist.barrier()
            done_jobs.append({"job": jb["name"], "w": tag, "n": len(paths), "of": len(jb["paths"]), "min": round((time.time() - t) / 60, 1)})
            if R0:
                _log(f"[dino] đã suy luận {jb['name']} ({tag}): {len(paths)}/{len(jb['paths'])} ảnh, {done_jobs[-1]['min']} phút")
    info["final_jobs"] = done_jobs
    info["total_h"] = round((time.time() - t_start) / 3600, 3)
    if R0:
        (out / "train_info.json").write_text(json.dumps(info, default=str))
        if wb:
            wb.summary.update({"epochs_done": info["epochs_done"], "steps": step})
            wb.finish()
        _log(f"[dino] XONG: {info['epochs_done']} epoch ({step} bước), train {info['train_h']} giờ, tổng {info['total_h']} giờ")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    train_main(sys.argv[1])
