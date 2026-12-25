# Tìm người trong rừng từ ảnh drone: YOLO26l-P2 (nhánh B)

[English](README.md) · **Tiếng Việt**

Phát hiện người trong ảnh drone chụp rừng, phục vụ tìm kiếm cứu nạn. Người nhìn từ 10 đến 90 m thường chỉ cao 5 đến 30
điểm ảnh và bị cây che một phần. Repo này là **nhánh B** trong khoá luận tốt nghiệp FA26AI71 của Trường Đại học FPT
(*Human Detection for Drones Robust to Environmental Occlusion via Procedural Synthetic Data*): mô hình YOLO26l-P2 cỡ
lớn, train trên khung hình độ phân giải gốc. **Giải pháp đề xuất trong repo này là của riêng tôi (Tưởng Anh Kiệt)**:
tôi thiết kế, train và đánh giá trong khuôn khổ dự án nhóm. Đây không phải bản chốt của nhóm, và không gồm phần việc của
các thành viên khác.

| | |
|---|---|
| Bài toán | một lớp (người), ảnh RGB từ drone và độ cao thấp |
| Dữ liệu | ForestPersons + NOMAD (10–90 m), thêm ảnh synthetic của nhóm (Infinigen + MPFB) |
| Mô hình | YOLO26l-P2 (25,7 triệu tham số, đầu dò bước 4), Ultralytics 8.4 |
| Phiên bản | B-V1 (một mô hình) → B-V2 (ghép hai mô hình) → B-V3 (ghép bốn mô hình khác nhau, WBF) |
| Điểm chính | NOMAD AP50 ở 10–50 m trên 20 người chưa từng thấy khi train: **52,5 → 55,6 → 59,7** |
| Tính toán | Kaggle, 2 × T4; lịch sử train lưu trên Weights & Biases |

> Video giới thiệu: *sẽ cập nhật link* (YouTube, đang biên tập).

![Pipeline nhánh B](results/figures/pipeline_branch_b.png)

## Kết quả

Tập test: NOMAD gồm 20 người không có trong train (8.471 ảnh) và tập test ForestPersons. AP = AP50:95 (pycocotools)
trên cả ảnh 1920. Số lấy từ báo cáo nhánh B của tôi (`docs/`, không phải báo cáo chính thức của nhóm), chương VI.

| Tập test (%) | NOMAD AP | AP50 | AR | ForestPersons AP | AP50 | AR | **AP50 10–50 m** | Báo nhầm / 100 ảnh không người |
|---|---|---|---|---|---|---|---|---|
| YOLO26s, trọng số COCO, chưa train | 12,6 | 18,4 | – | 30,6 | 47,3 | – | – | – |
| B-V1 | 25,2 | 38,9 | 35,0 | 69,6 | 95,2 | 75,4 | 52,5 | 12 |
| B-V2 | 27,1 | 41,3 | 38,5 | 69,8 | 95,3 | 75,5 | 55,6 | 15 |
| **B-V3** | **28,4** | **45,5** | **40,2** | **70,5** | **96,4** | **76,3** | **59,7** | **8** |

- Mỗi bước được kiểm bằng bootstrap ghép cặp theo 20 người test: B-V2 − B-V1 = +3,1 [1,1; 5,4] (P < 0,001),
  B-V3 − B-V2 = +4,2 [1,0; 7,3] (P = 0,003). Mỗi phiên bản được chốt bằng luật trên tập val trước khi chấm test
  (val 54,4 → 58,1 → 61,7).
- Người ở xa và bị che nhiều vẫn là bài toán mở: ở 90 m B-V3 đạt 9,3 AP, người bị che nặng (v20) dưới 8 AP.
- DINO-R50 train cùng công thức: ngang YOLO với công thức V1, V2; thấp hơn 5,1 AP50 với V3 ([−8,5; −1,6]).
- Tốc độ trên một T4 (FP16, có lượt ảnh lật), mỗi khung 1920: 0,20 s (B-V1), 0,42 s (B-V2), 0,89 s (B-V3).

![Test AP theo khoảng cách và mức che](results/figures/test_ap_by_distance_and_visibility.png)

Toàn bộ số ở dạng máy đọc: [`results/test_results.json`](results/test_results.json).

## Giải pháp đề xuất (Tưởng Anh Kiệt): ba phiên bản được xây thế nào

![Vì sao có nhánh B](results/figures/why_branch_b.png)

- **Điểm xuất phát.** Hai baseline của bài báo, YOLOv11n và DINO, train theo giao thức ForestPersons (thu ảnh về
  640 px), bỏ sót người ở xa và bị che: test AP 24,1 và 26,0, dưới 10 AP từ 50 m. Ở 640 px người ở 50 m chỉ cao khoảng
  10 điểm ảnh.
- **B-V1** giữ độ phân giải gốc: train trên ô cắt 960 × 960 từ khung 1920, test trên cả khung, thêm đầu dò bước 4 (P2)
  để người cao 8–11 điểm ảnh vẫn phủ nhiều ô. Train 20 epoch từ trọng số COCO, thêm ảnh rừng không người và người dán
  (dan-2).
- **B-V2** sửa điều lỗi của B-V1 cho thấy (ít người khác nhau): tinh chỉnh B-V1 6 epoch với người dán tốt hơn (dan-4)
  và người của tập val, hai lần với hai seed, rồi ghép bằng Weighted Boxes Fusion (WBF). Luật nhận dan-4 được viết
  trước khi có bất kỳ số nào của dan-4.
- **B-V3** chống học thuộc 70 người train: bốn mô hình train từ COCO, mỗi mô hình có tầng thích nghi ngữ cảnh và một kỹ
  thuật riêng (ít khung NOMAD hơn mỗi epoch, MixStyle, nền mới từ HERIDAL, người synthetic từ ảnh render của nhóm), lấy
  trung bình trọng số (SWA), ghép bằng WBF. Thành viên được chọn chỉ dựa trên tập val.

![B-V3](results/figures/b_v3_four_members.png)

## Cấu trúc repo

Xem bản tiếng Anh ([README.md](README.md#repository-layout)); tên notebook giữ số gốc (thứ tự chạy) và tiếng Việt, ô
đầu mỗi notebook ghi notebook làm gì.

## Chạy lại

Mọi thứ chạy trên Kaggle ("Always use latest environment", GPU T4 × 2 hoặc CPU). Khoá không nằm trong code: notebook
đọc `WANDB_API_KEY` (và `KAGGLE_KEY` khi cần) từ Kaggle Secrets.

1. Tải `train/common_library/` lên Kaggle thành dataset `fa26ai71-code`.
2. Đưa dữ liệu lên (`data/01_kaggle_staging`), kiểm tra (`02`), dựng bộ gộp và nhãn sạch (`04`).
3. Tạo ảnh thêm: ảnh không người (notebook 09), dan-2 (15), dan-4 (25), dan-4nb (41), người synthetic (45, 47).
4. Train: B-V1 `train/b_v1/16_train_Lp2tnd.ipynb`; B-V2 `train/b_v2/19_train_Ld4v.ipynb` hai lần (`RUN = "Ld4v"`, rồi
   `RUN = "Ld4s1v"`), ghép và chấm test bằng `24_wbf_fusion_and_test.ipynb`; B-V3 notebook 50, 34, 42, 46 → 48.
5. Ghép và chấm B-V3 bằng `evaluation/kaggle_notebooks/56_kiem_chung_B.ipynb`.

## Trọng số

Trọng số cuối nằm ở [GitHub Release](../../releases) của repo (kèm md5): B-V1 `Lp2tnd`; B-V2 `Ld4v` + `Ld4s1v`;
B-V3 `V3ad20` + `Lfin4thadms` + `T13nb` + `V3synbft`.

## Kiểm tra thêm sau báo cáo

Chạy sau khi viết báo cáo, cho video giới thiệu; **không có trong báo cáo**. Mô hình chỉ có trọng số COCO, không train
trên dữ liệu của tôi, chấm trên cùng tập test (`evaluation/pretrained_models_check/`):

| AP50 (%) | NOMAD 10–50 m | NOMAD 70–90 m | NOMAD mọi khoảng cách | ForestPersons |
|---|---|---|---|---|
| YOLOv8l | 36,4 | 2,1 | 22,6 | **56,1** |
| YOLO11l | 36,1 | 2,6 | 22,4 | 49,7 |
| YOLO26l | **40,9** | **3,6** | **26,0** | 52,8 |

Trên ảnh drone 10–50 m YOLO26l cao nhất (+4,5 [1,0; 7,9] so với YOLOv8l, +4,8 [2,0; 7,6] so với YOLO11l), nhưng trên
ForestPersons YOLOv8l cao hơn. Việc chọn YOLO26 có trước lần kiểm tra này.

## Dự án và nhóm

Trường Đại học FPT, khoá luận AI FA26AI71, nhóm GFA26AI34, 2026.
Thành viên: Tưởng Anh Kiệt (trưởng nhóm; tác giả nhánh B và repo này), Nguyễn Đức Mạnh, Quách Gia Phúc, Nguyễn Việt Anh.
Giảng viên hướng dẫn: thầy Nguyễn Xuân Huy. Giảng viên hướng dẫn ngoài: thầy Nguyễn Quốc Trung.

Dự án nhóm còn một hướng khác (nhánh A, các biến thể YOLOv11n, do thành viên khác làm) và báo cáo chung của nhóm; cả
hai không nằm trong repo này. Báo cáo và slide trong `docs/` là bản nhánh B của tôi, không phải báo cáo hay slide chính thức của nhóm.

## Giấy phép và dữ liệu

Code: [AGPL-3.0](LICENSE) (dựa trên Ultralytics, giấy phép AGPL-3.0). Dữ liệu giữ giấy phép riêng và không phân phối lại
ở đây; xem [DATASETS.md](DATASETS.md).
