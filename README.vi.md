# Tìm người trong rừng từ ảnh drone: YOLO26l-P2 (nhánh B)

[English](README.md) · **Tiếng Việt**

Phát hiện người trong ảnh drone chụp rừng, phục vụ tìm kiếm cứu nạn. Người nhỏ và bị cây che một phần: trong khung 1920
px, người ở mức trung vị cao khoảng 15 px ở 50 m và 8 đến 9 px ở 90 m. Repo này là **nhánh B** trong khoá luận tốt nghiệp FA26AI71 của Trường Đại học FPT
(*Human Detection for Drones Robust to Environmental Occlusion via Procedural Synthetic Data*): mô hình YOLO26l-P2 cỡ
lớn, train trên khung hình độ phân giải gốc. **Giải pháp đề xuất trong repo này là của riêng tôi (Tưởng Anh Kiệt)**:
tôi thiết kế, train và đánh giá trong khuôn khổ dự án nhóm. Đây không phải bản chốt của nhóm, và không gồm phần việc của
các thành viên khác; những phần tôi có dùng được [ghi tên và tóm tắt bên dưới](#phần-của-thành-viên-khác-có-dùng-ở-đây).

| | |
|---|---|
| Bài toán | một lớp (người), ảnh RGB từ drone và độ cao thấp |
| Dữ liệu | ForestPersons + NOMAD (10–90 m), thêm ảnh synthetic của nhóm (Infinigen + MPFB) |
| Mô hình | YOLO26l-P2 (25,7 triệu tham số, đầu dò bước 4), Ultralytics 8.4 |
| Quá trình phát triển | một quá trình gồm ba bước: B-V1 (một mô hình) → B-V2 (ghép hai mô hình) → B-V3 (ghép bốn mô hình khác nhau, WBF), đầy đủ nhất |
| Điểm chính | NOMAD AP50 ở 10–50 m trên 20 người chưa từng thấy khi train: **40,9** (YOLO26l làm sẵn) **→ 52,5 → 55,6 → 59,7** |
| Tính toán | Kaggle, 2 × T4; lịch sử train lưu trên Weights & Biases |

> **Video:** [giới thiệu nhánh B trên YouTube](https://youtu.be/i8MHuYHN7t8) (32 phút, tiếng Việt), có phần demo trước và sau khi dạy.

**Câu hỏi nghiên cứu.** Dạy mô hình với sự hỗ trợ của ảnh nhân tạo có giúp tìm người từ ảnh drone tốt hơn không?
**Trả lời: một phần.** Khi có thành viên dùng ảnh nhân tạo, AP50 ở 70–90 m tăng từ 20,9 lên 22,6; ở 10–50 m gần như không
đổi (59,4 → 59,7), và chưa thấy lợi rõ với người bị che nhiều. Mỗi cách chỉ được train một lần nên cần thêm lần chạy để
khẳng định. Train trên ảnh drone thật có tác dụng lớn nhất: +18,8 AP50 ở 10–50 m so với YOLO26l làm sẵn.

![Pipeline nhánh B](results/figures/pipeline_branch_b.png)

## Kết quả

Tập test: NOMAD gồm 20 người không có trong train (8.471 ảnh) và tập test ForestPersons. AP = AP50:95 (pycocotools)
trên cả ảnh 1920. Số lấy từ báo cáo nhánh B của tôi (`docs/`, không phải báo cáo chính thức của nhóm), chương VI.

| Tập test (%) | NOMAD AP | AP50 | AR | ForestPersons AP | AP50 | AR | **AP50 10–50 m** | Báo nhầm / 100 ảnh không người |
|---|---|---|---|---|---|---|---|---|
| YOLO26l làm sẵn (mốc so sánh chính) | 17,7 | 26,0 | 29,9 | 35,0 | 52,8 | 45,2 | 40,9 | – |
| YOLO26s làm sẵn | 12,6 | 18,4 | – | 30,6 | 47,3 | – | – | – |
| B-V1 | 25,2 | 38,9 | 35,0 | 69,6 | 95,2 | 75,4 | 52,5 | 12 |
| B-V2 | 27,1 | 41,3 | 38,5 | 69,8 | 95,3 | 75,5 | 55,6 | 15 |
| **B-V3** | **28,4** | **45,5** | **40,2** | **70,5** | **96,4** | **76,3** | **59,7** | **8** |

- "Làm sẵn" = trọng số COCO công khai, chưa train trên dữ liệu của tôi.
- Mỗi bước được kiểm bằng bootstrap ghép cặp theo 20 người test: B-V3 − YOLO26l làm sẵn = +18,8 [11,5; 25,8]
  (P < 0,001), B-V2 − B-V1 = +3,1 [1,1; 5,4] (P < 0,001),
  B-V3 − B-V2 = +4,2 [1,0; 7,3] (P = 0,003). Mỗi phiên bản được chốt bằng luật trên tập val trước khi chấm test
  (val 54,4 → 58,1 → 61,7).
- Người ở xa và bị che nhiều vẫn là bài toán mở: ở 90 m B-V3 đạt 9,3 AP, người bị che nặng (v20) dưới 8 AP.
- DINO-R50 train cùng công thức dữ liệu trong 1,2 đến 1,7 epoch (YOLO: 6 đến 20): ngang YOLO với công thức V1, V2; thấp
  hơn 5,1 AP50 với V3 ([−8,5; −1,6]). Khi cả hai cùng dùng công thức ngắn đó, DINO hơn khoảng 21 điểm, với thời gian GPU
  mỗi lượt dữ liệu gấp khoảng 8,5 lần.
- Tốc độ trên một T4 (FP16, có lượt ảnh lật), mỗi khung 1920: 0,20 s (B-V1), 0,42 s (B-V2), 0,89 s (B-V3).

![Test AP theo khoảng cách và mức che](results/figures/test_ap_by_distance_and_visibility.png)

Toàn bộ số ở dạng máy đọc: [`results/test_results.json`](results/test_results.json).

## Giải pháp đề xuất (Tưởng Anh Kiệt): ba phiên bản được xây thế nào

![Vì sao có nhánh B](results/figures/why_branch_b.png)

- **Điểm xuất phát.** Hai baseline của bài báo, YOLOv11n và DINO, do Quách Gia Phúc train trong dự án nhóm theo giao thức ForestPersons (thu ảnh về
  640 px), bỏ sót người ở xa và bị che: test AP 24,1 và 26,0, dưới 10 AP từ 50 m. Ở 640 px người trung vị ở 50 m chỉ cao
  khoảng 5 px (15 px trong khung 1920 px).
- **B-V1** giữ độ phân giải gốc: train trên ô cắt 960 × 960 từ khung 1920, test trên cả khung, thêm đầu dò bước 4 (P2)
  để người cao 8–11 điểm ảnh vẫn phủ nhiều ô ([một lần chạy sau đó bỏ đầu dò này](train/ablation_without_p2/)
  chưa cho thấy nó làm điểm tăng hay giảm, Table 21 của báo cáo). Train 20 epoch từ trọng số COCO, thêm ảnh rừng không người và người dán
  (dan-2).
- **B-V2** sửa điều lỗi của B-V1 cho thấy (ít người khác nhau): tinh chỉnh B-V1 6 epoch với người dán tốt hơn (dan-4)
  và người của tập val, hai lần với hai seed, rồi ghép bằng Weighted Boxes Fusion (WBF). Luật nhận dan-4 được viết
  trước khi có bất kỳ số nào của dan-4.
- **B-V3** chống học thuộc 70 người train: bốn mô hình train từ COCO, mỗi mô hình có tầng thích nghi ngữ cảnh và một kỹ
  thuật riêng (ít khung NOMAD hơn mỗi epoch, MixStyle, nền mới từ HERIDAL, người synthetic từ ảnh render của nhóm), lấy
  trung bình trọng số (SWA) ở thành viên 1, 3 và 4, ghép bằng WBF. Thành viên được chọn chỉ dựa trên tập val.

![B-V3](results/figures/b_v3_four_members.png)

## Cấu trúc repo

Xem bản tiếng Anh ([README.md](README.md#repository-layout)); tên notebook giữ số gốc (thứ tự chạy) và tiếng Việt, ô
đầu mỗi notebook ghi notebook làm gì.

## Chạy lại

Mọi thứ chạy trên Kaggle ("Always use latest environment", GPU T4 × 2 hoặc CPU). Khoá không nằm trong code: notebook
đọc `WANDB_API_KEY` (và `KAGGLE_API_TOKEN` khi cần) từ Kaggle Secrets.

1. Tải `train/common_library/` lên Kaggle thành dataset `fa26ai71-code`.
2. Đưa dữ liệu lên (`data/01_kaggle_staging`), kiểm tra (`02`), dựng bộ gộp và nhãn sạch (`04`).
3. Tạo ảnh thêm: ảnh không người (notebook 09), dan-2 (15), dan-4 (25), dan-4nb (41), người synthetic (45, 47).
4. Train: B-V1 `train/b_v1/16_train_Lp2tnd.ipynb`; B-V2 `train/b_v2/19_train_Ld4v.ipynb` hai lần (`RUN = "Ld4v"`, rồi
   `RUN = "Ld4s1v"`), ghép và chấm test bằng `24_wbf_fusion_and_test.ipynb`; B-V3 notebook 50, 34, 42, 46 → 48.
5. Ghép và chấm B-V3 bằng `evaluation/kaggle_notebooks/56_kiem_chung_B.ipynb`.

## Trọng số

Trọng số cuối nằm ở [GitHub Release](../../releases) của repo (kèm md5):

| Phiên bản | File trong release | Run train |
|---|---|---|
| B-V1 | `b_v1_yolo26l_p2.pt` | `Lp2tnd` best.pt |
| B-V2 (hai mô hình, WBF) | `b_v2_model1_seed0.pt` | `Ld4v` best.pt |
| | `b_v2_model2_seed1.pt` | `Ld4s1v` best.pt |
| B-V3 (bốn mô hình, WBF) | `b_v3_member1_adapters_swa.pt` | `V3ad20` swa.pt |
| | `b_v3_member2_adapters_mixstyle.pt` | `Lfin4thadms` best.pt |
| | `b_v3_member3_heridal_swa.pt` | `T13nb` swa.pt |
| | `b_v3_member4_synthetic_swa.pt` | `V3synbft` swa.pt |

Mã kiểm tra: [`weights/CHECKSUMS.md`](weights/CHECKSUMS.md).

## Phần của thành viên khác có dùng ở đây

Đây không phải phần tôi làm nên chỉ tóm tắt; chi tiết thuộc về người thực hiện.

| Phần | Người làm | Công nghệ | Tóm tắt |
|---|---|---|---|
| Ảnh nhân tạo | Nguyễn Đức Mạnh | Infinigen, MPFB với MakeHuman, Blender | sinh cảnh rừng, đặt mô hình người vào, rồi kết xuất từ độ cao drone kèm nhãn; chỉ thành viên 4 của B-V3 dùng |
| Hai baseline | Quách Gia Phúc | YOLOv11n (Ultralytics), DINO (detrex) | mỗi mô hình train một lần theo giao thức của bài báo ForestPersons; ở đây chỉ dùng kết quả test làm điểm xuất phát |
| Ứng dụng demo của nhóm | Nguyễn Đức Mạnh | ứng dụng web và máy chủ suy luận trong một container | hiện khung người trên hình trực tiếp hoặc video quay sẵn; không có trong repo này (các ứng dụng trong `demo/` là của tôi) |

![Ví dụ ảnh nhân tạo](results/figures/synthetic_example.jpg)

*Ví dụ dữ liệu nhân tạo (Nguyễn Đức Mạnh làm): một cảnh rừng kết xuất có hai người, phóng to ở góc, và hai mô hình người.*

## Mô hình làm sẵn trên cùng tập test

Chạy sau khi thí nghiệm đã xong và không dùng để chọn phiên bản nào (báo cáo mục VI.1.2, Table 12). Mô hình chỉ có
trọng số COCO, không train trên dữ liệu của tôi (`evaluation/pretrained_models_check/`):

| AP50 (%) | NOMAD 10–50 m | NOMAD mọi khoảng cách | ForestPersons |
|---|---|---|---|
| YOLO26n | 21,7 | 12,8 | 49,1 |
| YOLO26s | 33,4 | 19,2 | 46,9 |
| YOLO26m | 40,1 | 24,0 | 52,2 |
| YOLO26l | 40,9 | 26,0 | 52,8 |
| YOLO26x | **46,8** | **30,0** | **63,0** |
| YOLOv8l | 36,4 | 22,6 | 56,1 |
| YOLO11l | 36,1 | 22,4 | 49,7 |
| B-V3 (đã train) | 59,7 | 45,5 | 96,4 |

Trên ảnh drone 10–50 m YOLO26l cao hơn hai mô hình cùng cỡ l (+4,5 [1,0; 7,9] so với YOLOv8l, +4,8 [2,0; 7,6] so với YOLO11l), nhưng trên
ForestPersons YOLOv8l cao hơn. Việc chọn YOLO26 có trước lần kiểm tra này. Cỡ lớn nhất (x) có
điểm cao nhất nhưng không được train vì chi phí. Ở đây khung dưới 0,005 bị bỏ, nên
YOLO26s được 46,9 trên ForestPersons, thay vì 47,3 như bảng kết quả ở trên.

## Dự án và nhóm

Trường Đại học FPT, khoá luận AI FA26AI71, nhóm GFA26AI34, 2026.
Thành viên: Tưởng Anh Kiệt (trưởng nhóm; tác giả nhánh B và repo này), Nguyễn Đức Mạnh, Quách Gia Phúc, Nguyễn Việt Anh.
Giảng viên hướng dẫn: thầy Nguyễn Xuân Huy. Giảng viên hướng dẫn ngoài: thầy Nguyễn Quốc Trung.

Dự án nhóm còn một hướng khác (nhánh A, các biến thể YOLOv11n, do thành viên khác làm) và báo cáo chung của nhóm; cả
hai không nằm trong repo này. Báo cáo và slide trong `docs/` là bản nhánh B của tôi, không phải báo cáo hay slide chính thức của nhóm.

## Giấy phép và dữ liệu

Code: [AGPL-3.0](LICENSE) (dựa trên Ultralytics, giấy phép AGPL-3.0). Dữ liệu giữ giấy phép riêng và không phân phối lại
ở đây; xem [DATASETS.md](DATASETS.md).
