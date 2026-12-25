# Kiểm tra nhãn 3 bộ + xuất ảnh GT/dự đoán để xem bằng mắt (25/10/2026)

File: `kiem_tra_nhan_anh.py` (md5 `ff072c68`). Dùng `fa26_common.py` bản v4 (md5 `e86835ca`), không sửa gì trong đó.

## Cách chạy: hai lần, mỗi tài khoản một lần, CPU, mọi thứ Private

Mỗi lần chỉ Add Input notebook/dataset của chính tài khoản đó, không cần chia sẻ gì sang tài khoản kia. Script tự tìm `*_preds.json`, `*_metrics.json`, `best.pt`, ảnh `train_batch` trong Input; bộ nào không có trong Input thì tự bỏ qua.

**Tài khoản 1 (có notebook 03-train-yolo26s-fp)**
1. Notebook mới, Accelerator **None**. Add Input: `fa26ai71-code` (có `fa26_common.py` v4), `fa26-forestpersons`, output của notebook **03-train-yolo26s-fp**. Thêm `fa26-labels-v4` nếu tài khoản này có nó.
2. Ô đầu tiên: dán cả file script, sửa dòng `DATASETS = ...` thành `DATASETS = "fp"` (hoặc chạy `%env FA26_AUDIT_DATASETS=fp` trước).
3. Chạy. Tải về `fa26_audit/bao_cao_nhan.txt` và `fa26_audit_fp-result_3_fp.zip`.

**Tài khoản 2 (có notebook yolo-nomad, yolo-joint)**
1. Notebook mới, Accelerator **None**. Add Input: `fa26ai71-code`, `fa26-forestpersons`, `fa26-nomad`, `fa26-joint`, output của **yolo-nomad** và **yolo-joint**. Thêm `fa26-labels-v4` nếu tài khoản này có nó.
2. Giữ `DATASETS = "fp,nomad"` (bộ gộp cần nhãn cả hai bộ; ảnh FP ở lần này là của model joint).
3. Chạy. Tải về `bao_cao_nhan.txt` và các file `fa26_audit_fp-joint_nomad-joint_nomad-result_*.zip` (1_nomad_test, 2_nomad_train, 3_fp).

Hai file `bao_cao_nhan.txt` trùng tên: đổi tên khi gửi (ví dụ `bao_cao_acc1.txt`, `bao_cao_acc2.txt`). Ảnh `train_batch*`, `val_batch*` nằm trong mỗi zip nếu tìm thấy; nếu không, gửi các zip `ket_qua_yolo_*.zip` đã có.

Phần tuỳ chọn chạy `best.pt` trên ảnh train (tìm người thiếu nhãn): cần Internet On để cài ultralytics; trên CPU chỉ chạy 60 ảnh NOMAD / 30 ảnh FP, khoảng 5–10 phút. Không có best.pt hay không có mạng thì phần này bị bỏ qua, phần còn lại vẫn đủ.

**fa26-labels-v4 (FA26AI71 prebuilt clean labels v4)**: các notebook train đọc nhãn từ bộ này khi khoá khớp, nên đây là nhãn model thật sự đã học. Bộ này là Private nên chỉ kiểm được trên tài khoản đang giữ nó (nếu cả hai tài khoản đều có thì thêm ở cả hai). Không có trong Input thì script ghi "chưa kiểm được" và chạy tiếp.

Thời gian mỗi lần trên CPU: tài khoản 1 khoảng 20–40 phút; tài khoản 2 khoảng 40–90 phút, chủ yếu do chạy best.pt cỡ 1920 trên 60 ảnh train NOMAD (mỗi ảnh có thể 20–40 giây trên CPU Kaggle; muốn bỏ phần này thì chạy `%env FA26_AUDIT_TRAIN_PRED=0` trước) (thêm vài phút nếu có fa26-labels-v4, vì phải tính lại nhãn để so).

## Script làm gì

**1. Kiểm tra nhãn** (nhãn sạch mà model học và được chấm), mỗi bộ, mỗi split:
- số người mỗi ảnh, ảnh 0 người, vùng bỏ qua (iscrowd);
- box hỏng, box vượt khung, cỡ người (px ảnh stage), cạnh ngắn < 2/4/8/16 px, tỉ lệ cao/rộng bất thường;
- cặp box gần trùng, box nằm trong box khác;
- phân bố che khuất (4 mức và 10 mức gốc NOMAD), tư thế FP, quy tắc sửa nhãn đã áp dụng;
- NOMAD: bảng theo actor (split, địa điểm, khung nhiều người, cỡ người theo độ cao), so phân bố train/val/test, **nhãn nhảy vị trí giữa hai khung liền nhau**, quy ước box (`label_quality`);
- JOINT: số ảnh/người khớp hai bộ nguồn, md5 khớp JOINT.json, cổng quy ước box;
- mở thử 200 ảnh mỗi bộ/split: kích thước file có khớp nhãn không, EXIF xoay, khung gần như một màu.

**1b. Nhãn dựng sẵn fa26-labels-v4**: với mỗi file `fa26_labels_{fp,nomad}.json.gz` trong Input:
- đọc được không (gzip kiểm CRC), ngày tạo, các phần, md5 sửa tay lúc dựng so với hiện tại, mục sửa tay không khớp box nào;
- khoá có khớp dữ liệu + sửa tay + code hiện tại không (khớp thì notebook train dùng đúng bản này);
- tính lại nhãn sạch từ nhãn gốc (tắt cache) và so từng split train/val/test/test_eval: ảnh thiếu/thừa, box thiếu/thừa/đổi, kèm ví dụ tên file và box; so số lần áp từng quy tắc sửa nhãn;
- so md5 với `SUMMARY.json` và với md5 ghi trong `metrics.json` của từng run (nhãn test đã chấm, nhãn train/val đã học; run joint thì so md5 nhãn gộp).

**2. Phân loại lỗi trên test** (ghép kiểu COCO, IoU 0,5, ngưỡng vận hành trong metrics.json), model A = result, model B = joint:
- người bị sót: `sot_khong_thay` (không có box nào gần), `sot_diem_thap` (có box đúng chỗ nhưng dưới ngưỡng), `sot_lech_box` (box trên ngưỡng chồng lên nhưng IoU < 0,5);
- báo động giả: `xa` (không chạm GT nào), `bao_gt` (box model to hơn, chứa GT), `trong_gt` (box model là một phần GT), `lech`; kèm "model kia có báo cùng chỗ không";
- bảng recall theo actor × độ cao (FP: theo video) và theo vis_raw × độ cao.

**3. Ảnh xuất ra** (mỗi ảnh có tiêu đề ghi rõ đây là trường hợp gì; `index.csv` liệt kê lại):
- ảnh chi tiết: cả khung (vòng tím đánh dấu đối tượng đang xét) + ô phóng to của từng đối tượng, ô trái không vẽ gì, ô phải có box. Ảnh test NOMAD thuộc tập SAHI thì ô phóng to lấy từ **ảnh gốc 5472**;
- lưới 16 ô: người bị sót theo từng độ cao, báo động giả điểm cao, GT theo mức che khuất (để xem box vẽ phần nhìn thấy hay cả người);
- ảnh train: chỗ best.pt báo người mà không có nhãn (nghi thiếu nhãn trong tập train), nhãn nhảy vị trí (kèm ô của khung liền trước), mẫu ngẫu nhiên;
- ảnh train_batch / val_batch của Ultralytics (kiểm nhãn có đúng chỗ trên ảnh thật sự đưa vào model).

Cấu hình ở đầu file: `N_PANELS`, `N_TRAIN_PANELS`, `RUN_MODEL_ON_TRAIN`, `N_TRAIN_PRED`, `MODEL_FILTER`.

## Đã thử
Chạy hết (cả đường CPU, tên file có tiền tố, best.pt không nằm trong runs/detect) trên máy không có Kaggle với nhãn NOMAD gốc (annotations.json), nhãn test FP gốc, 4 file dự đoán thật và ảnh giả. Recall tính lại khớp metrics.json (FP 86,79 % so với 86,88 %; NOMAD 38,4 % trên nhãn gốc chưa sửa so với 37,79 % trên nhãn sạch). Đã thử riêng hai cách chạy: chỉ `fp` với preds/best.pt của run FP, và `fp,nomad` với preds của run NOMAD + joint, cả hai chạy hết, tên zip đúng. Chưa chạy trên Kaggle thật: đường đọc ảnh trong tar/thư mục giải nén và best.pt trên GPU mới chỉ thử bằng bản giả.

## Phân tích sơ bộ từ file dự đoán (trước khi xem ảnh)
Tính bằng nhãn gốc NOMAD và preds của `nomad_yolo26m-p2_result-v4-m`, ngưỡng 0,163:
- 71 % báo động giả **không chạm GT nào** (trung vị cách GT 11 lần chiều cao người). Ở điểm ≥ 0,5 có 887 box như vậy, 41 % được model joint báo ở đúng chỗ đó. Nhiều nhất ở actor 28 (Paintball, điểm tới 0,89, gần như mọi khung 50–90 m), 13, 46, 66, 75. Cần xem ảnh: người thật không có nhãn hay vật giống người.
- Actor 39 (Field) 50–90 m: model thường đặt box to gấp khoảng 4,8 lần GT và chứa GT (`bao_gt`), nên GT bị tính là sót. Cần xem box GT có chỉ là một phần nhỏ người không.
- Trên tổng số người trong test: 38 % tìm đúng, 42 % không có box nào của model ở gần, 19 % model có box đúng chỗ nhưng điểm dưới ngưỡng, 1 % box lệch.
- Nhãn nhảy vị trí: tập trung ở vis_raw 10 (255/409 cặp). Ví dụ Actor075_a90 f0202 và f0206 nằm ở (4277, 2510) trong khi f0200, f0204, f0208 ở quanh (2800, 830); Actor080_a10 nhảy qua lại giữa nhiều chỗ. Đây là dấu hiệu nhãn che nặng có thể đặt sai chỗ; theo phép thử chặt (khung trước và sau khớp nhau, khung giữa lệch > 4 lần chiều cao) thì chỉ 0,4 % khung, tập trung ở actor 73, 80, 79, 71.
