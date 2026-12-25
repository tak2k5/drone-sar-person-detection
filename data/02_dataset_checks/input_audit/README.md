# Kiểm tra toàn bộ file nhãn gốc (18/10/2026)

Chạy lại được: `audit_fp.py` (3 json FP), `audit_fp_csv.py` (csv so với json, từng box), `audit_nomad.py` (4 json NOMAD). Số dưới đây là output của các script đó, không lấy từ kết luận cũ.

## Kết luận ngắn
1. **Dữ liệu đã stage đúng với file gốc.** Mọi bất thường trong file gốc đều đã có quy tắc xử lý và khớp số trong log 00/01/01b. Không cần stage lại. `fa26_common.py` chỉ được thêm phần đo (xem mục 3 bên dưới), nhãn không đổi.
2. **CSV của FP là bản trải phẳng của json** (mỗi dòng một box, mọi trường trùng khớp). Nó không thêm thông tin và còn thiếu 20 ảnh không có box. Pipeline tiếp tục đọc json.
3. **Hai việc ảnh hưởng thật tới kết quả** nằm ở notebook train/đo (02–06), không nằm ở dữ liệu: độ phân giải đầu vào cho NOMAD, và cách đọc kết quả theo địa điểm. Xem mục "Việc cần làm".

## ForestPersons (train/val/test json, 3 csv)
| | train | val | test |
|---|---|---|---|
| ảnh / box (khớp bài báo) | 67686 / 145816 | 18243 / 37395 | 10553 / 20867 |
| video | 262 | 57 | 58 (không video nào ở 2 split) |
| file_name trùng | 182 | 0 | 8 |
| ảnh không box | 13 | 0 | 7 |
| box trùng y hệt trong một ảnh | 4 | 1 | 0 |
| ảnh 2288×1080 (còn lại 1920×1080) | 2473 | 657 | 570 |

- Box sạch về hình học: không có toạ độ âm, không vượt khung, không có box w/h ≤ 0, area = w×h. Box nhỏ nhất có cạnh ngắn khoảng 31 px (p1), trung vị khoảng 90 px.
- Thuộc tính nằm trong `attributes`: pose, visibility_level, camera, weather, season, place. Mỗi video chỉ có một giá trị camera/mùa/nơi, khớp với tên thư mục. Pipeline lấy place/weather/season từ box (log 00: "lấy từ box").
- Tên category = `pose_visibility`, khớp attributes ở mọi box, trừ **1 box `unknown_0` (val, id 11399)**. Box này không có visibility_level và trùng box 11398 (cùng ảnh, IoU khoảng 0,97). Quy tắc `dup` đã bỏ nó.
- 182 + 8 file_name trùng là nguồn duy nhất làm số ảnh đã stage lệch bài báo (67504 / 10545). Quy tắc `dup_image` đã gộp.
- 20 ảnh không box đang được giữ làm ảnh âm. Bài báo (phụ lục C.5) có nhắc tới ảnh âm, nên nhiều khả năng 20 ảnh này là ảnh âm cố ý. 01e vẫn vẽ chúng ra để xác nhận bằng mắt.
- Đối chiếu csv với json: 0 box lệch ở train/test. Val lệch 2 dòng: box `unknown_0` ở trên (csv để trống pose) và thời tiết của 2 box trong ảnh 367-0129 (json ghi rain, csv ghi clear). Không ảnh hưởng nhãn đo.

## NOMAD (4 json, md5 khớp `ann_md5` trong STAGED.json)
**annotations.json**
- 42825 ảnh, tất cả 5472×3078, 43487 box. Mọi box có category 0, iscrowd 0, bbox_mode 1 (XYWH). visibility là chuỗi "10" đến "100".
- 100 actor × 5 độ cao. Mỗi cặp có 85 khung, riêng actor 1 có 150. Không trùng tên, không box vượt khung.
- Số box mỗi ảnh: 42162 ảnh có 1 box, 661 ảnh có 2 box, 1 ảnh có 3 box. 1 ảnh có 0 box (Actor088_a30_f2100) và đã bị quy tắc `exclude_nobox` bỏ.
- Khung có từ 2 box trở lên chỉ ở actor 6 (29), 45 (169), 46 (255), 56 (7), 60 (201), 61 (1), đúng với ghi chú trong metadata.
- 72 box có cạnh ngắn dưới 2,85 px ảnh gốc, tức dưới 1 px sau khi thu nhỏ. Đây là `tiny_ignore`.

**activityLabels.json và activityLabels_waterRoutine.json** (pipeline không dùng)
- Mỗi actor, mỗi độ cao có các khoảng khung Walking / Hiding / Laying / Hiding (Laying).
- 9 actor quay ở hồ (36, 37, 38, 40, 41, 54, 55, 56, 64) có thêm file nước. Trong file này, đoạn "Hiding" thực ra là **Swimming / Drowning** (khoảng 1.900 khung người dưới nước).
- File chính có 4 khoảng viết sai: `["0174.0334"]`, `["1140.1598"]`, `["0728"]`, `"1320}"`.
- Mức nhìn thấy trung bình theo hoạt động hợp lý: Walking 82, Laying 84, Hiding (Laying) 46, Swimming 45, Hiding 36, Drowning 32. Điều này cho thấy nhãn vis của NOMAD nhất quán.

**metadata.json**
- 100 actor. Mọi video 5,4K 30 fps, ống kính 8 mm. Ghi chú về người ngoài, Blackout và quay nhầm actor đã có trong log stage.
- Địa điểm trong **test**: Paintball 10, School 3, School (Nature) 2, Lake 2, Forest **1 (actor 6)**, Field 1, Golf Course 1.

## Việc cần làm (cho notebook 02–06; dữ liệu giữ nguyên)
1. **Độ phân giải đầu vào cho NOMAD và bộ gộp.** Bảng dưới là tỉ lệ box có cạnh ngắn dưới 8 px (và trung vị cạnh ngắn) theo cạnh dài của ảnh đưa vào model:

   | cạnh dài | 10 m | 30 m | 50 m | 70 m | 90 m |
   |---|---|---|---|---|---|
   | 1920 (ảnh đã stage) | 4 % (41 px) | 18 % (15) | 34 % (10) | 60 % (7) | 79 % (6) |
   | 1280 (hướng dẫn môn) | 9 % (27) | 33 % (10) | 70 % (6,5) | 93 % (4,7) | 98 % (4) |
   | 640 | 22 % (14) | 89 % (5) | 100 % (3) | 100 % | 100 % |

   - Nhóm đang xử lý cả hai bộ ở 1920×1080 (Kiet, 18/10), tức dòng 1920 ở trên. Ảnh FP gốc 2288×1080 thành 1920×906.
   - Lợi ích của 1920 chỉ giữ được khi model cũng nhận ảnh 1920: YOLO `imgsz=1920`; Faster R-CNN `min_size=1080`, `max_size=1920` (mặc định 800/1333 thu ảnh về 1333, tức dòng 1333 ở trên); RF-DETR `resolution` gần 1920 nhất mà thư viện cho phép. Ghi giá trị thực dùng vào báo cáo.
   - Ngay cả ở 1920, 70 và 90 m vẫn có 60 % và 79 % box dưới 8 px. Đây là giới hạn của ảnh thu nhỏ; phần SAHI trên ảnh gốc dùng để đo phần mất này.
2. **AP theo địa điểm** (`by_location`): "Forest" trong test chỉ có 1 actor, nên không dùng con số này để kết luận về rừng. Nếu cần so với ForestPersons, dùng AP chung kèm khoảng tin cậy theo actor (`bootstrap_ci`).
3. **Đã làm: AP theo hoạt động và theo cỡ người cho NOMAD** trong `../code_v2/fa26_common.py` (md5 `3c6a6bed`, xem `../code_v2/README.md`). Ý ban đầu:, tương tự AP theo tư thế của FP: Walking, Laying, Hiding, Hiding (Laying), Swimming/Drowning. activityLabels đã được chép vào `raw_meta/` của dataset fa26-nomad, nên làm được mà không cần stage lại. Việc này cần thêm một trường ảnh trong code, chỉ làm nếu nhóm muốn đưa vào báo cáo.
