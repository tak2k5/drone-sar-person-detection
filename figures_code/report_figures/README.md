# Hình cho báo cáo (29/11), chỉ nhánh B

Các hình so sánh với dữ liệu và tập test của nhánh A đã được bỏ khỏi repo này.

Chạy lại: `python ve_hinh.py` (chỉ cần numpy + matplotlib). Script đọc số trong `data/` và ghi PNG 300 dpi vào `hinh/`. Nhãn trên hình bằng tiếng Anh, khoảng tin cậy 95 %. Chấm tô đặc nghĩa là khoảng tin cậy không chứa 0.

| Hình | Nội dung | Đặt ở đâu trong báo cáo |
|---|---|---|
| hinh5_l_tru_m | l − m theo độ cao và trên test B, test A, val B | Mục 3 (cỡ model) |
| hinh7_synthetic_vis_do_cao | Heatmap độ cao × mức che: synthetic có ích ở đâu | Mục 7 (câu hỏi đề tài về synthetic) |
| hinh8_v3synbche | Người synthetic bị che nhiều: không có ích rõ | Mục 1 và 7.2 |
| hinh10_fig19_nhanh_B | Kiểu Fig. 19 cho nhánh B: AP test của B-V1, B-V2, B-V3 theo độ cao và mức che NOMAD (B-V3 tính bằng tinh_f19b.py) | Thay Fig. 20 |

