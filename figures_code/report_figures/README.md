# Hình cho báo cáo (29/11)

Chạy lại: `python ve_hinh.py` (chỉ cần numpy + matplotlib). Script đọc số trong `data/` và ghi PNG 300 dpi vào `hinh/`. Nhãn trên hình bằng tiếng Anh, khoảng tin cậy 95 %. Chấm tô đặc nghĩa là khoảng tin cậy không chứa 0.

| Hình | Nội dung | Đặt ở đâu trong báo cáo |
|---|---|---|
| hinh1_so_sanh_co_kiem_soat | Forest plot của 4 phép so sánh có kiểm soát (FP AP, NOMAD AP, NOMAD AP50 ở 10–50 m và 70–90 m) | Phần so sánh hai nhánh dữ liệu (mục 6 của doc, IV.5 / VI) |
| hinh2_tach_khoang_chenh_nomad | Tách khoảng chênh NOMAD 3,81: ảnh +1,02, nhãn +0,01, tỉ lệ FP +0,25, còn ≈2,8 do dữ liệu train | Mục 2 / 6.1 (NOMAD) |
| hinh3_ty_le_fp | Tỉ lệ FP 22/53/73 % so với AP của FP và NOMAD | Mục 6.2 / 6.3 (FP, joint) |
| hinh4_anh_mem_theo_do_cao | Ảnh mềm hơn làm giảm AP NOMAD của cả 3 model, theo độ cao | Mục 4 (Table XXV), 6.1 |
| hinh5_l_tru_m | l − m theo độ cao và trên test B, test A, val B | Mục 3 (cỡ model) |
| hinh6_do_net_psnr | Độ nét và PSNR của ảnh nhánh A so với B theo độ cao | Mục 4 (Table XXV) |
| hinh7_synthetic_vis_do_cao | Heatmap độ cao × mức che: synthetic có ích ở đâu | Mục 7 (câu hỏi đề tài về synthetic) |
| hinh8_v3synbche | Người synthetic bị che nhiều: không có ích rõ | Mục 1 và 7.2 |
| hinh9_bon_run_bo_sung | Sơ đồ: 4 run bổ sung, câu hỏi và câu trả lời | Đầu mục 6 (phương pháp kiểm chứng) |
| hinh10_fig19_nhanh_B | Kiểu Fig. 19 cho nhánh B: AP test của B-V1, B-V2, B-V3 theo độ cao và mức che NOMAD (B-V3 tính bằng tinh_f19b.py) | Thay Fig. 20 |

Chưa có: hình ảnh mẫu (cùng một người ở 10/50/90 m, cắt từ ảnh nhánh A và nhánh B). Hình này cần đọc ảnh gốc nên phải chạy trên Kaggle.
