# Hình minh họa WBF cho B-V1, B-V2, B-V3 (29/11, notebook 57 bản 2)

Tất cả trên ảnh test thật, số trong chú thích là điểm thật của khung vẽ trên hình (đã kiểm). `danh_sach.md` có chú thích từng hình, `hinh_wbf.pdf` gom tất cả.

| Hình | Nội dung | Gợi ý dùng trong báo cáo |
|---|---|---|
| wbf_00_co_che.png | Sơ đồ 4 bước của WBF (số minh hoạ) | Phần phương pháp, chỗ giới thiệu WBF |
| wbf_tta_BV1_*.png (5) | B-V1: ảnh thường + ảnh lật ghép bằng WBF, 10 tới 90 m; điểm ghép trùng điểm đã lưu | B-V1, suy luận có lật ngang |
| wbf_01–06 | B-V3 giữ người mà 3 trên 4 model bỏ sót | B-V3, lợi ích ghép 4 model |
| wbf_07–12, 23–27 | B-V3 / B-V2 xoá báo nhầm của một model | B-V2, B-V3 |
| wbf_13–17, 28–31 | Khung ghép khít hơn từng model (IoU cao hơn) | Giải thích AP75 tăng |
| wbf_18–22, 32–35 | Cái giá: model bỏ sót kéo điểm ghép xuống, mất người | Hạn chế của WBF |
| wbf_36–41 | Cùng ảnh: B-V3 thấy, B-V1 và B-V2 không | So sánh ba phiên bản |
| wbf_42–43 | Cùng ảnh: B-V1 thấy, B-V3 không | So sánh ba phiên bản (trung thực) |

Lưu ý khi viết: ở ngưỡng hiển thị 0,25 (không phải AP), ca "cứu" người mà phần lớn model bỏ sót rất hiếm (7 ca trong 4000 ảnh NOMAD và 1500 ảnh FP đã quét, B-V3), còn ca có model thấy người mà WBF làm mất là khoảng 200. Lợi ích chính của WBF là xoá báo nhầm và khung khít hơn. Bản 1 (/mnt/project-files/hinh_wbf.zip) bị bỏ vì chú thích không khớp hình.

## Hình nên tránh (kiểm 29/11 sau khi thread báo cáo hỏi)
Chú thích các hình này đúng theo luật IoU 0,5 nhưng hình gây hiểu lầm, vì có khung ≥ 0,25 khác nằm cạnh người hoặc trong cùng vùng phóng to:
- wbf_42, wbf_43 (B-V1 thấy, B-V3 sót): B-V3 vẫn có khung trên người nhưng lệch. Ở wbf_42 khung 0,50 có IoU 0,47; ở wbf_43 khung 0,27 có IoU 0,38, còn khung 0,24 có IoU 0,60. Đây là ca sát biên, không phải sót hẳn.
- wbf_03, wbf_18: có thêm một khung của một model lệch khỏi người (IoU 0,45 và 0,38).
- wbf_11, wbf_23: trong vùng phóng to còn báo nhầm khác (wbf_23 còn một báo nhầm 0,42 không bị xoá).
- wbf_28, wbf_34: có khung ≥ 0,25 khác chồng một phần lên người.
Bảy hình thread báo cáo đã dùng (tta_30m, 25, 12, 14, 06, 19, 39) không có vấn đề này.
