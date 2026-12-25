# Gán tay actor cho Actor 46 (test NOMAD, 50/70/90 m)

Trạng thái: **đã xác nhận bằng mắt (17/10, ảnh a46_check_50/70/90m): xanh = actor, đỏ = người ngoài.** File sẵn sàng là `fa26_label_fixes.json` (cùng nội dung với bản DRAFT). Chưa áp dụng vào dataset; bước 2 trở đi do Kiet làm.

## Căn cứ chọn actor (chưa nhìn ảnh, suy ra từ nhãn gốc)
Mỗi khung hình 50/70/90 m có đúng 2 box ở hai cụm cách nhau 1.300 đến 2.700 px, theo dõi được không lẫn. Cụm "actor":
- di chuyển (khoảng 250 đến 360 px theo x) còn cụm kia gần như đứng yên (37 đến 54 px);
- mức nhìn thấy bám kịch bản của actor (`activityLabels.json`): Walking cao hơn Hiding/Laying khoảng 46, 51, 55 điểm ở 50/70/90 m; cụm kia gần như phẳng (0,3 / 17 / 0,4).
Cụm còn lại được coi là người ngoài (metadata ghi "1 non-actor at 50m, 70m, 90m").

## Kết quả mô phỏng bằng đúng `clean_labels` của fa26_common.py (md5 439a1d4b)
Chạy `simulate_with_fa26_common.py` (tái hiện đúng 248 ambiguous_ignore và 10 tiny_ignore của log thật trước khi sửa):

| | box dương 50 / 70 / 90 m | ảnh không có positive 50 / 70 / 90 m |
|---|---|---|
| Trước | 1 / 1 / 5 | 84 / 84 / 80 |
| Sau | 84 / 84 / 80 | 1 / 1 / 5 |

7 khung còn lại có box actor chỉ 1 đến 4 px nên luật tiny_ignore vẫn bỏ qua, nhưng trước đây box người ngoài còn lại bị tính là positive; bản sửa đặt nó thành bỏ qua. Kiểm tra `validate_labels` đạt, 0 mục không khớp.

## Các bước
1. Mở notebook Kaggle CPU, Input = fa26-nomad, dán `a46_contact_sheet.py`, chạy; xem 3 ảnh `a46_check_{50,70,90}m.jpg` (xanh = actor, đỏ = người ngoài; mỗi hàng có ảnh toàn cảnh và hai ảnh phóng to). Đúng thì sang bước 2; sai (hoặc không rõ) thì báo lại, đừng áp dụng.
2. Thay `fa26_label_fixes.json` trong dataset `fa26ai71-code` bằng `fa26_label_fixes_actor046_DRAFT.json` (503 mục: 248 keep + 255 ignore) và tạo version mới của dataset đó.
3. Chạy lại 01b rồi 01c (không cần 01a, không stage lại). 01b sẽ in "Sửa tay nomad: 503 mục", md5 file sửa tay mới, md5 nhãn test NOMAD mới (thay `4bb75df6`).
4. Cập nhật báo cáo: md5 mới, và nói rõ đây là sửa tay theo quy ước (người ngoài thành vùng bỏ qua).
Lưu ý: mọi kết quả 02 đến 05 đã chạy với test md5 cũ phải chạy lại hoặc ghi rõ.

Các file: `gen_actor046_fixes.py` (sinh danh sách), `actor046_actor_vs_other.json` (box actor/người ngoài từng khung), `simulate_with_fa26_common.py` (mô phỏng, đường dẫn trỏ vào /mnt/project-files).
