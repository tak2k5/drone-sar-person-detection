# 11 ảnh ForestPersons không có box nào, nghi thiếu nhãn (28/10)

Nguồn: đối chiếu `fa26_fp_audit.json` (393 mục) với nhãn sạch tính lại từ nhãn gốc của tác giả bằng `fa26_common.py` 4c9ccaa1
và `fa26_label_fixes.json` 09cfd778. 382 mục đã được xử lý hoặc không áp dụng (xem `doi_chieu_fp_audit_393_muc.csv`). 11 mục còn lại
là ảnh không có box nào, đang được giữ làm ảnh nền. Ở cả 11 ảnh, 3 khung liền trước và 3 khung liền sau trong cùng video đều có người,
nên rất có thể người vẫn có trong ảnh nhưng thiếu nhãn.

| Split | File | Số box của các khung lân cận (−3 … +3) |
|---|---|---|
| train | 095_FPV_Person_summer_forest/095_FPV_Person_summer_forest-0062.jpg | 1 1 1 · 0 · 1 1 1 |
| train | 111_FPV_Person_summer_forest/111_FPV_Person_summer_forest-0019.jpg | 1 1 1 · 0 · 1 1 1 |
| train | 133_FPV_Person_summer_forest/133_FPV_Person_summer_forest-0008.jpg | 1 1 1 · 0 · 1 1 1 |
| train | 199_FPV_Person_summer_forest/199_FPV_Person_summer_forest-0014.jpg | 1 1 1 · 0 · 1 1 1 |
| train | 329_FPV_Person_summer_forest/329_FPV_Person_summer_forest-0047.jpg | 1 1 1 · 0 · 1 1 1 |
| train | 329_FPV_Person_summer_forest/329_FPV_Person_summer_forest-0072.jpg | 1 1 1 · 0 · 1 1 1 |
| test | 043_FPV_Person_summer_forest/043_FPV_Person_summer_forest-0014.jpg | 3 3 3 · 0 · 3 3 1 |
| test | 160_FPV_Person_summer_forest/160_FPV_Person_summer_forest-0041.jpg | 1 1 1 · 0 · 1 1 1 |
| test | 160_FPV_Person_summer_forest/160_FPV_Person_summer_forest-0058.jpg | 1 1 1 · 0 · 1 1 1 |
| test | 160_FPV_Person_summer_forest/160_FPV_Person_summer_forest-0077.jpg | 1 1 1 · 0 · 1 1 1 |
| test | 160_FPV_Person_summer_forest/160_FPV_Person_summer_forest-0092.jpg | 1 1 1 · 0 · 1 1 1 |

Không có ảnh nào thuộc val.

Cách sửa: `exclude_image` (bỏ hẳn ảnh). Bỏ ảnh an toàn dù ảnh có người hay không, nên không bắt buộc phải mở ảnh xem trước.

Hai bản `fa26_label_fixes.json` (đều là 512 mục cũ cộng thêm mục mới, đã chạy thử trên nhãn gốc, mọi mục khớp ảnh):

- `A_chi_test/` (517 mục, md5 badcbec9): bỏ 5 ảnh test. Nhãn train/val của FP, NOMAD và bộ gộp không đổi (md5 bộ gộp vẫn
  46e990b8 / d81eef90, khớp `fa26-joint`), nên run S không bị ảnh hưởng và không cần chạy lại 01c. Test FP còn 10.538 ảnh.
- `B_ca_11/` (523 mục, md5 bc53a1b6): bỏ cả 11 ảnh. Nhãn train FP đổi (67.491 ảnh), md5 bộ gộp đổi (7837e496), nên phải chạy lại
  01c với split v4 để tạo version mới của `fa26-joint` trước khi train.
