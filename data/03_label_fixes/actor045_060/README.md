# Actor 45 và 60 (train NOMAD): KHÔNG áp dụng
Đã theo dõi được actor ở cả 6 cặp (actor, độ cao): cụm actor có chênh lệch mức nhìn thấy Walking trừ Hiding 36 đến 60 điểm, người ngoài -4 đến 10 (`gen_fixes.py`, `map_a45_a60.json`, `fixes_a45_a60.json`: 740 mục).
Mô phỏng bằng clean_labels thật (`simulate.py`): ảnh không có positive 229 -> 1, nhưng ảnh có vùng bỏ qua tăng 234 -> 370.
`trainable()` bỏ mọi ảnh train có vùng bỏ qua, nên số ảnh học KHÔNG tăng mà còn giảm 136. Đặt người ngoài thành nền (drop) thì dạy model sai. Kết luận: giữ nguyên, không đổi file sửa tay vì việc này.
Chưa xem ảnh xác nhận (không cần vì không áp dụng).
