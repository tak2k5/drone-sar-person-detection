# Gói kiểm chứng B-V1, B-V2, B-V3 và hình WBF (29/11)

## Chuẩn bị (một lần)
1. Tải `fa26-56-du-doan.zip` (47 MB) lên Kaggle làm dataset tên **fa26-56-du-doan**. Trong đó có file dự đoán đã lưu của 10 model, script chấm (`cham_bang_B.py`, `them_val_B.py`, `_fast.py`), 43 mẫu WBF (`wbf_mau.json`) và script vẽ (`ve_wbf.py`).
2. Cả hai notebook dùng cùng 6 input: `fa26ai71-code` (bản có `fa26_t5d.py` t5-10), `fa26-joint`, `fa26-forestpersons`, `fa26-nomad`, `fa26-labels-v4`, `fa26-56-du-doan`. GPU T4 x2, Internet On, secret `WANDB_API_KEY`.

## Notebook 56: kiểm chứng số liệu (khoảng 1,5 đến 2 giờ)
- Kiểm md5 của 10 trọng số tải từ wandb so với md5 ghi trong file dự đoán.
- Suy luận lại 360 ảnh mẫu và so từng khung với file đã lưu (đạt khi ít nhất 97% khung khớp hai chiều và AP50 lệch không quá 0,5).
- Tính FP val bằng trọng số SWA của V3ad20, T13nb, V3synbft (phần trước ghi "not computed").
- Chấm lại toàn bộ số theo quy tắc nhóm đã chọn (ghép WBF rồi bỏ khung ghép < 0,005).
- Kết quả: `ket_qua_56.zip`, gửi lại cho Claude.

## Notebook 57: hình minh họa WBF (khoảng 30 phút, chạy song song với 56 được)
- Bản 2 (29/11 chiều): mẫu chọn lại và script vẽ nhúng sẵn trong notebook, không cần tải lại dataset. Chỉ chọn người đứng riêng, và số trong chú thích phải đúng là điểm của khung vẽ trên hình; bỏ trường hợp điểm sát ngưỡng 0,25.
- 43 hình trên ảnh test thật: 13 của B-V2, 22 của B-V3, 8 so sánh ba phiên bản trên cùng ảnh. Trải 10, 30, 50, 70, 90 m và ForestPersons.
- Năm loại: WBF giữ người mà phần lớn model đơn bỏ sót; WBF xoá báo nhầm của một model; khung ghép khít hơn; cái giá của lấy trung bình; B-V3 thấy mà bản trước sót (và ngược lại).
- B-V1 chỉ có một model nên không có WBF giữa các model, nhưng vẫn có WBF giữa ảnh thường và ảnh lật. Phần cuối notebook chạy B-V1 trên GPU cho 5 ảnh NOMAD (10, 30, 50, 70, 90 m; người B-V1 thấy rõ) để vẽ phần này.
- Kết quả: `hinh_wbf.zip` (PNG 200 dpi, `hinh_wbf.pdf`, `danh_sach.md` có chú thích từng hình).

## Có sẵn, không cần chạy
- `hinh/wbf_00_co_che.png`: sơ đồ 4 bước của WBF (nhóm khung, lấy trung bình theo điểm, điểm = tổng / số model). Số trong hình là ví dụ minh hoạ, tính đúng theo cách code làm.

## Thư mục `code/`
`gen56.py`, `gen57.py` (sinh notebook), `chon_mau_wbf.py` (chọn 43 mẫu từ dự đoán test), `ve_wbf.py`, `ve_co_che_wbf.py`.
