# Xác nhận số liệu B-V1, B-V2, B-V3 (29/11)

Chạy lại (CPU, không cần GPU): `python cham_3_phien_ban.py <thư mục chứa các ket_qua_*> cham_3_phien_ban.json`, đặt cạnh `fa26_common.py`, `fa26_t5.py`, `_fast.py`.

## Quy tắc chung cho cả 3 phiên bản
- NOMAD: suy luận 1920 px có lật ngang. ForestPersons: 1920 px không lật (như mọi bảng).
- Hệ nhiều model: ghép WBF (`C.fuse_runs`), rồi bỏ khung ghép có điểm < 0,005. Đây đúng là cách đã làm file B-V2 chính thức ngày 14/11.
- Bootstrap: 2000 lượt theo actor, seed 0, AP50 NOMAD.

## Kết quả kiểm tra
- B-V1 và B-V2 trên test: mọi số trong báo cáo khớp đúng (NOMAD 25,2 / 38,9 / 26,6 / 35,0 và 27,1 / 41,3 / 29,1 / 38,5; FP; theo độ cao; theo mức che; báo nhầm 12/7/3/0 và 15/8/7/2).
- Chỗ không thống nhất: B-V2 val (cặp sinh đôi) và toàn bộ B-V3 trước đây được tính KHÔNG bỏ khung < 0,005. Bỏ khung thấp làm AP50 giảm tối đa 0,2 và AR giảm khoảng 1–3.

| Số | Trong báo cáo | Theo quy tắc chung |
|---|---|---|
| B-V2 val NOMAD AP/AP50/AP75/AR | 29,5 / 47,6 / 30,4 / 40,9 | 29,4 / 47,5 / 30,3 / 39,7 |
| B-V2 val NOMAD AP50 10–50 m | 58,2 | 58,1 |
| B-V2 val FP | 69,3 / 97,2 / 82,6 / 75,4 | 69,2 / 97,2 / 82,2 / 75,3 |
| B-V3 test NOMAD AP50 10–50 m | 59,93 | 59,72 |
| B-V3 test NOMAD AP/AP50/AP75/AR | (mới) 28,5 / 45,8 / 29,6 / 42,9 | 28,4 / 45,5 / 29,6 / 40,2 |
| B-V3 test FP AP/AP50/AP75/AR | (mới) 70,6 / 96,4 / 83,6 / 76,8 | 70,5 / 96,4 / 83,4 / 76,3 |
| B-V3 val NOMAD AP50 10–50 m | 61,84 | 61,71 |
| B-V3 − B-V2 test 10–50 m | +4,21 [1,04; 7,39] | +4,15 [1,01; 7,33], P 0,003 |

## Phần trước ghi "not computed", nay đã tính được
- Bootstrap val B-V3 − B-V2 (file val của cặp sinh đôi Ld4 + Ld4s1 có trong uploads): 10–50 m +3,63 [1,09; 5,91], P 0,0005; mọi độ cao +2,10 [−0,83; 4,89]; 70–90 m −0,63 [−5,73; 4,38].
- Kèm theo: B-V3 − B-V1 và B-V2 − B-V1 trên test và val (trong json).

## Notebook 56 (GPU, 29/11 chiều): đã kiểm và đã tính xong
- md5 của 10 trọng số tải từ wandb khớp md5 ghi trong file dự đoán (ket_qua_56/kiem_trong_so.json).
- Suy luận lại mẫu: NOMAD val và test (15 file) khớp 100% từng khung (V3synbft val 99,6%), AP50 như cũ. FP test (5 file) khớp 94–97% khung,
  AP50 lệch tối đa 0,06; chưa đạt ngưỡng 97% đặt trước. Có thể do khác batch khi suy luận fp16 (chưa xác minh); không đổi số nào trong bảng.
- FP val của 3 trọng số SWA đã tính (ket_qua_56/eval_fp_val_swa_*.json.gz). bang_B_cut.json nay đủ số; 620 số cũ giữ nguyên, thêm 36 số.
  Bản trước khi thêm: bang_B_cut_truoc_56.json.

| FP val (bỏ khung < 0,005) | AP | AP50 | AP75 | AR |
|---|---|---|---|---|
| B-V2 | 69,2 | 97,2 | 82,2 | 75,3 |
| B-V3 | 69,9 | 98,0 | 83,1 | 75,8 |
| B-V3 base (4 model cũ) | 69,9 | 98,0 | 83,2 | 75,9 |
| R1 (một model) | 68,8 | 97,1 | 80,9 | 74,9 |
