Kiểm chứng cho tài liệu "Hướng đi tiếp theo cho đề tài" (29/10/2026).

match.py   AP kiểu COCO với tiêu chí khớp tuỳ chọn: IoU 0,5 / 0,25 / 0,1 và "trúng tâm"
           (tâm người nằm trong box dự đoán hoặc ngược lại, box dự đoán không to quá max(4 × diện tích người, 32×32 px ở 1920)).
verify.py  (1) AP50 / AP25 / AP10 / AP trúng tâm theo mức thấy (20/40/70/100 và mức gốc 10/20/30) và theo độ cao, val (S3, joint v4, WBF) và test (S3, joint v4 ở 3840);
           (2) AP50 khi xoá hết báo nhầm nền, theo mức thấy; (3) độ lệch chuẩn bootstrap của hiệu hai model (NOMAD val theo actor, FP val 1 000 ảnh theo video), MDE80 = 2,8 × sd.
           Kết quả in: verify.log; số đầy đủ: verify_out.json.
human.py   So người xem (thí nghiệm psych_er của NOMAD, results.json) với model trên đúng các ảnh val/test đó:
           người click một lần, model "click" vào tâm box điểm cao nhất, trúng khi cách box người không quá bán kính của lượt đó. Kết quả: human.log, human_out.json.

Đầu vào nằm trong thư mục nháp của phiên phân tích (biến SP): nhãn sạch ev/lab/nomad_lab.pkl, k/lab/fp_lab.pkl; file val_eval và dự đoán test trong r4/ (gói "results 4.zip");
dự đoán test joint v4 ở 3840: /mnt/project-files/nomad_yolo26m-p2_joint-v4-m_preds.json; WBF val: an5/val_wbf.pkl (notes/phan_tich_2026-10-29/ens.py); psych_er: r8/thu_thap/E_drive_files/psych_er/results.json (gói "results 5.zip").
Kiểm tra: AP50 val S3 10–30 m qua match.py = 60,16, khớp evlib.py.
