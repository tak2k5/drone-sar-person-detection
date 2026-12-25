Phân tích 29/10/2026: rà toàn bộ kết quả NOMAD/FP sau run S3 (joint-yolo26m-p2-train-v5s3z).

Đầu vào:
- Nhãn test/val NOMAD sạch: lab/nomad_lab.pkl, dựng bằng notes/phan_tich_2026-10-26/repro_nomad.py (nhãn test md5 7464ac2e).
- Dự đoán test: nomad_yolo26m-p2_result-v4-m_preds.json, nomad_yolo26m-p2_joint-v4-m_preds.json (thư mục gốc dự án, suy luận 3840),
  và results/nomad_yolo26m-p2_joint-v5s3z/..._preds.json trong "results 4.zip" (S3, 1920 + lật).
- Val (10 actor, 1920 + lật, cùng code): val_eval_joint-yolo26m-p2-train-v5s3z_nomad.json.gz, val_eval_ref_joint_v4_nomad.json.gz
  trong "results 4.zip".
Đường dẫn trong script trỏ vào thư mục nháp của phiên phân tích (biến SP trong evlib.py): sửa SP và các đường dẫn r4/ ev/ trước khi chạy lại.

Thứ tự: t_check.py (kiểm AP50 khớp metrics.json: 30,64 / 36,76 / 29,92) -> breakdown.py -> errs.py, oracle.py, ens.py,
boot2.py, visq.py, fppi.py, localt.py, scores.py. Kết quả in ra nằm ở các file .txt cùng tên.
AP tính kiểu COCO (maxDets 100, iscrowd là vùng bỏ qua), bootstrap theo actor (B = 2000 hoặc 1000, seed 0).

Bổ sung cùng ngày (sau khi viết tài liệu "Rà soát toàn bộ kết quả và các hướng đi"):
- boot3.py: test 10–30 m, bootstrap joint v4 trừ NOMAD v4 và S3 trừ NOMAD v4 (cả hai v4 ở 3840).
- loo.py, loo2.py: val, bỏ từng actor (61, 78) xem hiệu S3 trừ joint v4 đổi thế nào.
- a61.py, a61b.py, a61c.py: actor val 61 ở 10 m: S3 báo nhầm một vật đứng yên sát mép trái (58/85 ảnh, điểm 0,26–0,29).
- errs_counts.py: số người theo loại lỗi và mức thấy (test S3, 10–30 m, ngưỡng 0,25), dùng cho biểu đồ mục 5.
- ens2.py, ens3.py: val, WBF và định tuyến theo từng độ cao; WBF khi bỏ từng actor.
- ens_fp.py: WBF trên FP val (AP50 97,65; AP50:95 69,00), kiểm luật FP của notebook 07.
- power.py: val 10–30 m, CI95 của hiệu S3 trừ joint v4 ở riêng nhóm thấy 20 / 40 / 20+40 %.
