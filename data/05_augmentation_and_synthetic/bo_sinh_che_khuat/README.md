# Bộ sinh che khuất theo thủ tục cho T5 (bản occ-3, 30/10)

Giai đoạn 0 của tài liệu "Hướng đi tiếp theo cho đề tài": code bộ sinh, chọn trước tập 10 % (A, B) và tập 5 % (A5). **Chưa train
gì.** Thầy để nhóm tự quyết, nên nhóm đã chốt: che khuất ghép lên ảnh thật được tính là dữ liệu tổng hợp theo thủ tục, và T5 chạy
đủ ba tập A, A5, B (mục "Các câu nhóm đã tự chốt" trong tài liệu). Notebook 10 dùng bộ sinh này để sinh dữ liệu, notebook 11 train.

## occ-3 (chiều 30/10): xem Output notebook 10 A và B

Ở FP người đứng sát nhau, vật che P dán cho một người đôi khi che lây sang người bên cạnh. occ-2 chỉ ghép E theo những người P
*chủ động* che, nên người bị che lây ở P vẫn nguyên ở E: trên Output notebook 10, 13 % ảnh FP lệch tập người bị che giữa P và E,
P che nhiều hơn E khoảng 7 %. occ-3: P ghi thêm người bị che lây (`family: "lay"`, đúng phần box bị che) và E xoá đúng phần đó;
E dùng đúng phần che của P, không chặn dưới. Thử trên ảnh FP thật có thêm hai người giả sát hai bên (12 bản mỗi ảnh): số lần lệch
giảm từ 38 xuống 8 đến 15 (tuỳ seed). Chỗ lệch còn lại là vùng xoá của E chạm nhẹ người bên cạnh (2 đến 8 % box), mức thấy gần
như không đổi: chấp nhận. `fa26_t5.py` bản t5-3; notebook 11 không nhận Output notebook 10 làm bằng t5-2.

## occ-2 (30/10): xem trên 55 ảnh 1920 thật của notebook 09

Chạy `run_test.py` trên 45 ảnh NOMAD và 10 ảnh FP thật (phần M của notebook 09). occ-1 có hai lỗi, occ-2 sửa cả hai:

1. **Lấy nhầm vân không phải cây.** Mái tôn xanh ngọc (Farm) và mặt nước có ExG cao nên bị coi là lá: tán lá dán lên trông như
   mảng mái tôn giữa bãi cỏ. Mép vùng lấy vân còn dính mảnh tường trắng (cho phép tới 20 % ô không phải cây). occ-2 thêm điều kiện
   lá phải xanh lục hơn xanh lam rõ rệt ((G − B) / tổng ≥ 0,01, đủ điểm ở 0,05) và hạ ô không phải cây dưới mặt nạ xuống 10 %.
   Trên 55 ảnh, các mảng mái tôn và mảnh tường biến mất; số người che được giữ nguyên.
2. **E che nhiều người hơn P.** P cần vùng cây để lấy vân nên không che được người ở cảnh không có cây (bãi biển, mặt nước), còn E
   thì che được: trên ảnh thật E che 44 người, P 39. Notebook 10 đã bỏ ảnh nào chỉ một trong hai sinh được, nhưng trong cùng ảnh
   vẫn có thể lệch người. occ-2: `synth(..., mode="E", like=info_P)` chỉ che đúng những người P đã che, với đúng phần box P đã
   che, và chỉ dán vật che nền ở những lượt P dán được. Kết quả: P và E cùng 39 người, cùng phân bố mức thấy (40 %: 26, 20 %: 10,
   70 %: 3). `fa26_t5.py` bản t5-2 gọi theo cách này.

Còn lại, đã chấp nhận: cành vẽ đôi khi chĩa xa ra nền đất trống; vân thân cây FP vẫn hơi giả khi nhìn gần. Lưới mới:
`anh_mau_that/luoi_*.jpg` (cột: gốc, P, E).

## Trong thư mục

| File | Là gì |
|---|---|
| `fa26_occ.py` | Bộ sinh (chỉ cần numpy và OpenCV). Hàm chính `synth(img, anns, source, mode, seed)` |
| `chon_tap_t5.py`, `t5_tap_con.json` | Tập 10 % chọn trước bằng seed 0: tập A cho T5, tập B cho lần lặp, và nơi đo |
| `chon_tap_5pt.py`, `t5_tap_5pt.json` | Tập 5 % (A5) chọn trước tối 29/10, nằm trong tập A |
| `anh_mau_that/luoi_*.jpg` | Như `anh_mau/` nhưng trên 55 ảnh 1920 thật, bản occ-2 |
| `anh_mau/luoi_01..06.jpg` | Mỗi hàng một người: ảnh gốc, bản P (che theo thủ tục), bản E (xoá ngẫu nhiên). Box vàng là box cũ, box xanh là box mới |
| `anh_mau/full_*.jpg` | Ảnh đầy đủ bản P, thấy cả vật che dán lên nền |
| `make_testbed.py`, `run_test.py`, `stress.py`, `stress_final.txt`, `estimate_time.py` | Dựng ảnh thử, vẽ lưới, kiểm nhiều seed, kết quả kiểm, ước lượng thời gian sinh cho tập A |

Cách dùng:

```python
import fa26_occ as O
r = O.synth(img_rgb, anns, source="nomad", mode="P", seed=(0, image_id, 0))   # mode "E" cùng seed: cùng người, cùng mức che
if r is not None:
    img2, anns2, info = r   # anns2: bbox mới, vis, vis_raw, occ (phần box bị che); info: họ vật che, nguồn vân
```

## Tập 10 % cho T5 (chốt trước, seed 0)

| | NOMAD (7 trong 70 actor train, mỗi địa điểm lớn một actor) | FP (26 trong 262 video train) |
|---|---|---|
| Tập A (cho T5) | actor 26 Paintball, 73 School, 7 Forest, 87 Golf Course, 56 Lake, 4 Farm, 99 Quarry: 2.975 ảnh (9,9 %) | 6.280 ảnh (9,3 %) |
| Tập A5 (5 %, nằm trong A) | actor 4 Farm, 73 School, 87 Golf Course, 99 Quarry: 1.700 ảnh (5,7 %) | 13 trong 26 video của A: 3.389 ảnh (5,0 %) |
| Tập B (lần lặp, luôn chạy) | actor 51, 60, 31, 88, 64, 2, 96: 2.974 ảnh | 7.415 ảnh (11,0 %) |

- Video FP dài từ 11 đến 1.645 khung, nên luật FP là: rút 26 video, nhận lần rút đầu tiên có tổng số ảnh trong 9–11 % ảnh FP train.
- Người trong tập A theo mức thấy, NOMAD: 20 % 1.223, 40 % 811, 70 % 694, 100 % 250.
- Bộ sinh chỉ che người đủ lớn và đang thấy ≥ 40 % (xem mục dưới). Trong tập A, NOMAD chỉ có **793 / 2.975 ảnh** có người che
  được: 10 m 394 người, 30 m 310, 50 m 84, 70 m 5, 90 m 0 (người ở 50 m trở lên phần lớn nhỏ hơn 12 px ở cỡ 1920). FP có 5.851 /
  6.280 ảnh, 12.953 người. Vậy phần NOMAD của R+P gần như chỉ nằm ở 10–30 m, đúng phạm vi Review 2, còn phần lớn lượng che đến từ FP.
- Nơi đo của T5: 63 actor train không thuộc A, 236 video FP train không thuộc A, val v4, FP val đủ. So A với B thì dùng 56 actor
  không thuộc cả hai. md5 của lựa chọn: `4d813bcae83934d671fad5781adf7d6f`.
- Tập A5: 4 trong 7 actor của A rút bằng `random.Random(2)`, 13 trong 26 video rút bằng `random.Random(3)` (nhận lần rút đầu
  tiên có 4,5–5,5 % ảnh FP train). A5 dùng lại bản tổng hợp của A và đo trên cùng 63 actor. md5: `ce25708de0b8600e2ff734c0a880bd35`.

## Bộ sinh làm gì

- **Người được che**: cạnh ngắn ≥ 12 px và diện tích ≥ 300 px² ở cỡ 1920, đang thấy ≥ 40 %. Mức che mục tiêu rút đều trong
  20–80 % diện tích box, chặn để mức thấy sau khi che vẫn ≥ 20 %.
- **Họ vật che**: NOMAD có tán lá 65 %, tán lá kèm cành 35 %. FP có tán lá 40 %, tán lá kèm cành 25 %, thân cây 35 % (FP chụp
  ngang dưới tán rừng, thân cây là vật che hay gặp nhất).
- **Tán lá**: hình là nhiễu fBm ngưỡng hoá, có kẽ lá và mép răng cưa, đi vào box từ một hướng ngẫu nhiên (FP lệch về phía dưới,
  như bụi cây trước chân), cỡ khoảng 0,6–1,1 lần người. Vân là một vùng cây khác **trong cùng ảnh**, cắt đúng hình mặt nạ. Vùng
  đó phải gần như toàn lá, ưu tiên cùng độ cao trong ảnh (cùng khoảng cách), độ sáng và độ nét gần vùng quanh người. Độ sáng được
  kéo một nửa về phía vùng quanh người. FP không có vùng lá đủ tốt thì lấy vùng nhiều chi tiết (đá, cành khô). NOMAD không lấy kiểu
  này vì vùng nhiều chi tiết ở đó thường là mái, xe, sỏi, dán vào trông như cắt ghép.
- **Cành**: 1–3 nét thon dần, có nhánh con, màu tối vừa (không phải lá) lấy từ cùng ảnh.
- **Thân cây** (chỉ FP): dải gần thẳng đứng chạy suốt chiều cao ảnh, hơi nghiêng, thon dần lên trên. Vân vỏ cây tổng hợp có khe
  nứt dọc và tối dần ra hai mép, màu lấy từ ảnh.
- **Vật che trên nền**: thêm 1–2 vật che cùng kiểu ở chỗ không có người, để model không học lối tắt "có vật che là có người".
- **Nhãn**: c là phần box bị che, đo trên chính mặt nạ. Mức thấy mới bằng mức thấy gốc × (1 − c), làm tròn về bậc 10 rồi xếp vào
  nhóm 20/40/70/100 như NOMAD. Box mới là khung bao phần box còn thấy, bỏ các đốm lọt kẽ lá nhỏ hơn 3 % box.
- **Khác tài liệu một điểm**: tài liệu ghi "dưới 20 % thì thành vùng bỏ qua". Nhưng pipeline train bỏ mọi ảnh có vùng bỏ qua, nên
  bộ sinh chặn mức che để không bao giờ tạo vùng bỏ qua. Ảnh vốn có vùng bỏ qua thì không sinh.
- **R+E (đối chứng)**: cùng seed nên cùng người, cùng mức che mục tiêu và cùng chỗ đặt vật che nền. Chỉ khác ở vật che: hình chữ
  nhật nằm trong box, tô nhiễu đều (Random Erasing). Nhãn cập nhật theo cùng luật.

## Kết quả kiểm (24 ảnh thử, 5 seed, cả P và E)

- Không lỗi. Box mới luôn nằm trong box cũ, mức thấy mới luôn ≥ 20 %.
- P che 62 người, phần box bị che có trung vị 0,42. Mức thấy mới: 30 người ở 20 %, 29 người ở 40 %, 3 người ở 70 %.
  E che 62 người, trung vị 0,43, phân bố gần như trùng (31 / 28 / 3). P và E che đúng cùng người ở 51 trên 54 cặp ảnh.
- **Một khác biệt cố ý giữa hai nhóm**: box co lại ở 31/62 người của P nhưng chỉ 3/62 người của E. Vật che thật đi vào từ ngoài
  box nên hay che hẳn một phía, còn hình chữ nhật Cutout nằm trong box. Khi báo T5 phải ghi rõ điểm này.
- Tốc độ (một luồng, Xeon 2,1 GHz như CPU của Kaggle), tính trên ảnh có người được che: P khoảng 0,6 giây với NOMAD và 1,4 giây
  với FP (chậm nhất 2,7 giây), E khoảng 0,4 giây. Số 0,42 / 0,17 giây trong `stress_final.txt` là trung bình gồm cả các ảnh không
  có người nào che được (trả về ngay), nên thấp hơn thực tế. Sinh P và E cho tập A ước khoảng 3,5 giờ một lõi, tức khoảng 1–2 giờ
  trên notebook CPU 4 lõi của Kaggle, không tốn quota GPU.

## Giới hạn đã biết

- Ảnh thử được dựng lại từ các lưới kiểm nhãn cũ của tập train (khung 1600 px phóng lên 1920 rồi xoá nét vẽ), nên mờ hơn ảnh stage
  thật. Phải xem lại trên ảnh 1920 thật (40 ảnh mẫu từ phần M của notebook 09) trước khi sinh dữ liệu cho T5.
- FP: tán lá đôi khi trông như một mảng dán, vì rừng FP có nhiều lớp độ sâu. Thân cây dùng vân tổng hợp nên nhìn gần vẫn hơi giả.
- Chưa dùng ảnh TN làm nguồn vân (hàm đã hỗ trợ qua `tex_pool`). Với tập A chỉ được dùng ảnh TN của 7 actor A.

## Bước tiếp

1. Khi có `cham_1920.zip`: chạy `run_test.py` trên ảnh mẫu 1920 thật, xem lại và chỉnh nếu cần (ghi thành bản occ-2, rồi chạy
   lại notebook 10 trước khi train R+E và R+P).
2. Notebook `10_sinh_du_lieu_t5` (CPU) sinh 2 bản P và 2 bản E cho mỗi ảnh có người che được của tập A hoặc B (`FA26_GEN`), và
   bản P cho tập train đủ (`FA26_GEN=full`, chỉ dùng khi H1 đạt). Đã chốt: sinh 2 bản cho mọi ảnh, cả NOMAD và FP; mỗi lượt thay
   ảnh thật bằng một bản chọn ngẫu nhiên với xác suất 0,5, nên số lượt và tỉ lệ NOMAD/FP giữ nguyên.
3. Notebook `11_train_t5_f0tn` train và chấm từng run (t5A-R, t5A-E, t5A-P, t5A5-*, t5B-*, f0tn, f0tnp). `phan_tich_t5.py` ở
   thư mục cha tính bảng và áp luật quyết định.
