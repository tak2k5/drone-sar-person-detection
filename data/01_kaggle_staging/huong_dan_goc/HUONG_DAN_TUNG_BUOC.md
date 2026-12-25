# Hướng dẫn từng bước cho người mới (FA26AI71 trên Kaggle)

File này dành cho người **chưa quen Kaggle**. Cứ làm lần lượt từ trên xuống, mỗi dòng có số là một việc. Chữ **đậm** là tên nút cần bấm hoặc chữ cần gõ đúng y hệt.

Gặp lỗi lạ hoặc muốn hiểu sâu hơn: xem `README.md` (cùng thư mục). File này chỉ đi theo đường chính.

---

## Bây giờ nhóm đang ở đâu?

Mục tiêu: tạo **3 dataset dữ liệu** trên Kaggle, rồi train và đo.

| Dataset | Chứa gì | Tạo bằng |
|---|---|---|
| `fa26-forestpersons` | ảnh và nhãn ForestPersons | 2 notebook **00** → notebook **01a** |
| `fa26-nomad` | ảnh và nhãn NOMAD | 3 notebook **01** → notebook **01a** |
| `fa26-joint` | nhãn gộp NOMAD + ForestPersons (không chứa ảnh, ảnh lấy từ hai dataset trên) | notebook **01c** |

Đánh dấu những việc đã xong:

- [x] Có đủ khoá (Phần A) và dataset code `fa26ai71-code` (Phần A6)
- [x] ForestPersons: 2 notebook 00 (`fp-p0`, `fp-p1`) đã chạy xong
- [x] NOMAD: đã chép cả bộ sang Google Drive của nhóm bằng Colab (notebook `01pre`, in `XONG. Link thư mục chép: …`)
- [ ] **Việc tiếp theo: làm Phần C, từ bước C0.**

---

## Phần 0. Vài từ cần biết

| Từ | Nghĩa đơn giản |
|---|---|
| **Notebook** | Một trang chứa code, chạy trên máy của Kaggle (không chạy trên máy anh/chị). File đuôi `.ipynb`. |
| **Cell** | Một ô code trong notebook. Dòng đầu mỗi ô có số, ví dụ `# 4) Cấu hình` là **cell 4**. |
| **Dataset** | Một "thư mục dữ liệu" lưu trên Kaggle. |
| **Input** | Những dataset (hoặc kết quả của notebook khác) mà một notebook được phép đọc. |
| **Output** | Kết quả một notebook tạo ra sau khi chạy xong (tab **Output** của bản đã chạy). |
| **Secret** | Chỗ cất khoá an toàn trong Kaggle. **Không bao giờ dán khoá vào code hay gửi qua chat.** |
| **Commit (Save & Run All)** | Cách chạy cả notebook trên máy Kaggle. Tắt máy tính vẫn chạy tiếp (tối đa 12 giờ). |
| **Log** | Những dòng chữ notebook in ra. **Dòng cuối log luôn nói việc tiếp theo.** |

Ba điều luôn nhớ:
1. Mọi dataset để **Private** (riêng tư).
2. Không dán key, token vào notebook, chat hay tài liệu. Không gửi link thư mục NOMAD đã chép cho người ngoài nhóm.
3. Chỉ dùng **một** tài khoản Kaggle để tạo dữ liệu.

---

## Phần A. Chuẩn bị tài khoản (đã làm, chỉ xem lại khi cần)

### A1. Kaggle: xác minh số điện thoại

1. Vào **kaggle.com**, đăng nhập bằng tài khoản sẽ giữ mọi dataset.
2. Xác minh số điện thoại (chưa xác minh thì không bật được Internet và GPU).

### A2. Kaggle: token API (khoá `KAGGLE_API_TOKEN`)

1. Ảnh đại diện → **Settings** (hoặc https://www.kaggle.com/settings/api).
2. Mục **API** → **Generate New Token** → chép token. Đây là **`KAGGLE_API_TOKEN`**.

### A3. Hugging Face: token (khoá `HF_TOKEN`, chỉ notebook 00)

1. Vào **huggingface.co**, mở trang **etri/ForestPersons** → **Agree** điều khoản.
2. https://huggingface.co/settings/tokens → **New token** → loại **Read** → **Create token** → chép. Đây là **`HF_TOKEN`**.

### A4. Google: API key cho Drive (khoá `GDRIVE_API_KEY`, chỉ notebook 01)

1. Mở https://console.cloud.google.com → tạo project `fa26-nomad` → chọn project đó.
2. Menu ☰ → **APIs & Services** → **Library** → tìm **Google Drive API** → **Enable**.
3. Menu ☰ → **APIs & Services** → **Credentials** → **+ Create credentials** → **API key**.
4. **API restrictions**: chọn **Google Drive API**. **Application restrictions**: **None**. Không tick ô *service account*. **Create** → chép key. Đây là **`GDRIVE_API_KEY`**.

### A5. wandb (khoá `WANDB_API_KEY`, `WANDB_ENTITY`)

1. Vào **wandb.ai**, tạo một **team** (ví dụ `fa26ai71`). Tên team là **`WANDB_ENTITY`**.
2. Tạo project tên đúng **`FA26AI71-baseline-result`**, quyền xem **Team** (hoặc **Restricted**), không chọn Open/Public.
3. **User Settings** → **API Keys** → **Create new API key** → chép ngay. Đây là **`WANDB_API_KEY`**.

### A6. Dataset chứa code `fa26ai71-code`

Lần đầu: **Datasets** → **+ New Dataset** → kéo **đúng 3 file** `fa26_common.py`, `fa26_label_fixes.json`, `fa26_fp_audit.json` (trong `fa26ai71_kaggle.zip`) → tên **`fa26ai71-code`** → **Private** → **Create**. Cập nhật bản mới: xem bước C0.

---

## Phần B. Cách làm chung với MỌI notebook

Phần C và D ghi "làm B1, B2…" nghĩa là quay lại đây.

### B1. Đưa notebook lên Kaggle

1. kaggle.com → **Code** → **+ New Notebook**.
2. Menu **File** → **Import Notebook** → chọn file `.ipynb` → **Import**.
3. Bấm tên notebook (góc trên bên trái) để đổi tên theo gợi ý. **Không** đặt tên bắt đầu bằng `fa26-`.

Cần chạy một file nhiều lần (ví dụ NOMAD 3 lần)? Lặp lại B1, mỗi lần là một notebook riêng.

### B2. Cài đặt (thanh bên phải)

1. **Accelerator**: notebook 02, 03, 04, 05 chọn **GPU T4 x2**. Mọi notebook khác chọn **None**.
2. **Environment**: **Always use latest environment**.
3. **Internet**: **On**.

### B3. Gắn secret

1. Menu **Add-ons** → **Secrets**.
2. Khoá chưa có: **Add a new secret** → **Label** gõ đúng tên khoá (ví dụ `GDRIVE_API_KEY`) → **Value** dán khoá → **Save**.
3. Ở **từng notebook**: tick ô cạnh tên khoá cần dùng. Chưa tick thì notebook không đọc được.
4. Kaggle có thể gợi ý một đoạn code `from kaggle_secrets import …`: **bỏ qua**, không dán vào notebook.

### B4. Thêm Input

1. Thanh bên phải → **Input** → **+ Add Input**.
2. Dataset: gõ tên (ví dụ `fa26ai71-code`) → bấm **+** cạnh dataset của tài khoản mình.
3. Kết quả của notebook khác (chỉ dùng ở 01a): trong hộp Add Input chọn lọc **Notebooks** (hoặc *Your Work*) → gõ tên notebook → bấm **+**.
4. Một dataset có version mới: ở notebook đã gắn nó, bấm vào tên dataset trong thanh **Input** → chọn **bản mới nhất**. Notebook không tự đổi.

### B5. Chạy và xem kết quả

1. Sửa ô cấu hình nếu bước đó yêu cầu.
2. **Save Version** → **Save & Run All (Commit)** → **Save**. (*Quick Save* chỉ lưu, không chạy.)
3. Có thể đóng tab, tắt máy. Có thể bấm **Stop Session** ở phiên đang mở để đỡ tốn giờ; bản đang chạy không bị ảnh hưởng.
4. Xem tiến độ: **View Active Events** (góc dưới bên trái), hoặc trang **Versions** → bản đang chạy → **Logs**.
5. Chạy xong: mở bản đã chạy, **đọc dòng cuối log**.

---

## Phần C. Tạo 3 dataset dữ liệu

Thứ tự: **C0 (cập nhật code) → C1 (chia sẻ thư mục NOMAD) → C2 (3 notebook NOMAD) → C3 (01a cho ForestPersons, làm ngay được) → C4 (01a cho NOMAD) → C5 (01b) → C6 (duyệt nhãn) → C7 (01c)**.

C3 không cần chờ NOMAD: làm C3 trong lúc 3 notebook NOMAD đang chạy.

### C0. Cập nhật dataset code `fa26ai71-code` (bắt buộc trước khi chạy NOMAD)

Bản code mới đọc đúng file `metadata.json` thật của NOMAD và xử lý vài điểm lạ trong nhãn NOMAD (xem cuối file). Phần ForestPersons không đổi, nên **không phải chạy lại 2 notebook 00**.

1. Giải nén `fa26ai71_kaggle.zip` mới trên máy tính.
2. Mở trang dataset **`fa26ai71-code`** → **New Version** → tải lên đủ 3 file `fa26_common.py`, `fa26_label_fixes.json`, `fa26_fp_audit.json` → **Create**. Không tạo dataset thứ hai.
3. Chờ trang dataset hết báo đang xử lý.

Kiểm tra: khi notebook chạy, cell nạp thư viện in md5 của `fa26_common.py`. Số này phải bắt đầu bằng **`a341b389`**. Khác số này là notebook đang dùng bản code cũ (làm lại B4, thao tác 4).

### C1. Chia sẻ thư mục NOMAD đã chép (làm một lần)

1. Mở link thư mục mà notebook `01pre` in ở dòng `XONG. Link thư mục chép: …` (thư mục **`NOMAD_fa26_copy`** trong My Drive).
2. Bấm **Share** (Chia sẻ).
3. Ở **General access** chọn **Anyone with the link**, quyền **Viewer** → **Done**. Không làm bước này thì Kaggle không đọc được.
4. Bấm **Copy link** để lấy link (dạng `https://drive.google.com/drive/folders/...`). Chỉ giữ link này trong nhóm.

### C2. Chạy 3 notebook NOMAD

Mỗi notebook tải ảnh từ thư mục đã chép, sửa nhãn, thu nhỏ ảnh. Chúng **không tạo dataset**; bước C4 sẽ gom kết quả lại.

| Tên notebook | Cell 4, dòng `ACTORS = ""` sửa thành |
|---|---|
| `nomad-1-34` | `ACTORS = "1-34"` |
| `nomad-35-67` | `ACTORS = "35-67"` |
| `nomad-68-100` | `ACTORS = "68-100"` |

Với mỗi notebook:
1. B1: import `01_stage_nomad.ipynb` (bản trong zip mới). Có notebook NOMAD cũ trên Kaggle thì **tạo notebook mới**, không dùng lại notebook cũ.
2. B2: Accelerator **None**.
3. B3 secrets: tick **`GDRIVE_API_KEY`**, **`WANDB_API_KEY`**, **`WANDB_ENTITY`**.
4. B4 Input: **`fa26ai71-code`** (bản mới nhất, xem C0).
5. Cell 4 sửa **hai** dòng:
   - `ACTORS = "1-34"` (theo bảng trên). Chỉ gõ số, dấu `-` và dấu `,`.
   - `DRIVE_FOLDER = "dán link ở bước C1 vào đây"`. Giữ hai dấu nháy.
6. Chạy B5.

Lần đầu nên chạy thử một notebook ở chế độ tương tác (bấm từng cell 1 → 5) trước khi Save & Run All:
- Cell 4 phải in `Đọc ảnh từ: bản chép của nhóm`. In `Drive của TÁC GIẢ` là chưa dán link.
- Cell 5 phải in `43325 ảnh (bài báo: 42.825)`. Số ảnh nhiều hơn 42.825 là đúng: khoảng 500 ảnh "không có người" không có nhãn, code không dùng chúng.
- Các dòng ví dụ phải có dạng `-> (số actor, độ cao, False)`. Có chữ `None`: dừng, gửi ảnh chụp cell 5 cho nhóm.

Nếu Kaggle báo quá số phiên chạy cùng lúc: đợi một notebook xong rồi bấm tiếp.

**Khi chạy xong, đọc cuối log:**
- Có dòng `1) Xong phần …` và **không** có dòng `2)` → notebook đó xong. **Đừng** tạo dataset từ Output.
- Có dòng `2) Chạy phần còn thiếu … ACTORS = "18-34"` → notebook dừng sớm nhưng không mất gì:
  1. Chép chuỗi `ACTORS = "…"` ở dòng `2)`.
  2. Import lại `01_stage_nomad.ipynb` thành **một notebook mới** (ví dụ `nomad-18-34`). **Không** chạy lại notebook cũ.
  3. Cùng secrets, cùng Input, cùng `DRIVE_FOLDER`; dán chuỗi `ACTORS` vừa chép → chạy.
- Có dòng `Không actor nào xong` → kết quả lần đó bỏ đi. Đọc dòng `Dừng sớm vì: …`, chạy lại cùng cấu hình ở notebook mới. Không hiểu lý do: gửi log cho nhóm.

Trong log có bảng **"Sửa nhãn nomad"**. Các dòng `tiny_ignore`, `actor_mix`, `multi_person`, `ambiguous_ignore` là bình thường (giải thích ở cuối file).

**Giữ lại mọi notebook stage (00 và 01) trên Kaggle cho tới khi xong đồ án.**

### C3. Notebook 01a lần 1: tạo `fa26-forestpersons` (làm ngay, không cần chờ NOMAD)

1. B1: import `01a_merge_datasets.ipynb`, đặt tên `merge-fp`.
2. B2: Accelerator **None**.
3. B3 secrets: **`KAGGLE_API_TOKEN`** (bắt buộc), `WANDB_API_KEY`, `WANDB_ENTITY`.
4. B4 Input: **`fa26ai71-code`** (bản mới nhất) + **Output của `fp-p0`** + **Output của `fp-p1`** (chọn lọc **Notebooks**). Có notebook FP chạy tiếp thì thêm cả nó.
5. Cell 3 sửa dòng đầu thành: `SOURCES = ["fp"]`
6. Chạy B5.
7. Cuối log phải có **`XONG`** và link dataset `fa26-forestpersons`. Mở link: dataset để **Private**, không còn báo "đang xử lý".

Nếu đã tạo `fa26-forestpersons` từ trước (đã có trang dataset và 01a đã in `XONG`): bỏ qua C3.

### C4. Notebook 01a lần 2: tạo `fa26-nomad` (khi 3 notebook NOMAD đã xong)

1. B1: import `01a_merge_datasets.ipynb` thành notebook **mới**, đặt tên `merge-nomad`.
2. B2, B3 như C3.
3. B4 Input: **`fa26ai71-code`** + **Output của `nomad-1-34`, `nomad-35-67`, `nomad-68-100`** và mọi notebook NOMAD chạy tiếp. Không thêm output của notebook NOMAD cũ đã bỏ.
4. Cell 3 sửa dòng đầu thành: `SOURCES = ["nomad"]`
5. Chạy B5. Cuối log phải có **`XONG`** và link `fa26-nomad` (Private).

Nếu log có:
- `Thiếu … actor NOMAD: X` → chạy thêm một notebook NOMAD mới với `ACTORS = "X"`, thêm Output của nó vào Input (giữ các Input cũ), rồi chạy lại 01a.
- `Kaggle vẫn đang xử lý` → không phải lỗi: chờ trang dataset hết báo đang xử lý rồi làm C5.
- `LỖI` hoặc `CHƯA XONG` khác → đọc dòng đó, tra `README.md` mục 11.3.

Sau bước này trên Kaggle có: `fa26-forestpersons`, `fa26-nomad` (và `fa26ai71-code`).

### C5. Notebook 01b: kiểm tra hai dataset

1. B1: import `01b_check_datasets.ipynb`.
2. B2: Accelerator **None**.
3. B3 secrets: `WANDB_API_KEY`, `WANDB_ENTITY`.
4. B4 Input: **`fa26ai71-code`** + **`fa26-forestpersons`** + **`fa26-nomad`** (bản mới nhất). Không thêm Output của notebook stage.
5. Chạy B5.
6. Cuối log phải có **`TẤT CẢ ĐẠT`**. Không có thì đọc dòng lỗi, tra `README.md` mục 11.4.
7. Ghi vào báo cáo: bảng "Sửa nhãn" của từng bộ và số ảnh mỗi tập (log in sẵn).

### C6. Duyệt nhãn (nên làm trước khi train)

1. Mở tab Output của từng notebook stage → thư mục `label_review/`: xem ảnh `.jpg` và file `events.csv` (code đã sửa nhãn gì). Đỏ: box trước khi sửa, xanh: sau khi sửa, vàng: vùng bỏ qua khi đo.
2. Mở Output của 01b: xem các dòng `CẦN XEM` và file `fp_audit_reconcile.csv`.
3. Thấy chỗ code sửa sai thì báo nhóm. Cách sửa tay: `README.md` mục 8.4. Không chạy lại notebook stage.

### C7. Notebook 01c: tạo `fa26-joint` (NOMAD + ForestPersons)

1. B1: import `01c_build_joint.ipynb`.
2. B2: Accelerator **None**.
3. B3 secrets: **`KAGGLE_API_TOKEN`**, `WANDB_API_KEY`, `WANDB_ENTITY`.
4. B4 Input: **`fa26ai71-code`** + **`fa26-forestpersons`** + **`fa26-nomad`**.
5. Chạy B5.
6. Cuối log phải có: `1) Đã có dataset fa26-joint.`
7. Đọc dòng `Quy ước box: … -> …`:
   - Kết thúc bằng `visible`: tốt, đi tiếp.
   - `full`, `unclear` hoặc `unknown`: báo nhóm trước khi train bộ gộp (`README.md` mục 5.7).

**Xong phần tạo dữ liệu.** Trên Kaggle có đúng 3 dataset dữ liệu: `fa26-forestpersons`, `fa26-nomad`, `fa26-joint` (cộng `fa26ai71-code`).

Sau khi 01b in `TẤT CẢ ĐẠT`: mở lại thư mục `NOMAD_fa26_copy` → **Share** → General access: **Restricted**. Nên giữ thư mục (nếu phải stage lại NOMAD thì không phải chép lại); cần chỗ trống thì xoá và dọn Thùng rác.

---

## Phần D. Train và đo

Mọi notebook 02, 03, 04, 05:
- B2: Accelerator **GPU T4 x2**.
- B3 secrets: **`WANDB_API_KEY`** (bắt buộc), `WANDB_ENTITY`.
- B4 Input theo bảng:

| Đang làm bộ | Dòng `DATASET` ở ô cấu hình | Input |
|---|---|---|
| ForestPersons | `"fp"` | `fa26ai71-code` + `fa26-forestpersons` |
| NOMAD | `"nomad"` | `fa26ai71-code` + `fa26-nomad` |
| NOMAD + ForestPersons (chỉ 03, 04, 05) | `"joint"` | `fa26ai71-code` + `fa26-joint` + `fa26-forestpersons` + `fa26-nomad` |

### D1. Notebook 02 (baseline, chưa train)

1. Tạo 2 notebook từ `02_baseline.ipynb`: `02-fp` (giữ `"fp"`) và `02-nomad` (đổi thành `"nomad"`).
2. Chạy cả hai.

### D2. Chạy thử để biết mất bao nhiêu giờ GPU

1. Với 03, 04, 05: đặt `TIMING_RUN = True` → chạy.
2. Ghi số giờ in ra vào báo cáo.

### D3. Train thật

1. Với 03, 04, 05: đặt `TIMING_RUN = False`, chạy lần lượt với `DATASET = "fp"`, rồi `"nomad"`, rồi `"joint"`.
2. Notebook dừng vì hết giờ phiên: chỉ cần **Save & Run All lần nữa**, nó tự train tiếp.
3. **Không** chạy cùng lúc hai notebook cho cùng một cặp bộ dữ liệu + model.

### D4. Notebook 06 (tổng hợp bảng)

1. B1: import `06_summary.ipynb`. B2: Accelerator **None**. B3: `WANDB_API_KEY`, `WANDB_ENTITY`.
2. B4 Input: **`fa26ai71-code`** + **`fa26-forestpersons`** + **`fa26-nomad`**.
3. Chạy B5. Bảng 1, 2, 3 ở tab Output, thư mục `summary/`, và trên wandb (run `summary`).

---

## Phần E. Gặp lỗi thì làm gì

1. Đọc **dòng cuối log**. Hầu hết lỗi đều in sẵn cách sửa.
2. Tra bảng lỗi trong `README.md`:

| Lỗi ở notebook | Xem mục |
|---|---|
| Secret, Input, cài đặt | 11.1 |
| 00, 01 (stage) | 11.2 |
| 01a (gom và đăng dataset) | 11.3 |
| 01b, 01c | 11.4 |
| 02–06 (train, đo, tổng hợp) | 11.5 |
| wandb | 11.6 |

3. Vẫn không được: gửi cho nhóm **ảnh chụp dòng lỗi** (không chụp chỗ có key hay token).

Lỗi hay gặp ở C2 (NOMAD):
- `File đã hết lượt tải trong ngày` khi đọc từ thư mục đã chép: kiểm tra đã dán đúng link ở `DRIVE_FOLDER` (cell 4 in `bản chép của nhóm`) và đã làm C1. Vẫn bị: đợi vài giờ rồi chạy phần còn thiếu ở notebook mới.
- Lỗi quyền (403, `not found`) khi liệt kê thư mục: thư mục chưa chia sẻ **Anyone with the link** (làm lại C1).
- Cần chép lại NOMAD (đã xoá thư mục chép): `README.md` mục **5.13**.

---

## Nhãn NOMAD: code đã kiểm tra và xử lý gì

Nhóm đã soát 4 file json thật trong thư mục `annotations` của NOMAD. File json **không bị sửa**; mọi xử lý nằm trong code và được ghi vào nhật ký (`label_fix_log.json`, `label_review/`).

| File | Dùng để | Kết quả kiểm tra |
|---|---|---|
| `annotations.json` | nhãn box | 42.825 ảnh, 43.487 box, mọi ảnh 5472×3078, không id trùng, không box ra ngoài ảnh |
| `metadata.json` | địa điểm, thời tiết, mùa của 100 actor | code bản cũ không đọc được (thông tin nằm lồng bên trong); bản mới đọc đủ 100 actor, 10 actor quay ở rừng (`Forest`) |
| `activityLabels.json`, `activityLabels_waterRoutine.json` | nhãn hành động (đi, nấp, nằm, bơi, đuối nước) | không phải box, không dùng |

Những dòng sẽ thấy trong bảng "Sửa nhãn nomad" (số ước tính trên cả bộ, số thật in trong log):

| Dòng | Nghĩa | Khoảng bao nhiêu |
|---|---|---|
| `tiny_ignore` | Actor gần như bị che hết, box nhỏ hơn 1 điểm ảnh sau khi thu nhỏ. Giữ làm **vùng bỏ qua khi đo** (đoán trúng không được cộng, bỏ sót không bị trừ), ảnh vẫn ở val/test | 619 box |
| `actor_mix` | 29 khung hình `Actor006_a90` (khung 420–985) có cả Actor010 theo ghi chú của tác giả. Bỏ, để không actor nào nằm ở hai tập | 29 ảnh |
| `exclude_nobox` | Ảnh không có box nào (`Actor088_a30_f2100.jpg`). Bỏ | 1 ảnh |
| `multi_person` | Có thêm người thật cỡ như actor, các box tách rời. Giữ cả | 142 ảnh |
| `ambiguous_ignore` | Nhiều box không rõ đâu là actor. Thành vùng bỏ qua khi đo | 430 ảnh |

Ảnh có vùng bỏ qua không dùng để train. Ảnh "không có người" (true-negative) không có trong `annotations.json` nên không dùng.

---

## Danh sách đánh dấu cuối cùng

- [ ] `fa26ai71-code` bản mới, md5 `fa26_common.py` bắt đầu bằng `a341b389`
- [ ] Thư mục `NOMAD_fa26_copy` chia sẻ **Anyone with the link · Viewer** (trong lúc chạy C2)
- [ ] 3 notebook NOMAD (và mọi notebook chạy tiếp) có dòng `1) Xong phần …`
- [ ] 01a in `XONG` cho `fa26-forestpersons` và cho `fa26-nomad`; cả hai để Private
- [ ] 01b in `TẤT CẢ ĐẠT`
- [ ] 01c in `1) Đã có dataset fa26-joint.`
- [ ] Trên Kaggle chỉ có 3 dataset dữ liệu (cộng `fa26ai71-code`)
- [ ] Thư mục `NOMAD_fa26_copy` đã đặt lại **Restricted**
- [ ] Project wandb để quyền xem Team hoặc Restricted
- [ ] 02, 03, 04, 05 chạy xong cho `fp`, `nomad` (03–05 thêm `joint`); 06 tạo được Bảng 1, 2, 3

**Lưu ý:** 3 notebook NOMAD đọc bản chép mới chạy thử trên Drive giả lập (cho nhãn và ảnh giống hệt khi tải thẳng); lần chạy thật đầu tiên nên theo dõi log, nhất là cell 4 và cell 5.
