# FA26AI71 · Baseline/Result trên Kaggle + wandb: hướng dẫn từng bước

Gói này tạo ra **toàn bộ số liệu** cho Bảng 1 (ForestPersons), Bảng 2 (NOMAD) và Bảng 3 (train trên bộ gộp hai bộ) của báo cáo Baseline Result. Dữ liệu nằm trên Kaggle, lịch sử train, model, kết quả test và biểu đồ nằm trên wandb.

Đọc lần lượt từ trên xuống. Mỗi dòng đánh số là **một thao tác**. Chữ **đậm** là tên nút, tên ô hoặc giá trị phải gõ đúng.

## 0. Năm quy tắc chung

1. **Một tài khoản Kaggle** làm mọi việc tạo dữ liệu. Không cần tài khoản thứ hai.
2. **Mọi dataset để Private.** ForestPersons có license CC BY-NC-SA: không công khai, không phát hành lại ảnh.
3. **Project wandb để quyền xem Team hoặc Restricted, không để Open hay Public** (wandb không có lựa chọn tên "Private"; ảnh minh hoạ và ảnh dự đoán trên wandb là ảnh dữ liệu).
4. **Không dán key hay token vào notebook, vào chat hay vào tài liệu.** Mọi key nằm trong *Secrets* của Kaggle (mục 3.6).
5. **Tập test chỉ dùng để đo cuối cùng.** Không sửa nhãn test theo lỗi của một model cụ thể.

"Cell N" trong tài liệu là số ở dòng đầu mỗi ô code (ô bắt đầu bằng `# 4) Cấu hình` là cell 4), không đếm ô chữ.

## 1. Gói này có gì

| File | Dùng để | Máy Kaggle |
|---|---|---|
| `fa26_common.py` | Thư viện dùng chung: stage dữ liệu, nhãn chung cho hai bộ, sửa nhãn lỗi, gộp và đăng dataset, dự đoán, đánh giá pycocotools, ghi wandb, train tiếp giữa các phiên | — |
| `fa26_label_fixes.json` | Danh sách sửa nhãn bằng tay (ban đầu rỗng: `[]`) | — |
| `fa26_fp_audit.json` | Báo cáo rà soát ForestPersons của nhóm (393 mục) dạng JSON. Tuỳ chọn: 01b đối chiếu từng mục, không tự sửa nhãn | — |
| `00_stage_forestpersons.ipynb` | Tải ForestPersons từ Hugging Face, đổi sang nhãn chung, sửa nhãn lỗi, thu nhỏ về cạnh dài 1280. Chạy 2 lần (2 phần) | CPU |
| `01_stage_nomad.ipynb` | Tải NOMAD từ bản chép trên Drive của nhóm (dán link ở `DRIVE_FOLDER`; để trống thì từ Drive tác giả), đổi sang nhãn chung, sửa nhãn lỗi, chia theo actor, thu nhỏ về 1280. Chạy 3 lần (3 khoảng actor) | CPU |
| `01pre_copy_nomad_colab.ipynb` | Chỉ khi ảnh NOMAD trên Drive tác giả bị khoá lượt tải kéo dài: chạy trên **Google Colab**, chép `images/` và `annotations/` NOMAD vào Drive của nhóm (khoảng 280 GB, chép ngay trên Google), để 3 notebook 01 đọc bản chép (mục 5.13) | Colab |
| `01a_merge_datasets.ipynb` | **Gộp output các lần chạy 00 và 01** thành đúng hai dataset `fa26-forestpersons` và `fa26-nomad`, đăng lên Kaggle bằng API | CPU |
| `01b_check_datasets.ipynb` | Kiểm tra hai dataset trước khi train: đủ video, đủ actor, không trùng, cùng nhãn chung, cùng cỡ ảnh, nhãn đã sạch | CPU |
| `01c_build_joint.ipynb` | Tạo và đăng dataset bộ gộp `fa26-joint` (chỉ nhãn train/val gộp) | CPU |
| `02_baseline.ipynb` | Baseline: 3 model pretrained COCO, chưa train, đo trên test + SAHI cho NOMAD | GPU T4 x2 |
| `03_train_yolo26s.ipynb` | Fine-tune YOLO26s + đo trên test | GPU T4 x2 |
| `04_train_rfdetr_s.ipynb` | Fine-tune RF-DETR-S + đo trên test | GPU T4 x2 |
| `05_train_frcnn.ipynb` | Fine-tune Faster R-CNN R50-FPN v2 + đo trên test | GPU T4 x2 |
| `06_summary.ipynb` | Lấy mọi kết quả từ wandb, làm Bảng 1, 2, 3, biểu đồ, khoảng tin cậy, kiểm tra hợp lý | CPU |

## 2. Kết quả cuối cùng trên Kaggle: đúng 3 dataset dữ liệu

| Dataset (Private) | Tạo bởi | Bên trong |
|---|---|---|
| `fa26-forestpersons` | notebook 01a | Mọi phần ForestPersons đã stage, mỗi phần một thư mục con, và `MERGED.json` (danh sách phần) |
| `fa26-nomad` | notebook 01a | Mọi phần NOMAD (đủ 100 actor), mỗi phần một thư mục con, và `MERGED.json` |
| `fa26-joint` | notebook 01c | Nhãn train/val của bộ gộp (`JOINT.json`, `joint_train.json`, `joint_val.json`), không có ảnh |

Thêm một dataset **mã nguồn** `fa26ai71-code` (mục 3.7), không phải dữ liệu.

**Các notebook stage (00, 01) không tạo dataset.** Kết quả của chúng nằm trong tab *Output* của chính notebook đó. Notebook 01a đọc thẳng các output này (Add Input → notebook) và gộp lại. Vì vậy dù có 5 hay 8 lần chạy stage, trên Kaggle vẫn chỉ có hai dataset `fa26-forestpersons` và `fa26-nomad`.

Chỉ có hai cách dự phòng tạo thêm dataset, và cả hai đều ghi rõ cách gộp lại:
- Stage NOMAD trên Colab (mục 5.10): mỗi lần chạy Colab tạo một **dataset tạm**. 01a gộp nó vào `fa26-nomad` như một output stage; xoá dataset tạm sau khi 01b đạt (trừ khi NOMAD phải dùng cách dự phòng mục 5.9: khi đó giữ nó).
- 01a không đăng được dù đã sửa lỗi (mục 5.9): bộ bị lỗi dùng các **dataset phần** tạo từ Output. Các notebook sau tự gộp chúng khi đọc; bộ đó không có dataset gộp, nên giữ các dataset phần và ghi vào báo cáo.

Thứ tự:

```
01 NOMAD  ×3 (ACTORS 1-34 | 35-67 | 68-100) ─┐
00 FP     ×2 (PART_INDEX 0 | 1)             ─┴─► 01a gộp + đăng ─► fa26-forestpersons, fa26-nomad
                                                    │
                                                    ▼
                                         01b kiểm tra ─► duyệt nhãn ─► 01c ─► fa26-joint
                                                    │
                                                    ▼
                         02 baseline ─► 03, 04, 05 train (fp, nomad, joint) ─► 06 tổng hợp
```

## 3. Chuẩn bị tài khoản (làm một lần)

### 3.1 Kaggle: tài khoản và số điện thoại

1. Đăng nhập kaggle.com bằng tài khoản sẽ sở hữu mọi dataset.
2. Xác minh số điện thoại của tài khoản. Chưa xác minh thì notebook không bật được Internet và không dùng được GPU; trong thanh cài đặt của notebook sẽ có dòng mời xác minh (kiểu *Get phone verified*), bấm vào đó.

### 3.2 Kaggle: token API → secret `KAGGLE_API_TOKEN`

Notebook 01a và 01c dùng token này để **tự tạo dataset** trong chính tài khoản của anh/chị.

1. kaggle.com → bấm ảnh đại diện (góc trên bên phải) → **Settings** (hoặc mở thẳng https://www.kaggle.com/settings/api).
2. Kéo tới mục **API** → bấm **Generate New Token**.
3. Chép token vừa hiện ra. Nếu lỡ đóng trước khi chép, tạo token mới.
4. Chưa dán đi đâu cả: token sẽ được thêm vào *Secrets* ở mục 3.6 với tên **`KAGGLE_API_TOKEN`**.

Nếu chỉ có file `kaggle.json` kiểu cũ (mục *Legacy API Credentials* trên cùng trang): thêm hai secret **`KAGGLE_USERNAME`** và **`KAGGLE_KEY`** lấy từ file đó thay cho `KAGGLE_API_TOKEN`. Code chấp nhận cả hai cách.

### 3.3 Hugging Face → secret `HF_TOKEN` (chỉ notebook 00)

1. Đăng nhập huggingface.co.
2. Mở trang dataset **etri/ForestPersons** bằng **đúng tài khoản sẽ tạo token**, đọc điều khoản, bấm **Agree** (dataset tự cấp quyền ngay). Danh sách file thì ai cũng xem được, kể cả khi chưa đồng ý, nên không dùng nó để kiểm tra: đã có quyền khi khung *Gated dataset* không còn nút Agree mà báo đã được cấp quyền.
3. Mở https://huggingface.co/settings/tokens → **New token**.
4. Chọn loại **Read**, đặt tên (vd. `kaggle-fa26`) → **Create token** → chép token.
   - Nếu chọn loại *Fine-grained*: phải tick ô **Read access to contents of all public gated repos you can access**, không thì tải bị lỗi 403.
5. Token sẽ được thêm vào *Secrets* với tên **`HF_TOKEN`**.

### 3.4 Google Drive API key → secret `GDRIVE_API_KEY` (chỉ notebook 01)

NOMAD gốc khoảng 250–300 GB, không vừa máy cá nhân hay Drive của nhóm. Notebook 01 chạy trên Kaggle và đọc thẳng thư mục Drive **công khai** của tác giả bằng Google Drive API. Chỉ cần một API key: không đăng nhập Google trong notebook, không chép gì vào Drive của nhóm. Một key dùng chung cho cả 3 lần chạy (giới hạn tải của Drive API tính theo project Google, khoảng 1 TB mỗi 24 giờ, đủ cho NOMAD).

1. Mở https://console.cloud.google.com bằng một tài khoản Google bất kỳ.
2. Ở thanh trên cùng bấm ô chọn project → **New Project** → tên `fa26-nomad` → **Create**. Chọn project vừa tạo.
3. Menu ☰ → **APIs & Services** → **Library** → tìm **Google Drive API** → **Enable**.
4. Menu ☰ → **APIs & Services** → **Credentials** → **+ Create credentials** → **API key**.
5. Trong hộp thoại tạo key:
   - Đặt tên (vd. `kaggle-nomad`).
   - **API restrictions**: chọn **Google Drive API** (Google bắt buộc chọn ít nhất một API khi tạo key).
   - **Application restrictions**: để **None** (máy Kaggle không có IP cố định).
   - **Không** tick ô *Authenticate API calls through a service account*.
   - Bấm **Create**, chép key.
6. Nếu hộp thoại không hỏi giới hạn: bấm vào tên key trong danh sách → **API restrictions** → **Restrict key** → chọn **Google Drive API** → **Save**.
7. Không cần bật thanh toán (billing).
8. Key sẽ được thêm vào *Secrets* với tên **`GDRIVE_API_KEY`**. Giới hạn vừa đổi có thể mất vài phút mới có hiệu lực.

### 3.5 wandb → secret `WANDB_API_KEY`, `WANDB_ENTITY`

1. Đăng ký hoặc đăng nhập wandb.ai. Tài khoản tạo sau tháng 5/2024 chỉ ghi được vào **team**: khi đăng ký, tạo một team (vd. `fa26ai71`). Tên team là **`WANDB_ENTITY`**; tên này cũng nằm trong đường dẫn `wandb.ai/<team>/…`. Gói học thuật của wandb miễn phí cho nghiên cứu.
2. Tạo project trước lần chạy đầu tiên: trang **Projects** của team → **Create new project** → tên **`FA26AI71-baseline-result`** → quyền xem **Team** (hoặc **Restricted**) → tạo.
   - Project đã có sẵn: mở project → bấm biểu tượng quyền xem cạnh tên project → **Project Visibility** → chọn **Team** → **Save**.
3. Lấy API key: ảnh đại diện → **User Settings** → mục **API Keys** → **Create new API key** (hoặc *New key*) → đặt tên → **Create** → chép ngay (key chỉ hiện một lần).
   - Key mới dài khoảng 86 ký tự; cần wandb ≥ 0.22.3. Notebook tự cài wandb bản mới nhất nên không phải làm gì.
4. Key sẽ thành secret **`WANDB_API_KEY`**, tên team thành secret **`WANDB_ENTITY`**.
5. Mọi notebook phải ghi vào **cùng một chỗ** (cùng team, cùng project), vì checkpoint để train tiếp và kết quả cho notebook 06 đều đọc từ đó.
6. Dung lượng: notebook chỉ giữ 2 bản checkpoint gần nhất cho mỗi model; file dự đoán test ForestPersons khá lớn. Theo dõi trang **Usage** của team.

### 3.6 Thêm secret vào notebook Kaggle

Secret thuộc về tài khoản, nhưng phải **gắn vào từng notebook**.

1. Mở notebook trong trình soạn của Kaggle.
2. Menu trên cùng **Add-ons** → **Secrets**.
3. Lần đầu: **Add a new secret** → **Label** là tên trong bảng dưới (gõ đúng chữ hoa) → **Value** là key/token → **Save**.
4. Ở mọi notebook: tick ô cạnh tên secret để gắn (*Attached*) vào notebook đó. Notebook chỉ đọc được secret đã tick.
5. Tick xong **trước** khi bấm Save Version (mục 4).

| Secret | 00 | 01 | 01a | 01b | 01c | 02–06 |
|---|---|---|---|---|---|---|
| `HF_TOKEN` | bắt buộc | | | | | |
| `GDRIVE_API_KEY` | | bắt buộc | | | | |
| `KAGGLE_API_TOKEN` | | | **bắt buộc** | | nên có (không có thì tạo `fa26-joint` bằng tay) | |
| `WANDB_API_KEY` | nên có | nên có | nên có | nên có | nên có | **bắt buộc** |
| `WANDB_ENTITY` | nên có | nên có | nên có | nên có | nên có | nên có |

"Nên có" với wandb: không có thì notebook vẫn chạy và tạo dữ liệu bình thường, chỉ không có biểu đồ tiến độ và bằng chứng trên wandb.

### 3.7 Dataset mã nguồn `fa26ai71-code`

1. Giải nén file zip của gói này trên máy.
2. kaggle.com → **Datasets** → **+ New Dataset**.
3. Kéo vào **ba file**: `fa26_common.py`, `fa26_label_fixes.json`, `fa26_fp_audit.json`.
4. Tên dataset: **`fa26ai71-code`** → chọn **Private** → **Create**.
5. Mọi notebook đều thêm dataset này làm Input. Cell nạp thư viện in md5 để đối chiếu:
   - `fa26_common.py`: md5 phải bắt đầu bằng **`a341b389`**.
   - `fa26_label_fixes.json` rỗng (`[]`): md5 bắt đầu bằng **`58e0494c`** (khác số này sau khi nhóm thêm sửa tay là đúng).
6. Khi có bản code mới hoặc file sửa tay mới: mở trang dataset `fa26ai71-code` → **New Version** → tải file mới lên. Notebook đã gắn bản cũ vẫn giữ bản cũ: trong notebook mở thanh **Input** → `fa26ai71-code` → chọn bản mới nhất (hoặc bỏ Input rồi Add Input lại).
7. Notebook dừng nếu Input có hai bản `fa26_common.py` hoặc hai bản `fa26_label_fixes.json` khác nhau.

## 4. Thao tác chung với mọi notebook Kaggle

**Nhập notebook**
1. Tải file zip của gói này về, giải nén lấy các file `.ipynb`.
2. kaggle.com → **Code** → **+ New Notebook** → menu **File** → **Import Notebook** → chọn file `.ipynb` → **Import**.
3. Mỗi lần chạy là **một notebook riêng**: import cùng một file nhiều lần (vd. 3 notebook từ `01_stage_nomad.ipynb`). Đặt tên dễ nhận, **không** bắt đầu bằng `fa26-` (vd. `nomad-1-34`): tên `fa26-…` dành cho dataset. 01a sẽ tìm output theo tên notebook.

**Cài đặt (thanh bên phải, mục Session options / Settings)**
4. **Accelerator**: 02–05 chọn **GPU T4 x2**; 00, 01, 01a, 01b, 01c, 06 chọn **None** (CPU). Kaggle đã bỏ GPU P100 từ 15/9/2026. Cell kiểm tra GPU (02–05) dừng ngay nếu chưa bật GPU hoặc GPU không chạy được; notebook CPU không kiểm tra, nên đừng bật GPU cho chúng (tốn giờ GPU).
5. **Environment**: **Always use latest environment**.
6. **Internet**: **On**.
7. **Secrets**: tick theo bảng ở mục 3.6.

**Input (dữ liệu đưa vào notebook)**
8. Thanh bên phải → **Input** → **+ Add Input**.
9. Thêm dataset: gõ tên (vd. `fa26ai71-code`) → bấm **+** cạnh đúng dataset của tài khoản mình.
10. Thêm **output của một notebook khác** (chỉ dùng cho 01a): trong hộp Add Input chọn lọc **Notebooks** (hoặc *Your Work*), gõ tên notebook stage → bấm **+**. Lặp lại cho từng notebook.
11. Không cần sửa đường dẫn nào: code tự tìm trong `/kaggle/input/` (dataset thường nằm ở `/kaggle/input/datasets/<tài khoản>/<tên>/`, output notebook ở `/kaggle/input/notebooks/<tài khoản>/<tên notebook>/`; bố cục cũ `/kaggle/input/<tên>/` cũng được).

**Chạy**
12. Sửa ô cấu hình (cell 3 hoặc 4, tuỳ notebook) như hướng dẫn của bước đó.
13. Bấm **Save Version** → chọn **Save & Run All (Commit)** → **Save**. *Quick Save* chỉ lưu, không chạy.
14. Bản commit chạy trên máy Kaggle, tối đa **12 giờ**: tắt tab hoặc tắt máy vẫn chạy. Sau khi bấm Save có thể **Stop Session** phiên đang mở để không tốn giờ; bản commit không bị ảnh hưởng.
15. Xem tiến độ: **View Active Events** (góc dưới bên trái) hoặc trang **Versions** của notebook → bản đang chạy → **Logs**. Có wandb thì xem biểu đồ tiến độ từ máy khác.
16. Xong: mở bản đã chạy → tab **Output** để xem file kết quả; dòng cuối log của từng notebook ghi rõ việc tiếp theo.
17. Chỉ dùng chế độ chạy tương tác (Edit, Run từng cell) để thử vài cell đầu.

**Giới hạn của tài khoản**: hạn mức GPU khoảng 30 giờ mỗi tuần, có tuần cao hơn (theo tài liệu *Efficient GPU Usage* của Kaggle; xem số còn lại trên trang Kaggle); khoảng 5 phiên commit CPU và 2 phiên commit GPU chạy cùng lúc (số do cộng đồng ghi nhận, Kaggle không công bố chính thức). Kaggle từ chối phiên vượt số này thì đợi một phiên xong rồi bấm tiếp.

## 5. Tạo 3 dataset dữ liệu, từng bước

### 5.1 Bước 1: NOMAD, 3 notebook 01 (bấm cùng lúc với Bước 2)

1. Import `01_stage_nomad.ipynb` **3 lần**, đặt tên `nomad-1-34`, `nomad-35-67`, `nomad-68-100`.
2. Mỗi notebook: Accelerator **None**, Internet **On**, Secrets `GDRIVE_API_KEY` (+ `WANDB_API_KEY`, `WANDB_ENTITY`), Input `fa26ai71-code`.
3. Ở cell 4 sửa hai dòng:
   - `DRIVE_FOLDER = ""`: dán link thư mục `NOMAD_fa26_copy` (bản chép của nhóm, mục 5.13), giữ trong dấu ngoặc kép. Để trống thì notebook đọc Drive tác giả, hay bị khoá lượt tải. Cell 4 in `Đọc ảnh từ: bản chép của nhóm` khi đã dán đúng.
   - `ACTORS = ""`, mỗi notebook một khoảng:
   - notebook 1: `ACTORS = "1-34"`
   - notebook 2: `ACTORS = "35-67"`
   - notebook 3: `ACTORS = "68-100"`
   - Chỉ số, dấu `-` và `,`. Cell 4 dừng ngay nếu để trống, có chữ hoặc khoảng ngược (`"67-35"`).
4. Chạy thử trước ở **một** notebook: chạy cell 1 → 5 (chế độ tương tác) để chắc key đọc được Drive. Cell 5 in số ảnh, dung lượng, vài tên file và cách đọc actor/độ cao. Có chữ `None` thì dừng, gửi output cell 5 cho nhóm, không tự sửa code.
5. **Save Version → Save & Run All (Commit) → Save** cả 3 notebook.
6. Notebook làm từng actor: tải ảnh gốc vào ổ tạm → đổi nhãn → thu nhỏ về 1280 → gói `.tar` → xoá ảnh gốc. Ổ tạm chỉ cần chứa một actor (khoảng 3 GB).
7. Notebook **tự dừng gọn** trước 11 giờ, khi output gần 18 GB, hoặc khi lỗi tải không tự khỏi (mất mạng lâu, hết lượt tải), và vẫn giữ các actor đã xong.
8. Đọc cuối log (cell 8):
   - `1) Xong phần fa26-nomad-a001-034 …` và `Lần chạy này xong 34 actor` → xong, **không tạo dataset**, chuyển sang notebook khác.
   - `2) Chạy phần còn thiếu ở một notebook MỚI … ACTORS = "18-34"` → xem mục 5.3.
   - `Không actor nào xong` → output này không dùng được (01a tự bỏ qua). Đọc lý do dừng, sửa rồi chạy lại cùng `ACTORS` ở notebook mới.
9. Cell 7 vẽ 16 box (chỉ khi lần chạy có actor thuộc tập test): nhóm `vis=20` phải là người bị che gần hết.

Ảnh hỏng hoặc không tải được bị bỏ, log có dòng `BỎ ẢNH …`, số ảnh bỏ ghi trong `STAGED.json` (`skipped_images`): ghi vào báo cáo. Một actor có quá 5 % ảnh như vậy thì actor đó không được tính và notebook dừng gọn.

Chia tập NOMAD: theo actor, 10 fold cố định (seed 0): fold 1–7 train, 8 val, 9–10 test. Mọi lần chạy cho cùng một cách chia. Nếu tác giả gửi danh sách fold chính thức, đặt `FOLDS_JSON` tới file đó trước lần chạy đầu tiên. Link Drive đổi (bản chép mới, hoặc Drive tác giả đổi link): sửa dòng `DRIVE_FOLDER = …` ở cell 4, dán nguyên link (giữ cả phần `?resourcekey=...` nếu có).

### 5.2 Bước 2: ForestPersons, 2 notebook 00 (cùng lúc với Bước 1)

1. Import `00_stage_forestpersons.ipynb` **2 lần**, đặt tên `fp-p0`, `fp-p1`.
2. Mỗi notebook: Accelerator **None**, Internet **On**, Secrets `HF_TOKEN` (+ `WANDB_API_KEY`, `WANDB_ENTITY`), Input `fa26ai71-code`.
3. Cell 3: giữ `N_PARTS = 2`, `VIDEOS = ""`.
   - notebook `fp-p0`: `PART_INDEX = 0`
   - notebook `fp-p1`: sửa thành `PART_INDEX = 1` **trước** khi chạy.
4. **Save Version → Save & Run All (Commit) → Save** cả 2.
5. Đọc cuối log (cell 7):
   - `1) Xong phần fa26-forestpersons-p0. KHÔNG tạo dataset từ output này …` và không có dòng `2)` → xong.
   - Có dòng `2) Chạy phần còn lại … VIDEOS = "…"` → xem mục 5.3.
   - `Không video nào xong` → output không dùng được. Đọc `Dừng sớm vì: …`, sửa rồi chạy lại cùng cấu hình ở notebook mới.
6. Cell 4 báo giá trị che khuất lạ (không phải 20/40/70/100): làm theo hướng dẫn in trong log, khai báo `VIS_MAP` cho **mọi** giá trị được in; mọi phần dùng cùng `VIS_MAP`.

Mọi lần chạy FP phải cùng `N_PARTS`, `REVISION`, `VIS_MAP` (01a dừng nếu khác).

Tổng cộng Bước 1 và 2 là 5 phiên CPU chạy cùng lúc. Bấm NOMAD trước vì tải lâu nhất.

### 5.3 Khi một lần stage dừng sớm

Không mất gì: phần đã xong nằm trong output của lần chạy đó. **Không tạo dataset.**

1. Chép chuỗi được in ở dòng `2)` (vd. `ACTORS = "18-34"` hoặc `VIDEOS = "151-240"`).
2. Import lại file notebook thành **một notebook mới** (vd. `nomad-18-34`, `fp-p0-tiep`). Không chạy lại notebook cũ: lần chạy mới của cùng notebook thay output cũ.
3. Đặt đúng chuỗi vừa chép (FP: giữ cùng `N_PARTS`, `PART_INDEX`), cùng Secrets, cùng Input → Save & Run All.
4. Lý do dừng là sắp hết giờ hoặc output sắp đầy: chạy tiếp ngay. Lý do là tải treo, lỗi mạng, hết lượt tải: đợi vài giờ (hết lượt tải Drive có thể tới 24 giờ). Ảnh NOMAD vẫn bị khoá sau 24 giờ: mục 5.13 (hoặc 5.12).
5. 01a sẽ gộp output của **cả** notebook cũ lẫn notebook mới.

### 5.4 Bước 3: notebook 01a gộp và đăng `fa26-forestpersons`, `fa26-nomad`

Chạy khi mọi notebook stage (thường là 5, nhiều hơn nếu có lần chạy tiếp) đã xong. Cũng có thể làm **từng bộ khi bộ đó xong**: xong hai notebook 00 thì chạy 01a với `SOURCES = ["fp"]` và Input chỉ gồm `fa26ai71-code` + `fp-p0`, `fp-p1`; xong ba notebook 01 thì chạy một notebook 01a mới với `SOURCES = ["nomad"]` và Input `fa26ai71-code` + ba output NOMAD. Hai dataset độc lập: đăng `fa26-nomad` không động tới `fa26-forestpersons`.

1. Import `01a_merge_datasets.ipynb`, đặt tên `fa26-merge`.
2. Accelerator **None**, Internet **On**, Environment **latest**.
3. Secrets: **`KAGGLE_API_TOKEN`** (bắt buộc), `WANDB_API_KEY`, `WANDB_ENTITY`.
4. Input:
   - `fa26ai71-code`.
   - **Output của mọi notebook stage** (mục 4, thao tác 10): `nomad-1-34`, `nomad-35-67`, `nomad-68-100`, `fp-p0`, `fp-p1`, và mọi notebook chạy tiếp.
5. Cell 3 (thường giữ nguyên):
   - `SOURCES = ["fp", "nomad"]`: gộp cả hai bộ.
   - `WAIT_HOURS = 3.0`: chờ Kaggle xử lý mỗi dataset tối đa 3 giờ.
   - `DRY_RUN = True` nếu chỉ muốn kiểm tra và đóng gói thử, không đăng (không cần token).
6. Chạy thử cell 1 → 4 ở chế độ tương tác: cell 3 liệt kê mọi phần thấy trong Input; cell 4 đăng nhập Kaggle API và in tên tài khoản.
7. **Save Version → Save & Run All (Commit) → Save.**
8. Với từng bộ, notebook:
   1. Kiểm tra: đủ video/actor, không trùng, cùng cấu hình, đủ file ảnh. Thiếu hoặc trùng thì dừng bộ đó, **không đăng gì**, và in phần cần chạy thêm.
   2. Đóng gói mỗi phần thành một file `.zip` (không nén lại) ở ổ tạm của phiên, kèm `MERGED.json`.
   3. Đăng thành dataset **Private**: lần đầu tạo mới, các lần sau tạo **version mới** của đúng dataset đó.
   4. Chờ Kaggle xử lý xong (trạng thái `ready`), in vài tên file để đối chiếu, xoá file tạm.
9. Cuối log phải có **`XONG`**, kèm link hai dataset. Mở từng link: dataset để **Private**, không còn dòng báo đang xử lý.
10. Log có `Kaggle vẫn đang xử lý` → không phải lỗi: chờ trang dataset hết báo đang xử lý rồi mới làm Bước 4.
11. Một bộ lỗi không chặn bộ kia: bộ nào đã `ready` thì dùng được; sửa lỗi bộ còn lại theo dòng `LỖI` rồi chạy lại 01a (có thể chỉ bộ đó: `SOURCES = ["nomad"]`).

Lưu ý:
- **Version mới thay toàn bộ file**, nên mỗi lần chạy 01a, Input phải có **đủ mọi phần** của bộ đó (hoặc dataset đã gộp đang có + phần mới, mục 5.8).
- 01a không xoá version cũ: nếu lần đăng lỗi giữa chừng, version đủ trước đó vẫn còn trên trang dataset.
- Sau mỗi version mới của `fa26-forestpersons`/`fa26-nomad`: notebook đã gắn bản cũ vẫn giữ bản cũ. Trong 01b, 01c, 02–06 mở thanh **Input** → dataset đó → chọn bản mới nhất (như mục 3.7, thao tác 6).
- Cùng một phần thêm hai lần y hệt (vd. vừa ở `fa26-forestpersons` vừa ở output stage) thì notebook tự giữ một bản và in `Bỏ bản trùng y hệt`.
- Thời gian đóng gói và tải lên chưa đo trên Kaggle: log in tiến độ mỗi phút; ghi số thật vào báo cáo.
- Output của 01a có `MERGED_fp.json`, `MERGED_nomad.json` (bằng chứng: phần nào, md5 nào). wandb có run `merge-fp`, `merge-nomad`.
- Input có dataset phần tạm (dataset tạm Colab mục 5.10, hoặc dataset phần mục 5.9): cell 6 in `Đã gộp N dataset phần tạm vào <dataset gộp>: …` cho từng bộ đã đăng (cả khi bộ kia lỗi). Sau khi 01b in `TẤT CẢ ĐẠT` với Input là dataset gộp đó: xoá đúng các dataset trong dòng đó (trang dataset → **Settings** → **Delete**).

### 5.5 Bước 4: notebook 01b kiểm tra

1. Import `01b_check_datasets.ipynb`.
2. Accelerator **None**, Internet **On**, Secrets `WANDB_API_KEY`, `WANDB_ENTITY` (tuỳ chọn).
3. Input: `fa26ai71-code` + **`fa26-forestpersons`** + **`fa26-nomad`**. Không thêm output các notebook stage. (Bộ dùng cách dự phòng mục 5.9: đủ mọi dataset phần của bộ đó thay cho dataset gộp.)
4. Save & Run All. Cuối log phải có **`TẤT CẢ ĐẠT`**.
5. Ghi vào báo cáo: bảng "Sửa nhãn" của từng bộ, các dòng chất lượng nhãn, số ảnh mỗi tập.
6. Dừng giữa chừng: tra dòng lỗi ở mục 11.

Nếu thành viên khác sẽ chạy 02–06 bằng tài khoản của họ: chia sẻ ba dataset (và `fa26ai71-code`) cho tài khoản đó trước, rồi để họ chạy lại 01b một lần.

### 5.6 Bước 5: duyệt nhãn (trước khi train)

1. Mở tab *Output* của từng lần chạy 00/01 (hoặc thư mục phần trong dataset `fa26-forestpersons`/`fa26-nomad`): xem `label_review/*.jpg` và `label_review/events.csv`.
2. Mở output của 01b: các dòng `CẦN XEM` của phần đối chiếu báo cáo rà soát FP, file `fp_audit_reconcile.csv`.
3. Chỉ khi thấy quy tắc sửa sai: thêm mục vào `fa26_label_fixes.json` (cách viết ở mục 8.4) → **New Version** dataset `fa26ai71-code` → trong Input của 01b chọn bản `fa26ai71-code` mới nhất (mục 3.7, thao tác 6) → chạy lại 01b. md5 `fa26_label_fixes.json` in ở cell 2 phải khác số cũ.
4. **Không cần stage lại, không cần chạy lại 01a**: mọi notebook tính lại nhãn sạch từ nhãn gốc mỗi lần nạp.

### 5.7 Bước 6: notebook 01c tạo `fa26-joint`

1. Import `01c_build_joint.ipynb`.
2. Accelerator **None**, Internet **On**, Secrets **`KAGGLE_API_TOKEN`** (+ `WANDB_API_KEY`, `WANDB_ENTITY`).
3. Input: `fa26ai71-code` + `fa26-forestpersons` + `fa26-nomad` (cách dự phòng mục 5.9: đủ mọi dataset phần của bộ đó thay cho dataset gộp).
4. Chạy sau khi 01b báo `TẤT CẢ ĐẠT` và đã duyệt nhãn. Save & Run All.
5. Cell 5 tự đăng dataset **`fa26-joint`** (Private; lần sau là version mới). Cuối log: `1) Đã có dataset fa26-joint.`
6. Đăng lỗi vì mạng hoặc Kaggle: chạy lại 01c với đúng Input như lần đó (đã có `fa26-joint` thì thành version mới, không tạo dataset mới). Không có secret `KAGGLE_API_TOKEN`: cell 5 in cách làm bằng tay.
   - **Lần đầu** (chưa có `fa26-joint`): mở bản đã chạy → tab **Output** → **Create Dataset** → tên `fa26-joint` → **Private** → tạo.
   - **Đã có `fa26-joint`** (chạy lại sau khi sửa nhãn): **không** Create Dataset lần nữa, vì sẽ thành dataset bộ gộp thứ hai. Cách nên dùng: thêm secret `KAGGLE_API_TOKEN` rồi chạy lại 01c, notebook tự tạo version mới. Hoặc: tab **Output** → tải `JOINT.json` (notebook train chỉ đọc file này) → trang dataset `fa26-joint` → **New Version** → tải `JOINT.json` lên thay bản cũ → **Create**.
7. Đọc dòng `Quy ước box: … -> visible`: train chung được. Kết quả `full`, `unclear` hoặc `unknown`: báo nhóm, xem ảnh minh hoạ theo mức che khuất (notebook 01, cell 7) trước khi train. Cả nhóm chấp nhận thì thêm `os.environ["FA26_JOINT_ACCEPT"] = "1"` ở cell cấu hình của 03–05 và ghi vào báo cáo.
8. Thêm sửa tay, hoặc tạo version mới của `fa26-forestpersons`/`fa26-nomad` về sau: trong thanh **Input** của 01c chọn bản mới nhất của `fa26ai71-code`, `fa26-forestpersons`, `fa26-nomad` (notebook đã gắn bản cũ vẫn giữ bản cũ), rồi chạy lại 01c (không có token thì cập nhật `fa26-joint` như thao tác 6, mục "Đã có"). Ở notebook train chọn bản `fa26-joint` mới cùng bản FP/NOMAD mới. Notebook train dừng nếu nhãn đã đổi mà `fa26-joint` chưa tạo lại.

### 5.8 Bổ sung phần thiếu, stage lại, cập nhật dataset

| Tình huống | Làm gì |
|---|---|
| 01a báo `Thiếu … actor NOMAD: X` hoặc `Thiếu … video ForestPersons … PART_INDEX = p, VIDEOS = "…"` | Chạy phần thiếu ở **một notebook stage mới** đúng như dòng lỗi ghi. Rồi chạy lại 01a: Input giữ mọi output cũ và thêm output mới. |
| Đã có `fa26-nomad`, sau đó mới chạy thêm một phần còn thiếu | Chạy lại 01a với Input: `fa26-nomad` đang có + output phần mới (hoặc lại mọi output stage). 01a tạo version mới đủ phần. Rồi chọn bản mới nhất của `fa26-nomad` trong Input của 01b, 01c, 02–06. |
| Phải stage lại một phần (vd. lần chạy đó lỗi) | Bộ đang dùng cách dự phòng mục 5.9: làm theo mục 5.9, thao tác 6. Còn lại: chạy lại phần đó ở notebook mới. Rồi chạy 01a với **mọi output stage**, **bỏ output cũ của phần đó**. Không đưa dataset đã gộp cũ vào Input, vì nó còn chứa bản cũ. Rồi chọn bản mới nhất của dataset đó trong Input của 01b, 01c, 02–06. Vì vậy **không xoá các notebook stage trên Kaggle** cho tới khi xong đồ án. Phần NOMAD từng stage trên Colab (dataset tạm đã xoá) không còn ở output stage nào: phải stage lại phần đó trên Colab (mục 5.10) và thêm dataset tạm mới vào Input. Stage lại trên Colab đúng khoảng actor cũ mà dataset tạm cũ còn: cell 9 thêm version mới vào chính dataset đó, chỉ cần chọn bản mới nhất của nó trong Input. |
| 01a hoặc 01b báo `có ở nhiều chỗ trong Input` | Hai bản **khác nhau** cùng làm một video/actor. Dòng lỗi ghi tên phần và đường dẫn của từng bản: bỏ bản cũ khỏi Input. |
| Có bản code `fa26_common.py` mới | New Version `fa26ai71-code`, chọn bản mới trong Input của notebook. Chỉ stage lại khi notebook báo `được stage bằng bản code cũ`. |
| Gần hết hạn mức 200 GB dataset Private | Xoá dataset không dùng nữa (trang dataset → **Settings** → **Delete**): dataset thử nghiệm, và các dataset tạm 01a đã gộp (01a in tên ở dòng `Đã gộp N dataset phần tạm vào …`) sau khi 01b in `TẤT CẢ ĐẠT` với Input là dataset gộp. **Không xoá** dataset phần của bộ đang dùng cách dự phòng mục 5.9 (kể cả dataset tạm Colab): bộ đó không có dataset gộp, chúng là bản dữ liệu duy nhất. 01a không xoá version cũ, vì cờ xoá của Kaggle CLI xoá ngay trong lần tải lên, kể cả khi version mới thiếu file. Version cũ có bị tính vào hạn mức hay không thì chưa kiểm tra được. |

### 5.9 Cách dự phòng: dùng thẳng các dataset phần (khi 01a không đăng được)

Chỉ dùng khi 01a **vẫn** không đăng được một bộ sau khi đã sửa theo dòng `LỖI`:
- `Token Kaggle không dùng được`, hoặc Kaggle từ chối tạo dataset, dù đã tạo token mới, sửa secret, bật Internet (mục 11.3);
- `Ổ tạm của phiên chỉ còn … GB` (01a cần cùng chỗ trống dù Input là gì, nên chạy lại không giúp).

Chỉ làm cho **bộ bị lỗi**. Bộ kia 01a đã đăng (`ready`) thì giữ nguyên dataset gộp của nó, không tạo dataset phần cho bộ đó.

1. Với mỗi lần chạy stage **của bộ bị lỗi**: mở bản đã chạy → tab **Output** → **Create Dataset** → tên = tên phần in ở cuối log (vd. `fa26-nomad-a001-034`, `fa26-forestpersons-p0`) → **Private** → tạo. Chờ trang dataset hết báo đang xử lý. Phần NOMAD stage trên Colab đã có dataset tạm (mục 5.10): dataset tạm đó chính là dataset phần, không tạo thêm.
2. Dùng thẳng các dataset phần: trong Input của 01b, 01c, 02–06, thêm **đủ mọi dataset phần** của bộ đó thay cho `fa26-forestpersons` hoặc `fa26-nomad`. Mọi notebook tự gộp các phần khi đọc và kiểm tra đủ, không trùng như với dataset gộp. Nếu lần 01a lỗi (`Đăng … chưa thành công`) đã kịp tạo `fa26-nomad`/`fa26-forestpersons` của bộ đó: version mới nhất của nó có thể thiếu phần, nên không đưa nó vào Input nào cho tới khi thao tác 5 in `XONG` (lần đó tạo version đủ phần).
3. **Không xoá** các dataset phần này (kể cả dataset tạm Colab): bộ đó không có dataset gộp, nên chúng là bản dữ liệu duy nhất trên Kaggle. Ghi vào báo cáo: dữ liệu bộ đó nằm ở N dataset phần, tên từng dataset.
4. Không trộn: Input của một notebook chỉ có **hoặc** dataset đã gộp **hoặc** các dataset phần của cùng một bộ. Bản y hệt thì code tự bỏ; bản khác nhau thì dừng với lỗi `có ở nhiều chỗ trong Input`.
5. Về sau 01a đăng được (vd. lỗi token đã hết): chạy 01a với Input = `fa26ai71-code` + **mọi dataset phần** của bộ đó (kể cả dataset tạm Colab; 01a chỉ in tên các dataset có trong Input của nó), và ở cell 3 đặt `SOURCES = ["nomad"]` (hoặc `["fp"]`): chỉ bộ đó, vì Input không có dữ liệu bộ kia. Khi 01a in `XONG`: trong Input của 01b, 01c, 02–06 thay mọi dataset phần của bộ đó bằng dataset gộp (bản mới nhất). Khi 01b in `TẤT CẢ ĐẠT` với Input là dataset gộp: xoá đúng các dataset 01a in ở dòng `Đã gộp N dataset phần tạm vào …`.
6. Phải stage lại một phần của bộ đang dùng cách này: tạo dataset phần mới từ Output lần chạy mới, đặt tên khác (vd. thêm `-r2`), dùng nó **thay** dataset phần cũ của đúng phần đó trong Input của 01b–06 (giữ cả hai trong Input sẽ dừng với lỗi `có ở nhiều chỗ trong Input`). Khi 01b in `TẤT CẢ ĐẠT` với dataset phần mới, xoá dataset phần cũ đó (chỉ nó). Phần NOMAD stage lại trên Colab: cell 9 tự tải lên; xong đủ đúng khoảng actor cũ thì tên trùng dataset cũ và cell 9 thêm **version mới vào chính dataset đó** (kagglehub không tạo dataset thứ hai): không xoá gì, chỉ chọn bản mới nhất của nó trong Input của 01b–06 rồi chạy lại 01b. Tên khác (lần đó chỉ xong một phần khoảng actor): làm như câu đầu.

### 5.10 Cách dự phòng cho NOMAD: Google Colab (khi Drive API bị chặn trên Kaggle)

Colab miễn phí **không chạy nền**: phải giữ tab mở và máy không ngủ. Một phiên tối đa 12 giờ; thời gian bị ngắt khi rảnh Google không công bố. Mỗi lần chỉ nên làm 5–10 actor; trên Colab notebook tự dừng gọn trước 6 giờ.

1. Mở link thư mục NOMAD của tác giả → **Add shortcut to Drive** (thêm lối tắt vào My Drive, không tốn dung lượng).
2. Chép `fa26_common.py` và `fa26_label_fixes.json` (đúng bản dùng chung) vào thư mục `My Drive/fa26ai71-code/`.
3. Mở `01_stage_nomad.ipynb` trên Colab (**File → Upload notebook**).
4. Biểu tượng chìa khoá (**Secrets**) ở thanh trái → **Add new secret**: `KAGGLE_API_TOKEN` (mục 3.2) và `KAGGLE_USERNAME` (tên tài khoản Kaggle) → bật **Notebook access** cho cả hai.
5. Cell 4: `SOURCE = "mount"`, `RAW_ROOT` = đường dẫn lối tắt NOMAD (vd. `/content/drive/MyDrive/NOMAD`), `ACTORS` = khoảng nhỏ (vd. `"18-25"`), `KAGGLE_USER` nếu không thêm secret `KAGGLE_USERNAME`.
6. **Runtime → Run all**, cho phép gắn Google Drive khi được hỏi. Giữ tab mở.
7. Cell 9 đẩy output lên Kaggle thành **dataset tạm** (Private) bằng `kagglehub`, tên là tên phần (vd. `fa26-nomad-a018-025`).
8. Colab dừng sớm (cell 8 in `2) Chạy phần còn thiếu trên Colab: …`): trước hết chờ cell 9 in `Đã tải lên dataset tạm`. Cell 9 lỗi thì sửa theo dòng lỗi rồi chạy lại riêng cell 9; chưa tải lên được thì **không** ngắt hay xoá runtime, vì output lần đó chỉ nằm trên máy Colab. Rồi sửa `ACTORS` ở cell 4 đúng chuỗi được in → **Runtime → Run all**. Mỗi khoảng `ACTORS` ghi vào thư mục riêng (`/content/fa26-nomad-a…`). Dòng `2)` in số giờ phiên Colab đã chạy; gần 6 giờ thì (sau khi cell 9 đã tải lên) **Runtime → Disconnect and delete runtime** rồi mới Run all. Mỗi lần chạy tạo thêm một dataset tạm. Không actor nào xong thì cell 9 không có gì để tải lên: sửa `ACTORS` rồi Run all luôn. Tải lên mãi không được: chép thư mục output sang Drive (ô code mới: `!cp -r /content/fa26-nomad-a… /content/drive/MyDrive/`) rồi mới ngắt runtime; về sau, ở phiên Colab mới, chạy lần lượt cell 1–4 (đúng `ACTORS` của lần đó), thêm một ô code `OUT = Path("/content/drive/MyDrive/fa26-nomad-a…"); meta = C.load_json(OUT / "STAGED.json"); DATASET_NAME = meta["dataset_name"]` và chạy nó, rồi chạy cell 9.
9. Thêm **mọi** dataset tạm vào Input của 01a, cùng output các notebook stage NOMAD trên Kaggle (mục 5.4). 01a gộp chúng vào `fa26-nomad` và cuối log in tên các dataset tạm.
10. Chỉ xoá dataset tạm khi 01a in tên nó ở dòng `Đã gộp N dataset phần tạm vào fa26-nomad: …` **và** 01b in `TẤT CẢ ĐẠT` với Input là `fa26-nomad`. Nếu NOMAD phải dùng cách dự phòng mục 5.9 (không có `fa26-nomad`): **giữ** dataset tạm, nó là một dataset phần. Về sau nếu phải stage lại một phần NOMAD bất kỳ thì phải stage lại cả phần Colab này (mục 5.8), vì nó chỉ còn nằm trong `fa26-nomad`.

### 5.11 Cách dự phòng khi file nhãn NOMAD hết lượt tải (lỗi `downloadQuotaExceeded` ở file `.json`)

Google giới hạn số lượt tải mỗi ngày của **từng file** trên Drive công khai. `annotations/annotations.json` của NOMAD được rất nhiều người tải nên hay bị khoá; khi đó cả 3 notebook NOMAD dừng ở cell 5. Không cần đợi, làm một lần:

1. Đăng nhập Google trên trình duyệt, mở thư mục NOMAD của tác giả (https://drive.google.com/drive/folders/1zRiOzedR-PzO1bps5I1vb6jtVoQHFWzg) → thư mục `annotations`.
2. Với từng file `annotations.json`, `metadata.json`, `activityLabels.json`, `activityLabels_waterRoutine.json`: chuột phải → **Make a copy** (Tạo bản sao). Bản sao nằm trong **My Drive**, tên dạng `Copy of annotations.json`; giữ nguyên tên cũng được.
3. Trong **My Drive**: chọn 4 bản sao → chuột phải → **Download**. Nếu Google gói thành file `.zip` thì giải nén ra 4 file `.json`.
4. Kaggle → **Datasets → New Dataset** → kéo 4 file `.json` vào → tên `nomad-annotations` → để **Private** → **Create**.
5. Ở mỗi notebook NOMAD: **Add Input** → `nomad-annotations` (giữ cả `fa26ai71-code`) → chạy lại. Cell 5 phải in dòng `Dùng bản trong Input (md5 khớp Drive) thay vì tải: [...]`.

Notebook so md5 từng file trong Input với file trên Drive: chỉ bản sao giống hệt mới được dùng; file khác hoặc hỏng bị bỏ qua và lỗi cũ hiện lại. Ảnh vẫn tải từ Drive như cũ. Nếu Google không cho **Make a copy** khi file đang bị khoá thì đợi vài giờ (tới 24 giờ) rồi tải thẳng file gốc ở bước 2. Bước 1–4 chưa được thử trên Drive thật.

### 5.12 Cách dự phòng khi ảnh NOMAD bị khoá lượt tải kéo dài: Colab tải qua bản sao

Nếu Drive của nhóm còn 300 GB trống, dùng mục 5.13 thay cho mục này: chép một lần rồi chạy nền trên Kaggle, không phải giữ tab Colab hàng chục giờ.

Dùng khi notebook 01 trên Kaggle dừng ngay actor đầu với `File đã hết lượt tải trong ngày …` và đợi khoảng 24 giờ chạy lại vẫn bị. Khi đó Google đang khoá lượt tải của chính các file ảnh gốc, chờ thêm có thể không hết vì nhiều người cùng tải bộ này. Cách này chạy trên **Colab**, đăng nhập bằng tài khoản Google của nhóm. Với từng ảnh, notebook:

1. tạo một **bản sao** trong My Drive (thư mục tạm `fa26_nomad_tmp_copies`);
2. tải bản sao đó về máy Colab;
3. **xoá hẳn** bản sao (không qua Thùng rác).

Bản sao là file mới của tài khoản mình nên không dùng chung lượt tải với file gốc. Cùng lúc chỉ có khoảng 8 bản sao (vài chục MB) nằm trong Drive. File nhãn `.json` cũng đi đường này, nên không cần mục 5.11.

Làm giống mục 5.10, chỉ khác các chỗ sau:
- Bỏ thao tác 1 (không cần lối tắt NOMAD).
- My Drive cần còn trống ít nhất 1 GB.
- Ở thao tác 5, cell 4 điền `SOURCE = "copy"`, `ACTORS` = khoảng nhỏ (5–10 actor, vd. `"1-8"`), `KAGGLE_USER` như mục 5.10; không cần `RAW_ROOT`.
- Ở thao tác 6, Colab hỏi đăng nhập **hai lần**: lần đầu ở cell 2 (gắn Drive), lần sau ở cell 4 (cho notebook dùng Google Drive). Cả hai lần chọn đúng tài khoản Google rồi bấm **Allow**.
- Cell 5 vẫn in số ảnh và dung lượng như trên Kaggle. Cell 6 in tiến độ từng actor.

Cách này chậm hơn tải thẳng: mỗi ảnh tốn ba lệnh gửi Google (tạo bản sao, tải, xoá). Google cũng giới hạn mỗi tài khoản tải lên và sao chép tối đa 750 GB mỗi ngày; cả bộ ảnh khoảng 280 GB. Vì vậy mỗi lần chỉ chạy một tab Colab cho một khoảng `ACTORS`.

Lỗi riêng của cách này (cell 4–6):
- `Google từ chối đăng nhập`: chạy lại cell 4, đăng nhập lại, rồi chạy cell 5 trở đi.
- `Google Drive của tài khoản đang chạy đã đầy`: xoá bớt file trong My Drive, dọn Thùng rác, rồi chạy lại.
- `Bản sao cũng hết lượt tải` hoặc `Google không cho tạo bản sao`: cách này không dùng được lúc đó. Đợi vài giờ rồi chạy lại; vẫn bị thì nhóm liên hệ tác giả NOMAD xin link tải khác.
- Colab bị ngắt giữa chừng: thư mục `fa26_nomad_tmp_copies` có thể còn trong My Drive. Lần chạy sau notebook tự xoá nó; xoá tay cũng được.

**Chưa thử trên Drive thật.** Notebook mới chạy thử trên Drive giả lập: ảnh gốc bị khoá, tải qua bản sao, ảnh và nhãn ra giống hệt lần tải thẳng, không sót bản sao nào. Chưa kiểm chứng được Google có cho tạo bản sao file đang bị khoá lượt tải hay không. Lần đầu nên chạy thử `ACTORS = "1"` và xem cell 6 in dòng `[1/1] actor 1: … ảnh` trước khi chạy khoảng lớn.

### 5.13 Cách dự phòng khi ảnh NOMAD bị khoá lượt tải kéo dài: chép NOMAD sang Drive của nhóm (nên dùng nếu Drive còn 300 GB)

Dùng khi notebook 01 trên Kaggle dừng ngay actor đầu với `File đã hết lượt tải trong ngày …` và đợi khoảng 24 giờ vẫn bị. Ý tưởng: chép một lần cả bộ ảnh vào Drive của một thành viên (chép ngay trên Google, không tải về máy), rồi 3 notebook 01 trên Kaggle tải từ **bản chép** thay cho Drive tác giả. Bản chép là file của nhóm, không dùng chung lượt tải với những người khác đang tải NOMAD. Phần còn lại (01, 01a, 01b) giữ nguyên, vẫn chạy nền trên Kaggle.

Cần: một tài khoản Google còn trống ít nhất **300 GB** trên Drive (cả bộ khoảng 280 GB); Google Colab (bản miễn phí đủ, không cần GPU).

**Phần 1, trên Colab (notebook `01pre_copy_nomad_colab.ipynb`):**
1. Chép `fa26_common.py` (bản mới nhất) vào `My Drive/fa26ai71-code/` của tài khoản có 300 GB trống.
2. Mở https://colab.research.google.com → **File → Upload notebook** → chọn `01pre_copy_nomad_colab.ipynb`.
3. Giữ `ACTORS = "1"` ở cell 2 (thử 1 actor trước) → **Runtime → Run all**.
4. Cell 1 hỏi gắn Google Drive, cell 3 hỏi đăng nhập Google: cả hai lần chọn **đúng tài khoản có 300 GB trống** → **Allow**.
5. Cell 4 in `XONG. Link thư mục chép: …` và `Thử xong 1.` → cách này dùng được. Báo `Google không cho tạo bản sao`: cách này không dùng được, xem cuối mục.
6. Sửa `ACTORS = ""` ở cell 2 → chạy lại cell 2 rồi cell 4. Cell 4 in tiến độ mỗi phút (số file, GB, thời gian còn lại dự kiến). **Giữ tab mở**, máy không ngủ.
7. Bị ngắt (mất mạng, Colab ngắt khi rảnh) hoặc in `DỪNG GỌN vì gần hết 11 giờ`: mở lại notebook, **Runtime → Run all** (vẫn `ACTORS = ""`). Notebook chỉ chép phần còn thiếu, so từng file theo md5; bản chép dở hoặc trùng tự bị xoá.
8. Khi cell 4 in `XONG` và 3 dòng `Việc tiếp theo`: mở link thư mục chép → **Share (Chia sẻ)** → **General access**: **Anyone with the link**, quyền **Viewer** → **Done**. API key trên Kaggle chỉ đọc được thư mục chia sẻ kiểu này.

**Phần 2, trên Kaggle (3 notebook 01 như mục 5.1, chỉ khác một dòng):**
9. Tạo 3 notebook 01 **mới** (import lại `01_stage_nomad.ipynb`), secret `GDRIVE_API_KEY`, Input `fa26ai71-code` bản mới nhất.
10. Ở cell 4 mỗi notebook: `DRIVE_FOLDER = "<link thư mục chép>"` (dán nguyên link in ở bước 8), `SOURCE = "drive"`, `ACTORS` = `"1-34"`, `"35-67"`, `"68-100"`.
11. **Save Version → Save & Run All**. Cell 4 phải in `Đọc ảnh từ: bản chép của nhóm`, cell 5 phải in `43325 ảnh (bài báo: 42.825)` (ảnh có nhãn là 42.825, khoảng 500 ảnh còn lại là ảnh true-negative không có trong `annotations.json`). Rồi làm tiếp mục 5.3, 5.4 (01a), 5.5 (01b) như bình thường.

**Sau khi xong:** khi 01b in `TẤT CẢ ĐẠT` với Input là `fa26-nomad`, vào thư mục chép → Share → General access: **Restricted** (hoặc xoá thư mục để lấy lại 280 GB, nhớ dọn Thùng rác). Giữ lại thì sau này stage lại một phần không cần chép lại. Không đưa link thư mục chép ra ngoài nhóm: NOMAD là dữ liệu của tác giả.

**Lưu ý:**
- Google giới hạn mỗi tài khoản tải lên và sao chép tối đa 750 GB mỗi ngày, nên chép cả bộ (khoảng 280 GB) nằm trong giới hạn. Không chạy hai notebook 01pre cùng lúc.
- Tốc độ chép phụ thuộc giới hạn ghi của Google Drive cho mỗi tài khoản, chưa đo được: xem dòng tiến độ ở cell 4.
- Bản chép giữ nguyên tên và md5 từng file, nên dữ liệu stage từ bản chép giống hệt stage từ Drive tác giả; 01a, 01b không cần biết nguồn.
- **Đã chạy trên Drive thật (nhóm, tháng 10/2026):** Google cho chép các file NOMAD đang bị khoá lượt tải; chép được khoảng 278 file mỗi phút; tới khoảng 39.500 file thì Google báo `userRateLimitExceeded` (giới hạn số lệnh chép của tài khoản, đoán là theo ngày), đợi rồi chạy lại cell 4 thì chép nốt và in `XONG`. Bước đọc bản chép bằng API key trên Kaggle mới chạy trên Drive giả lập (nhãn và ảnh giống hệt khi tải thẳng); lần chạy thật đầu tiên xem cell 5 như bước 11.

## 6. Train và đo (notebook 02–06)

Mọi notebook 02–05: Accelerator **GPU T4 x2**, Internet **On**, Secrets `WANDB_API_KEY` (+ `WANDB_ENTITY`). Input theo bảng:

| `DATASET` | Input |
|---|---|
| `"fp"` | `fa26ai71-code` + `fa26-forestpersons` |
| `"nomad"` | `fa26ai71-code` + `fa26-nomad` |
| `"joint"` (chỉ 03–05) | `fa26ai71-code` + `fa26-joint` + `fa26-forestpersons` + `fa26-nomad` |

Cách dự phòng mục 5.9: thay `fa26-forestpersons` hoặc `fa26-nomad` bằng **đủ mọi dataset phần** của bộ đó.

| Bước | Notebook | Làm gì |
|---|---|---|
| 1 | 02 với `DATASET = "fp"`, rồi `"nomad"` | Sửa dòng `DATASET = os.environ.get("FA26_DATASET", "fp")` ở cell 4. Nên tạo 2 notebook riêng (`02-fp`, `02-nomad`). |
| 2 | 03, 04, 05 với `TIMING_RUN = True` | Mỗi model chạy thử 1 epoch (Faster R-CNN: 400 vòng) để biết số giờ GPU thật ở cỡ ảnh 1280. Ghi số này vào báo cáo. |
| 3 | 03, 04, 05 với `TIMING_RUN = False`, `DATASET = "fp"`, `"nomad"`, rồi `"joint"` | Train quá 12 giờ thì notebook tự dừng khi phiên đã chạy `TRAIN_HOURS` giờ (10,5 giờ; bộ gộp 10 giờ vì cuối phiên đo hai tập test), checkpoint đã ở wandb. Chỉ cần **Save & Run All lần nữa**: notebook tự tải checkpoint, train tiếp đúng epoch đang dở, nối vào cùng run wandb. Train xong thì cùng lần chạy đó đo trên test và lưu model. Bộ gộp đo riêng trên test FP và test NOMAD (`eval-fp-…-joint`, `eval-nomad-…-joint`). |
| 4 (tuỳ chọn) | 02 với `DATASET = "nomad"`, `RUN_CROSS = True` | Model đã fine-tune trên ForestPersons đo thẳng trên NOMAD. |
| 5 | 06 | Accelerator **None**. Input: `fa26ai71-code` + `fa26-forestpersons` + `fa26-nomad` (cách dự phòng mục 5.9: đủ mọi dataset phần của bộ đó; **bắt buộc**: 06 tính lại kết quả cũ theo nhãn test hiện tại và dừng nếu thiếu dataset của bộ đã có kết quả). Kết quả ở tab *Output* `summary/` và run wandb `summary`. |

**Giờ GPU.** Chạy lần lượt từng cặp dataset–model; checkpoint nằm trên wandb nên phiên sau nối tiếp phiên trước. **Không chạy cùng lúc hai phiên cho cùng một cặp dataset–model**, vì hai phiên sẽ ghi đè checkpoint của nhau.

Số giờ GPU cho mỗi model ở cỡ ảnh 1280: **[TBD — điền sau bước 2]**.

## 7. wandb lưu gì, ở đâu

Project **`FA26AI71-baseline-result`** (quyền xem Team hoặc Restricted, mục 3.5). Mỗi cặp dataset–model là một *group* (`fp-yolo26s`, `nomad-frcnn`, `joint-rfdetr_s`, …). `{ds}` dưới đây là `fp`, `nomad` hoặc `joint`; kết quả test luôn mang tên bộ **test** (`fp` hoặc `nomad`).

**Tạo dữ liệu (00, 01, 01a, 01b, 01c).** Có secret `WANDB_API_KEY` thì mỗi notebook là một run. Không có secret thì notebook in `wandb: chưa có secret WANDB_API_KEY …`; wandb lỗi (key sai, mất mạng) thì in `Bỏ qua wandb (…)`. Cả hai trường hợp dữ liệu vẫn tạo bình thường. Cuối lần chạy notebook chờ wandb đồng bộ tối đa 10 phút rồi đi tiếp. Log của wandb để ngoài `/kaggle/working`, không lọt vào output.

| Run (job type, group) | Nội dung |
|---|---|
| `fp-stage-p{PART_INDEX}[-v{VIDEOS}]` (`stage`, `fp-data`) | Sau mỗi video một điểm trên biểu đồ (trục ngang là giờ đã chạy): `stage/videos_done`, `stage/images_done`, `stage/output_gb`, `stage/images_per_min`, `stage/skipped_images`, `stage/eta_hours`. Cuối lần chạy: tóm tắt `status` (xong / dừng sớm / không video nào xong), `stopped`, `next_run` (chuỗi `VIDEOS` cần chạy tiếp), số ảnh và box mỗi split, md5 các file nhãn; bảng sửa nhãn, ảnh theo video, ảnh bị bỏ; ảnh minh hoạ. Lỗi làm notebook dừng: run hiện *failed*. Kaggle dừng cứng phiên: run hiện *crashed*, biểu đồ giữ tới điểm cuối. |
| `nomad-stage-a{ACTORS}` (`stage`, `nomad-data`) | Như trên, mỗi actor một điểm, thêm `stage/drive_mb_s` (tốc độ tải Drive); `next_run` là chuỗi `ACTORS`. |
| `merge-fp`, `merge-nomad` (`merge`, `fp-data`/`nomad-data`) | Notebook 01a: bảng các phần đã gộp (tên, file zip, GB, số file, video/actor), link và trạng thái dataset trên Kaggle. |
| `check-datasets` (`check`, `data-check`) | Notebook 01b: trạng thái từng bộ, số ảnh, md5 nhãn test, tỉ lệ ảnh mất vì nhãn; bảng sửa nhãn, bảng dataset và phạm vi video/actor, bảng đối chiếu báo cáo rà soát FP. Run *failed* nếu 01b chưa đạt. |
| `joint-build` (`joint-build`, `joint-data`) | Notebook 01c: số ảnh mỗi nguồn, kết quả kiểm tra quy ước box, md5 nhãn train/val gộp và md5 nhãn test của từng bộ. |

| Artifact (loại) | Nội dung |
|---|---|
| tên phần, vd. `fa26-forestpersons-p0`, `fa26-nomad-a001-034` (`dataset-meta`) | Bằng chứng của một lần stage: `STAGED.json`, `label_fix_log.json`, `label_review/events.csv`, tiến độ, ảnh minh hoạ thu nhỏ có vẽ box (tối đa 13 ảnh, không chứa bộ ảnh); NOMAD thêm danh sách file Drive, cách chia actor, danh sách ảnh SAHI. |
| `fa26-forestpersons`, `fa26-nomad` (`dataset-meta`) | `MERGED.json` của 01a; nối với artifact các phần đã gộp. |
| `data-check` (`data-check`) | `check_report.json` và `fp_audit_reconcile.csv` của 01b. |
| `fa26-joint` (`dataset-meta`) | `JOINT.json` của 01c. |

**Lineage.** Các run kiểm tra, train và đánh giá ghi là đã dùng artifact của dataset nó đọc (`fa26-forestpersons`, `fa26-nomad`, `fa26-joint`); `merge-…` nối dataset gộp với các phần. Trên wandb mở artifact → tab *Lineage* để thấy kết quả nào đến từ dữ liệu nào. Dataset tạo khi chưa bật wandb thì không có artifact để nối: bỏ qua, không lỗi.

**Train và đánh giá (02–06).**

| Run (job type) | Nội dung |
|---|---|
| `{ds}-{model}-train` (`train`) | Loss, lr, mAP val theo epoch. YOLO thêm đường PR, ma trận nhầm lẫn, ảnh dự đoán val. Một run duy nhất dù train qua nhiều phiên. |
| `{ds}-{model}-baseline` (`baseline-eval`) | Metric test (AP, AP50, AP75, AR100), bảng và biểu đồ AP50 theo mức che khuất, tư thế (FP), độ cao và 10 mức che khuất gốc (NOMAD), tốc độ suy luận, md5 nhãn test, tỉ lệ box gần trùng. |
| `{ds}-{model}-result` (`result-eval`) | Như trên, cho model đã fine-tune, kèm cấu hình train và md5 nhãn train/val đã dùng. |
| `fp-{model}-joint`, `nomad-{model}-joint` (`joint-eval`) | Model train trên bộ gộp, đo riêng trên test FP và test NOMAD (group `joint-{model}`). |
| `summary` (`summary`) | Bảng 1, 2, 3, bảng che khuất/tư thế, bảng NOMAD theo 10 mức gốc, biểu đồ, khoảng tin cậy. |

| Artifact | Nội dung |
|---|---|
| `ckpt-{ds}-{model}:latest` | Checkpoint để train tiếp (last + best), metadata có `label_md5`. Chỉ giữ 2 bản. |
| `model-{ds}-{model}:best` | Trọng số tốt nhất (chọn theo val) sau khi train xong. |
| `eval-{test}-{model}-{phase}` | `phase` = `baseline`, `result`, `fp2nomad` hoặc `joint`. File dự đoán, metric JSON (có `gt_md5` của nhãn test), biểu đồ. |
| `summary-tables` | CSV, Markdown, PNG cho báo cáo. |

Bản sao cục bộ của mọi kết quả nằm trong `/kaggle/working/results/` (tab *Output* của phiên).

## 8. Nhãn chung cho hai bộ và sửa nhãn lỗi

### 8.1 Một kiểu nhãn, một kiểu output, một cỡ ảnh
Sau khi stage, ForestPersons và NOMAD có **cùng bộ trường** (`LABEL_SCHEMA = 1`), cùng định dạng COCO, cùng lớp duy nhất `person` (id 1), cùng cỡ ảnh.

| | Trường |
|---|---|
| Ảnh | `id, file_name, width, height` (ảnh đã thu nhỏ), `orig_width, orig_height` (ảnh gốc), `source` (`fp`/`nomad`), `seq` (video FP / actor NOMAD), `split`, `distance_m` (NOMAD), `actor` (NOMAD), `tn` (ảnh không có người, NOMAD), `location, weather, season` |
| Box | `id, image_id, category_id, bbox, area, iscrowd, vis` (thang chung), `vis_alt` (cách gộp thứ hai, NOMAD), `vis_raw` (giá trị gốc; với NOMAD, `vis` và `vis_alt` luôn được tính lại từ `vis_raw` mỗi lần đọc nhãn), `pose` (FP), `src_id` (id box trong file nhãn gốc), `fix` (các quy tắc đã sửa box này) |

- **Cỡ ảnh:** cả hai bộ thu nhỏ về cạnh dài **1280** (FP 1920×1080 → 1280×720, NOMAD 5472×3078 → 1280×720), và cả 3 model dùng đầu vào 1280 ở cả hai bộ (YOLO `imgsz`, RF-DETR `resolution`, Faster R-CNN `min_size = max_size`). Các notebook dừng nếu một dataset có cỡ khác. Đánh giá luôn trên toạ độ ảnh gốc (`test_eval.json`).
- **Che khuất:** thang chung là 4 mức của ForestPersons (§3.2 bài FP, không có ngưỡng số): 20 che nặng, gần như không nhận ra; 40 che một phần, vẫn nhận ra; 70 che ít, thấy rõ phần lớn cơ thể; 100 không bị che. Mức NOMAD 10…100 là cận trên khoảng 10 điểm của **tổng điểm bộ phận cơ thể nhìn thấy** (§4.4.1 và Hình 4 bài NOMAD: đầu 6, thân 14, cánh tay trên 8, cẳng tay 6, bàn tay 4, đùi 10, cẳng chân 8, bàn chân 4; bộ phận thấy dưới nửa được nửa điểm), nên tổng điểm luôn ≥ phần thật sự nhìn thấy. NOMAD không gộp mức; cách gộp 4 mức là **quy ước của nhóm**: `vis` lấy điểm giữa khoảng (mức − 5) rồi gán mức FP gần nhất, cách đều thì lấy mức thấp: 10–30 → 20, 40–60 → 40, 70–90 → 70, 100 → 100. `vis_alt` chỉ khác ở hai mức còn tranh cãi (30 → 40, 60 → 70) để kiểm tra độ nhạy (wandb ghi `test/vis_alt…`). Kết quả NOMAD còn ghi **AP theo 10 mức gốc**, tổng và theo từng độ cao (`test/visraw…`, bảng `nomad_ap_theo_10_muc_goc` ở 06), không phụ thuộc cách gộp.
- **Tư thế:** chỉ ForestPersons có (`standing/sitting/lying`); NOMAD để trống.

### 8.2 Quy tắc sửa nhãn tự động
Code trong `fa26_common.py` sửa nhãn, không phải sửa tay. Nguyên tắc: **chỉ xoá box khi chắc là trùng**; không chắc thì biến box thành **vùng bỏ qua khi đo** (`iscrowd = 1`: dự đoán trùng vùng này không được tính đúng cũng không bị tính sai; ảnh có vùng này không dùng để train), hoặc chỉ ghi **nghi vấn** để người xem lại. Mọi thay đổi được ghi từng box (trước/sau) trong `label_fix_log.json` và `label_review/events.csv`, có ảnh minh hoạ trong `label_review/`.

| Nhóm | Quy tắc | Làm gì |
|---|---|---|
| Lúc stage | `cat`, `dangling`, `missing_file`, `bad_image`, `size_mismatch`, `rescale`, `dup_id`, `dup_id_ambiguous` | Box không phải người, box trỏ tới ảnh không có, ảnh thiếu file/hỏng, kích thước trong nhãn khác ảnh thật (cùng tỉ lệ thì co box theo, khác tỉ lệ thì bỏ ảnh), id trùng (cấp id mới; không biết box thuộc ảnh nào thì bỏ ảnh). Ảnh trong nhãn không có file quá max(10, 0,5 %) thì dừng ngay từ đầu (thường do tên file lệch quy ước) |
| Hình học | `geom`, `outside`, `clip`, `tiny` | Box hỏng hoặc ngoài ảnh bị bỏ, box tràn mép bị cắt theo khung ảnh, box có cạnh dưới 2 px ảnh gốc hoặc dưới 1 px ảnh 1280 bị bỏ (FP) |
| | `tiny_ignore` (NOMAD) | Box actor quá nhỏ như trên (NOMAD: dưới khoảng 4,3 px ảnh gốc; gần hết là mức che 10, actor gần như bị che hết): **không bỏ** mà thành vùng bỏ qua, vì actor vẫn có trong ảnh; ảnh vẫn ở val/test, không dùng để train |
| | `actor_mix` (NOMAD) | Khung hình `metadata.json` ghi là có actor khác (`Actor006_a90` f0420–f0985 có Actor010; actor 6 ở test, actor 10 ở val): bỏ ảnh, để không actor nào xuất hiện ở hai split |
| **Hai box một người** | `dup` | Hai box IoU ≥ 0,95, hoặc ≥ 0,8 cùng tư thế và che khuất lệch ≤ 1 mức: giữ box đầu, bỏ box sau |
| | `dup_conflict` | IoU ≥ 0,8 nhưng khác tư thế hoặc che khuất lệch ≥ 2 mức (có thể là hai người đứng sát): box sau thành vùng bỏ qua |
| | `nested_ignore` | Box bộ phận nằm gọn trong box cả người (FP: cùng tư thế, cỡ gần bằng hoặc chung ≥ 2 cạnh; NOMAD: mọi box lồng trong box actor, trừ khi box ngoài quá 8 lần cỡ actor): thành vùng bỏ qua |
| | `merge_parts` (NOMAD) | Actor bị cành cây cắt thành hai mảnh sát nhau, mỗi mảnh nhỏ hơn cỡ actor thường gặp, gộp lại vừa cỡ: gộp thành một box |
| **Trùng kết quả** | `dup_image`, `dup_image_conflict` | Một file ảnh có nhiều mục trong nhãn (bị đo hai lần): giữ một mục; box của mục bỏ đi khớp box của mục giữ lại (IoU ≥ 0,5) thì bỏ, không khớp thì thành vùng bỏ qua. Mục giữ lại không có box: dùng box của mục trùng có nhiều box nhất |
| **Lỗi chưa xác định hết** | `multi_person` (NOMAD) | Có thêm người thật cỡ như actor và các box không chồng nhau (IoU < 0,5): giữ cả, ghi lại |
| | `ambiguous_ignore` (NOMAD) | Nhiều box không gộp được và không đều cỡ người, hoặc hai box cỡ actor chồng nhau (IoU ≥ 0,5: có thể là một người vẽ hai lần), hoặc box cỡ actor nằm trong một box quá 8 lần cỡ actor: các box đó thành vùng bỏ qua; ảnh vẫn ở test, không dùng để train |
| | `exclude_nobox` (NOMAD) | Khung hình không có box nào dù mọi khung đều có actor: bỏ ảnh |
| | `suspect_nested`, `suspect_overlap`, `suspect_split`, `suspect_empty` (FP: ảnh không có box, giữ làm ảnh âm) | Nghi vấn (box nhỏ trong box lớn nhưng có thể là người khác; hai box chồng IoU 0,5–0,8; hai box như hai mảnh một người ở FP): **không sửa**, chỉ ghi để xem lại |
| Thiếu thông tin | `vis_missing`, `pose_missing` | Giữ box, không tính vào AP theo mức che khuất / tư thế |

"Cỡ actor thường gặp" của NOMAD = trung vị diện tích box ở các khung hình chỉ có một box, cùng actor, cùng độ cao. Tham số nằm ở `FIX_PARAMS`, mô tả ở `FIX_RULES`; đổi quy tắc của bộ nào thì tăng số của bộ đó trong `LABEL_FIX_VERSIONS`.

### 8.3 Code chịu trách nhiệm thế nào
- **Nhãn gốc không mất:** mỗi lần stage ghi `annotations/raw_{split}.json` (chưa sửa) trước, rồi mới sửa. Lỗi ở bước sửa không làm hỏng lần stage.
- **Mọi notebook tính lại nhãn sạch từ nhãn gốc bằng cùng một code** (`Staged.labels()`): sửa quy tắc hoặc thêm sửa tay không cần stage lại, không cần chạy lại 01a. Sửa từng phần (FP 2 phần, NOMAD 3 lần chạy) cho kết quả giống hệt sửa cả bộ, đã thử.
- **Hậu kiểm** (`validate_labels`) chạy lúc stage và mỗi lần nạp: đủ trường, id không trùng, mỗi file ảnh một mục, box trong ảnh, không còn hai box IoU ≥ 0,8 trong một ảnh, NOMAD mỗi ảnh đúng một người (trừ `multi_person`). Sai thì dừng.
- **01b** so nhãn đã lưu khi stage với nhãn tính lại, in bảng sửa nhãn, tỉ lệ ảnh mất hoặc có vùng bỏ qua (dừng nếu quá 10 %), tỉ lệ ảnh lệch kích thước (dừng nếu quá 0,5 %), bảng quy tắc theo độ cao (NOMAD), và quy ước vẽ box.
- **Ghim phiên bản nhãn:** mọi kết quả ghi `gt_md5` của nhãn test; checkpoint ghi md5 nhãn train/val; train tiếp trên nhãn đã đổi thì dừng (trừ khi đặt `FA26_ALLOW_LABEL_CHANGE=1`); notebook 06 tính lại kết quả cũ trên nhãn test hiện tại từ file dự đoán đã lưu, dừng nếu các kết quả không cùng một bộ nhãn test hoặc thiếu dataset trong Input, và cảnh báo dòng Result nào train trên nhãn train/val khác nhãn hiện tại.

### 8.4 Duyệt và sửa tay
1. Mở tab *Output* của mỗi lần chạy 00/01 (hoặc thư mục phần trong `fa26-forestpersons`/`fa26-nomad`): `label_review/<quy tắc>.jpg` (đỏ: box trước khi sửa, xanh: sau khi sửa, vàng: vùng bỏ qua) và `label_review/events.csv` (mở bằng Excel/Sheets: mỗi dòng một thay đổi; toạ độ ảnh gốc; cột `before_xywh_orig` là box trước khi sửa, `after_xywh_orig` là box sau khi code sửa nếu code đổi box).
2. Chỉ sửa tay khi ảnh minh hoạ cho thấy quy tắc làm sai, hoặc khi kiểm tra một mẫu ngẫu nhiên. **Không sửa nhãn test theo lỗi của một model cụ thể.**
3. Thêm mục vào `fa26_label_fixes.json` (một danh sách JSON):
   ```json
   [
     {"source": "fp", "file": "<file_name như trong events.csv>", "src_id": 123, "bbox_orig": [x, y, w, h],
      "action": "keep", "why": "hai người đứng sát, không phải trùng"},
     {"source": "nomad", "file": "Actor012/Actor012_a30/Actor012_a30_f22303.jpg", "src_id": 5, "action": "vis", "value": 30},
     {"source": "fp", "file": "...", "action": "exclude_image", "why": "ảnh mờ, không xác định được người"}
   ]
   ```
   `action`: `drop` (bỏ box), `ignore` (thành vùng bỏ qua), `keep` (giữ box mà quy tắc tự động định bỏ, cần `src_id`), `vis` (đổi mức che khuất; FP 20/40/70/100, NOMAD 10…100 theo thang gốc), `bbox` (đổi box, `value` theo toạ độ ảnh gốc), `exclude_image` (bỏ cả ảnh). Nên ghi `bbox_orig` = box **hiện tại**: chép cột `after_xywh_orig` của dòng đó nếu có giá trị, không thì `before_xywh_orig`. Box hiện tại lệch quá 2 px thì notebook dừng thay vì sửa nhầm box.
4. **New Version** dataset `fa26ai71-code` với file mới; trong Input của 01b và 01c chọn bản mới nhất (mục 3.7, thao tác 6). Chạy lại 01b (dừng nếu có mục không khớp ảnh/box nào), rồi 01c. Ghi số mục sửa tay và md5 file (01b in ra) vào báo cáo.

## 9. Quy tắc đo (giống nhau cho mọi lần đo)

- Test chỉ dùng để đo cuối; checkpoint chọn theo val.
- conf = 0,001; tối đa 100 box **person** mỗi ảnh; dự đoán đưa về toạ độ ảnh gốc; đánh giá bằng pycocotools trên `test_eval.json` (nhãn đã sửa, toạ độ gốc). Cùng một hàm đánh giá cho cả hai bộ và cả 3 model.
- **Số chính** đo trên nhãn đã sửa. Mỗi lần đo còn in thêm **AP trên nhãn gốc chưa sửa** của cùng các ảnh (`test/raw_labels/…` trên wandb), để so với số trong bài báo.
- Trước khi đo, dự đoán được kiểm tra: image_id phải có trong nhãn test, mỗi ảnh tối đa 100 box, không có dự đoán lặp y hệt. Hai tỉ lệ của chính model được ghi lại để báo cáo, không sửa: box gần trùng một box điểm cao hơn (IoU ≥ 0,7, `test/near_dup_rate`) và box nằm gọn trong box điểm cao hơn (≥ 80 % diện tích, `test/inside_rate`); xét các box điểm ≥ 0,25.
- Ô bảng phụ không có box GT nào: AP ghi `None`, không ghi -100 hay 0; biểu đồ để trống ô đó.
- AP50 theo mức che khuất: các box khác mức được đánh dấu bỏ qua (`iscrowd`), không bị tính là bỏ sót.
- Khoảng tin cậy 95%: bootstrap lấy mẫu lại theo video (FP) hoặc actor (NOMAD).
- SAHI (phần phụ NOMAD): gộp kết quả các ô cắt bằng **NMS theo IoU 0,5** (`SAHI_POSTPROCESS`, ghi trong config của run), vì SAHI tự đổi GREEDYNMM/IOS thành NMS/IoU khi ngưỡng điểm < 0,1.

## 10. Điểm khác với hướng dẫn gốc — cần ghi trong báo cáo

- Ảnh hai bộ thu nhỏ về cạnh dài 1280 trước khi lưu (giới hạn 20 GB output Kaggle) và cả 3 model dùng đầu vào 1280 ở cả hai bộ. Muốn đối chiếu với số công bố ở cỡ mặc định (YOLO 640, RF-DETR-S 512, Faster R-CNN 800/1333): đặt `RUN_NATIVE = True` ở notebook 02 (dòng phụ, tag `_native`).
- Nhãn test đã qua sửa nhãn tự động (bảng ở 01b); dòng AP trên nhãn gốc in kèm.
- Che khuất NOMAD: cách gộp 10 mức về 4 mức của ForestPersons là quy ước của nhóm; báo cáo kèm bảng AP theo 10 mức gốc và số theo `vis_alt`. Trọng số bộ phận cơ thể lấy theo Hình 4 bài NOMAD (đầu 6 %, thân 14 %, cánh tay trên 8 %, cẳng tay 6 %, bàn tay 4 %, đùi 10 %, cẳng chân 8 %, bàn chân 4 %), không phải con số ghi trong file hướng dẫn của môn (đầu 10 %, thân 30 %, mỗi tay/chân 15 %).
- Ảnh có vùng bỏ qua không dùng để train và chọn checkpoint (01b và log train in số ảnh bị loại).
- NOMAD, kết quả kiểm tra 4 file json thật (`annotations.json` md5 `d704fb0e…`, không sửa file, chỉ xử lý bằng quy tắc): 42.825 ảnh có nhãn, 43.487 box, mọi ảnh 5472×3078, không id trùng, không box ra ngoài ảnh. Theo seed 0, xem trước trên cả bộ: 619 box actor quá nhỏ thành vùng bỏ qua (`tiny_ignore`: train 421, val 40, test 158), 29 ảnh test bị bỏ vì lẫn actor (`actor_mix`), 1 ảnh không có box bị bỏ (`Actor088_a30_f2100.jpg`), 142 ảnh có thêm người thật giữ cả hai box (`multi_person`), 430 ảnh có box không xác định thành vùng bỏ qua (`ambiguous_ignore`: train 218, test 212). Số thật của lần stage in ở bảng sửa nhãn của 01 và 01b.
- NOMAD: khoảng 500 ảnh true-negative trên Drive không có trong `annotations.json` nên không dùng (`metadata.json` còn ghi actor 45, 46, 60 có người không phải actor trong ảnh TN). Hai file `activityLabels*.json` là nhãn hành động theo khoảng khung hình (đi, nấp, nằm, bơi, đuối nước), không phải box: không dùng.
- NOMAD: địa điểm, thời tiết, mùa của từng actor đọc từ `metadata.json` (mùa suy ra từ tháng quay). 9 loại địa điểm: Paintball 27 actor, School 24, **Forest 10**, Lake 9, Golf Course 9, School (Nature) 8, Farm 6, Quarry 5, Field 2. Bảng AP theo địa điểm (`by_location`) có dòng Forest để so riêng với ForestPersons; số actor rừng trong test phụ thuộc cách chia, ghi số thật vào báo cáo.
- Chọn checkpoint trên một tập con cố định 3000 ảnh val (`VAL_SUBSET`) để tiết kiệm giờ GPU.
- Suy luận FP16 trên GPU.
- RF-DETR train trên 1 GPU; tổng batch 16 (2×8); 30 epoch là điểm xuất phát của nhóm, không phải số của bài báo.
- Faster R-CNN giữ đầu ra 91 lớp COCO, person = 1.
- SAHI (phần phụ NOMAD) chỉ chạy trên tối đa 100 ảnh test mỗi độ cao.
- Nếu GPU yếu hơn T4 phải đổi sang YOLO26n / RF-DETR-N: ghi rõ.

## 11. Sự cố thường gặp

### 11.1 Cài đặt, secret, Input

| Dòng báo hoặc hiện tượng | Cách xử lý |
|---|---|
| "GPU này không chạy được với PyTorch hiện tại" | Đổi Accelerator sang **GPU T4 x2**. |
| "Chưa bật GPU" (02–05) | Thanh bên phải → Accelerator → **GPU T4 x2**, chạy lại. |
| "Thiếu secret …" | Mục 3.6: thêm secret, tick gắn vào notebook, chạy lại. |
| `CalledProcessError` ở cell 1 (pip) | Internet đang Off: bật Internet (cần xác minh số điện thoại), chạy lại. |
| "Chưa thấy fa26_common.py" | Add Input dataset `fa26ai71-code`. |
| md5 in ở cell nạp thư viện khác số ở mục 3.7 | Đang dùng code cũ: thanh *Input* → `fa26ai71-code` → chọn bản mới nhất. |
| "Input có nhiều bản fa26_common.py khác nhau" / "nhiều bản fa26_label_fixes.json khác nhau" | Chỉ giữ một dataset `fa26ai71-code` trong Input. |

### 11.2 Notebook 00 và 01 (stage)

| Dòng báo hoặc hiện tượng | Cách xử lý |
|---|---|
| "VIDEOS = … sai dạng" / "phần … chỉ có video 1-N" (00) | Sửa dòng `VIDEOS = "…"` ở cell 3: dán đúng chuỗi in ở cell 7 của lần chạy trước, vd. `"151-240"`; để trống là cả phần. |
| "Điền ACTORS" / "ACTORS … sai dạng" / "khoảng phải từ số nhỏ đến số lớn" (01) | Sửa dòng `ACTORS = "…"` ở cell 4: chỉ số, `-` và `,`, vd. `"35-67"`. |
| "ACTORS = … không khớp actor nào trong nhãn" | Khoảng actor nằm ngoài 1–100 (hoặc tên file NOMAD đã đổi): sửa `ACTORS`; đúng mà vẫn báo thì gửi log. |
| "Google từ chối API key" / "chưa bật Google Drive API" / "API key bị giới hạn" | Làm lại mục 3.4 (bật Drive API, key chỉ giới hạn theo API, *Application restrictions* = None), đợi vài phút rồi chạy lại. |
| "Drive từ chối truy cập: …" | Kiểm tra lại mục 3.4; vẫn báo thì gửi log. |
| "Drive API lỗi sau 10 lần thử" | Drive hoặc mạng lỗi kéo dài: chạy lại sau ít phút ở notebook mới với cùng `ACTORS` (hoặc chuỗi `ACTORS` còn lại nếu log có). |
| "Không thấy thư mục có cả images/ và annotations/" / "Drive không thấy …" | Link NOMAD sai hoặc đã đổi: kiểm tra link trên GitHub tác giả; link có `?resourcekey=...` thì dán nguyên link vào `DRIVE_FOLDER`. |
| "File đã hết lượt tải trong ngày" | Báo ở cell 5 (file nhãn `.json`): làm theo mục 5.11, không cần đợi. Đang tải actor (ảnh): notebook dừng gọn, giữ actor đã xong; chạy phần còn lại ở notebook mới sau vài giờ (tới 24 giờ). Đợi 24 giờ vẫn bị ngay actor đầu: mục 5.13 (chép NOMAD sang Drive nhóm, cần 300 GB trống) hoặc 5.12 (Colab, tải qua bản sao). |
| `… mất kết nối … tải lại` hoặc `… md5 không khớp — tải lại` | Bình thường, file đó được tải lại. |
| "… ảnh trong file nhãn NOMAD không có file ảnh" (01, dừng ngay đầu) | Tên file trong nhãn khác tên trên Drive hoặc Drive thiếu ảnh: gửi log. Chắc chắn Drive thiếu ảnh thật: thêm `os.environ["FA26_ALLOW_MISSING"] = "1"` ở cell 4, chạy lại, ghi số ảnh thiếu vào báo cáo. |
| "Không tải được file nhãn/metadata NOMAD" | Chạy lại sau ít phút; vẫn báo thì gửi log. |
| "Giá trị che khuất gốc … không phải 20/40/70/100" / "VIS_MAP thiếu hoặc sai" (00) | Khai báo `VIS_MAP` cho **mọi** giá trị được in, như hướng dẫn trong log; mọi phần dùng cùng `VIS_MAP`. |
| `BỎ ẢNH …` | Bình thường với vài ảnh: ghi trong `STAGED.json` (`skipped_images`). Ghi tổng số ảnh bỏ vào báo cáo. |
| "LỖI khi sửa nhãn …: … output này VẪN dùng được" | Ảnh và nhãn gốc đã ghi đủ: 01a vẫn gộp. Gửi log cho nhóm; sửa code xong, các notebook sau tự tính lại nhãn sạch. |
| "DỪNG GỌN vì …" (00), "… — dừng sớm vì …" và "CÒN … actor chưa làm" (01), kèm dòng `2) Chạy phần còn …` | Mục 5.3 (Colab: mục 5.10, thao tác 8). Lặp lại ở cùng video/actor thì gửi log. |
| "Tiến trình thu nhỏ ảnh bị dừng đột ngột … FA26_RESIZE_WORKERS" | Thiếu RAM: notebook đã dừng gọn. Ở notebook chạy tiếp (mục 5.3) thêm `os.environ["FA26_RESIZE_WORKERS"] = "2"` ở cell cấu hình. |
| "Không video nào xong" / "Không actor nào xong" | Output không dùng được (01a tự bỏ qua). Lỗi mạng: chạy lại cùng cấu hình ở notebook mới sau ít giờ. Lỗi khác: gửi log. |
| Phiên báo *Error*/*Cancelled*/quá 12 giờ | Xem run `fp-stage-…`/`nomad-stage-…` trên wandb: đã xong tới đâu. Tab *Output* của bản đó có `STAGED.json` thì vẫn đưa vào 01a. Không có (hoặc Output trống) thì chạy lại cùng phần ở notebook mới. Kaggle có giữ output của bản commit lỗi hay không thì chưa kiểm chứng, vì vậy notebook luôn tự dừng gọn trước giới hạn. |
| Log lâu không có dòng mới | Không cần canh: mỗi lần tải có hạn chờ, lỗi thì tự thử lại (`thử lại sau …s`), notebook tự dừng gọn trước 11,5 giờ. Notebook 00 in tiến độ mỗi 10 video; tiến độ mới nhất cũng nằm trong `stage_progress.json`. |

### 11.3 Notebook 01a (gộp và đăng)

| Dòng báo | Cách xử lý |
|---|---|
| "Không thấy dữ liệu đã stage cho 'fp'/'nomad'" | Chưa thêm output notebook stage vào Input (mục 4, thao tác 10), hoặc notebook stage chưa chạy xong. |
| `Thiếu … actor NOMAD: X` / `Thiếu … video ForestPersons … PART_INDEX = p, VIDEOS = "…"` | Trước hết so với danh sách phần cell 3 in ra: đã thêm đủ output mọi notebook stage chưa. Đúng là thiếu: chạy phần đó ở notebook stage mới, thêm output mới vào Input (giữ Input cũ), chạy lại 01a. |
| `… có ở nhiều chỗ trong Input` | Hai bản khác nhau cùng làm một video/actor (thường do đã stage lại một phần). Dòng lỗi ghi tên phần và đường dẫn: bỏ bản cũ khỏi Input. Bản cũ nằm trong dataset đã gộp thì bỏ dataset đó, thêm lại mọi output stage. Phần NOMAD từng stage trên Colab đã xoá dataset tạm thì phải stage lại phần đó trên Colab (mục 5.8). |
| "không cùng cấu hình (… khác nhau)" | Các phần tạo với cài đặt khác nhau (seed, `MAX_SIDE`, `VIS_MAP`, `N_PARTS`, `stage_version`, hoặc file nhãn NOMAD trên Drive đã đổi giữa các lần chạy): đừng trộn, gửi log. `n_parts khác nhau`: bỏ hết phần FP, chạy lại mọi phần với cùng `N_PARTS`. |
| "được stage bằng bản code cũ" | Stage lại bằng 00/01 với `fa26_common.py` mới. |
| "Thiếu secret KAGGLE_API_TOKEN" | Mục 3.2 và 3.6. |
| "Token Kaggle không dùng được" | Token (hoặc `KAGGLE_KEY`) sai, đã thu hồi, hoặc Internet Off: tạo token mới (mục 3.2), sửa giá trị secret, bật Internet. Notebook kiểm tra bằng một lệnh gọi Kaggle thật trước khi đóng gói. Làm lại rồi vẫn báo: mục 5.9. |
| "Ổ tạm của phiên chỉ còn … GB" | Ổ tạm không đủ cho bộ đó. 01a đã làm từng bộ một và xoá file tạm trước bộ sau, nên chạy riêng từng bộ không giúp. Dùng cách dự phòng mục 5.9 cho bộ đó. |
| "Đăng … chưa thành công" | Lặp lại với cùng lỗi quyền của Kaggle (401, 403, permission) dù đã tạo token mới: mục 5.9. Thường do mạng khi tải lên. Kaggle CLI 2.2.4 vẫn tạo version mới từ các file đã tải được, nên version mới nhất của dataset có thể đang **thiếu phần** (version đủ trước đó vẫn còn, vì 01a không xoá version cũ). Chạy lại 01a ngay với đúng Input như lần này; chưa chạy 01b/01c cho tới khi 01a in `XONG`. Lặp lại thì gửi dòng lỗi (in kèm phần cuối log Kaggle). |
| `CẢNH BÁO: Kaggle chưa liệt kê phần …` | Mở trang dataset xem đủ thư mục phần chưa. Thiếu thì chạy lại 01a; đủ thì chạy 01b (01b kiểm tra chắc chắn). |
| "Kaggle báo xử lý … lỗi (failed)" | Chạy lại 01a; lặp lại thì mở trang dataset xem thông báo của Kaggle, gửi cho nhóm. |
| "Kaggle vẫn đang xử lý" | Không phải lỗi: chờ trang dataset hết báo đang xử lý rồi chạy 01b. |
| "CHƯA XONG: …" ở cuối | Ít nhất một bộ lỗi: đọc dòng `LỖI` của bộ đó ở cell 5; bộ còn lại nếu đã `ready` thì dùng được. |
| "FA26_ALLOW_PARTIAL=1 chỉ để thử code" (01a hoặc 01c) | Biến chạy thử đã bị đặt: xoá dòng đặt `FA26_ALLOW_PARTIAL`, chạy phần còn thiếu rồi chạy lại notebook báo dòng này (01a hoặc 01c). 01a, 01c không bao giờ đăng dữ liệu thiếu phần; không tạo dataset bằng tay từ output lần đó. |
| `Đã gộp N dataset phần tạm vào …` | Không phải lỗi. Sau khi 01b in `TẤT CẢ ĐẠT` với Input là dataset gộp đó: xoá đúng các dataset trong dòng (mục 5.4, lưu ý cuối). |

### 11.4 Notebook 01b, 01c

| Dòng báo | Cách xử lý |
|---|---|
| `Thiếu … video ForestPersons …` / `Thiếu … actor NOMAD …` | 01a đã kiểm tra đủ trước khi đăng, nên thường là Input của 01b sai (đã thêm `fa26-forestpersons`/`fa26-nomad` bản mới nhất chưa), hoặc lần chạy 01a gần nhất báo `Đăng … chưa thành công` (version mới nhất thiếu phần: chạy lại 01a, mục 11.3). Đúng là thiếu: mục 5.8. |
| `… có ở nhiều chỗ trong Input` | Input có cả dataset đã gộp và một dataset phần/output stage khác bản trong đó: chỉ giữ `fa26-forestpersons`/`fa26-nomad`. Bộ dùng mục 5.9: chỉ giữ đủ mọi dataset phần của bộ đó. |
| "danh sách video khác nhau" | Các lần chạy FP dùng `REVISION` khác nhau: dừng, báo nhóm. |
| "id trùng" / "danh sách file Drive khác nhau" | Dừng, báo nhóm, chưa chạy 02–06. |
| "thiếu … ảnh trong dataset" | Kaggle chưa xử lý xong hoặc giải nén thiếu file: chờ trang dataset hết báo đang xử lý, Add Input lại (bản mới nhất), chạy lại 01b; vẫn thiếu thì chạy lại 01a, rồi báo nhóm nếu còn lỗi. |
| "thiếu … ảnh gốc SAHI" | Như dòng trên, cho `fa26-nomad`. |
| "nhãn đã lưu khác nhãn tính lại" / "Nhãn … chưa sạch" | Lỗi code sửa nhãn hoặc file sửa tay: dừng, gửi log, chưa chạy 02–06. |
| "mục sửa tay không khớp ảnh/box nào" / "mục sửa tay sai dạng" | Chép lại từ `label_review/events.csv`, sửa theo mục 8.4. |
| "Mục sửa tay cũ: …" | `bbox_orig` lệch quá 2 px so với box hiện tại: dùng `after_xywh_orig` (mục 8.4) hoặc xem `events.csv` mới. |
| "ảnh bị bỏ hoặc có vùng bỏ qua vì nhãn (quá 10 %)" / "ảnh lệch kích thước" | Xem `label_review/` và bảng quy tắc theo độ cao, gửi log. Đã xem và chấp nhận: thêm `os.environ["FA26_ALLOW_LABEL_LOSS"] = "1"` ở đầu cell 2 của 01b, ghi tỉ lệ vào báo cáo. |
| "actor có ở nhiều split" | Lỗi chia tập NOMAD: dừng, gửi log. |
| 01b: `CẦN XEM …` ở phần đối chiếu báo cáo rà soát FP | Không làm 01b dừng. Mở ảnh đó; đúng là lỗi nhãn thì thêm sửa tay (mục 8.4). Danh sách đủ ở `fp_audit_reconcile.csv` (cột `result` = `cần xem`). `image_without_annotations` luôn là `cần xem` vì pipeline giữ ảnh đó làm ảnh âm: không có người thì giữ, có người thì sửa tay `exclude_image`. `file nhãn: KHÁC`: báo cáo làm trên file nhãn khác bản đã stage. |
| 01c hoặc 03–05 (`"joint"`): "Không thấy dataset bộ gộp (JOINT.json)" | Chạy 01c (mục 5.7), thêm `fa26-joint` làm Input cùng `fa26-forestpersons`, `fa26-nomad`. |
| "Nhãn FP/NOMAD đã đổi sau khi tạo dataset bộ gộp" | Đã thêm sửa tay hoặc version mới của dataset sau khi chạy 01c. Trong Input của 01c chọn bản mới nhất của `fa26ai71-code`, `fa26-forestpersons`, `fa26-nomad`, chạy lại 01c; rồi ở notebook train chọn bản `fa26-joint` mới (cùng bản FP/NOMAD mới) trong Input. Chạy lại 01c mà không đổi Input thì `fa26-joint` vẫn như cũ. |
| "Quy ước box của NOMAD là 'full' / 'unclear' / 'unknown'" | Mục 5.7, thao tác 7. |
| "Input có … bản bộ gộp khác nhau" | Chỉ giữ một bản `fa26-joint` (mới nhất) trong Input. Lỡ tạo dataset bộ gộp thứ hai (tên khác `fa26-joint`): xoá nó, cập nhật `fa26-joint` như mục 5.7, thao tác 6. |

### 11.5 Train, đo, tổng hợp (02–06)

| Dòng báo hoặc hiện tượng | Cách xử lý |
|---|---|
| "Không đủ ổ đĩa để giải nén ảnh train/val của cả hai bộ" (03–05 bộ gộp) | Ghi số GB in trong log, gửi nhóm: bộ gộp chưa train được trên máy này. |
| "Không đủ ổ đĩa để giải nén" | Ghi dung lượng trống in trong log, gửi nhóm. |
| Baseline 02 báo "chỉ đo trên từng bộ" | `DATASET` của 02 chỉ là `fp` hoặc `nomad`. |
| "CẢNH BÁO: hơn 3 % ảnh … có vùng bỏ qua" | Không dừng: ghi số này vào báo cáo. |
| "Nhãn train/val đã đổi so với lúc bắt đầu train checkpoint này" | Muốn train lại từ đầu: xoá artifact `ckpt-…` trên wandb. Chấp nhận train tiếp trên nhãn mới: thêm `os.environ["FA26_ALLOW_LABEL_CHANGE"] = "1"` ở cell cấu hình, ghi rõ trong báo cáo. |
| "dự đoán có image_id không có trong nhãn test" / "ảnh có hơn 100 dự đoán" / "dự đoán lặp y hệt" | Lỗi gom kết quả (không phải lỗi model): gửi log, không dùng số. |
| CUDA out of memory | Giảm batch (YOLO `BATCH`, RF-DETR `BATCH_SIZE` và tăng `GRAD_ACCUM`, Faster R-CNN `BATCH_PER_GPU`), ghi lại thay đổi. |
| Phiên bị dừng trước hạn giờ | Chạy lại: train tiếp từ checkpoint đã đẩy gần nhất (mất tối đa `UPLOAD_EVERY_MIN` phút). |
| RF-DETR in "CẢNH BÁO: khác tài liệu RF-DETR" | Model chưa train đủ; kiểm tra mAP val trên wandb trước khi dùng số. |
| 06: "bộ ảnh test đã đổi so với lúc dự đoán" | Dataset được stage lại hoặc có ảnh bị bỏ thêm: chạy lại notebook tạo kết quả đó (02, hoặc 03–05: Save & Run All lại, notebook thấy đã train xong nên chỉ đo). |
| 06: "Thiếu dataset … trong Input" / "các kết quả đo trên nhãn test khác nhau" | Thêm `fa26-forestpersons` và `fa26-nomad` vào Input (bộ dùng mục 5.9: đủ mọi dataset phần của bộ đó) rồi chạy lại. |
| 06: "CẢNH BÁO: … train trên nhãn train/val md5 …" | Model của dòng Result học trên bộ nhãn khác bộ hiện tại: train lại (xoá `ckpt-…`) hoặc ghi rõ trong báo cáo. |
| 06: "CẢNH BÁO" ở phần kiểm tra hợp lý | Đọc từng dòng, kiểm tra lại trước khi đưa số vào báo cáo. |

### 11.6 wandb

| Dòng báo | Cách xử lý |
|---|---|
| `wandb: chưa có secret WANDB_API_KEY …` (00, 01, 01a, 01b, 01c) | Dữ liệu vẫn tạo bình thường, chỉ thiếu biểu đồ và bằng chứng trên wandb. Thêm secret cho lần chạy sau. |
| `Bỏ qua wandb (…)` | Key sai, chưa vào team, mất mạng: dữ liệu không bị ảnh hưởng. Kiểm tra `WANDB_API_KEY`/`WANDB_ENTITY`. |
| `API key must be 40 characters long` | wandb quá cũ cho key mới: cell 1 đã nâng wandb, kiểm tra Internet On rồi chạy lại. |
| `wandb: chưa đồng bộ xong sau 10 phút` | Mạng chậm cuối phiên: output vẫn được lưu; run trên wandb có thể thiếu bảng hoặc artifact cuối. |

Lỗi khác: chụp log (cell lỗi và vài dòng trước đó), gửi cho nhóm, không dùng output của lần chạy lỗi.

## 12. Đã kiểm tra những gì

**Đã kiểm tra** (dữ liệu giả lập có cài sẵn lỗi nhãn, CPU, wandb offline, máy chủ Drive giả lập, Kaggle CLI giả lập in đúng các dòng và mã thoát của kaggle 2.2.4; bản `fa26_common.py` md5 `a341b389`):
- **Cả chuỗi trên một tài khoản, ra đúng 3 dataset dữ liệu** (chạy với bản `be018060`; bản hiện tại chỉ đổi cách đọc thuộc tính nhãn ForestPersons, thêm mục 5.11, cách tải qua bản sao (mục 5.12) và chép NOMAD sang Drive nhóm (mục 5.13), các kiểm tra còn lại đều chạy lại trên bản hiện tại): 3 notebook 00 (FP phần 0; phần 1 chạy hai lần, lần sau bằng `VIDEOS` in ở lần trước) và 3 notebook 01 (NOMAD theo 3 khoảng actor) chạy cùng lúc, không notebook nào tạo dataset; 01a đọc 6 output đó (bố cục `/kaggle/input/notebooks/<tài khoản>/<notebook>/`) và đăng đúng hai dataset `fa26-forestpersons` (3 phần) và `fa26-nomad` (3 phần); 01b in `TẤT CẢ ĐẠT` trên hai dataset đó; 01c tự đăng `fa26-joint`; 02 cho hai bộ; 03, 04, 05 cho `fp`, `nomad` và `joint`; 06 làm Bảng 1, 2, 3. Sau cả chuỗi, Kaggle giả lập chỉ có ba dataset dữ liệu.
- **01a khi thiếu một lần chạy NOMAD:** dừng bộ NOMAD, in đúng chuỗi `ACTORS` cần chạy, không đăng gì cho NOMAD, vẫn đăng `fa26-forestpersons`.
- **Gộp và đăng, 65 kiểm tra:** tạo mới rồi version mới (version mới thay toàn bộ file, không nhân đôi phần); Kaggle giải nén zip ở gốc, vào thư mục mang tên zip, giữ nguyên zip, hoặc cả hai: đều đọc được, đủ ảnh; output notebook dạng `_output_.zip`; tìm phần sâu 6 cấp, bỏ qua bản giả trong thư mục ảnh; không đưa `__notebook__.ipynb`, log wandb vào dataset; lệnh kaggle chạy không có token tự cấp của notebook và không bao giờ kèm cờ xoá version cũ; lỗi tải lên một file (như CLI 2.2.4: version mới nhất thiếu file, lời nhắn nói rõ, chạy lại ngay cho version đủ), Kaggle báo xử lý lỗi, lỗi tạo dataset, token sai, khoá cũ `KAGGLE_KEY` sai (bắt trước khi đóng gói), thiếu token, ổ tạm không đủ: đều dừng với lời nhắn rõ và xoá file tạm; lệnh hỏi trạng thái bị treo thì chờ tiếp; đọc lại STAGED.json trong từng zip trước khi đăng; kiểm tra sau khi đăng dùng cả danh sách file; thiếu phần thì không tạo dataset nào; phần thêm hai lần y hệt thì giữ một bản; hai bản khác nhau của cùng phần thì dừng và ghi đường dẫn từng bản; gộp từ dataset đã gộp đang có cộng output mới cho version đủ phần; output không có video nào xong bị bỏ qua; output stage bằng bản code trước (chưa ghi tên phần) vẫn được đóng gói, không mất phần; tìm một bộ thì chỉ giải nén zip của bộ đó, cell 3 liệt kê phần mà không giải nén; `fa26-joint` đăng đủ 3 file; chạy thử không đăng (`DRY_RUN`); biến chạy thử `FA26_ALLOW_PARTIAL` không làm 01a hay 01c đăng gì, và 01c khi đó không gợi ý tạo dataset bằng tay; Input có dataset phần tạm (mục 5.9, 5.10; cả khi Kaggle giữ nguyên `archive.zip` của dataset đó, hoặc bố cục cũ `/kaggle/input/<tên>/`) thì gộp được và in đúng tên các dataset cần xoá, kể cả khi bộ kia lỗi, và cả bản y hệt (còn nguyên zip) của một phần đã gộp nằm ở dataset riêng; dataset gộp không bao giờ bị liệt kê để xoá, dù Kaggle giải nén theo kiểu nào; 01c chạy lại không có token in đủ cách làm lần đầu và cách cập nhật khi đã có `fa26-joint`; Kaggle báo lỗi xử lý khi đã có `fa26-joint` thì 01c nhắc chạy lại, không tạo dataset thứ hai.
- **Cách dự phòng:** 01b đọc thẳng các phần riêng lẻ và gộp như dataset đã gộp; Input có cả dataset đã gộp lẫn bản y hệt của một phần thì tự bỏ bản trùng (01b vẫn `TẤT CẢ ĐẠT`).
- **wandb cho tạo dữ liệu (offline):** mỗi notebook 00, 01 ghi đủ điểm tiến độ, tóm tắt trạng thái, bảng sửa nhãn và artifact mang tên phần; 01a ghi `merge-fp`, `merge-nomad` và artifact mang tên dataset gộp; 01b và 01c ghi run và artifact riêng; không có thư mục wandb nào lọt vào output. wandb tắt, không có secret, hoặc wandb hỏng lúc kết thúc run: dữ liệu vẫn tạo xong như bình thường.
- **01b** bắt đúng các tình huống lỗi: thiếu video FP (in đúng `N_PARTS`, `PART_INDEX`, `VIDEOS` cần chạy), video FP có ở hai chỗ, thiếu một lần chạy NOMAD, actor có ở hai chỗ, dữ liệu stage bằng bản code cũ. **06** dừng đúng khi thiếu dataset trong Input.
- **Quy tắc sửa nhãn**, 12 nhóm kiểm thử: hai box một người, box lồng nhau, NOMAD gộp mảnh / thêm người thật / box không xác định / ảnh không box / box quá nhỏ thành vùng bỏ qua / khung hình lẫn actor, một file ảnh hai mục, sửa tay đủ 6 loại, hậu kiểm bắt nhãn chưa sạch, sửa từng phần rồi gộp giống hệt sửa cả bộ, đổi che khuất NOMAD theo quy tắc điểm giữa, đọc `metadata.json` dạng thật (địa điểm, thời tiết, mùa lồng trong `environmental`). Quy tắc ForestPersons không đổi: box nhỏ vẫn bị bỏ, dữ liệu FP đã stage vẫn được 01a, 01b nhận.
- **4 file json NOMAD thật** (`annotations.json`, `metadata.json`, hai file `activityLabels*.json`): notebook 01 đọc đúng file nhãn, bỏ qua hai file nhãn hành động, đọc `metadata.json` ra địa điểm của đủ 100 actor; xem trước sửa nhãn trên cả 42.825 ảnh cho đúng các số ở mục 10. Ảnh dùng để thử là ảnh rỗng cùng tên, nên bước thu nhỏ ảnh chưa chạy trên ảnh thật.
- **183 kiểm tra trên dữ liệu cài lỗi:** mỗi lỗi cài sẵn được sửa đúng quy tắc và ghi vào `label_fix_log.json` / `events.csv`; mục sửa tay sai dạng hoặc lệch box thì dừng; kiểm tra dự đoán; ô bảng phụ rỗng ghi `None`; ghim md5 nhãn vào kết quả và checkpoint.
- **FP dừng gọn và chạy tiếp, 50 kiểm tra:** lỗi giữa chừng, quá giờ, đầy output đều giữ phần đã xong và in đúng `VIDEOS` còn lại; chạy tiếp rồi gộp cho nhãn giống hệt một lần chạy trọn; tiến trình thu nhỏ bị giết thì tự chạy lại với ít tiến trình hơn; đối chiếu báo cáo rà soát (393 mục) xếp đúng loại.
- **Tải NOMAD qua Drive giả lập, 51 kiểm tra:** 3 lần chạy theo actor gộp lại giống hệt một lần chạy; lỗi 403/429 tạm thời tự thử lại; hết giờ thì dừng gọn rồi chạy tiếp cho kết quả như một lần; báo đúng khi thiếu hoặc trùng actor, key sai, thiếu `resourcekey`.
- **File nhãn NOMAD hết lượt tải (mục 5.11):** chưa có bản sao thì dừng và chỉ mục 5.11; bản sao sai nội dung bị bỏ qua; bản sao đúng (tên đổi thành `Copy of …`) thì chạy xong, nhãn giống hệt khi tải thẳng từ Drive.
- **Ảnh NOMAD bị khoá lượt tải, tải qua bản sao (mục 5.12), 11 kiểm tra:** Drive giả lập khoá mọi file gốc; đường API key dừng và chỉ mục 5.12; đường bản sao chạy xong actor 1–3, ảnh và nhãn giống hệt khi tải thẳng, mọi bản sao và thư mục tạm (cả thư mục sót từ lần trước) đều bị xoá; bản sao cũng bị khoá, Google không cho tạo bản sao, hoặc sai đăng nhập: dừng với lời nhắn riêng, không sót bản sao. Notebook 01 chạy cell 1–8 với `SOURCE = "copy"` trên Colab giả lập cũng ra đủ 3 actor.
- **Chép NOMAD sang Drive nhóm rồi Kaggle đọc bản chép (mục 5.13), 10 kiểm tra:** ảnh gốc bị khoá; chép thử `ACTORS = "1"` đúng số file; chép cả bộ dùng lại thư mục cũ, xoá bản chép trùng và bản chép sai nội dung, đủ mọi file đúng md5; chạy lại khi đã đủ thì không chép thêm; notebook 01 dán link bản chép, đọc bằng API key, ra nhãn và ảnh giống hệt khi tải thẳng; Google giới hạn số lệnh chép theo ngày thì dừng gọn, in từng thư mục còn thiếu file, hết giới hạn chạy lại thì chép nốt; Google không cho tạo bản sao thì dừng, nhắn rõ. Notebook `01pre` (Colab giả lập) rồi notebook 01 (kiểu Kaggle) chạy nối tiếp cũng ra đủ 3 actor.
- **Nhãn ForestPersons dạng thật:** tư thế, thời tiết, mùa, nơi chụp nằm trong trường `attributes` của từng box; mức che khuất nằm trong `attributes` hoặc chỉ có trong tên category (vd. `standing_70`); box `unknown_0` không có mức che khuất: đều đọc đúng từng box.
- **Phép đo AP** cho kết quả giống hệt bản trước trên 200 trường hợp ngẫu nhiên.
- **Các vòng rà soát độc lập** (quy tắc nhãn, pipeline tạo dataset, phần đo, hướng dẫn, đổi che khuất NOMAD, bộ gộp, wandb cho tạo dữ liệu, gộp và đăng 3 dataset, README mới; vòng cuối đối chiếu thêm mã nguồn kaggle CLI 2.2.4 và trang Hugging Face, Kaggle): mọi lỗi thật tìm được đã sửa, kèm kiểm thử mới, rồi chạy lại toàn bộ các kiểm tra trên.

**Chưa kiểm tra được** (cần lần chạy thật đầu tiên trên Kaggle): Kaggle có cho notebook tạo dataset bằng token cá nhân không (01a, 01c; nếu không: mục 5.9 và cách làm bằng tay ở 01c); Kaggle giải nén file zip tải lên theo kiểu nào (code đọc được cả ba kiểu: giải nén ở gốc, giải nén vào thư mục mang tên zip, giữ nguyên zip) và mất bao lâu; dung lượng ổ tạm của phiên khi 01a đóng gói (01a đo trước khi đóng gói và báo số GB); tốc độ tải lên; đường dẫn gắn output notebook trong `/kaggle/input` (code tìm sâu tới 8 cấp, đọc được cả `_output_.zip`); việc Kaggle giữ bản commit chạy khi tắt tab; số phiên chạy cùng lúc của một tài khoản; Drive API thật với thư mục NOMAD của tác giả (tốc độ, giới hạn lượt tải khi 3 lần chạy dùng chung một key); đường tải qua bản sao và chép NOMAD sang Drive nhóm trên Drive thật (mục 5.12, 5.13: Google có cho tạo bản sao file đang bị khoá không, tốc độ chép); tên trường và giá trị nhãn thật của cả hai bộ; quy ước vẽ box thật của NOMAD (01b và 01c in số để kiểm); ổ đĩa của máy GPU Kaggle cho bộ gộp (03–05 kiểm trước khi giải nén); Kaggle có giữ output của bản commit lỗi hoặc quá giờ không; version cũ của dataset có tính vào hạn mức 200 GB không; đường chạy Colab (cell 9 tải lên bằng `kagglehub`, Kaggle sắp xếp file của dataset tạm ra sao; 01a tìm sâu nên đọc được nếu thư mục giữ nguyên) và việc nhận ra dataset tạm để nhắc xoá; giao diện **New Version** khi cập nhật `fa26-joint` bằng tay; tỉ lệ lỗi nhãn thật (ngưỡng trong `FIX_PARAMS` chọn theo hình học: xem `label_review/` ở lần chạy đầu); GPU thật và DDP 2 GPU ở cỡ 1280; wandb online; tải ForestPersons đầy đủ từ Hugging Face. Tên nút trên giao diện lấy từ tài liệu chính thức khi có (tháng 10/2026); một số tên chỉ có trong hướng dẫn của khoá học hoặc diễn đàn (vd. *Get phone verified*, *Always use latest environment*, *View Active Events*, *Add a new secret*, bộ lọc Notebooks/Your Work trong Add Input, ô gated repos của token fine-grained Hugging Face, *Notebook access* và *Disconnect and delete runtime* của Colab, *Add shortcut to Drive*). Tất cả chưa bấm thử: giao diện khác thì tìm nút có tên gần nhất. Lần chạy đầu tiên của mỗi notebook nên theo dõi log.
