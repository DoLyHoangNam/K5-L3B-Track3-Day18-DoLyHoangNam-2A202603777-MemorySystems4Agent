# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Đỗ Lý Hoàng Nam
- **MSSV:** 2A202603777
- **Link repo:** `https://github.com/DoLyHoangNam/K5-L3B-Track3-Day18-DoLyHoangNam-2A202603777-MemorySystems4Agent`
- **Commit base khi triển khai:** `fab9df1` *(cập nhật bằng hash commit bài nộp ngay khi push lên nhánh `main`)*
- **Môi trường thực tế:** Windows 11, Python 3.11.7 (virtualenv `.venv`), `pytest==8.4.2`, `tabulate==0.9.0`, `python-dotenv==1.0.1`
- **Lệnh cài đặt và chạy kiểm chứng (từ root repo):**

```powershell
python -m venv .venv
.\.venv\bin\python.exe -m pip install -r lab/config/requirements.txt
.\.venv\bin\python.exe lab/tools/check_frozen.py
.\.venv\bin\python.exe lab/tools/test_lab.py lab/tests/autograder -q
.\.venv\bin\python.exe lab/tools/test_lab.py lab/tests/student -q
.\.venv\bin\python.exe lab/src/benchmark.py
.\.venv\bin\python.exe lab/tools/test_lab.py -q
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ & Estimator dùng chung (`lab/src/memory_store.py`)
- **Estimator (`estimate_tokens`):** Chuẩn hóa văn bản qua `vi_text.normalize_text` (Unicode NFC + gộp khoảng trắng). Trả về `0` với chuỗi rỗng/chỉ có khoảng trắng; ngược lại trả về `max(1, math.ceil(len(cleaned) / 4))`. Cả `BaselineAgent` và `AdvancedAgent` dùng chung hàm này nên số liệu so sánh nhất quán.
- **Lớp 1 — Short-term (Within-session):**
  - `BaselineAgent` lưu toàn bộ tin nhắn của từng thread trong `SessionState.messages` (RAM), không nén và không lưu file bền vững (`memory_file_size = 0`, `compaction_count = 0`).
  - `AdvancedAgent` giữ nguyên `compact_keep_messages` tin nhắn gần nhất qua `CompactMemoryManager`.
- **Lớp 2 — Persistent Profile (`UserProfileStore` → `User.md`):**
  - Ánh xạ mỗi `user_id` tới `state_dir/profiles/<safe_user>/User.md`.
  - **Bảo vệ đường dẫn (`path_for`):** Chặn `user_id` rỗng hoặc chứa `..`, `/`, `\`, `:`, null byte bằng `ValueError`; kiểm tra `candidate.resolve().is_relative_to(root_dir.resolve())`. Với ID có ký tự đặc biệt/Unicode, tạo slug kèm 10 ký tự SHA-256 để tránh hai user hợp lệ dùng chung file.
  - **Định dạng hồ sơ & CRUD:** Lưu dạng Markdown có cấu trúc `- **<Label>** (\`<key>\`): <value>` dựa trên `PROFILE_FIELDS`. `read_text` trả chuỗi rỗng khi chưa có file; `write_text` tự tạo thư mục cha và ghi UTF-8; `edit_text` thay đúng lần xuất hiện đầu tiên (`replace(..., 1)`) và trả `bool`. `upsert_facts` sử dụng `edit_text` để cập nhật trường cũ tại chỗ, không ghi đè mất các nội dung Markdown tự do khác trong `User.md`.
- **Lớp 3 — Compact Memory (`CompactMemoryManager` & `summarize_messages`):**
  - Khi tổng token của thread (`estimate_tokens(summary) + sum(estimate_tokens(m['content']))`) vượt `threshold_tokens` và số tin nhắn lớn hơn `keep_messages`, các tin cũ được gom cùng `summary` trước đó vào `summarize_messages`, chỉ giữ nguyên văn `keep_messages` tin gần nhất và tăng bộ đếm `compactions` riêng của thread đó.
  - **Bảo toàn fact qua nhiều lần nén:** `summarize_messages` tách phần `[Facts]` (trích từ tin user cũ và kế thừa `[Facts]` của summary trước đó) khỏi tối đa `max_items` ghi chú rút gọn (<= 90 ký tự/mục). Nhờ vậy, thông tin ổn định từ đầu hội thoại (ví dụ tên người dùng) không bị đẩy mất khi nén lặp lại 15–20 lần, đồng thời dung lượng summary vẫn bị chặn trên.

### 2. Trích xuất fact, xử lý đính chính (correction) và nhiễu
- `extract_profile_updates_with_confidence` tách câu bằng `vi_text.split_sentences`, loại bỏ hoàn toàn câu hỏi (dấu `?` hoặc từ nghi vấn như `tên gì`, `ở đâu`, `làm nghề gì`, `phải không`, `có sống ở... không`, `nhắc lại giúp`...).
- **Lọc nhiễu & xử lý đính chính:**
  - Địa điểm dùng `vi_text.find_known_locations` kết hợp fallback regex cho địa danh ngoài danh sách; loại trừ các địa danh đi kèm cụm phủ định/nhiễu trong cùng mệnh đề (`không còn ở`, `không sống ở`, `chỉ là nơi đi họp`, `công tác`, `ví dụ cũ`, `từ X sang Y`) và ưu tiên địa danh có dấu hiệu đính chính (`chuyển sang sống ở`, `cập nhật từ ... sang`, `giờ mình đang ở`) ở vị trí mới nhất.
  - Nghề nghiệp tách theo mệnh đề, bỏ qua mệnh đề chứa `chỉ là câu đùa`, `đùa với`, `không còn làm`, `không còn là`, `đừng nói`, `nghề cũ`.
  - Khi trả lời recall (`_offline_response`), `AdvancedAgent` chỉ đọc giá trị hiện hành trong `User.md` trên đĩa, không lặp lại các giá trị cũ hay nhiễu xuất hiện trong câu hỏi.

### 3. Tách biệt user/thread và kế toán token (`agent_baseline.py`, `agent_advanced.py`)
- `AdvancedAgent` khóa ngữ cảnh compact theo `f"{user_id}::{thread_id}"` để hai người dùng khác nhau không bao giờ dùng chung lịch sử dù trùng tên thread; hồ sơ đọc lại trực tiếp từ `User.md` trên đĩa nên khởi tạo lại instance vẫn nhớ chính xác.
- **Kế toán token:**
  - `token_usage(thread_id)` cộng `estimate_tokens(user_message) + estimate_tokens(assistant_reply)` đúng một lần cho mỗi lượt.
  - `prompt_token_usage(thread_id)` của `BaselineAgent` cộng toàn bộ `session.messages` (gồm tin user hiện tại đúng một lần) ở mỗi lượt; của `AdvancedAgent` cộng `User.md` + `summary` + recent `messages` (trong đó tin user hiện tại đã nằm cuối `messages`, không đếm đôi).

---

## Hai bảng benchmark CP4

Kết quả chạy thật được lưu tại `lab/results/benchmark.txt`:

### Standard Benchmark
Dataset: `conversations.json` (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3484 | 15059 | 0.00% | 1.00 / 5.00 | 0 | 0 |
| Advanced | 3250 | 26977 | 100.00% | 5.00 / 5.00 | 597 | 0 |

### Long-Context Stress Benchmark
Dataset: `advanced_long_context.json` (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2815 | 22589 | 0.00% | 1.00 / 5.00 | 0 | 0 |
| Advanced | 2854 | 10695 | 100.00% | 5.00 / 5.00 | 463 | 19 |

### Định nghĩa chỉ số, giao thức đo và kiểm tra tính lặp lại
- **Chuẩn hóa recall (`recall_points`):** Chuẩn hóa cả câu trả lời và từng chuỗi kỳ vọng về Unicode NFC + `casefold()`. Đủ toàn bộ chuỗi kỳ vọng = `1.0`, khớp một phần = `0.5`, không khớp hoặc danh sách kỳ vọng rỗng = `0.0`.
- **Công thức `heuristic_quality` (thang 0–5):**
  - Câu trả lời rỗng → `0.0`.
  - Độ phủ fact: `3.5 * recall_points(answer, expected)` (`0.0`, `1.75`, hoặc `3.5`).
  - Độ đầy đủ tối thiểu: `+1.0` nếu độ dài chuỗi đã strip `>= 15` ký tự, ngược lại `+0.5`.
  - Tính khẳng định (không né tránh): `+0.5` nếu `recall > 0` và không chứa cụm từ thiếu thông tin (`chưa có thông tin`, `không biết`, `chưa rõ`).
  - Giới hạn trong `[0.0, 5.0]`. **Lưu ý phạm vi:** đây là heuristic offline phục vụ so sánh định lượng lặp lại được, **không thay thế** đánh giá ngữ nghĩa của mô hình ngôn ngữ thật.
- **Giao thức benchmark (`run_agent_benchmark` & `_run_suite`):** Mỗi suite và mỗi agent chạy trong một `tempfile.TemporaryDirectory()` riêng (state sạch hoàn toàn, tự dọn sau khi xong). Sau khi nạp hết các lượt `turns` của từng conversation vào một training thread, chương trình hỏi ngay các `recall_questions` của conversation đó trên **mỗi câu một thread mới riêng**, không truyền `expected_contains` vào agent, và cộng tất cả training + recall threads vào `Agent tokens only`, `Prompt tokens processed` và `Compactions`.
- **Đối chiếu 2 lần chạy độc lập:** Chạy `python lab/src/benchmark.py` 2 lần liên tiếp cho kết quả trùng khớp tuyệt đối từng con số (`run1 == run2: True`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả & trade-off
- **Recall qua instance mới và thread mới:** `BaselineAgent` đạt `0.00%` recall ở cả 2 suite vì mọi câu hỏi recall đều chạy trên thread mới và Baseline không có bộ nhớ bền vững. `AdvancedAgent` đạt `100.00%` trên cả Standard (14/14 câu) và Stress (3/3 câu) nhờ lưu và đọc lại `User.md` trên đĩa, xử lý đúng các lượt đính chính (Đà Nẵng → Huế, backend engineer → MLOps engineer ở Standard; Huế → Đà Nẵng, bỏ qua nhiễu Hà Nội và câu đùa product manager ở Stress).
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard)?**
  - Trong Standard, mỗi hội thoại chỉ ~10 lượt ngắn nên không thread nào vượt ngưỡng `600` token (`Compactions = 0`). Ở mọi lượt (kể cả lượt recall), `AdvancedAgent` đều phải nạp thêm nội dung `User.md` (tăng dần tới 597 bytes) vào prompt context. Kết quả là `Prompt tokens processed` của Advanced là **26,977** so với **15,059** của Baseline (+79.1%), dù `Agent tokens only` của hai agent gần tương đương (3,250 vs 3,484).
- **Compact memory giảm tải prompt ra sao ở hội thoại dài (Stress)?**
  - Trong Stress (16 lượt văn bản dài trên 1 thread), `BaselineAgent` phải mang toàn bộ lịch sử không nén qua từng lượt nên chi phí prompt tăng bậc hai ($O(N^2)$) lên **22,589** tokens. `AdvancedAgent` kích hoạt **19 lần compact**, giữ lại 4 tin gần nhất + summary ngắn gọn + `User.md`, kéo chi phí prompt xuống còn **10,695** tokens (**giảm 52.65%**) trong khi vẫn giữ **100.00%** recall.
- **Memory growth, rủi ro fact sai và giới hạn mô phỏng offline:**
  - `User.md` tăng trưởng **597 bytes** (Standard) và **463 bytes** (Stress). Nếu không kiểm soát gộp/cắt (hiện giới hạn tối đa 6 mục cho `interests`, 3 mệnh đề cho `response_style`), file hồ sơ sẽ phình to theo thời gian và làm tăng chi phí cố định ở mọi phiên sau.
  - Rủi ro của rule-based extraction & summary: nếu người dùng diễn đạt gián tiếp hoặc mỉa mai ngoài các mẫu nhận diện, hệ thống có thể lưu sai fact hoặc bỏ sót; summary nén dạng snippet có thể làm rơi chi tiết sự kiện/số liệu dài (như thông số độ cao X-59 hay xác suất WMO) khi ưu tiên giữ `[Facts]`.
  - Giới hạn của phép đo so khớp chuỗi (`expected_contains`): một câu trả lời liệt kê cả giá trị cũ sai lẫn giá trị mới đúng (ví dụ *"Đà Nẵng và Huế"*) vẫn có thể đạt điểm recall 1.0 dù sai về mặt ngữ nghĩa; do đó cần kiểm tra thêm điều kiện phủ định (assertion không chứa giá trị cũ) trong test correction.

### 2. Test cá nhân và lỗi thực tế đã phát hiện
- File `lab/tests/student/test_agents.py` gồm **7 test** (log tại `lab/results/pytest-student.txt`: `7 passed`, log autograder tại `lab/results/pytest-core.txt`: `27 passed`, toàn bộ suite `test_lab.py -q`: `54 passed`):
  1. `test_user_markdown_read_write_edit`: kiểm tra đọc rỗng, ghi file, `edit_text` thay đúng 1 lần, trả `False` khi không khớp, cô lập user và chặn path traversal `../../etc/passwd`.
  2. `test_compact_trigger`: kiểm tra kích hoạt compact >= 2 lần, giữ đúng 2 tin gần nhất, bảo toàn tên user ban đầu trong summary và tách biệt thread khác.
  3. `test_cross_session_recall`: kiểm tra Baseline nhớ cùng thread nhưng quên thread mới (`memory_file_size == 0`), trong khi `AdvancedAgent` khởi tạo lại instance vẫn nhớ tên, nơi ở, nghề nghiệp từ `User.md`.
  4. `test_compact_reduces_prompt_load_on_long_thread`: đối chứng 25 lượt dài, chứng minh `advanced.compaction_count > 0` và `advanced.prompt_token_usage < baseline.prompt_token_usage`.
  5. `test_unseen_correction_noise_and_user_isolation` *(ngoài dataset)*: kiểm tra tên/địa danh/nghề mới (`Quốc Bảo`, `Cần Thơ` → `Vũng Tàu`, `QA engineer`), nhiễu (`Tokyo`, `product designer`), câu hỏi phủ định và user thứ hai (`Thảo My` ở `Đà Lạt`).
  6. `test_bonus_b1_confidence_threshold_filtering` *(Bonus B1)*.
  7. `test_bonus_b2_controlled_memory_decay` *(Bonus B2)*.
- **Các lỗi thực tế đã tìm thấy, sửa và kiểm chứng lại:**
  1. **Lỗi không phân biệt hoa thường ở đầu câu (`_extract_name`) và từ khóa hỏi nơi ở:** Lần chạy đầu tiên fail 3 test `cp2`/`cp3` vì regex `mình tên là` không có `(?i:...)` nên bỏ sót `"Mình tên là Lan Anh."`, đồng thời mẫu câu hỏi chưa bắt cụm `"nơi mình đang sống"`. Sau khi sửa dùng scoped flag `(?i:...)` và bổ sung pattern vị trí, toàn bộ 19/19 test `cp1–cp3` pass.
  2. **Lỗi trích nhầm `"nghiệp"` và `"yêu thích"` khi đọc lại `User.md` thực tế:** Ở lần chạy benchmark đầu tiên, Standard recall chỉ đạt `89.29%`. Kiểm tra trực tiếp file `User.md` cho thấy câu *"Nhớ ưu tiên thông tin nghề nghiệp mới..."* bị regex `nghề` (với `là` tùy chọn) bắt nhầm từ `"nghiệp"`, và câu hỏi về đồ uống yêu thích làm lọt cụm vào `interests`. Sau khi yêu cầu tường minh `là`/`:` cho `nghề nghiệp`, thêm danh sách loại trừ `_NON_PROFESSION_STARTS` và lọc đồ uống/món ăn khỏi `interests`, `User.md` sạch hoàn toàn và Standard recall đạt `100.00%`.
  3. **Lỗi câu ghép thiếu lặp đại từ (`test_cross_session_recall` tự phát hiện):** Câu `"Mình đang sống ở Quy Nhơn và làm data engineer."` không lặp lại `"mình"` trước `"làm"` khiến nghề nghiệp bị bỏ sót. Mở rộng mẫu sang `(?:mình|tôi|và)\s+...làm` đã khắc phục triệt để và đưa toàn bộ 54/54 test sang trạng thái xanh.

---

## Bonus và tự đánh giá

### Bonus đã thực hiện (log đối chứng tại `lab/results/pytest-bonus.txt`)
- **B1 — Confidence threshold (+3đ):**
  - Triển khai `extract_profile_updates_with_confidence` gán điểm tin cậy trong `[0.0, 1.0]` (đính chính tường minh `0.95–0.96`, khẳng định trực tiếp `0.84–0.94`, phát ngôn rào đón như `"có thể"`, `"hình như"`, `"chắc là"`, `"đang cân nhắc"` bị hạ xuống `0.50`). `AdvancedAgent` lọc cập nhật theo `self.config.confidence_threshold` (mặc định `0.7`).
  - Đối chứng tại `test_bonus_b1_confidence_threshold_filtering`: với câu mơ hồ `"Có thể mình đang ở Hải Phòng và hình như mình thích uống trà đào."`, cấu hình chuẩn `confidence_threshold=0.7` chặn ghi đè (giữ nguyên `Đà Lạt` và `trà sen`), còn khi hạ ngưỡng xuống `0.4` thì hệ thống chấp nhận ghi đè thành `Hải Phòng` và `trà đào`.
  - Lợi ích/rủi ro: giảm rủi ro làm bẩn `User.md` bởi phỏng đoán tạm thời, nhưng nếu đặt ngưỡng quá cao có thể bỏ sót sở thích nói theo kiểu khiêm tốn.
- **B2 — Controlled memory decay (+3đ):**
  - Triển khai `MemoryDecayTracker` và tham số tùy chọn `decay_max_age_steps` trên `AdvancedAgent`, chạy xác định theo chỉ số bước lượt (`step`) và tần suất nhắc lại (`mentions`), không phụ thuộc đồng hồ hệ thống. Các trường danh tính cốt lõi (`pinned_fields = ("name", "location", "profession")`) và fact được củng cố `>= 3` lần được bảo vệ; các sở thích không ghim, chỉ nhắc 1 lần quá `max_age_steps` lượt sẽ bị loại khỏi `User.md`.
  - Đối chứng tại `test_bonus_b2_controlled_memory_decay`: sau 7 lượt với `decay_max_age_steps=5`, agent có decay vẫn giữ `name`, `location` và `favorite_drink` (nhắc 3 lần), tự loại `favorite_food` (nhắc 1 lần ở lượt đầu) giúp giảm cả dung lượng byte lẫn số token của `User.md` so với agent không decay.
  - Lợi ích/rủi ro: kìm hãm tăng trưởng bộ nhớ dài hạn và loại bỏ sở thích nhất thời, nhưng có rủi ro **quên fact vẫn còn đúng** nếu người dùng đơn giản là lâu không đề cập lại (trade-off giữa memory footprint và long-tail recall).
- **B3 — Live mode:** Không thực hiện (toàn bộ bài chạy offline deterministically, không sử dụng API key hay secret).

### Bảng tự đánh giá

| Phần | Mã tiêu chí | Tự chấm | Ghi chú |
|---|---|---:|---|
| Bắt buộc | C1 — Estimator dùng chung | 5 / 5 | `estimate_tokens`, 11/11 test `cp1` pass |
| Bắt buộc | C2 — CRUD & bảo vệ path | 10 / 10 | `UserProfileStore`, cô lập user & chống traversal |
| Bắt buộc | C3 — Compact có tác dụng | 15 / 15 | Giữ recent, kế thừa `[Facts]`, giảm 52.65% prompt ở Stress |
| Bắt buộc | C4 — Baseline & counter | 10 / 10 | Nhớ cùng thread, quên thread mới, không tạo `User.md` |
| Bắt buộc | C5 — Persistent recall | 15 / 15 | Đọc từ đĩa qua instance mới, prompt tính đủ 3 lớp |
| Bắt buộc | C6 — Correction, nhiễu, tách user | 10 / 10 | Xử lý đính chính & nhiễu đạt 100% Standard & Stress |
| Bắt buộc | C7 — Định nghĩa chỉ số | 10 / 10 | Recall NFC/casefold, công thức quality 0–5 rõ ràng, đủ 6 cột |
| Bắt buộc | C8 — Giao thức benchmark | 10 / 10 | Fresh recall thread, `TemporaryDirectory`, 2 lần chạy giống nhau |
| Bắt buộc | C9 — Test cá nhân | 5 / 5 | Đủ 4 test cốt lõi + 3 test mở rộng có assertion thật |
| Bắt buộc | C10 — Báo cáo & bằng chứng | 10 / 10 | Đủ bảng, phân tích, log thật, `FROZEN OK: 39/39` |
| **Tổng bắt buộc** | **C1–C10** | **100 / 100** | |
| Bonus | B1 — Confidence threshold | +3 / 3 | Có đối chứng ngưỡng `0.7` vs `0.4` trong `pytest-bonus.txt` |
| Bonus | B2 — Memory decay | +3 / 3 | Decay xác định theo step/tần suất, đối chứng trước/sau |
| Bonus | B3 — Live mode | +0 / 4 | Không thực hiện |
| **Tổng bonus** | **B1–B3** | **+6 / 10** | |

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Antigravity (trợ lý lập trình AI) hỗ trợ đọc hiểu cấu trúc đề, gợi ý thiết kế module `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, chẩn đoán lỗi regex trích xuất tiếng Việt và cấu trúc hóa báo cáo.
- **Tài liệu tham khảo:** Các tài liệu chính thức trong repo đề (`README.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `docs/SUBMISSION.md`).
- **Tự kiểm chứng:** Đọc kiểm tra trực tiếp nội dung `User.md` sinh ra sau benchmark Standard/Stress, chạy `check_frozen.py` xác nhận 39/39 file khóa nguyên vẹn, chạy toàn bộ 54 test (`pytest-core`, `pytest-student`, smoke/infra) và chạy `benchmark.py` 2 lần để xác nhận tính lặp lại.
- **Khó khăn gặp phải:** Xử lý câu tiếng Việt có nhiều mệnh đề vừa chứa thông tin cũ/câu đùa vừa chứa đính chính trong cùng một câu, cũng như tránh để các câu meta/hướng dẫn làm ghi đè fact thật trong `User.md`. Việc kiểm tra trực tiếp file `User.md` và viết test với thực thể ngoài dataset là bước quan trọng nhất giúp phát hiện và khắc phục các lỗi biên này.
