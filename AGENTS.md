# AGENTS.md — Zalo AI Challenge 2026

Rules chung cho mọi agent làm việc trong repo này (Codex, Claude Code, Antigravity `agy`, DeepSeek Harness `dsh`).
Cuộc thi có 2 track: **LifeMate** (track 1) và **DataMate** (track 2).

## Thông tin đội thi (Team Information)

- **Tên đội chính thức**: `SOH_12A7`
- Mọi tài liệu nộp bài, tên file Docker image (`zac2026_SOH_12A7.tar.gz`), tên container/image tag (`zac2026-soh_12a7:v1` hoặc `zac2026_SOH_12A7:v1`), `README.md` mô tả solution trong Docker, và các metadata liên quan đến đội thi đều bắt buộc dùng tên đội này: **`SOH_12A7`**.

## Ủy quyền thường trực cho agent

**Quy ước user ngày 2026-11-09 — áp dụng cho workspace này:** user đồng ý thường trực để Codex, Claude Code và Antigravity (`agy`) phối hợp hoặc được dùng cho các task trong repo; không cần xin lại quyền sử dụng AGY hay gửi phần nội dung repo liên quan đến task cho AGY/Gemini ở mỗi task. Chỉ chia sẻ nội dung cần thiết cho task; không gửi secret, token, API key hay thông tin đăng nhập. Tiếp tục tuân thủ sandbox, quy trình approval và các quy tắc AGY khác; không dùng `--dangerously-skip-permissions`.

- Quyền này có hiệu lực cho đến khi user thay đổi hoặc thu hồi.
- User tự thực hiện mọi thao tác nộp bài / submit Public LB; agent không submit thay user.

## Cách gửi input Kaggle cho user (bắt buộc)

Quy ước user yêu cầu ngày 2026-11-02, áp dụng cho **Codex, Claude Code, DeepSeek Harness (`dsh`) và Antigravity (`agy`)**:

- Khi hướng dẫn Add Input trên Kaggle, **luôn gửi cả tên input và URL đầy đủ trên cùng một dòng**, mỗi input một dòng, để user dễ copy. Không chỉ gửi tên hoặc chỉ gửi link.
- Ví dụ định dạng: `lifemate-asr-ft-gipformer https://www.kaggle.com/code/<owner>/lifemate-asr-ft-gipformer`.
- Khi trả lời user, thay `<owner>` bằng owner thật lấy từ metadata local hoặc nguồn đã xác nhận; không bắt user tự ghép link. Notebook Output dùng URL `/code/<owner>/<slug>`; dataset dùng `/datasets/<owner>/<slug>`.
- Nếu cần chọn version/checkpoint cụ thể, ghi chú ngay dưới input tương ứng. Phân biệt input bắt buộc với input khuyến nghị.
- Trong file được git theo dõi, ví dụ vẫn dùng `<owner>` / `<user>` theo quy tắc bảo mật tài khoản bên dưới; link đầy đủ có owner thật được gửi trực tiếp trong hội thoại.
- **Ưu tiên gắn sẵn mọi input cần thiết ngay trong file `.ipynb`** (dataset, Notebook Output/checkpoint, wheels nếu dùng và các input khác Kaggle hỗ trợ), kèm GPU/Internet phù hợp, để user **Import Notebook → Save & Run All**. Không chỉ thêm vào `kernel-metadata.json` vì Import không đọc file đó.
- Lấy ID/version thật từ Kaggle, gắn vào `metadata.kaggle.dataSources` theo đúng loại nguồn; pin version có đủ file/checkpoint cần dùng và kiểm quyền truy cập của tài khoản chạy. Không đoán ID, không tự đổi input private thành public. Giữ `dataset_sources` / `kernel_sources` / `model_sources` trong metadata CLI nhất quán cho luồng push.
- Chỉ yêu cầu Add Input thủ công khi Kaggle không hỗ trợ gắn sẵn, chưa có quyền truy cập hoặc chưa xác nhận được ID/version; khi đó nói rõ phần còn thiếu và vẫn gửi **tên + URL đầy đủ**. Không khẳng định import là chạy được nếu chưa kiểm các input bắt buộc.

## Ý nghĩa từng folder

### `.vscode/docs/` — Thông tin cuộc thi (CHỈ ĐỌC)
- Chứa quy chế, thể lệ, đặc tả kỹ thuật 2 track, công thức chấm điểm, prompt mẫu.
- Đây là nguồn sự thật. Khi cần biết luật, format nộp bài, giới hạn model, metric → đọc ở đây, không đoán.
- Không sửa, không thêm file vào đây trừ khi user yêu cầu.

| File | Nội dung |
| :--- | :--- |
| `COMPETITION_OVERVIEW_2026.md` | Tổng quan, timeline, quy chế nộp bài & Docker |
| `AGENT_CHEATSHEET.md` | Tra cứu nhanh + các cạm bẫy |
| `TRACK1_LIFEMATE_SPECIFICATION.md` | Đặc tả track LifeMate |
| `TRACK2_DATAMATE_SPECIFICATION.md` | Đặc tả track DataMate |
| `OFFICIAL_METRICS_AND_MATCHING_RULES.md` | Công thức chấm điểm, quy tắc so khớp |
| `PROMPT_TEMPLATES_AND_EXAMPLES.md` | Prompt & few-shot mẫu |
| `zalo-ai-challenge-regulations-vi.pdf` | Thể lệ gốc — ưu tiên cao nhất khi có mâu thuẫn |

### `question-zaic-2026/` — FAQ / giải đáp chính thức của BTC (CHỈ ĐỌC)

| File | Nội dung |
| :--- | :--- |
| `FAQ_ZAIC2026_chuyen_mon.md` | Giải đáp chuyên môn: chung 2 track, LifeMate, DataMate |
| `FAQ_ZAIC2026_quy_trinh_ky_thuat.pdf` | Thủ tục: tuổi, đội, gộp/xóa đội, số lượt nộp |

- Giải đáp của BTC, bổ sung cho thể lệ: khi `.vscode/docs/` không nói rõ hoặc nói khác FAQ thì theo FAQ; mâu thuẫn với thể lệ gốc (PDF) thì báo user. Đọc FAQ trước khi quyết định về dữ liệu, giới hạn tham số, cách chấm, thời gian, Docker.
- Điểm chính (đọc file để biết chi tiết):
  - **Public test**: không dùng để train, inference, sinh dữ liệu hay rút thông tin train (kể cả tool catalog, `zaic_tools`, state, shop file, rulebook public). Tập train (kể cả môi trường / state train) dùng thoải mái.
  - **Synthetic / distill**: được dùng model lớn hơn hoặc API bên ngoài để sinh dữ liệu train (kiểm license API). Phải nộp code train, xử lý dữ liệu và dữ liệu synthetic / thủ công để reproduce. Inference offline, chỉ model đúng giới hạn.
  - **Đếm tham số**: MoE tính tổng (Gemma-4-E2B = 5,1B); theo tên chính thức nếu có; LoRA vẫn tính; thư viện có LLM cũng tính; LifeMate không tính vision encoder.
  - **Thời gian (LifeMate)**: 30 s/mẫu tính từ lúc nhận đầu vào (gồm ASR cả history, mọi vòng tool) tới khi có kết quả; không tính load model (load 1 lần trước vòng lặp).
  - **Chấm LifeMate**: read call và call lỗi vẫn tính vào F1; thừa tham số tùy chọn vẫn khớp, nhưng write call có tham số làm đổi state thì 0 điểm. `sys.ask_missing_info`: tập params phải giống hệt (không xét thứ tự), chỉ hỏi tham số bắt buộc còn thiếu. Không đọc state trực tiếp lúc inference, chỉ qua tool call.
  - **DataMate**: BTC chạy lại Docker tối đa 2 lần trên 2×5090; câu trả lời bằng Python thẳng có thể để `code` / `output` rỗng trong log. Private test tự chạy bằng đúng Docker nộp cuối.
  - **Nộp bài**: tối đa 5 lượt/ngày/đề; Docker tối đa 2 lần, lấy lần cuối, BTC không chạy thử trước; hòa điểm thì xét thời gian inference. Khóa sửa đội từ 00:00 16/11/2026. Dữ liệu cuộc thi không dùng cho mục đích khác.
- BTC cập nhật FAQ thì sửa phần tóm tắt này cho khớp.

### `Docker_Guide_ZAC2026_LifeMate.md` (+ `.pdf`) — Hướng dẫn chính thức build Docker nộp bài LifeMate (CHỈ ĐỌC)

Đọc toàn bộ file này trước khi viết `predict.py` / `predict.sh` / `predict_notebook.ipynb`, Dockerfile hay `training_code/` cho bản nộp.

**Quy trình làm Docker LifeMate (chuẩn bị → thuê máy build → nộp → destroy → ngày private test): [`DOCKER_RUNBOOK_LIFEMATE.md`](DOCKER_RUNBOOK_LIFEMATE.md).** Mọi agent đọc và làm theo file này khi đụng tới Docker, thuê máy Vast.ai hay private test; làm xong bước nào thì đánh dấu trong file và ghi kết quả vào `.vscode/history_plan/lifemate.md` (quy ước user 2026-11-12; là ngoại lệ được phép của quy tắc "không tạo file plan").

Điểm chính:

- **Môi trường chấm (phần cứng)**: theo luật Track 1: *"each sample must be processed within 30 seconds; samples that time out or fail to execute score 0. The solution must run fully offline… Scoring hardware: 1 NVIDIA A30 GPU, a 16-core Intel Xeon Gold 6442Y CPU and 64 GB RAM"* → **1× A30 24 GB, Xeon Gold 6442Y 16 nhân, RAM 64 GB**. Docker guide (`.md` + `.pdf`) **ghi nhầm phần cứng** (RTX 5090 32 GB, Xeon Gold 6459C, driver 595.58.03): bỏ qua phần đó; **mọi thông tin khác trong guide vẫn đúng** (quy ước user 2026-11-12). Thiết kế và đo 30 s/mẫu theo A30: VRAM ≤ 24 GB, image chạy được trên A30 (sm_80); Vast không có A30 → đo trên RTX 3090 24 GB (băng thông bộ nhớ ≈ A30). Base image CUDA ≤ 13.2 (ví dụ `nvidia/cuda:13.2.0-devel-ubuntu22.04`). Lúc chấm container **không có mạng**: mọi model (ASR, LLM, tokenizer) phải nằm sẵn trong image, không tải HF lúc chạy.
- **`/code` cần có**: `predict.sh`, `predict.py`, `requirements.txt`, `start_jupyter.sh` (jupyter lab port 9777, password/token `zac2026`, phải cài `jupyterlab`), `predict_notebook.ipynb`, `README.md`, `saved_models/`, `training_code/` (kèm README).
- **Input**: BTC mount `/data/private_test/` (read-only) cùng cấu trúc public test: `<split>.jsonl`, `<split>_tools_catalog.json`, `audio/<id>/<id>.wav` (+ `<id>_u1.wav`… cho history), `zaic_tools/`. Import `zaic_tools` từ `/data/<split>` (không dùng bản đóng trong image); **không đọc `<split>_environment/`**, chỉ truy cập qua tool call; đúng **một `ToolEnv` mỗi mẫu**.
- **Output**: `predict.sh` ghi `/result/submission.jsonl` (tự tạo `/result`), mỗi dòng `{"id", "tool_calls", "state_hash", "time"}` với `time` = ms đo từ trước khi đọc audio tới khi xong mẫu; in thời gian load model và predict ra stdout. Hyperparameter đặt mặc định trong code.
- **Notebook đo thời gian** `predict_notebook.ipynb`: các cell tách riêng (1) set seed, (2) load model, (3) đọc test case (tự dò split qua `*_tools_catalog.json`), (4) loop dự đoán từng mẫu; BTC chỉ Run All. Ghi `/result/jupyter_submission.jsonl` (prefix `jupyter_`), điểm phải giống `submission.jsonl` thì BTC mới dùng trường `time`.
- **`training_code/` + README**: README mô tả ý tưởng (ASR, LLM: tên, số tham số, context length; vòng lặp agent; dữ liệu + cách sinh synthetic). BTC reproduce train có internet: dữ liệu train / model upload lên HF (hoặc tương tự), ghi URL, **không sửa sau deadline**. Không đóng base model vào image, chỉ weights fine-tune dùng lúc inference. Cố định seed cả train lẫn inference.
- **Đóng gói và nộp**: `docker commit` → `docker save <image> | gzip > zac2026_SOH_12A7.tar.gz` (tag `zac2026-soh_12a7:v1`), kiểm lại bằng `docker load` + chạy `predict.sh` với `--gpus` và mount `/data:ro`, `/result`. `md5sum`, upload Google Drive "Anyone with the link", nộp link + checksum qua form "Solution Submission" trước **23:59 16/11/2026**; tối đa 2 lần, BTC lấy lần cuối. Private test phát hành 9:00 20/11, đội tự chạy Docker nộp cuối và nộp JSONL trước 23:59 23/11. Agent chỉ chuẩn bị; user tự upload và nộp.

### `.vscode/extracted_images/` — Ảnh công thức trích từ đề (CHỈ ĐỌC)

### `.vscode/history_plan/` — Tracking (mỗi track một file)
- `lifemate.md`, `datamate.md`: bảng mọi run Kaggle (cách làm → `run_id` → kết quả → kết luận), log nộp Public LB, và kiến thức đã kiểm chứng / ngõ cụt / nhóm lỗi / ý tưởng.
- Không tạo thêm file: không run card riêng, không plan riêng, không snapshot. Quy ước: `.vscode/history_plan/README.md`.

### `notebook-kaggle/` — Nơi implement & chạy thử nghiệm
- Mỗi track một thư mục con: `notebook-kaggle/lifemate/`, `notebook-kaggle/datamate/`.
- Chứa code thử nghiệm + `kernel-metadata.json` để push lên Kaggle.
- Code ở đây **chạy trên Kaggle**, không phải môi trường local. Đường dẫn dữ liệu dùng `/kaggle/input/...`.
- Mỗi thư mục track có `README.md` mô tả kernel của track đó.
- **Tên file notebook không được trùng** trong toàn bộ `notebook-kaggle/`, kể cả khi ở khác thư mục (Kaggle Import Notebook và tab Output chỉ hiện tên file). Đặt `<track>_<cách làm>_<biến thể>.ipynb`, ví dụ `lifemate_agent_dev.ipynb`, `lifemate_agent_sft.ipynb`. Tạo bản sao cho experiment mới thì đổi tên file luôn, và sửa `code_file` trong `kernel-metadata.json` cho khớp (sai tên thì `kaggle kernels push` lỗi).
- Mọi notebook của track phải có sẵn input dataset cuộc thi: xem mục "Input dataset trong notebook" bên dưới.

### `Link_data.txt` — Link dataset Kaggle của 2 track

### `dataset/` — Bản local dataset cuộc thi của 2 track (CHỈ ĐỌC, gitignored)
- Đã tải sẵn trên máy, cùng nội dung với 2 dataset Kaggle `thanhkhil/zaloai-<track>-dataset`. Đường dẫn tính từ root repo:

| Track | Thư mục local | Nội dung |
| :--- | :--- | :--- |
| LifeMate | `dataset/lifemate/train+public_test/` | `train/`, `public_test/`, `README.md`, `VERSION` |
| DataMate | `dataset/datamate/` | `train/` (`questions.jsonl`, `answers.jsonl`, `calendar.csv`, `rulebook.md`, `data/`), `public_test/` (như train, không có `answers.jsonl`) |

- Muốn xem format dữ liệu, làm EDA, đếm mẫu, đọc câu hỏi / đáp án mẫu, hay thử nhanh logic không cần GPU → đọc trực tiếp ở đây, **không tải lại** bằng `kaggle datasets download`.
- Chỉ dùng thư mục của track đang làm; không trộn dữ liệu 2 track.
- Không sửa, không xóa, không thêm file vào `dataset/`; output, cache, file tạm để ở scratchpad hoặc thư mục ngoài repo.
- Không commit (`dataset/` đã nằm trong `.gitignore`).
- Notebook trong `notebook-kaggle/` chạy trên Kaggle nên vẫn đọc `/kaggle/input/...`; không hard-code đường dẫn `dataset/...` vào notebook. Script chạy local thì nhận đường dẫn qua tham số / biến môi trường, mặc định trỏ vào `dataset/<track>/`.

## Luồng làm việc

1. **Plan** — đọc docs liên quan trong `.vscode/docs/` và file tracking `.vscode/history_plan/<track>.md` của track. Kế hoạch trao đổi trực tiếp với user, không tạo file plan.
2. **Implement** theo plan vào `notebook-kaggle/<track>/`.
3. **Chạy trên Kaggle** (push kernel, lấy output).
4. **Ghi kết quả** vào `.vscode/history_plan/<track>.md`.

## Kaggle CLI & pool 9 tài khoản

Máy đã cài sẵn `kaggle` CLI và công cụ quản lý nhiều tài khoản `kaggle-acc` (alias `kaggle-switch`).

**Danh sách tài khoản**: nằm trong file local `AGENTS.local.md` ở root repo (gitignored, chỉ có trên máy chủ repo). Nếu file tồn tại, **đọc nó trước khi dùng Kaggle**. Nếu không có, chạy `kaggle-acc list` để xem các tài khoản trên máy.

**Không bao giờ ghi username Kaggle vào file được git theo dõi** (AGENTS.md, README, docs, plan, commit message). Trong tài liệu dùng placeholder `<user>` / `<owner>`.

**Lệnh quản lý tài khoản**

```bash
kaggle-acc list                          # xem 9 tài khoản + tài khoản đang active
kaggle-acc current                       # tài khoản đang active
kaggle-acc run <user> kaggle <args...>   # chạy 1 lệnh dưới tài khoản <user> (KHÔNG đổi tài khoản global)
kaggle-switch <user_or_number>           # đổi tài khoản global (ghi đè ~/.kaggle/kaggle.json)
```

**Lệnh chạy thử nghiệm** (`<dir>` là thư mục chứa `kernel-metadata.json`, ví dụ `notebook-kaggle/lifemate`)

```bash
kaggle kernels push -p <dir>                       # đẩy code lên và chạy kernel
kaggle kernels status <owner>/<kernel-slug>        # xem trạng thái lần chạy mới nhất
kaggle kernels output <owner>/<kernel-slug> -p <dir>/output   # tải output (submission.jsonl, log) về
kaggle datasets download -d thanhkhil/zaloai-lifemate-dataset # tải dataset (tương tự cho datamate)
```

**Rules khi dùng Kaggle**

- Ưu tiên `kaggle-acc run <user> ...` thay cho `kaggle-switch`. `kaggle-switch` đổi tài khoản cho cả máy, làm hỏng việc của agent khác đang chạy song song.
- `kernel-metadata.json` **bị gitignore** vì chứa username, chỉ có trên máy local; không tạo file `.example.json`. Thư mục nào chưa có thì viết mới (copy từ thư mục notebook khác rồi sửa `id`, `title`, `code_file`).
- **Chủ sở hữu khi push (quy ước user 2026-11-04, bắt buộc với Codex, Claude Code, `agy`, `dsh`):** mọi notebook/kernel và dataset đẩy hay tạo trên Kaggle (`kaggle kernels push`, kể cả `--no-run`; `kaggle datasets create` / `version`) **chỉ thuộc tài khoản mặc định `acc3`** (username trong `AGENTS.local.md`): `id` trong `kernel-metadata.json` / `dataset-metadata.json` là `<acc3>/<slug>`, chạy bằng `kaggle-acc run <acc3> kaggle ...`. Không push, không tạo kernel/dataset trên 8 tài khoản còn lại, kể cả khi `acc3` hết quota GPU.
- Hết quota GPU → báo user notebook nào cần chạy (tên + URL đầy đủ); **user tự share thủ công** notebook đó cho tài khoản còn GPU trên Kaggle. Không copy hay push lại sang tài khoản khác. Lệnh chỉ đọc (status, output, download, list) dùng tài khoản nào cũng được. Ghi tài khoản đã chạy (bí danh `acc<N>`) khi log kết quả vào `.vscode/history_plan/<track>.md`.
- **Notebook nhiều phiên: không quick-save giữa 2 phiên (quy ước user 2026-11-11, Codex, Claude Code, `agy`, `dsh`):** Kaggle không cho chọn version khi Add Input Notebook Output: nó luôn lấy **version mới nhất** của notebook. `kaggle kernels push --no-run` (quick-save) tạo version mới **không có output**, nên phiên 2 sẽ không thấy checkpoint của phiên 1. Lần 2026-11-11 (lm-sft-096, lm-sft-097) phải tạo dataset checkpoint riêng để chữa, rất mất thời gian.
  - Từ lúc phiên 1 chạy cho tới khi phiên 2 đã bắt đầu, **không push / quick-save notebook đó** (kể cả `--no-run`, kể cả chỉ để gắn input). Gắn `sourceId` của version phiên 1 vào `.ipynb` không đảm bảo giao diện dùng đúng version đó.
  - Phiên 2: user mở notebook → Add Input output của chính notebook đó (version mới nhất = version phiên 1) → Save & Run All. Agent chỉ hướng dẫn, gửi tên + URL; không sửa notebook.
  - Cần sửa code sau phiên 1 → **hỏi user trước**; nếu vẫn phải push thì đưa checkpoint phiên 1 lên dataset `<acc3>/<slug>-ckpt<step>` (giữ tên thư mục mà `resume_dirs` tìm, ví dụ `sft_xxx/ckpt-*`; `--dir-mode zip` bị Kaggle giải nén mất lớp thư mục ngoài nên phải lồng thêm 1 lớp), share cho pool, rồi mới push.
  - Phiên 2 chạy: kiểm log trong ~15 phút đầu có dòng `resumed from .../ckpt-<step>`; nếu thấy train lại từ step 10 → Stop ngay.
- **Đề xuất account chạy mỗi notebook (quy ước user 2026-11-11, Codex, Claude Code, `agy`, `dsh`):** mỗi lần giao notebook cho user chạy (notebook mới, sau khi sửa, phiên 2), chạy `python3 notebook-kaggle/kaggle_quota.py --need <giờ GPU ước tính>` (chỉ đọc quota tuần của cả pool) rồi ghi rõ trong câu trả lời: **account nên chạy (username + email đăng nhập, lấy trong `AGENTS.local.md`)**, giờ còn lại, và 1 account dự phòng. Ưu tiên `acc3` nếu đủ giờ cho mọi phiên; không thì account còn nhiều giờ nhất đủ cả các phiên; không dồn 2 notebook nặng vào 1 account vượt quota. Notebook vẫn thuộc `acc3`; user tự share cho account được đề xuất. Không ghi username/email vào file được git theo dõi.
- **Share dataset cho cả pool (quy ước user 2026-11-10, Codex, Claude Code, `agy`, `dsh`):** mỗi dataset Kaggle tạo trên `acc3` (create hoặc version mới) phải share quyền đọc cho **cả 8 tài khoản còn lại** (danh sách trong `AGENTS.local.md`), trong cùng lượt làm việc, để account nào chạy notebook cũng Add Input được. **Notebook thì không share: user tự share thủ công.** Cách làm an toàn:
  1. `kaggle-acc run <acc3> kaggle datasets metadata <acc3>/<slug> -p <thư mục tạm ngoài repo>` để tải metadata hiện tại.
  2. Giữ nguyên `isPrivate: true` và các trường khác; gộp vào `collaborators` mỗi tài khoản còn thiếu dạng `{"username": "<user>", "role": "READER"}`, không xoá người đã có.
  3. `kaggle-acc run <acc3> kaggle datasets metadata <acc3>/<slug> --update -p <thư mục đó>`.
  4. Tải lại metadata để kiểm: vẫn `isPrivate: true` và đủ 8 tài khoản. Lệnh update đặt `isPrivate=false` nếu file thiếu trường này, nên **không bao giờ update từ file tự viết tay**.
- Không in, không commit API key Kaggle; không sửa `~/.kaggle/kaggle.json` bằng tay.

## Input dataset trong notebook (bắt buộc với mọi agent)

User **Import Notebook thủ công** trên Kaggle; Import chỉ đọc file `.ipynb`, không đọc `kernel-metadata.json`. Vì vậy mỗi notebook `notebook-kaggle/<track>/**/*.ipynb` (trừ `wheels/build_wheels.ipynb`) phải có khối `metadata.kaggle` dưới đây trong metadata của notebook (cùng cấp `kernelspec`), để Kaggle tự gắn dataset, GPU T4 x2 và Internet On. Áp dụng khi tạo notebook mới, sao chép notebook, hay ghi lại notebook bằng script (đừng để `nbformat` / `json.dump` làm mất khối này).

LifeMate (`thanhkhil/zaloai-lifemate-dataset`):

```json
"kaggle": {
 "accelerator": "nvidiaTeslaT4",
 "dataSources": [
  {"databundleVersionId": 22447570, "datasetId": 12872794, "sourceId": 21271194, "sourceType": "datasetVersion"}
 ],
 "isGpuEnabled": true,
 "isInternetEnabled": true,
 "language": "python",
 "sourceType": "notebook"
}
```

DataMate (`thanhkhil/zaloai-datamate-dataset`): như trên, thay phần tử `dataSources` bằng

```json
{"databundleVersionId": 22447572, "datasetId": 12872796, "sourceId": 21271196, "sourceType": "datasetVersion"}
```

- Mỗi notebook chỉ gắn dataset của track mình, không trộn 2 track.
- Đồng thời giữ `"dataset_sources": ["thanhkhil/zaloai-<track>-dataset"]` trong `kernel-metadata.json` (cho `kaggle kernels push`).
- Id ở trên là version 1 của 2 dataset (kiểm 2026-10-29). BTC ra version mới thì lấy lại id (trang dataset → request `GetDatasetBasics`: `datasetVersionId` = `sourceId`, `versionId` = `databundleVersionId`) rồi sửa ở đây và mọi notebook.
- Input private (`build-wheels`, cache, checkpoint) chỉ gắn sẵn khi đã xác nhận tài khoản chạy có quyền truy cập; notebook dùng chung nhiều account phải kiểm quyền từng account, không giả định account khác tự gắn được. Quy ước user 2026-11-02 ưu tiên gắn sẵn input để import là chạy.
- Kiểm tra trước khi báo xong:

```bash
python3 -c "import json,glob;[print(p, [d['datasetId'] for d in json.load(open(p))['metadata'].get('kaggle',{}).get('dataSources',[]) if d.get('sourceType')=='datasetVersion'] or 'THIẾU') for p in sorted(glob.glob('notebook-kaggle/*/*/*.ipynb'))]"
```

## Internet On cho mọi notebook (bắt buộc với Codex, Claude Code, `agy`, `dsh`)

Quy ước user 2026-11-11: mọi notebook Kaggle phải chạy với **Internet On**. Kaggle hay để mặc định Off (Import, Copy & Edit, share sang account khác), dù file đã ghi On; chạy với Internet Off thì tải model / pip lỗi sau nhiều phút.

- File: `metadata.kaggle.isInternetEnabled: true` trong mọi `.ipynb` (kể cả `wheels/build_wheels.ipynb`) và `enable_internet: true` trong mọi `kernel-metadata.json`. Tạo, sao chép hay ghi lại notebook bằng script không được làm mất 2 cờ này.
- **Tạo notebook mới / sao chép / ghi lại notebook → luôn Internet On ngay từ lúc tạo** (quy ước user 2026-11-12): sau khi tạo hoặc sửa notebook và **trước mọi `kaggle kernels push`** (kể cả `--no-run`), chạy `python3 notebook-kaggle/check_internet.py --fix` (bật cờ còn thiếu ở mọi `.ipynb` + `kernel-metadata.json`), rồi `python3 notebook-kaggle/check_internet.py` phải in `OK`. Claude Code có hook trong `.claude/settings.json` tự chạy script này sau mỗi lần ghi file / chạy lệnh và trước `kernels push`; Codex, `agy`, `dsh` không có hook nên phải tự chạy.
- Code: cell setup đầu tiên của notebook có tải gì (model, pip, HF) phải kiểm mạng và dừng ngay nếu Off, ví dụ `socket.create_connection(("huggingface.co", 443), timeout=15)` → `raise RuntimeError("bật Settings → Internet On rồi Save & Run All lại")`.
- Trả lời user: mỗi lần giao notebook, nhắc **bật Settings → Internet On** (kèm T4 x2) trước Save & Run All, nhất là khi chạy trên account được share. Account chưa xác minh số điện thoại không bật được Internet: chọn account khác.

## Tận dụng Kaggle 2× T4 (bắt buộc khi viết notebook GPU)

- Model vừa một T4 (16 GB, FP16, không BF16) → **một worker / GPU**, mỗi worker một bản model, shard dữ liệu theo hash ID ổn định (`CUDA_VISIBLE_DEVICES=i`). Chỉ chia model qua 2 card khi model không vừa một card (2 T4 không có NVLink, tensor-parallel chậm).
- Gom batch để vLLM sinh nhiều câu một lượt; **không để GPU chờ CPU**: việc CPU (chạy code, đọc file, tool call) phải chạy song song với lượt sinh kế tiếp hoặc đủ nhỏ.
- Mỗi run ghi `s/mẫu`, peak VRAM, thời gian load model vào `summary.shard*.json` → dòng run trong `.vscode/history_plan/<track>.md`; chỗ GPU còn rảnh đã biết: mục "Chưa kiểm / ý tưởng chờ thử" trong cùng file.

## Thư viện cài thêm: chỉ dùng wheels cho gói nặng (bắt buộc với mọi agent)

**Quy ước người dùng, 2026-10-29 — áp dụng cho Codex, Claude Code, DeepSeek Harness `dsh` và Antigravity `agy`, cả LifeMate và DataMate:** chỉ đưa thư viện nặng, tải/cài lâu hoặc cần biên dịch phức tạp vào bộ wheels dùng chung. Thư viện nhỏ, nhẹ, cài nhanh thì cài trực tiếp trong notebook; **không yêu cầu build lại wheels chỉ vì thêm một gói nhỏ**.

- Xét cả dependency kéo theo, không chỉ kích thước gói chính. Gói nhỏ nhưng kéo torch/CUDA hay nhiều dependency nặng phải xử lý như gói nặng.
- **Gói nhẹ** (ví dụ `wrapt`): cài từ mạng ngay trong cell setup của notebook, vào đúng môi trường sử dụng. Có thể dùng `pip_install(...)` sẵn có hoặc `%pip install ...` / `python -m pip install ...` với đúng Python. Không bắt buộc thêm vào `build_wheels.ipynb` hay smoke test của bộ wheels. Nếu đã có wheel thì vẫn có thể tận dụng, không cần xóa khỏi bộ cũ.
- **Gói nặng** (ví dụ vLLM và stack torch/CUDA đi kèm): dùng output `notebook-kaggle/wheels/build_wheels.ipynb` (trên Kaggle: `<owner>/build-wheels`). Notebook Add Input output này (`kernel_sources: ["<owner>/build-wheels"]`); ưu tiên cài offline bằng `--no-index --find-links /kaggle/input/**/wheels`, lỗi thì có thể fallback mạng.
- **Hai danh sách wheels**, ở 2 cell đầu của `build_wheels.ipynb` (mỗi dòng ghi notebook nào dùng):
  - `requirements.txt` → cài vào **môi trường gốc** Kaggle. Không thêm gói kéo theo torch/CUDA mới.
  - `requirements-vllm.txt` → cài vào **venv riêng** `/tmp/venv_vllm`. Ghim phiên bản nặng đã chạy được (`vllm==0.32.0`); gói nhẹ worker cần có thể cài thêm trực tiếp vào venv.
- **Không bao giờ `pip install vllm` vào môi trường gốc**: nó thay torch → torchaudio lệch → ASR / transformers chết (run lm-B-002, dm-D-002). Gói dùng bởi worker vLLM phải cài bằng Python của `/tmp/venv_vllm`, không chỉ cài vào môi trường gốc.

**Khi experiment cần thư viện mới:**
1. Kiểm tra image Kaggle đã có chưa, rồi xét độ nặng và dependency. Gói nhẹ → thêm lệnh cài trực tiếp trong notebook, không bắt người dùng chờ build wheels.
2. Chỉ với gói nặng mới thêm vào đúng danh sách trong `build_wheels.ipynb`, kèm tên notebook dùng nó, và thêm import / chạy thử vào dict `checks` của smoke test trong cùng thay đổi.
3. Khi bộ wheels nặng cần thay đổi, báo người dùng chạy lại `build-wheels` một lần; kiểm `wheels/SMOKE.json` phải toàn OK, ghi phiên bản đã xác nhận vào `.vscode/history_plan/<track>.md` và ghim phiên bản tương ứng.
4. Image Kaggle đổi (Python / CUDA / torch khác) → kiểm tra tương thích, build lại các wheels bị ảnh hưởng khi cần. Notebook nên đặt *Environment: Pin to original environment*.

## Tracking thực nghiệm (bắt buộc với mọi agent)

Mỗi track **một file** `.vscode/history_plan/<track>.md`. Áp dụng cho Codex, Claude Code, `agy`, `dsh` và mọi subagent.

- Trước khi đề xuất / chạy thí nghiệm: đọc file tracking của track để không lặp lại run cũ hay ngõ cụt.
- Mỗi lần chạy trên Kaggle (kể cả hỏng) = **một dòng** trong bảng Runs; nộp Public LB = một dòng trong bảng nộp. Quy ước `run_id` và account bí danh `acc<N>`: xem `.vscode/history_plan/README.md`.
- **Experiment chưa xong phải được ghi lại (quy ước user 2026-11-10):** mỗi file track có mục **"Đang chờ"** ở đầu file (quy ước: `.vscode/history_plan/README.md`). Quick-save / push / tạo run mới → thêm dòng ngay trong cùng lượt làm việc; trạng thái đổi → sửa dòng; ghi kết quả xong hoặc user bỏ → xóa dòng. Không để thông tin chỉ nằm trong hội thoại, vì phiên sau hay agent khác không thấy.
- **Đầu mỗi phiên làm việc với một track**, và khi user hỏi "còn gì đang chờ / notebook nào chưa xong": đọc mục "Đang chờ", kiểm `kaggle kernels status` (lệnh chỉ đọc) của các dòng liên quan, báo user **toàn bộ** danh sách (tên + URL đầy đủ với owner thật), không chỉ run mới nhất. Kernel đã COMPLETE mà chưa ghi kết quả → nhắc user và đổi trạng thái thành `đã chạy, chưa ghi kết quả`.
- **Synthetic data phải ghi lại phương pháp (quy ước user 2026-11-10):** mỗi đợt sinh dữ liệu (text, tool call, state, audio TTS, augmentation, kể cả do subagent / `agy` / Codex sinh) → một dòng trong mục **"Dữ liệu synthetic"** của `.vscode/history_plan/<track>.md`, ghi ngay trong cùng lượt làm việc: output, nguồn đầu vào, phương pháp (model/API + license, prompt, script, cách lọc/duyệt), số mẫu, run dùng. Lý do: BTC yêu cầu nộp kèm Docker dữ liệu synthetic và quy trình tạo để reproduce.
- **Không dùng public test để sinh dữ liệu (giải đáp BTC 2026-11-10):** không dùng câu hỏi, audio, state, catalog tool hay simulator `zaic_tools` của public test (DataMate: kể cả file shop của public) để sinh dữ liệu, chẩn đoán lỗi, viết rule hay chọn biến thể. Chỉ dùng tập train và dữ liệu ngoài đúng license. Đáp án API trên public chỉ phục vụ hạng mục API.
- Kết luận đã kiểm chứng → một dòng trong mục "Đã xác nhận" (ngày + run_id/nguồn).
- **Không tạo file mới** cho plan, run card, snapshot; không tạo lại thư mục `planning-research/`. Bản cũ xem bằng `git log -p`.

## Chấm tạm khi hết quota nộp Public LB (LifeMate)

Quy ước user ngày 2026-11-08, áp dụng cho Codex, Claude Code, `agy`, `dsh`:

- **Chỉ chấm khi user yêu cầu.** Mặc định user chấm bằng hệ thống BTC; không tự chấm bằng bản API, kể cả khi biết đã hết quota.
- Khi user yêu cầu (thường lúc đã hết 5 lượt nộp trong ngày), chấm tạm submission SLM bằng bản API **user chỉ định** (các bản API vẫn đang được cập nhật; không tự chọn bản mới nhất) làm đáp án, với scorer local (hash gate + call F1).
- Đây là **ước lượng**, không phải nhãn thật: bản API vẫn sai vài phần trăm. Chấm kèm một bản SLM đã có LB thật để xem chênh lệch, báo chênh lệch cặp + CI95, và ghi vào `.vscode/history_plan/<track>.md` là "ước lượng tạm bằng bản API vX".
- Chỉ dùng để biết sớm bản nào nhiều khả năng cao hơn. Có quota thì vẫn nộp để lấy điểm LB thật; quyết định cuối theo LB.
- **Không** dùng đáp án API để train, sinh dữ liệu train, hay dò hàng loạt biến thể / siêu tham số cho giải pháp SLM (spec Track 1 mục 6.3 cấm gán nhãn public_test để huấn luyện hay tinh chỉnh).

## Tra cứu model và paper (MCP có sẵn ở cả 4 agent)

- **Hugging Face MCP** (`huggingface`): kiểm model trước khi dùng — số tham số thật, ngày phát hành (LifeMate: trước 26/10/2026; DataMate: trước 01/10/2026), license, revision, file weights. Ghi kết quả vào mục "Đã xác nhận" của `.vscode/history_plan/<track>.md`.
- **arXiv MCP** (`arxiv`, gói `@cyanheads/arxiv-mcp-server`): tìm và đọc paper (`arxiv_search_papers`, `arxiv_read_paper`). Dẫn link arXiv trong `.vscode/history_plan/<track>.md` khi dùng ý tưởng từ paper.
- Không có MCP trong phiên hiện tại thì dùng `fetch` tới `huggingface.co` / `arxiv.org`; không đoán số tham số hay ngày phát hành từ trí nhớ.

## Job dài trên máy thuê GPU (Vast): không dùng timeout, tự biết khi xong (bắt buộc với Codex, Claude Code, `agy`, `dsh`)

**Thuê máy Vast đúng loại VM (bài học 2026-11-14):** chỉ thuê bằng **template** "Ubuntu 22.04 VM" hash `5df39691ff50e9d67c831bbfc40dbcb8` (`vastai create instance <offer_id> --template_hash 5df39691ff50e9d67c831bbfc40dbcb8 --disk 150 --ssh --direct`): template này mang cờ bật chế độ VM. Truyền `--image vastai/kvm:...` trần thì Vast chạy thành **container** (không có systemd / docker, phải hủy thuê lại). Không dùng template `eb81138672b619694cbce2fda9414035` (`onstart` chạy script lạ). Thuê xong kiểm ngay `ssh zac-vast 'cat /proc/1/comm; which docker'` phải ra `systemd` + đường dẫn docker; sai thì destroy luôn, thuê lại đúng offer bằng template. Chi tiết: bước 2 của `DOCKER_RUNBOOK_LIFEMATE.md`.

**Thuê + cài máy bằng một lệnh (quy ước user 2026-11-14):** không làm tay từng bước (thuê, attach key, kiểm VM, cài driver, reboot, rsync dữ liệu, `docker load`). Luôn dùng script `notebook-kaggle/lifemate/docker-submit/vast/vast_up.sh` (chạy trên máy local), script làm hết các bước trên và chép `exp.sh` vào `/work`:

```bash
notebook-kaggle/lifemate/docker-submit/vast/vast_up.sh                  # tự chọn VM RTX 3090 rẻ nhất (≥ 60 GB RAM, ≥ 12 nhân), thuê + cài
notebook-kaggle/lifemate/docker-submit/vast/vast_up.sh --offer <id>     # thuê đúng offer (thêm --disk 80 cho private test)
notebook-kaggle/lifemate/docker-submit/vast/vast_up.sh --instance <id>  # máy đã thuê (do user hay agent khác thuê): chỉ cài, chạy lại được
#   --gdrive <file_id>: tải .tar.gz image từ Drive + docker load;  --no-data: không rsync public test + docker-submit
```

- Chạy ở nền (Claude Code: Bash `run_in_background`; Codex / `agy` / `dsh`: lệnh blocking timeout tool lớn nhất, hết thì chạy lại với `--instance <id>`), không bọc `timeout`. Xong khi in `VAST_UP_OK <id>`; lỗi in `VAST_UP_FAIL <lý do>` → báo user ngay.
- Kết quả: driver ≥ 595 + `docker --gpus` CUDA 13.2 chạy được, `/work/data/public_test` (634 mẫu), `/work/data20/public_test` (20 mẫu), `/work/docker-submit`, `/work/exp.sh <tên> <data20|data> [-v ...]` (chạy image offline, ra `/work/out_<tên>/`). Sau đó dùng `ssh zac-vast` / VS Code Remote-SSH `zac-vast` như thường.
- Thiếu bước nào (gói mới, bước cài mới) thì **sửa `vast/remote_setup.sh` hoặc `vast_up.sh`**, không cài tay riêng trên máy, để lần thuê sau tự có.
- Thuê máy tốn tiền: chỉ thuê khi user yêu cầu; xong việc nhắc user destroy (`vastai destroy instance <id>`).

Quy ước user 2026-11-14: agent hay bọc job trên VM bằng timeout rồi bị cắt giữa chừng, hoặc ngủ cố định rồi mới xem lại, mất nhiều thời gian (VM tính tiền theo giờ). Agent phải **tự phát hiện job xong** rồi báo ngay.

- **Không** bọc job dài (`docker build` / `load` / `save`, rsync, `prepare_models.sh`, predict 634 mẫu, nbconvert, `hf upload`, rclone, apt) bằng `timeout N`, timeout của lệnh SSH hay timeout ngắn của tool shell; **không** `sleep N` cố định rồi mới kiểm. Thời gian ước tính chỉ để báo user, không phải điều kiện dừng.
- **Chạy tách khỏi phiên SSH** để timeout của tool / rớt SSH không giết job: `docker run -d --name <job> ...`, hoặc
  `ssh zac-vast 'mkdir -p /work/logs; nohup bash -c "<lệnh>; echo EXIT=\$? > /work/logs/<job>.done" > /work/logs/<job>.log 2>&1 & echo $! > /work/logs/<job>.pid'`.
  Log ra file, cuối job ghi file `.done` chứa exit code.
- **Chờ bằng điều kiện, không bằng giờ**: một lệnh chờ tự thoát khi có `.done` **hoặc** job không còn sống (chết giữa chừng cũng thoát ngay), rồi in exit code + cuối log:
  `ssh zac-vast 'while [ ! -f /work/logs/<job>.done ] && kill -0 $(cat /work/logs/<job>.pid) 2>/dev/null; do sleep 15; done; cat /work/logs/<job>.done; tail -n 30 /work/logs/<job>.log'`
  (job docker: thay `kill -0 ...` bằng `[ -n "$(docker ps -q --filter name=<job>)" ]`). Claude Code chạy lệnh chờ bằng Bash `run_in_background` để harness báo khi xong; Codex / `agy` / `dsh` chạy lệnh chờ blocking với timeout tool lớn nhất có thể, hết timeout tool thì chạy lại lệnh chờ (job vẫn chạy vì đã tách), không chạy lại job.
- Không dùng `pgrep -f` / `pkill -f` với chuỗi có trong chính lệnh đó (tự khớp, không bao giờ thoát / tự kill SSH).
- Log đứng yên lâu bất thường (ví dụ > 15 phút không có dòng mới, GPU 0%) → kiểm `nvidia-smi`, `dmesg`, báo user; **không tự kill** tiến trình đang kẹt trong lệnh CUDA (lần 2026-11-13 dính Xid 13, phải reboot).
- Job xong (thành công hay lỗi) → báo user ngay trong lượt đó, không đợi user hỏi.

## Rules chung

- Luôn xác định đang làm track nào; không trộn code/plan của LifeMate và DataMate.
- Code thuộc về `notebook-kaggle/`, ghi chép kết quả thuộc về `.vscode/history_plan/<track>.md`. Không đặt sai chỗ.
- Không commit dữ liệu, model weights, file audio, `submission.jsonl`.

## Giữ repo gọn (bắt buộc với Codex, Claude Code, `agy`, `dsh`)

Quy ước user ngày 2026-11-09: trong repo chỉ giữ file còn cần; file đã dùng xong thì bỏ.

- **Giữ:** notebook `.ipynb`, script và test đi kèm, `kernel-metadata.json`, file tracking, và file nộp `submission.jsonl` của các run (để ở `<notebook>/results/`, đã gitignore) cùng file nhỏ đi kèm như `verification.json`.
- **Không tải output Kaggle vào repo.** `kaggle kernels output` tải vào scratchpad hoặc thư mục tạm ngoài repo, dùng `--file-pattern` để chỉ lấy file nhỏ cần thiết (RESULT.json, per_id_scores.jsonl, submission.jsonl, verification.json). Không tải checkpoint, bản sao `lib/`, log lớn trừ khi cần.
- **Dùng xong thì bỏ:** output Kaggle, cache, file tạm, `__pycache__`, script phân tích một lần. Kết quả đã ghi vào `.vscode/history_plan/<track>.md` thì xóa bản tải về (bản gốc vẫn còn trên Kaggle). Nếu lỡ tải vào repo thì chuyển ra ngoài hoặc xóa ngay sau khi ghi kết quả.
- Trước khi báo xong, kiểm `git status --short -uall`: không còn file tạm hay output do agent tạo.

## Git: commit & push

- Chỉ commit / push khi user yêu cầu.
- **Commit chỉ đứng tên user.** Tuyệt đối **không** thêm dòng `Co-Authored-By:` (hay bất kỳ trailer nào) ghi tên agent/AI vào commit message.
- **Không** ghi attribution của agent trong commit message hoặc mô tả PR (ví dụ "Generated with ...", "🤖 ...", tên model/agent).
- Không sửa `git config user.name` / `user.email`. Không force-push trừ khi user yêu cầu rõ ràng.
- Commit message theo kiểu `feat:`, `fix:`, `docs:`, `chore:` như lịch sử repo.
