# AGENTS.md — Zalo AI Challenge 2026

Rules chung cho mọi agent làm việc trong repo này (Codex, Claude Code, Antigravity `agy`, DeepSeek Harness `dsh`).
Cuộc thi có 2 track: **LifeMate** (track 1) và **DataMate** (track 2).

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

## Rules chung

- Luôn xác định đang làm track nào; không trộn code/plan của LifeMate và DataMate.
- Code thuộc về `notebook-kaggle/`, ghi chép kết quả thuộc về `.vscode/history_plan/<track>.md`. Không đặt sai chỗ.
- Không commit dữ liệu, model weights, file audio, `submission.jsonl`.

## Git: commit & push

- Chỉ commit / push khi user yêu cầu.
- **Commit chỉ đứng tên user.** Tuyệt đối **không** thêm dòng `Co-Authored-By:` (hay bất kỳ trailer nào) ghi tên agent/AI vào commit message.
- **Không** ghi attribution của agent trong commit message hoặc mô tả PR (ví dụ "Generated with ...", "🤖 ...", tên model/agent).
- Không sửa `git config user.name` / `user.email`. Không force-push trừ khi user yêu cầu rõ ràng.
- Commit message theo kiểu `feat:`, `fix:`, `docs:`, `chore:` như lịch sử repo.
