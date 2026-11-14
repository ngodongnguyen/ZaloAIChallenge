@AGENTS.md
@AGENTS.local.md

Tên đội thi chính thức: **`SOH_12A7`** (áp dụng cho mọi tài liệu nộp bài, tên file Docker `zac2026_SOH_12A7.tar.gz`, container/image tag `zac2026-soh_12a7:v1` hoặc `zac2026_SOH_12A7:v1`, `README.md` solution).

Hướng dẫn Add Input Kaggle: luôn gửi **tên input + URL đầy đủ trên cùng một dòng**, mỗi input một dòng, để user copy; dùng owner thật trong hội thoại. Theo mục "Cách gửi input Kaggle cho user" trong `AGENTS.md`.

Notebook Kaggle: ưu tiên **gắn sẵn mọi input được hỗ trợ vào `metadata.kaggle.dataSources` trong `.ipynb`**, pin đúng version và kiểm quyền truy cập, kèm GPU/Internet, để user import rồi Run All. Không chỉ sửa `kernel-metadata.json`; chỉ hướng dẫn Add Input thủ công cho phần không thể gắn sẵn, kèm tên + link và lý do.

Thư viện Kaggle: tuân thủ mục thư viện trong `AGENTS.md`. Chỉ thêm gói nặng / cài lâu vào wheels; gói nhỏ, nhẹ (như `wrapt`) cài trực tiếp trong notebook, không yêu cầu rebuild wheels. vLLM luôn ở venv riêng; gói worker cần phải cài vào đúng venv.

Tracking: mỗi track một file `.vscode/history_plan/<track>.md` (bảng run + kết quả + điều đã biết). Mỗi run Kaggle một dòng. Không tạo file plan, run card hay snapshot; không tạo lại `planning-research/`.

Input dataset: mọi notebook phải có khối `metadata.kaggle` (dataset cuộc thi của track, GPU T4, Internet) theo mục "Input dataset trong notebook" trong `AGENTS.md`, vì user Import Notebook thủ công.

Dataset local: bản tải sẵn của 2 track ở `dataset/lifemate/train+public_test/` và `dataset/datamate/{train,public_test}/` (chỉ đọc, gitignored). Đọc trực tiếp khi cần xem format / EDA, không tải lại; notebook Kaggle vẫn dùng `/kaggle/input/...`. Chi tiết: mục `dataset/` trong `AGENTS.md`.

Kaggle push: mọi notebook/kernel và dataset đẩy hay tạo trên Kaggle (kể cả `push --no-run`) chỉ thuộc tài khoản mặc định `acc3` (username trong `AGENTS.local.md`); không tạo trên tài khoản khác. Hết quota GPU thì báo user, user tự share thủ công cho tài khoản còn GPU. Theo mục "Rules khi dùng Kaggle" trong `AGENTS.md`.

Giữ repo gọn: chỉ giữ file cần (notebook, script, tracking, `submission.jsonl` trong `<notebook>/results/`). Output Kaggle tải ra scratchpad / thư mục tạm ngoài repo bằng `--file-pattern`; ghi kết quả xong thì xóa output, cache, file tạm. Theo mục "Giữ repo gọn" trong `AGENTS.md`.

Đang chờ: mỗi file track có mục "Đang chờ" ở đầu; experiment chưa xong phải có dòng ở đó, đầu phiên đọc và báo user toàn bộ. Theo mục "Tracking thực nghiệm" trong `AGENTS.md`.

Synthetic data: mỗi đợt sinh dữ liệu ghi phương pháp vào mục "Dữ liệu synthetic" của file track ngay khi sinh; không dùng public test (câu hỏi, audio, state, catalog, simulator) để sinh dữ liệu hay viết rule. Theo mục "Tracking thực nghiệm" trong `AGENTS.md`.

Share Kaggle: mọi dataset tạo trên `acc3` phải share quyền đọc cho cả 8 tài khoản còn lại ngay khi tạo / ra version (giữ private, cách làm ở mục "Rules khi dùng Kaggle" trong `AGENTS.md`); notebook thì user tự share thủ công.

Chọn account chạy: mỗi lần giao notebook cho user, chạy `python3 notebook-kaggle/kaggle_quota.py --need <giờ>` rồi đề xuất **username + email** account nên chạy (email trong `AGENTS.local.md`) kèm 1 dự phòng; `acc3` vẫn là chủ notebook, user tự share. Theo mục "Rules khi dùng Kaggle" trong `AGENTS.md`.

Internet On: tạo / sao chép / sửa notebook xong và trước mọi `kaggle kernels push` chạy `python3 notebook-kaggle/check_internet.py --fix` (phải ra `OK`); mọi notebook có `isInternetEnabled: true` (`.ipynb`) + `enable_internet: true` (`kernel-metadata.json`) + cell kiểm mạng dừng sớm; mỗi lần giao notebook nhắc user bật **Settings → Internet On** (Kaggle hay để Off khi Import / Copy & Edit / share). Theo mục "Internet On cho mọi notebook" trong `AGENTS.md`.

Notebook nhiều phiên: từ khi phiên 1 chạy tới khi phiên 2 bắt đầu, **không push / quick-save** notebook đó (kể cả `--no-run`): Add Input Notebook Output luôn lấy version mới nhất, quick-save tạo version rỗng làm phiên 2 mất checkpoint. Phiên 2 user tự Add Input output chính notebook đó. Theo mục "Notebook nhiều phiên" trong `AGENTS.md`.

FAQ BTC: giải đáp chính thức ở `question-zaic-2026/` (`FAQ_ZAIC2026_chuyen_mon.md`, `FAQ_ZAIC2026_quy_trinh_ky_thuat.pdf`); đọc trước khi quyết định về dữ liệu, đếm tham số, cách chấm, thời gian, Docker. FAQ ưu tiên hơn `.vscode/docs/`, mâu thuẫn với thể lệ gốc thì báo user. Theo mục `question-zaic-2026/` trong `AGENTS.md`.

Docker nộp bài LifeMate: hướng dẫn chính thức ở `Docker_Guide_ZAC2026_LifeMate.md` (+ `.pdf`); đọc trước khi viết `predict.sh` / `predict.py` / `predict_notebook.ipynb` / `training_code/`. CUDA ≤ 13.2, chấm offline; máy chấm theo luật Track 1: **1× A30 24 GB + Xeon Gold 6442Y 16 nhân + 64 GB RAM**, 30 s/mẫu. Docker guide (`.md` + `.pdf`) **ghi nhầm phần cứng** (RTX 5090 / Xeon 6459C): bỏ qua phần đó, mọi thông tin khác trong guide vẫn đúng (user 2026-11-12); thiết kế + đo theo A30 (VRAM ≤ 24 GB, chạy được sm_80, đo trên RTX 3090), output `/result/submission.jsonl` + `/result/jupyter_submission.jsonl`, file nộp `zac2026_SOH_12A7.tar.gz` + md5, hạn 23:59 16/11/2026. Quy trình build → nộp → destroy → private test: **`DOCKER_RUNBOOK_LIFEMATE.md`** (đọc và làm theo, đánh dấu bước đã xong). Theo mục `Docker_Guide_ZAC2026_LifeMate.md` trong `AGENTS.md`.

Máy thuê GPU (Vast): thuê + cài bằng **một lệnh** `notebook-kaggle/lifemate/docker-submit/vast/vast_up.sh` (chạy nền, chờ `VAST_UP_OK` / `VAST_UP_FAIL`; máy đã thuê thì `--instance <id>`), không làm tay từng bước; thiếu bước thì sửa script. Script thuê bằng `--template_hash 5df39691ff50e9d67c831bbfc40dbcb8` (template "Ubuntu 22.04 VM" có cờ bật VM), **không** dùng `--image vastai/kvm:...` trần (ra container, không docker); thuê xong kiểm `cat /proc/1/comm` = `systemd` + có docker. Job dài chạy tách (`docker run -d` / `nohup` + file `.done`), chờ bằng lệnh nền tự thoát khi `.done` có hoặc job chết; **không bọc `timeout`, không `sleep` cố định**; xong báo user ngay. Theo mục "Job dài trên máy thuê GPU" trong `AGENTS.md`.
