# Runbook Docker LifeMate (SOH_12A7)

Quy trình build → nộp → destroy → private test. Làm xong bước nào thì đánh `[x]` và ghi kết quả vào
`.vscode/history_plan/lifemate.md` (run `lm-D-*`). Code: `notebook-kaggle/lifemate/docker-submit/`.
Không ghi username Kaggle / HF vào file này (dùng `<hf_user>`, `<owner>`).

## Trạng thái

- [x] 2026-11-13 **Bản backup lm-sft-107** (LB 67.58), run `lm-D-115`: image `zac2026-soh_12a7:v1` build trên Vast RTX 3090,
  634 public: 628/634 giống hệt submission 107, trung bình 10.7 s/mẫu, max 25.4 s, 0 mẫu > 30 s; notebook 20/20 giống
  `predict.sh`. `.tar.gz` 18.6 GB, md5 `a1b4a852944d4307677e40f66f8f711b`, trên Drive `zac2026_SOH_12A7/backup_lm107_20261113/`.
  VM đã destroy. README / `training_code/` trong image là **bản nháp** (chưa URL HF). Chưa nộp form (user còn cải tiến model).
  Bài học: test cả notebook (nbconvert) chứ không chỉ `predict.sh`: vLLM fork trong kernel Jupyter làm treo, đã ép `spawn`
  trong `lifemate/pipeline.py`. Không kill tiến trình đang kẹt trong lệnh CUDA rồi chạy tiếp: GPU dính Xid 13, phải reboot.
- [ ] **Bản final**: các bước dưới, trước **23:59 16/11/2026**.

## Bản final

### 1. Chốt model + upload HF (làm từ máy local, không cần VM)

- [ ] Chốt run final (run_id + Kaggle version). Nếu khác 107: sửa `build/prepare_models.sh` (ckpt, sha),
  `training_code/` (thêm / thay notebook của chuỗi train mới) và `code/README.md`.
- [ ] Tải artifact cần đưa lên HF vào thư mục tạm **ngoài repo**, chỉ lấy file cần:
  `kaggle-acc run <acc3> kaggle kernels output <owner>/<slug> -p <tmp> --file-pattern '<regex>'`.
- [ ] Gom 2 thư mục (không đưa dữ liệu BTC lên HF: audio, `train.jsonl`, catalog, environment, public test):
  - `hf_data/` (dataset): file trung gian do mình sinh: `asr_train_gipformer.shard*.jsonl`, `asr_train_medium.shard0.jsonl`,
    `asr_train_gipoof.shard0.jsonl`, `asr_train_noisy.shard0.jsonl`, `pairs.jsonl` (DPO), kèm `README.md` (nguồn + sha256 từng file).
  - `hf_models/` (model): LoRA từng mốc (`ckpt-000610` của 046, `ckpt-000494` của 096, ckpt DPO final), Whisper large FT,
    Gipformer FT, kèm `README.md` (base model + revision, sha256).
- [ ] Upload (đã `hf auth login`; kiểm bằng `hf auth whoami`):

  ```bash
  hf repos create <hf_user>/zac2026-soh12a7-lifemate-data --type dataset --public --exist-ok
  hf upload <hf_user>/zac2026-soh12a7-lifemate-data hf_data . --type dataset --commit-message "final 2026-11-1x"
  hf repos create <hf_user>/zac2026-soh12a7-lifemate-models --type model --public --exist-ok
  hf upload <hf_user>/zac2026-soh12a7-lifemate-models hf_models . --commit-message "final 2026-11-1x"
  hf repos tag create <hf_user>/zac2026-soh12a7-lifemate-data final --type dataset
  hf repos tag create <hf_user>/zac2026-soh12a7-lifemate-models final
  hf datasets info <hf_user>/zac2026-soh12a7-lifemate-data   # lấy sha commit
  hf models info <hf_user>/zac2026-soh12a7-lifemate-models
  ```

- [ ] Ghi 2 URL + sha commit (tag `final`) vào `code/training_code/README.md` (mục "URL tải"), **xóa mục "Cần chốt"** và
  dòng "BẢN NHÁP". Sau 23:59 16/11 **không sửa 2 repo này nữa** (luật BTC).

### 2. Build trên Vast (máy VM, ~$0.4/h)

- [ ] Thuê VM RTX 3090 24 GB (gần A30), loại **VM** (cần docker), ổ **150 GB** (lần backup đỉnh đo được 74 GB; final thêm
  backup `.tar.gz` + image load ≈ 110–120 GB nếu không dọn; 20 GB thêm chỉ ~$0.13/ngày), ưu tiên ổ nhanh.
  Template: **"Ubuntu 22.04 VM"** (image `vastai/kvm:ubuntu_cli_22.04-2025-11-21`, SSH direct), lần backup dùng bản này.
  Thuê bằng CLI: `vastai create instance <offer_id> --image vastai/kvm:ubuntu_cli_22.04-2025-11-21 --disk 150 --ssh --direct`.
  Dọn dần: `docker load` xong xóa `.tar.gz` backup; build xong `docker rmi` image cũ + `docker builder prune` trước khi save.
- [ ] SSH (máy local đã cấu hình sẵn, **không phải sửa gì khi thuê máy mới**): host **`zac-vast`** trong `~/.ssh/config`
  (VS Code Remote-SSH chọn `zac-vast`, terminal `ssh zac-vast`), `ProxyCommand ~/.local/bin/vast-ssh-proxy auto zac-vast`:
  hỏi Vast API lấy instance **đang chạy mới nhất** + IP + port SSH (đúng cả sau reboot); đổi sang máy khác thì tự
  `ssh-keygen -R zac-vast`. Đang chạy nhiều máy cùng lúc thì thay `auto` bằng instance id.
- [ ] Driver trong VM ≥ 595 (base CUDA 13.2): `apt-mark unhold $(apt-mark showhold)` → `apt-get install nvidia-driver-595` → reboot.
  Tắt `unattended-upgrades`.
- [ ] rsync `docker-submit/` + artifact (`ART`) + public test lên `/work`. Ổ chậm thì đọc trước vào page cache
  (`find … | xargs -P16 cat > /dev/null`) trước khi chạy.
- [ ] `docker load` bản backup từ Drive để có sẵn lớp môi trường, hoặc `docker build --target env -t lifemate-env .`;
  `bash build/prepare_models.sh`; `docker build -t zac2026-soh_12a7:v1 .`.
- [ ] Chạy 20 mẫu rồi 634 mẫu public, `--network none`: đủ 634 dòng, 0 mẫu > 30 s, so hash với submission Kaggle của run final.
- [ ] `predict_notebook.ipynb` (nbconvert) ra `jupyter_submission.jsonl` giống `submission.jsonl`; `start_jupyter.sh` mở port 9777.

### 3. Đóng gói và nộp

- [ ] `docker save zac2026-soh_12a7:v1 | pigz > zac2026_SOH_12A7.tar.gz` → `pigz -t` → `md5sum`.
- [ ] Upload Drive bằng rclone (remote `gdrive`, scope `drive.file`, đăng nhập: `rclone authorize "drive" <base64 {"scope":"drive.file"}>`
  trên máy local) → `rclone md5sum` khớp → `rclone link` (Anyone with the link).
- [ ] **User** nộp link + md5 qua form "Solution Submission" (tối đa 2 lần, BTC lấy lần cuối).
- [ ] Destroy máy Vast sau khi link Drive tải được.

### 4. Private test (phát hành 9:00 20/11, nộp trước 23:59 23/11)

- [ ] Thuê lại VM GPU (ổ ~80 GB là đủ), tải `.tar.gz` từ Drive → `docker load`.
- [ ] `docker run --gpus all --network none -v <private_test>:/data/private_test:ro -v <out>:/result zac2026-soh_12a7:v1`
  (đúng image đã nộp, không sửa).
- [ ] User nộp `submission.jsonl` private.
