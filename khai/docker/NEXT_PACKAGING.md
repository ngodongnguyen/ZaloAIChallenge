# Lần đóng gói tiếp theo (Docker X1)

Bản v1 (`zac2026-lifemate:v1`, MD5 58eda9f1b4eb7f345f0839de9c5be097, 18.07 GB) đã nộp Test Solution 00:38 ngày 11/11.

## Bắt buộc trước bản nộp cuối
1. **`training_code/` đầy đủ** (BTC yêu cầu): công thức L1 → C1 → X1 (Qwen3.5-4B LoRA r16/α32: L1 2 epoch toàn train;
   C1/X1 thêm 1 epoch warm start seed 2, lr 1e-4; X1 = transcript noisy `asr_prob 1.0` + masking `mask_frac 0.33`,
   checkpoint `ckpt-000305`), PhoWhisper-large FT (k103b), Gipformer FT (k101) + OOF 5 fold (k102),
   `make_noisy_cache.py`, `mask_tools.py`, `train_fuse_model.py`, `make_fuse_cache.py`, `merge_x1.py`, export ONNX.
   Upload trọng số fine-tune + dữ liệu sinh ra lên HuggingFace **trước hạn** (sau hạn không được sửa), ghi URL trong README.
   Không đưa base model vào image (đã đúng: chỉ có model đã merge).
2. **Bỏ phần vision (và mtp) của Qwen3.5 khỏi `saved_models/qwen35`**: tính theo file hiện là ~4.66B + Whisper 1.55B +
   Gipformer 0.07B ≈ 6.3B > 6B. Chỉ giữ `model.language_model.*` + `lm_head`; kiểm trên GPU rằng vLLM
   (`language_model_only=True`) vẫn nạp được và output không đổi. Ghi số tham số thật vào README.
3. **Chạy nóng máy trong `Pipeline.__init__`**: 1 lần Whisper greedy + beam5 trên audio giả, 1 lần `llm.generate` ngắn,
   để thời gian biên dịch kernel (vLLM/Triton) không rơi vào mẫu đầu tiên (BTC đo `time` từng mẫu).

## Nên làm
4. Áp dụng kết quả chạy trên RTX 3090 thuê (vast.ai): thời gian mỗi mẫu (max, số mẫu > 30 s), VRAM khi Whisper + vLLM
   cùng chạy (`gpu_memory_utilization 0.62`), mức trùng với `2026-11-09_k015-pub-x1.jsonl`.
5. Nếu LB xác nhận: thêm `searchfix` (loop/searchfix.py; sửa ngày khi tìm vé + liệt kê lại khi tìm theo tên rỗng),
   giới hạn luật ngày 1 lần thử lại / mẫu.
6. Ghim phiên bản `sherpa-onnx`, `soundfile`, `librosa` theo `requirements.lock` của v1.
7. Cân nhắc base `runtime` thay `devel` (nhẹ hơn ~2 GB nén) — chỉ khi đã chạy thử được trên GPU thuê.

## Quy trình build / xuất / upload (đã chạy được)
- Tách 2 image: image nền (thư viện + trọng số, build 1 lần) và image code (`FROM` image nền, chỉ COPY `lifemate/`,
  `predict*`, notebook) để sửa code không phải chép lại 12 GB context (mỗi lần chép mất ~25 phút).
- Đừng chạy `wsl --shutdown` giữa chừng build: mất phần context đã chép.
- Xuất: `bash /d/zac_docker/export.sh` (ghi thẳng ra file, kiểm tra đủ blob, gzip -1 + MD5). Không dùng `docker save | gzip`
  trong Git Bash (đứt giữa chừng).
- Upload: `rclone copy ... gdrive:ZaloAI/Docker --bind 0.0.0.0 --drive-chunk-size 128M --low-level-retries 20 --progress`
  trong cửa sổ PowerShell riêng (không phải terminal VS Code). `--bind 0.0.0.0` tránh lỗi IPv6. ~18 MB/s.
- Link: `rclone link gdrive:ZaloAI/Docker/<file>`.
- Có thể build + upload ngay trên máy GPU thuê (mạng datacenter) để khỏi upload từ nhà.
