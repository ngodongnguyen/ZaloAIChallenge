# Training code: LifeMate, đội SOH_12A7

Tái tạo các trọng số trong `/code/saved_models/` (bản nộp, LB public 67.58). Mọi notebook chạy trên Kaggle
(2× T4 16 GB, Internet On), đọc input qua glob `/kaggle/input/**/<tên file>`, nên chỉ cần gắn đúng các input liệt kê
bên dưới. Chỉ dùng tập train của BTC (`zaloai-lifemate-dataset`, thư mục `train/`); các notebook có chạy thêm public
test ở cuối để lấy file nộp, phần đó không ảnh hưởng trọng số.

> **BẢN NHÁP 2026-11-13.** Mục "Cần chốt" ở cuối phải xử lý xong (và xóa) trước khi đóng gói Docker.

## Base model

| Model | Revision | Dùng ở bước |
| :--- | :--- | :--- |
| `Qwen/Qwen3.5-4B` | `851bf6e` | 5, 6, 7, 8, 9 |
| `vinai/PhoWhisper-large` | `b9136a4` | 1 |
| Gipformer 1.5 (Zipformer RNN-T tiếng Việt, icefall `9c96676`) | xem notebook 2 | 2, 3 |

## Thứ tự chạy

| Bước | File | Việc | Input | Output dùng tiếp | Seed |
| :-: | :--- | :--- | :--- | :--- | :-: |
| 1 | `01_whisper_large_ft.ipynb` | LoRA r32/α64 PhoWhisper-large, lr 3e-4, 4 epoch, batch hiệu dụng 16, 5036 audio train, DDP 2 GPU; merge LoRA | dataset BTC, `training_data` | `lm_q35_large/whisper_large/model/` → `saved_models/phowhisper_large_lifemate` | 2026 |
| 2 | `02_gipformer_ft.ipynb` | Gipformer công thức `lr15`, 4 epoch, toàn bộ 5036 audio train | dataset BTC | `gip_full/lr15/model_best.pt` → `saved_models/gipformer15_lifemate` | trong notebook |
| 3 | `03_gipformer_oof.ipynb` | Gipformer `lr15` 5 fold theo `md5(id) % 5`; mỗi fold chép lời phần chưa học (greedy) | dataset BTC | `asr_train_gipoof.shard0.jsonl` | trong notebook |
| 4 | `04_make_noisy_cache.py` (+ `asr_fuse.py`, `make_fuse_cache.py`, `train_fuse_model.py`) | ghép lỗi nghe của transcript OOF vào format câu chuẩn: `fuse(gold, oof, bias=-1e9)` | train + output bước 3 | `asr_train_noisy.shard0.jsonl` (sha256 `af94fcdf…`) | — |
| 5 | `05_sft_046_full.ipynb` | SFT LoRA Qwen3.5-4B từ đầu: r16/α32 (+ `in_proj_qkv`, `in_proj_z`, `out_proj`), lr 1e-4, accum 16, `max_len` 8192, 1545 mẫu → 4869 example, 2 epoch = 610 step | dataset BTC, `training_data` | `sft_q35_full/ckpt-000610` | 0 |
| 6 | `06_sft_096_rename.ipynb` | SFT tiếp từ `ckpt-000610`: transcript có lỗi nghe (bước 4), + 3022 example lượt history có lệnh ghi / hỏi lại, xáo / bỏ app, xáo kết quả tool, 30% mẫu đổi tên app / tool; 7891 example = 494 step | dataset BTC, output bước 4, 5 | `sft_q35_rename/ckpt-000494` (sha256 `24e3f325…`) | 0 |
| 7 | `07_dpo_gen_pairs.ipynb` | merge LoRA bước 6, vLLM sinh trên 7891 prompt train (1 greedy + 3 sample T=1.0); câu sai so với đáp án (`call_match`) → rejected | dataset BTC, output bước 4, 6 | `lm_dpo_gen/pairs.jsonl` (sha256 `c167537e…`) | 7 |
| 8 | `08_dpo_train.ipynb` | DPO từ LoRA bước 6: 1 cặp / prompt = 1321 cặp, β 0.1 + 1.0 × NLL chosen, lr 2e-5, warmup 10%, 16 cặp / step = 83 step, 2 GPU | dataset BTC, output bước 4, 6, 7 | `dpo_q35/ckpt-000083` (sha256 `58c1a0b2…`) | 0 |
| 9 | `09_merge_qwen.py` | merge LoRA bước 8 vào Qwen3.5-4B (fp16), bỏ vision + MTP | base + output bước 8 | `saved_models/qwen35_4b_lifemate` (4,205,751,296 tham số) | — |
| 10 | `10_prepare_models.sh` | gom output bước 1, 2, 9 (+ icefall) vào `saved_models/`, `third_party/` để build image | output bước 1, 2, 8 | `/code/saved_models` | — |

Bước 5–8 mỗi bước 8–14 giờ trên 2× T4; notebook tự lưu checkpoint và resume khi chạy lại phiên 2 (gắn output của
chính notebook làm input).

## Dữ liệu

- Tập train BTC: `train.jsonl` (1545 mẫu), audio, catalog, simulator `zaic_tools` + environment train.
- `training_data` (URL ở mục dưới): các file trung gian để chạy từ bước 5 mà không phải dựng lại toàn bộ lịch sử thử
  nghiệm: transcript train của Gipformer / Whisper bản cũ (`asr_train_gipformer.shard*.jsonl`,
  `asr_train_medium.shard0.jsonl`), `asr_train_noisy.shard0.jsonl` (bước 4), `pairs.jsonl` (bước 7).
- Không có dữ liệu sinh bằng LLM / API bên ngoài: mọi example đều dựng từ nhãn train (augmentation đổi tên, xáo thứ
  tự, transcript có lỗi nghe).

## URL tải

| Gì | URL |
| :--- | :--- |
| `training_data` | `<HF_DATASET_URL>` |
| LoRA bước 6 + 8, model ASR bước 1 + 2 (đối chiếu) | `<HF_MODEL_URL>` |

## Cần chốt (xóa mục này trước khi đóng gói)

1. Upload `training_data` + checkpoint lên HF (public, không sửa sau 16/11), điền 2 URL ở trên. Không đưa dữ liệu BTC
   (audio, `train.jsonl`) lên HF; chỉ file do mình sinh ra.
2. Xác định nguồn của `asr_train_gipformer.shard*.jsonl`, `asr_train_medium.shard0.jsonl`,
   `eval_whisper_medium/per_id_scores.jsonl` (input kernel 364021094 / 364801062 / 363490930) và bước 5 có thực sự
   dùng chúng không (`sft_ep2/ckpt-000380` chỉ là glob của code cũ?).
3. Kiểm seed Gipformer (bước 2, 3) và ghi vào bảng.
4. Notebook 1 gồm cả phần agent của bản 046 (không dùng cho bản nộp): ghi chú hoặc tách.
