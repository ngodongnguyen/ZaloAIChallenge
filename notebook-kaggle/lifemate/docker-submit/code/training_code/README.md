# Training code: LifeMate, đội SOH_12A7

Tái tạo các trọng số trong `/code/saved_models/` (bản nộp: model 107 + bỏ phiếu 3 LoRA lm-B-116, LB public 68.44 với Docker). Mọi notebook chạy trên Kaggle
(2× T4 16 GB, Internet On), đọc input qua glob `/kaggle/input/**/<tên file>`, nên chỉ cần gắn đúng các input liệt kê
bên dưới. Chỉ dùng tập train của BTC (`zaloai-lifemate-dataset`, thư mục `train/`); các notebook có chạy thêm public
test ở cuối để lấy file nộp, phần đó không ảnh hưởng trọng số.

## Base model

| Model | Revision | Dùng ở bước |
| :--- | :--- | :--- |
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 5, 6, 6b, 7, 8, 9, 11 |
| `vinai/PhoWhisper-large` | `b9136a44b5f2ca664bd0b8f74baecf1715f6eeeb` | 1 |
| `g-group-ai-lab/gipformer1.5-68M-rnnt` (Zipformer RNN-T tiếng Việt, icefall `9c96676`) | `dd9227dcd8705c13f33bdbe59728d546ab94480f` | 2, 3 |

## Thứ tự chạy

| Bước | File | Việc | Input | Output dùng tiếp | Seed |
| :-: | :--- | :--- | :--- | :--- | :-: |
| 1 | `01_whisper_large_ft.ipynb` | LoRA r32/α64 PhoWhisper-large, lr 3e-4, 4 epoch, batch hiệu dụng 16, 5036 audio train, DDP 2 GPU; merge LoRA | dataset BTC, `training_data` | `lm_q35_large/whisper_large/model/` → `saved_models/phowhisper_large_lifemate` | 2026 |
| 2 | `02_gipformer_ft.ipynb` | Gipformer công thức `lr15`, 4 epoch, toàn bộ 5036 audio train | dataset BTC | `gip_full/lr15/model_best.pt` → `saved_models/gipformer15_lifemate` | 2026 |
| 3 | `03_gipformer_oof.ipynb` | Gipformer `lr15` 5 fold theo `md5(id) % 5`; mỗi fold chép lời phần chưa học (greedy) | dataset BTC | `asr_train_gipoof.shard0.jsonl` | 2026 |
| 4 | `04_make_noisy_cache.py` (+ `asr_fuse.py`, `make_fuse_cache.py`, `train_fuse_model.py`) | ghép lỗi nghe của transcript OOF vào format câu chuẩn: `fuse(gold, oof, bias=-1e9)` | train + output bước 3 | `asr_train_noisy.shard0.jsonl` (sha256 `af94fcdf…`) | — |
| 5 | `05_sft_046_full.ipynb` | SFT LoRA Qwen3.5-4B từ đầu: r16/α32 (+ `in_proj_qkv`, `in_proj_z`, `out_proj`), lr 1e-4, accum 16, `max_len` 8192, 1545 mẫu → 4869 example, 2 epoch = 610 step | dataset BTC, `training_data` | `sft_q35_full/ckpt-000610` | 0 |
| 6 | `06_sft_096_rename.ipynb` | SFT tiếp từ `ckpt-000610`: transcript có lỗi nghe (bước 4), + 3022 example lượt history có lệnh ghi / hỏi lại, xáo / bỏ app, xáo kết quả tool, 30% mẫu đổi tên app / tool; 7891 example = 494 step | dataset BTC, output bước 4, 5 | `sft_q35_rename/ckpt-000494` (sha256 `24e3f325…`) | 0 |
| 6b | `06b_sft_101_pmask.ipynb` | như bước 6 (cùng warm start `ckpt-000610`, cùng dữ liệu, 494 step), thêm: ở đúng các mẫu đổi tên app / tool, đổi luôn tên tham số (`p_<tên>` / `arg<Tên>` / viết tắt), nhất quán ở schema, history, target | dataset BTC, output bước 4, 5 | `sft_q35_pmask/ckpt-000494` (sha256 `320fe2de…`) | 2 |
| 7 | `07_dpo_gen_pairs.ipynb` | merge LoRA bước 6, vLLM sinh trên 7891 prompt train (1 greedy + 3 sample T=1.0); câu sai so với đáp án (`call_match`) → rejected | dataset BTC, output bước 4, 6 | `lm_dpo_gen/pairs.jsonl` (sha256 `c167537e…`) | 7 |
| 8 | `08_dpo_train.ipynb` | DPO từ LoRA bước 6: 1 cặp / prompt = 1321 cặp, β 0.1 + 1.0 × NLL chosen, lr 2e-5, warmup 10%, 16 cặp / step = 83 step, 2 GPU | dataset BTC, output bước 4, 6, 7 | `dpo_q35/ckpt-000083` (sha256 `58c1a0b2…`) | 0 |
| 9 | `09_merge_qwen.py` | merge LoRA bước 8 vào Qwen3.5-4B (fp16), bỏ vision + MTP | base + output bước 8 | `saved_models/qwen35_4b_lifemate` (4,205,751,296 tham số) | — |
| 10 | `10_prepare_models.sh` | gom output bước 1, 2, 9, 11 (+ icefall) vào `saved_models/`, `third_party/` để build image | output bước 1, 2, 6, 6b, 8 | `/code/saved_models` | — |
| 11 | `11_make_vote_loras.py` | 2 LoRA bỏ phiếu trên LLM đã merge: LoRA bước 6b và bước 6 lưu dạng hiệu so với LoRA bước 8 (`[A_x; A_8]`, `[B_x, −B_8]`, rank 32) | output bước 6, 6b, 8 | `saved_models/lora_101_minus_107`, `lora_096_minus_107` | — |

Bước 5–8 mỗi bước 8–14 giờ trên 2× T4; notebook tự lưu checkpoint và resume khi chạy lại phiên 2 (gắn output của
chính notebook làm input).

## Dữ liệu

- Tập train BTC: `train.jsonl` (1545 mẫu), audio, catalog, simulator `zaic_tools` + environment train.
- `training_data` (URL ở mục dưới, chỉ dữ liệu train do mình sinh, không có gì của public / private test): file trung
  gian để chạy từ bước 5 mà không phải dựng lại toàn bộ lịch sử thử nghiệm:
  `asr_train_gipformer.shard{0,1}.jsonl` (transcript train của Gipformer gốc, bước 5 đọc), `asr_train_gipoof.shard0.jsonl`
  (bước 3), `asr_train_noisy.shard0.jsonl` (bước 4, input LLM của bước 6, 6b, 7, 8), `pairs.jsonl` (bước 7, input bước 8),
  `asr_train_medium.shard0.jsonl` (transcript PhoWhisper-medium của thử nghiệm cũ, các bước trên không đọc). README của
  repo ghi sha256 từng file, khớp với `EXPECT` trong notebook.
- `models` (URL ở mục dưới): LoRA bước 5, 6, 6b, 8 (`adapter_state.pt` + `adapter_config.json`), Whisper bước 1,
  Gipformer bước 2; dùng để đối chiếu hoặc chạy tiếp từ một bước bất kỳ.
- Không có dữ liệu sinh bằng LLM / API bên ngoài: mọi example đều dựng từ nhãn train (augmentation đổi tên, xáo thứ
  tự, transcript có lỗi nghe).

## URL tải

Public trên Hugging Face, tag `final` (không sửa sau 23:59 16/11/2026):

| Gì | URL | Commit (tag `final`) |
| :--- | :--- | :--- |
| `training_data` | https://huggingface.co/datasets/kietnehi1211/zac2026-soh12a7-lifemate-data | `e55bfaef35b9587e6ed828c817c9a60d49f6d47e` |
| `models`: LoRA bước 5, 6, 6b, 8 + Whisper bước 1 + Gipformer bước 2 | https://huggingface.co/kietnehi1211/zac2026-soh12a7-lifemate-models | `ca31d098477c0ea130ab79852e88ccaf3ccf9110` |

Tải: `hf download kietnehi1211/zac2026-soh12a7-lifemate-data --repo-type dataset --revision final --local-dir training_data`
(tương tự cho `models`). Trên Kaggle: đưa thư mục tải về thành một dataset rồi Add Input; notebook tìm file theo glob và
kiểm sha256.

## Ghi chú

- Notebook 1 (`01_whisper_large_ft.ipynb`) còn phần agent của bản 046 ở cuối (chạy public test để lấy file nộp); phần đó
  không đổi trọng số Whisper, có thể bỏ qua.
- Thư viện nhúng trong các notebook (`%%writefile lmlib/*.py`) còn glob của thử nghiệm cũ (`sft_ep2/ckpt-000380`,
  `eval_whisper_medium/per_id_scores.jsonl`, `asr_public_test_*`): các bước trên không đọc chúng để train. File
  `asr_public_test_*` (transcript public test) chỉ dùng ở phần chạy public test cuối notebook, không đưa lên HF.
