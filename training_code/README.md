# LifeMate - Zalo AI Challenge 2026: ý tưởng, huấn luyện, suy luận

## 1. Hệ thống

```
audio (16 kHz) -> ASR -> văn bản -> LLM (vòng lặp agent) -> tool call -> môi trường zaic_tools -> kết quả -> LLM -> ... -> tool_calls + state_hash
```

| Thành phần | Mô hình | Tham số | Ghi chú |
|---|---|---|---|
| ASR | Gipformer 1.5 (g-group-ai-lab/gipformer1.5-68M-rnnt, MIT), fine-tune bằng icefall, xuất ONNX | 68.6M | chạy bằng sherpa-onnx trên CPU, giải mã modified_beam_search |
| LLM | Qwen/Qwen3.5-4B (Apache-2.0), fine-tune toàn bộ LoRA rồi gộp vào trọng số | 4.206B (chỉ phần ngôn ngữ) | độ dài ngữ cảnh khi train/suy luận: tối đa 6144 token (giới hạn 16K) |

Tổng khoảng 4.27B tham số (< 6B), LLM < 5B. Không dùng API ngoài lúc suy luận. Mọi seed cố định (42), giải mã tất định (greedy).

## 2. Vòng lặp agent (src/agent.py, src/prompt.py)

- Prompt gồm ngữ cảnh (giờ hiện tại, vị trí, hồ sơ người dùng), danh sách tool của các app đã cài (từ catalog) và lịch sử hội thoại.
- LLM trả về mỗi lượt một JSON `{"name": ..., "arguments": {...}}` hoặc `{"done": true}`. Mã gọi `env.call` (đúng một `ToolEnv` cho mỗi mẫu), đưa kết quả cho LLM ở lượt sau. Tối đa 7 bước, giới hạn thời gian 26 giây mỗi mẫu.
- Mã kiểm tra tham số trước khi gọi (bỏ tham số tuỳ chọn điền placeholder, chặn lặp lại một lời gọi). Không đọc `state.json`; mọi dữ liệu app đi qua `zaic_tools`.
- `sys.ask_missing_info` và danh sách rỗng `[]` (ngoài phạm vi) là những hành động mà LLM tự học từ dữ liệu huấn luyện.

## 3. Dữ liệu huấn luyện

- Dữ liệu cuộc thi: `train` (nhãn gold gồm tool_calls, tool_results) và audio của nó. Không dùng nhãn hay audio của public_test/private_test.
- ASR: toàn bộ audio train (câu cuối và các lượt user trong lịch sử), nhãn là transcript gold đổi sang dạng đọc (chữ thường, không dấu câu, số đọc thành chữ; `src/vinum.py`).
- LLM: mỗi mẫu train thành một quỹ đạo nhiều lượt (`train/build_sft.py`):
  1. transcript gold,
  2. hai bản viết lại câu nói (cùng nhãn) do Qwen3-14B sinh cục bộ (`train/paraphrase.py`, chỉ dùng khi phát triển, không dùng khi suy luận),
  3. transcript ASR "out-of-fold" của Gipformer (`scripts/gipformer_oof.sh`: chia 3 phần theo app, mỗi phần được phiên âm bởi bản huấn luyện trên hai phần còn lại, để lỗi giống lỗi trên giọng và app lạ).
- Phương pháp sinh dữ liệu tổng hợp nêu trên chỉ dựa vào dữ liệu train được cấp.

## 4. Tái tạo huấn luyện (có internet)

Mô hình nền và dữ liệu KHÔNG nằm trong Docker image. Tải về:

- LLM nền: https://huggingface.co/Qwen/Qwen3.5-4B
- ASR nền: https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt
- icefall (cần cho fine-tune ASR): https://github.com/k2-fsa/icefall (`git clone --depth 1`, lấy `icefall` và `egs/librispeech/ASR`)
- Dữ liệu huấn luyện đã dựng (quỹ đạo SFT, paraphrase, transcript out-of-fold) và trọng số fine-tune: **<ĐIỀN URL TẢI VỀ TRƯỚC KHI NỘP>**

Các bước (trên 1 GPU 16 GB; ASR dùng môi trường riêng với torch 2.8 + k2 + kaldifeat):

```bash
# 1. ASR (môi trường conda `gip`): fine-tune 14 epoch trên toàn bộ audio train, xuất ONNX
python train/gipformer_ft.py --epochs 14 --out models/gipformer_final
python scripts/gipformer_export_onnx.py --model-dir models/gipformer_final --out models/gipformer_final_onnx --no-int8

# 2. Transcript out-of-fold cho dữ liệu LLM (môi trường `gip`, ~1 giờ)
bash scripts/gipformer_oof.sh

# 3. LLM: dựng dữ liệu, huấn luyện 3 epoch, gộp adapter
python train/build_sft.py --root data --asr-cache cache/asr_gip_oof.jsonl --para train/paraphrases.jsonl --out train/sft_gip-q35e3.jsonl
MONEY_HINT=0 COND_HINT=0 RESULT_DIGEST=0 python train/sft.py --data train/sft_gip-q35e3.jsonl --base Qwen/Qwen3.5-4B \
    --out models/lifemate-llm-final --epochs 3 --max-len 6144 --holdout cache/holdout_all.txt
```

`scripts/run_e37.sh` chạy chuỗi bước LLM kèm đánh giá holdout. Mô hình nộp được huấn luyện với seed cố định 42.

## 5. Suy luận

`bash /code/predict.sh` đọc split được mount ở `/data`, ghi `/result/submission.jsonl` (mỗi dòng: `id`, `tool_calls`, `state_hash`, `time` tính bằng ms), in thời gian nạp mô hình và thời gian dự đoán ra stdout. `predict_notebook.ipynb` cho kết quả giống hệt, ghi `/result/jupyter_submission.jsonl`.
