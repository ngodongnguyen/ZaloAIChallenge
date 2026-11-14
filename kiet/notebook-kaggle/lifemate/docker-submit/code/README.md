# LifeMate (Track 1): đội SOH_12A7

Trợ lý giọng nói tiếng Việt gọi tool: mỗi mẫu đi qua **ASR → LLM agent → tool call trên `ToolEnv` của mẫu**.
Toàn bộ chạy offline trên 1 GPU (đo trên RTX 3090 24 GB, cùng cỡ VRAM / băng thông với A30).

## Chạy

| Lệnh | Kết quả |
| :--- | :--- |
| `bash /code/predict.sh` | đọc `/data/<split>/` (tự dò qua `<split>_tools_catalog.json`), ghi `/result/submission.jsonl` |
| `bash /code/start_jupyter.sh` → `predict_notebook.ipynb` → Run All | ghi `/result/jupyter_submission.jsonl` (cùng code, cùng kết quả) |

Mỗi dòng: `{"id", "tool_calls", "state_hash", "time"}`. `time` (ms) đo từ trước khi đọc audio của mẫu tới khi có tool call
và state hash. Thời gian nạp model in ra stdout riêng (`load model: … ms`). Mọi tham số mặc định nằm trong
`lifemate/pipeline.py` (`DEFAULTS`); seed 42 (`seed_everything`), sinh LLM greedy.

## Mô hình (tổng 5,94 tỷ tham số, dưới giới hạn 6B)

| Thành phần | Model gốc | Fine-tune | Số tham số |
| :--- | :--- | :--- | ---: |
| ASR 1 | `vinai/PhoWhisper-large` (rev `b9136a4`) | LoRA r32/α64 trên 5036 audio train, merge vào trọng số | 1.543B |
| ASR 2 | Gipformer (Zipformer RNN-T tiếng Việt, icefall) | train tiếp trên 5036 audio train (công thức `lr15`, 4 epoch) | 0.070B |
| LLM | `Qwen/Qwen3.5-4B` (rev `851bf6e`), chỉ phần ngôn ngữ | LoRA r16/α32: SFT rồi DPO, merge vào trọng số | 4.206B |
| LLM bỏ phiếu | 2 LoRA trên LLM trên (`lora_101_minus_107`, `lora_096_minus_107`) | 2 LoRA SFT khác (biến thể pmask, biến thể đổi tên), lưu dạng hiệu so với LoRA đã merge, rank 32 | 0.122B |

- LLM chạy bằng vLLM 0.32.0, fp16, `max_model_len` 16384 (prompt train dài nhất 6157 token, train với `max_len` 8192),
  không bật thinking. Phần vision và đầu MTP của Qwen3.5 bị bỏ khỏi checkpoint vì không dùng (không tính tham số).
- Trọng số trong `saved_models/` là bản đã fine-tune và merge; không kèm base model. Hai LoRA bỏ phiếu lưu
  `[A_x; A_107]`, `[B_x, −B_107]` (rank 32) nên LLM đã merge + LoRA đó = base + LoRA x (`build/make_vote_loras.py`);
  số tham số tính theo tensor lưu trong image (2 × 60,9M, một nửa lặp lại LoRA đã merge).

## Inference (`lifemate/pipeline.py`)

1. **ASR** mọi audio của mẫu (lượt hiện tại + các lượt history), `lifemate/asr_engine.py`: các lượt trước giải mã
   greedy; rồi mọi audio giải mã PhoWhisper-large beam 5 với prompt = tên trong profile + tên trong kết quả tool +
   transcript các lượt trước (câu rỗng giữ bản greedy). Gipformer modified beam search 4. Hai bản ghép thành một chuỗi
   (`lmlib/dualtext.py`): bản Whisper là chính; nếu Gipformer nghe ra từ khác (sau khi đưa cả hai về dạng đọc) thì nối
   thêm `[ASR 2: …]` để LLM tự chọn theo ngữ cảnh.
2. **Agent** (`lmlib/agent.py`), tối đa 8 bước: prompt gồm catalog tool của split, profile / history của mẫu, lời
   người dùng và kết quả các call trước (cắt 1500 ký tự); mỗi bước LLM trả về đúng một JSON: một tool call,
   `sys.ask_missing_info`, hoặc `{"done": true}`. Call đi qua `env.validate` rồi `env.call` của `ToolEnv`
   (đúng một `ToolEnv` mỗi mẫu, không đọc state trực tiếp). Proposal lỗi được báo lại cho LLM (tối đa 2 lần).
   **Bỏ phiếu**: mỗi bước LLM đã merge và 2 LoRA cùng sinh greedy trên cùng prompt (một lệnh vLLM multi-LoRA); call được
   nhiều phiếu nhất (so tên + arguments đã chuẩn hoá) được thực thi, hoà thì giữ câu của LLM đã merge.
3. **Tính lại thời gian** (`lifemate/action_normalizer.py`, luật cố định, không học): trước mỗi validate / call, tính
   lại tham số giờ của call từ lời người dùng và kết quả tool đã thấy (ví dụ "lùi 30 phút"). Không thêm / bớt call,
   không chọn ID mới, không đọc nhãn hay state; trường hợp mơ hồ giữ nguyên đề xuất của LLM.
4. **Giới hạn thời gian**: quá 24 s kể từ lúc đọc audio thì dừng gọi tool, để mỗi mẫu dưới 30 s.

Đo trên RTX 3090 24 GB với 634 mẫu public test: trung bình 8,4 s/mẫu, p99 18,3 s, chậm nhất 23,5 s, nạp model ~255 s;
đỉnh VRAM 22,1 GB (vLLM `gpu_memory_utilization` 0,50, ASR và LLM chung một GPU).

## Huấn luyện

Toàn bộ code, thứ tự chạy, dữ liệu và URL tải ở [`training_code/README.md`](training_code/README.md). Tóm tắt:

- **ASR**: fine-tune PhoWhisper-large (LoRA) và Gipformer trên 5036 audio của tập train.
- **Transcript có lỗi nghe thật cho LLM**: Gipformer train 5 fold (out-of-fold) chép lời audio train mà nó chưa học,
  ghép lỗi nghe vào format câu chuẩn, để LLM học trên transcript giống lúc inference.
- **LLM SFT** (LoRA Qwen3.5-4B): mỗi bước của tool call trong nhãn train là một example (prompt như inference, kết quả
  tool thật từ simulator train → JSON call kế tiếp); thêm các lượt history có lệnh ghi / hỏi lại; augmentation: xáo / bỏ
  app trong catalog, xáo kết quả tool, đổi tên app / tool trong 30% mẫu để model đọc catalog thay vì học thuộc tên.
- **DPO**: model SFT tự sinh câu trả lời trên prompt train (1 greedy + 3 sample); câu sai so với đáp án làm rejected,
  đáp án làm chosen (1321 cặp). DPO β 0.1 + NLL trên chosen, 83 step.
- Chỉ dùng tập train của BTC; không dùng public test (câu hỏi, audio, catalog, simulator) để train hay sinh dữ liệu.
- Seed cố định ở mọi bước train (ghi trong config từng notebook).
