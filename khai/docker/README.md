# LifeMate: giọng nói → tool calls

`bash /code/predict.sh`: đọc `/data/<split>/`, ghi `/result/submission.jsonl` (`id`, `tool_calls`, `state_hash`, `time` ms/mẫu).
`predict_notebook.ipynb`: cùng pipeline, ghi `/result/jupyter_submission.jsonl`.

## Inference (mỗi mẫu chạy riêng, đúng một ToolEnv)
1. **ASR** cho mọi audio của mẫu (các lượt user trong history + yêu cầu cuối):
   - PhoWhisper-large (1.55B) fine-tune toàn phần trên audio train; beam 5, prompt là hội thoại trước đó
     (tên người dùng, lượt assistant, tên trong tool_results, transcript greedy của lượt user trước).
   - Gipformer 1.5 68M RNN-T fine-tune trên audio train; modified beam search 4 (sherpa-onnx).
   - Fusion theo từ: chỗ hai bản khác nhau, bộ chọn logistic (đặc trưng: trigram LM từ audio_text của train + catalog tool
     của split, từ ngữ cảnh người dùng, từ của app đã cài) chọn từ của bản nào.
2. **Agent**: Qwen3.5-4B (LoRA r16 đã merge, chạy phần ngôn ngữ), mỗi bước sinh đúng một JSON action
   (`{"name", "arguments"}` hoặc `{"done": true}`), `env.validate` trước `env.call`, tối đa 8 call; prompt gồm ngữ cảnh,
   lịch sử (kèm tool_results), schema các tool của app đã cài. Greedy, seed 0.
3. **Luật thời gian 035**: trước mỗi call `calendar.update_event`, `ride_hailing.book`, `reminders.create`, `alarm.create`,
   tính lại giờ từ yêu cầu và kết quả tool đã thấy; nếu bản sửa không qua validate thì giữ call của model.

Tổng tham số: Qwen3.5-4B phần ngôn ngữ ~4.1B + PhoWhisper-large 1.55B + Gipformer 0.07B < 6B.

## Training
Xem `training_code/README.md`.
