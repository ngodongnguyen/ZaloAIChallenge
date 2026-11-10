# LifeMate (Zalo AI Challenge 2026, Track 1): ghi chú cho Claude chạy trên ai1

Người dùng nói tiếng Việt: trả lời bằng tiếng Việt. Hạn nộp Docker: **16/11/2026 23:59 (GMT+7)**; private test 20-23/11.

## Hệ thống đã chốt cho bản nộp
audio -> ASR Gipformer 1.5 fine-tune (ONNX, sherpa-onnx, CPU) -> LLM Qwen3.5-4B fine-tune (đã gộp) -> vòng lặp agent (`src/agent.py`) -> `zaic_tools` của ban tổ chức -> `submission.jsonl`.
- ASR: `models/gipformer_final_onnx` (train trên toàn bộ audio). LLM: `models/lifemate-llm-gip-q35e3` (3 epoch, holdout loại).
- Mọi cờ prompt tắt (MONEY_HINT, COND_HINT, RESULT_DIGEST, TIME_HINT = 0), `ARG_FIXES=1`, `TIME_BUDGET_S=26`. Mặc định nằm ở `src/runtime_defaults.py`.
- Điểm web cao nhất: 59.49 (ASR `gipformer_final_onnx` + LLM `gip-q35e3`). Holdout unseen 187 mẫu (ASR `gipformer_ft15_onnx`): 0.6172, hash 133/187; gold transcript 0.7385.
- Lịch sử đầy đủ: `docs/experiment.md` và `docs/result.md` (E1-E38). Đọc trước khi đề xuất thí nghiệm mới, nhiều hướng đã thử và thất bại.

## Môi trường trên ai1
- conda `nguyennd`: torch 2.14.1 (CUDA 13), transformers 5.20.2, sherpa-onnx 2.0.1, flash-linear-attention 0.6.0. Dùng cho infer/eval/train LLM.
- conda `gip`: k2, kaldifeat, icefall (`~/icefall`). Chỉ dùng cho `train/gipformer_ft.py`, `scripts/gipformer_export_onnx.py`, `scripts/gipformer_oof.sh`. Không cài thêm gì vào `nguyennd` mà không hỏi (một lần pip làm hỏng torch).
- Ổ `/` chỉ còn khoảng 50 GB. Docker (nếu cài) cần khoảng 45-50 GB cho image cộng file `.tar.gz`. **Không xóa model/cache khi chưa cho người dùng xem danh sách và dung lượng.**
- ai3 (RTX 5060 Ti) từng treo khi lưu bản gộp: train ở đó thì dùng `SFT_NO_MERGE=1`, gộp sau bằng `train/merge_adapter.py`.

## Lệnh hay dùng
- Holdout (187 mẫu unseen): `ASR_MODEL=models/gipformer_ft15_onnx LLM_MODEL=<llm> MONEY_HINT=0 COND_HINT=0 RESULT_DIGEST=0 TIME_BUDGET_S=400 python src/infer.py --root data --split train --ids cache/holdout_unseen.txt --out out/<tên>.jsonl` rồi `python src/eval.py --root data --split train --pred out/<tên>.jsonl [--detail ...]`. `eval.py` không có `--ids`.
- Phân rã lỗi: `python src/analyze.py --pred out/<tên>.jsonl --root data --split train --show 60`.
- Docker: `TEAM=<tên> LLM_DIR=models/lifemate-llm-gip-q35e3 DOCKER="sudo docker" bash scripts/build_docker.sh` (build, chạy thử 5 mẫu offline, xuất `.tar.gz`, in MD5). Cấu trúc nộp theo `Docker_Guide_ZAC2026_LifeMate.pdf`: `predict.sh`, `predict.py`, `predict_notebook.ipynb`, `start_jupyter.sh`, `training_code/README.md`.
- Máy chấm: **1 x RTX 5090 (Blackwell), driver 595, CUDA 13.2**, base image `nvidia/cuda:13.2.0-*`; mỗi mẫu tối đa 30 giây (tính cả ASR). Không có `causal-conv1d` trong image (cố ý, xem `requirements.txt`).

## Quy tắc người dùng đã đặt (phải tuân thủ)
- Không dẫn lệnh qua `tail` hoặc `head`: người dùng muốn thấy mọi dòng.
- Không dùng khối `export`: đặt biến môi trường trước từng lệnh (một khối export từng làm bẩn các lần chạy sau).
- Không tự `git commit` hay `git push`: chỉ đưa lệnh cho người dùng chạy. Không thêm `Co-Authored-By`. Không commit file `.md`, trừ `docs/experiment.md` và `docs/result.md` (`git add -f ...`) và `training_code/README.md` (cần cho Docker, `git add -f`).
- Mỗi thí nghiệm phải ghi vào `docs/experiment.md` và `docs/result.md` (E39 trở đi), kể cả kết quả không có lợi.
- Không dùng `nohup`/`tmux`.
- Nói thật về nhiễu: điểm web dao động khoảng ±1.8, holdout 187 mẫu khoảng ±0.04. Chênh dưới ngưỡng đó không phải bằng chứng. Không hứa điểm.

## Quy chế cần nhớ
- Không đọc/sao chép/parse `<split>_environment/` (kể cả `state.json`); mỗi mẫu đúng một `ToolEnv`; dùng `zaic_tools` của split trong `/data`, không dùng bản đóng sẵn trong image.
- Không gán nhãn public_test/private_test để train hay tinh chỉnh (kể cả train theo submission "điểm cao").
- Tổng tham số < 6B, LLM < 5B, ngữ cảnh <= 16K. Mô hình mã nguồn mở phải ra mắt trước 26/10/2026 và cho phép dùng thương mại (Gipformer 1.5: MIT, tải lên 21/08/2026).
- Chạy hoàn toàn offline, greedy, seed cố định. Không chia sẻ dữ liệu cuộc thi công khai (§4.3): repo HuggingFace chứa dữ liệu train phải để riêng tư và hỏi ban tổ chức cách cấp quyền.
- Docker phải chứa trọng số đã fine-tune, **không** chứa mô hình nền; code train, dữ liệu và URL tải nằm trong `training_code/README.md` (còn chỗ `<ĐIỀN URL>` chưa điền).
