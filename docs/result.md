# Results

Số liệu tổng hợp. Chi tiết cấu hình và lý do nằm ở `experiment.md` (cột "Exp" trỏ tới mục `E<n>`).
Cách tính offline: `src/eval.py`, tính điểm 0 nếu `state_hash` khác gold; "tool-call" là điểm khi bỏ qua hash.

## Điểm nộp trên web (public_test)
| Ngày | Exp | ASR | LLM | Điểm | Ghi chú |
|---|---|---|---|---|---|
| - | E1 | PhoWhisper-large | Qwen2.5-3B zero-shot | 7 | |
| - | E2 | PhoWhisper-large | Qwen2.5-1.5B SFT | 17.85 | Kaggle T4 |
| 2026-10-28 18:55 | E4 | PhoWhisper-large | Qwen3-4B SFT | 26.61 | "4b test" |
| 2026-10-28 22:48 | E7 | PhoWhisper-large + LoRA (`asr_ft`) | Qwen3-4B SFT | **46.69** | |
| 2026-10-29 | E9 | `asr_final` (LoRA, toàn bộ train) | Qwen3-4B SFT toàn bộ train, prompt v1 | **50.21** | +3.52 so với E7; bản tốt nhất hiện tại |

## Holdout nội bộ
| Exp | ASR | LLM | Tập | n | mean_score | tool-call | hash khớp | OOS đúng |
|---|---|---|---|---|---|---|---|---|
| E2 | transcript gold | 1.5B | seen | 60 | 0.5504 | - | - | - |
| E2 | transcript gold | 1.5B | unseen | 60 | 0.3335 | - | - | - |
| E4 | PhoWhisper gốc | 4B | seen | 100 | 0.4057 | 0.5503 | 54/100 | 7/10 |
| E7 | `asr_ft` | 4B | seen | 100 | **0.6715** | 0.7474 | 79/100 | 7/10 |
| E12 | transcript gold | 4B | seen | 100 | 0.7654 | 0.8257 | 83/100 | 8/10 |
| E11 | `asr_ft` | 4B + prompt v2 | seen | 100 | 0.6308 | 0.7163 | 74/100 | 7/10 |
| E8 | `asr_ft` | 4B | unseen | 187 | **0.5002** | 0.6455 | 112/187 | - (không có gold rỗng) |
| E11 | `asr_ft` | 4B + prompt v2 | unseen | 187 | 0.5027 | 0.6474 | 111/187 | - |
| E10 | `asr_ft` | 4B + đổi tên app/tool | unseen | 187 | 0.4757 | 0.6340 | 105/187 | - |
| E9 | `asr_final` | 4B final | seen (đã nằm trong train, chỉ kiểm tra không hỏng) | 100 | 0.8966 | 0.9256 | 92/100 | 8/10 |

Phân loại lỗi (`src/analyze.py`):
| Tập | ok | wrong_tool | arg_mismatch | extra_calls | empty_pred | spurious |
|---|---|---|---|---|---|---|
| seen (100) | 58% | 12% | 22% | 3% | 2% | 3% |
| unseen (187) | 35% | 29% | 22% | 10% | 4% | - |

Lưu ý: hàng E2 dùng cách tính cũ (chưa kiểm tra `state_hash`), nên không so trực tiếp với E4/E7.

## ASR
| Exp | Model | Tập đo | n | WER | CER |
|---|---|---|---|---|---|
| E5 | PhoWhisper-large | 150 clip đầu train | 150 | 0.275 | 0.205 |
| E5 | Whisper-large-v3-turbo | 150 clip đầu train | 150 | 0.395 | 0.315 |
| E6 | PhoWhisper-large (gốc) | 150 clip holdout | 150 | 0.235 | - |
| E6 | PhoWhisper-large + LoRA | 150 clip holdout | 150 | **0.098** | - |

## Huấn luyện
| Exp | Model | Dữ liệu | Epoch | Thời gian | Loss đầu -> cuối |
|---|---|---|---|---|---|
| E2 | Qwen2.5-1.5B LoRA fp16 | 1258 mẫu | 2 | (Kaggle T4) | - |
| E4 | Qwen3-4B LoRA bf16 | 1241 mẫu | 2 (156 bước) | 3h46 | 0.45 -> 0.02 |
| E6 | PhoWhisper-large LoRA bf16 | 4134 clip | 3 (774 bước) | ~2h (ước tính) | 1.82 -> 0.04 |
| E11 | Qwen3-4B LoRA bf16, prompt v2 | 1235 mẫu | 2 (156 bước) | 3h51 | 0.39 -> 0.03 |
| E10 | Qwen3-4B LoRA bf16, đổi tên app/tool 50% | 1239 mẫu | 2 (156 bước) | 3h48 | 0.40 -> 0.03 |
| E9 | Qwen3-4B LoRA bf16, toàn bộ train | 1525 mẫu | 2 (192 bước) | 4h37 | 0.47 -> 0.03 |
| E9 | PhoWhisper-large LoRA bf16, toàn bộ train | 5036 clip | 3 (943 bước) | 2h31 (9.7 s/bước) | 1.92 -> 0.04 |

## Tốc độ suy luận (RTX 4060 Ti)
- 1-14 s/mẫu trên holdout seen (giới hạn cuộc thi 30 s trên A30).


### E13 web result (2026-10-30)
- Thought model (teacher Qwen3-14B, holdout-excluded training, asr_final, TIME_BUDGET_S=26 on 4060 Ti): web 39.07, below v1 46.69 and E9 50.21. Thought is not adopted; keep E9 (submission_final.jsonl) as the best.
- Suspects: samples cut by the 26 s budget on the slow GPU, student copying wrong/rationalized thoughts, longer outputs. Holdout numbers still to be recorded.

## E19: Qwen3.5-4B, 3 epoch (holdout model, asr_final, public_test)
- Web: **58.41** (02/11/2026 10:28), so với 56.32 của 1 epoch (+2.09, nhiễu ≈ ±1.8).
- Loss cuối 0.00035; train_loss 0.0215; 531 steps. Merge phải chạy riêng (`train/merge_adapter.py`) vì đĩa đầy.
- Chưa có số holdout unseen của bản 3 epoch trong docs (cần đối chiếu với 0.5970 của 1 epoch).

## E20: Qwen3.5-4B, 1 epoch, E17 (base-ASR transcripts) + E16 rewrites + E18 hint (-q35nc)
- Holdout: unseen 0.5967 (1 epoch cũ 0.5970, 3 epoch 0.6054); seen 0.7890 (0.7035 / 0.7688); gold_price 0.69 (3 epoch 0.6586).
- Web: **57.0** (1 epoch cũ 56.32, 3 epoch 58.41). Mức tăng seen trên holdout không chuyển sang web; chênh lệch nằm trong nhiễu (±1.8).
- Hint giá vàng gần như không giúp: train_0197/0224 vẫn sai (0224 do ASR nghe 131 thành 151).
- ASR gold vs thật (3 epoch): unseen 0.7385 vs 0.6054, seen 0.8667 vs 0.7688. Lỗi ASR thật nằm ở từ miền và tên riêng; prompt Whisper (asr_prompt.txt) không giúp (WER 0.105 vs 0.101).

## E22 (dữ liệu tổng hợp cho 11 app lạ): bước tạo dữ liệu
- utter: 435 câu (Qwen3-14B 4bit, 15 phút); lọc tên người dùng còn 376.
- roll (T=1.0, 3 lần chạy, 90 phút): giữ 231 (61%), không đồng thuận 93, hỏi lại 48, lỗi 4. Với T=0.7 thử 10 câu giữ 8/10, nên nhiệt độ cao mới phân biệt được.
- Đọc tay 8 quỹ đạo (T=0.7): đúng tool, ID lấy từ kết quả đọc, không bịa; toàn việc đơn giản 1-3 lệnh.
- Train: 1 epoch Qwen3.5, dữ liệu E17+E18 (sft_asr-para-cond-q35nc) + 2 x 231 dữ liệu tổng hợp (SUFFIX=-synth). So với web 57.0 (E20).

## E22 kết quả: 1 epoch + 2 x 231 quỹ đạo tổng hợp cho 11 app lạ (-synth)
- Holdout unseen 0.6100 (E20 0.5967; +0.013, trong nhiễu). Web **56.31** (E20 57.0, 3 epoch 58.41).
- Kết luận: dữ liệu tự gán nhãn (student tự đồng thuận) không giúp; student chỉ lặp lại điều nó đã biết. Không tiếp tục hướng này.
- Tổng hợp các thí nghiệm 1 epoch trên Qwen3.5: 56.32 (thường), 57.0 (+E17+E18), 56.31 (+E22). Tất cả trong nhiễu; số epoch (3 epoch: 58.41) là thay đổi duy nhất có tác dụng.

## E23: LLM nền khác, probe zero-shot (60 mẫu unseen, transcript gold)
| Model | điểm | hash đúng |
|---|---|---|
| Qwen3.5-4B (mốc) | 0.3528 | 34/60 |
| Qwen3-4B-2507 | 0.2471 | 25/60 |
| Hunyuan-4B-Instruct (LLM_PREFILL='{') | 0.0722 | 7/60 |
| Gemma-SEA-LION-v4-4B-VL (LLM_PREFILL='{') | 0.0167 | 2/60 |
- Không phải lỗi pipeline: model nạp đúng, JSON hợp lệ; lỗi là chọn sai app/tool. gemma-3-4b-it (bị khóa) và Ministral-3-3B (lỗi transformers) chưa thử. Giữ Qwen3.5-4B.

## E24: n-best ASR voting (K=3), holdout_all 287
- Lần đầu 0.6644 không có giá trị (ba bản nghe giống hệt do lỗi cài đặt, đã sửa).
- Sau sửa: 0.6714 (hash 218/287) so với 0.6623 (214/287). Sai->đúng 7, đúng->sai 3 (p ~0.34, không đủ bằng chứng). Chậm gần gấp đôi (18-20 s/mẫu). Giữ như tùy chọn `--nbest 3`, chưa nộp web.

## E25: Qwen3-14B làm teacher local? (probe zero-shot, 60 mẫu unseen, transcript gold)
| Model | điểm | hash đúng |
|---|---|---|
| Qwen3.5-4B (mốc E23) | 0.3528 | 34/60 |
| Qwen3-14B nf4, tắt thinking | 0.2364 | 27/60 |
| Qwen3-14B nf4, bật thinking (THINK_TOKENS=1024) | 0.3368 | 32/60 |
- Cờ mới trong `src/llm.py`: `LLM_4BIT=1`, `LLM_THINK=1` (template gốc, enable_thinking=True, quá hạn mức thì đóng </think> rồi sinh JSON). Mặc định tắt.
- Thinking giúp 14B ít gọi thừa, nhưng không vượt 4B; 20-165 s/mẫu. Kết luận: 14B không đủ mạnh làm teacher (ngưỡng đặt ra ~0.55). Lỗi chính vẫn là banking/gold_price/reminders (0.00-0.19).

## E26: teacher local trên 72 mẫu khó (unseen, bản 3 epoch sai dù có transcript gold; `cache/probe_hard.txt`)
Cấu hình teacher: 4-bit, `LLM_THINK=1`, `FEWSHOT=3` (ví dụ gold gần nhất theo từ, loại mọi mẫu dùng 6 app holdout: `cache/fewshot_exclude.txt`).
| Model | điểm | hash đúng | đúng hoàn toàn | hơn/kém bản 3 epoch (số mẫu) | hỏi lại (gold 7) | s/mẫu |
|---|---|---|---|---|---|---|
| Qwen3.5-4B 3 epoch (fine-tune) | 0.321 | 36/72 | 0 | - | - | - |
| Qwen3-14B think + fs3 | 0.336 | 44/72 | 7 | 21 / 20 | 16 | ~70 |
| Qwen3.5-9B think + fs3 | **0.436** | **46/72** | **13** | **27 / 17** | 8 | 67 |
- Probe60 cũ không đo được teacher: bản 3 epoch đạt 0.904 (57/60) trên đó vì các mẫu lặp lại dạng câu có trong train.
- Không few-shot, 14B hỏi lại 16/60 (gold 0) và thêm tham số tùy chọn: thiếu quy ước, không phải thiếu suy luận.
- Qwen3.5-9B mạnh hơn Qwen3-14B. Ứng viên teacher: Qwen3.5-9B; cần kiểm tra bộ lọc đồng thuận có giữ đúng mẫu đúng không.
- Bộ lọc đồng thuận (9B greedy vs T=0.6, cùng 72 mẫu khó): đồng ý 19, trong đó đúng hoàn toàn 8, điểm TB 0.65 (không đồng ý: 0.36). Giữ "đồng thuận + không hỏi lại": 16 mẫu, đúng 7, điểm TB 0.71; không lọc: 63 mẫu, đúng 12, điểm TB 0.48. Chọn lọc đồng thuận (RUNS=2).
- Lưu ý khi đọc: tập 72 mẫu được chọn từ lỗi của bản 3 epoch (thiên lệch bất lợi cho học sinh) nên 0.436 so với 0.321 không so được với 0.66 của holdout; chưa có điểm 9B trên holdout_unseen/holdout_all.

## E27: E22 với teacher Qwen3.5-9B (`scripts/run_e27.sh`, log `out/run_e27.log`)
- Cùng 376 câu của E22; 9B 4-bit + thinking + FEWSHOT=3 (toàn bộ train) giải 2 lần (greedy, T=0.6), giữ khi đồng thuận, không lỗi, không hỏi lại. Ví dụ few-shot không đưa vào prompt SFT (`make_row`).
- Train: sft_asr-para-cond-q35nc + 2 x quỹ đạo giữ lại, Qwen3.5-4B 1 epoch, holdout loại; COND_HINT=1, MONEY_HINT=0. So với E22 (web 56.31) và E20 (57.0); tiêu chí chuyển sang 3 epoch: web >= ~58.5.
- Thử 3 câu: ~1 phút/câu (2 lần chạy), giữ 2, hỏi lại 1.
- Kết quả rollout: 376 câu, giữ 173 (46%), không đồng thuận ~145, hỏi lại ~52, lỗi ~5; ~10.5 giờ (1.6 phút/câu). SFT 5348 mẫu (346 dòng nhãn giáo viên = 6.5%), train 276 bước ~6.3 giờ. Thought của giáo viên không đưa vào dữ liệu SFT.
- Holdout unseen 187 (`asr_ft`): **0.6270** (tool-call 0.7405, hash 129/187), so với E22 0.6100, E20 0.5967, 3 epoch E19 0.6054. +0.017 so với E22, vẫn trong nhiễu (±0.04) nhưng là số unseen cao nhất từ trước.
- Bản nộp `out/submission_asr-para-cond-teach9b.jsonl` (634 dòng, 0 call sai schema): hỏi lại 65/634 (E22 72, E20 88, 3 epoch 121), dùng app lạ ở 291 mẫu (E22 288, 3 epoch 269).
- Web: **57.03** (E22 56.31, E20 57.0, 3 epoch 58.41). +0.7 so với E22, trong nhiễu (±1.8); chưa thấy lợi ích của chưng cất. Nhãn giáo viên chỉ chiếm 6.5% dữ liệu, mỗi quỹ đạo tốn ~1.6 phút nên khó tăng quy mô.

## E28: Qwen3.5-9B làm teacher đo trên cả 187 mẫu unseen (ai3, transcript gold)
Cấu hình: 4-bit, `LLM_THINK=1`, `FEWSHOT=3` (loại 6 app holdout), `COND_HINT=1`, `MONEY_HINT=0`, `RESULT_DIGEST=0`, `TIME_BUDGET_S=400`, chạy 4 phần `cache/hu_part_00..03`, gộp ở `out/pred_unseen_t9b_gold.jsonl`.
| Model (transcript gold, 187 unseen) | điểm | tool-call | hash đúng |
|---|---|---|---|
| Qwen3.5-4B 3 epoch fine-tune (mốc) | 0.7385 | - | - |
| Qwen3.5-9B 4-bit, think, few-shot 3 (zero-shot, chưa fine-tune) | **0.5542** | 0.6680 | 135/187 |
- Ngưỡng đặt trước: 9B >= ~0.78 thì mở rộng chưng cất; 0.70-0.75 thì dừng. Kết quả 0.5542 thấp hơn ngưỡng dừng 0.18 điểm so với học sinh.
- Teacher yếu hơn học sinh đã fine-tune trên chính tập này, nên nhãn của teacher có chất lượng thấp hơn nhãn gold ở phần lớn mẫu; bộ lọc đồng thuận chỉ giữ được ~46% câu và nhãn giáo viên chiếm 6.5% dữ liệu (E27). Điểm 9B trên 72 mẫu khó (0.436, E26) hợp với bức tranh này.
- Kết luận: không mở rộng chưng cất từ 9B. Hướng tiếp theo: Docker (hạn 16/11), giữ bản 3 epoch (web 58.41) làm bản nộp.

## E29: TIME_HINT (bảng ngày/thứ và bảng số phút đến mốc giờ trong prompt), 1 epoch, ai3
Cấu hình: `para-q35b-time` = dữ liệu E16 (3457 quỹ đạo) dựng với `TIME_HINT=1 MONEY_HINT=0 COND_HINT=0 RESULT_DIGEST=0`, Qwen3.5-4B 1 epoch, holdout loại, train 9 giờ 7 phút trên ai3 (198 s/bước, 166 bước), adapter lưu riêng. Đo gold trên 187 mẫu unseen.
| Model (gold, 187 unseen) | điểm | tool-call | hash đúng |
|---|---|---|---|
| Qwen3.5-4B 3 epoch (E19) | 0.7385 | 0.8234 | 151/187 |
| `para-q35b` 1 epoch, không hint | 0.7525 | 0.8313 | 150/187 |
| `para-q35b-time` 1 epoch, TIME_HINT | 0.7493 | 0.8361 | 151/187 |
- Hint làm 194/2842 ví dụ vượt `--max-len 6144` (không hint: 22), train mất thêm 172 mẫu dài.
- Chênh hint/không hint -0.003: không có tác dụng đo được. Trong 10 mẫu lỗi thời gian đã phân tích, chỉ train_0820 được sửa thêm; train_1548, 1500, 1055, 1229, 1056, 0999, 1338 vẫn sai. train_0889, 1245 (thứ trong tuần) bản không hint 1 epoch đã đúng sẵn: lỗi đó chỉ có ở bản 3 epoch.
- Phân tích 51 mẫu < 1 của bản 3 epoch (gold): 36 mẫu sai hash gồm ~12 sai số học ngày/giờ/delay/tiền, ~9 hỏi lại/hành động nhầm, ~15 sai đối tượng hoặc gọi thừa/thiếu hành động ghi; phần còn lại là văn tự do và gọi thừa get_status (hash đúng, mất 0.1-0.3).
- Kết luận: bỏ TIME_HINT (cờ vẫn trong code, mặc định tắt). Điểm gold unseen 1 epoch (0.7525) không thấp hơn 3 epoch (0.7385): 3 epoch không giúp trên app lạ.

## E30: phân tích 30 mẫu mất vì ASR + fine-tune ASR có tăng cường (ai1, `models/asr_aug`)
- `scripts/asr_loss.py`: holdout unseen 187, bản gold đúng hash mà bản ASR (`asr_ft` + 3 epoch) sai: 30 mẫu (ngược lại 9). Gần như toàn lỗi giọng miền Trung: sai từ chuyên ngành ("giặt nhanh" thành "gạch ngang", "bưu tá" thành "đô tá", "ốp lưng" thành "ốp lương/luân", "robot" thành "Robert"), sai tên riêng ("Lê Minh" thành "Minh lên", "Andrew Scott" thành "Audrey Scott"), sai số ("131" thành "151", "bốn mươi phần trăm" thành "phần năm"), nghe nhầm động từ ("nhắn" thành "nhắc", "xoá" thành "so/xé").
- Fine-tune PhoWhisper LoRA với `--speed 0.9,1.1 --specaug`, 3 epoch, 774 bước, 129 phút, holdout loại, WER 150 clip holdout:
| Công thức | WER |
|---|---|
| PhoWhisper gốc | 0.235 |
| E6 `asr_ft` (không tăng cường) | **0.098** |
| E21 (prompt từ vựng) | 0.105 |
| E30 tăng cường: epoch 1 / 2 / 3 / sau gộp | 0.119 / 0.100 / 0.099 / 0.101 |
- Kết luận: tăng cường không giúp (0.101 so với 0.098, nhiễu); WER chạm trần ~0.10 với dữ liệu hiện có, ba công thức khác nhau cùng ra ~0.10.
- Hạn chế của cách đo: `asr_ft` không được train trên audio của 6 app holdout nên các từ như "ốp lưng", "bưu tá", "giặt nhanh", "robot" là từ lạ với nó; bản nộp `asr_final` đã train trên mọi app. Đo ASR trên holdout vì vậy bi quan hơn thực tế nộp bài và không dự đoán được điểm web.

## E31: bỏ phiếu hash giữa nhiều bản LLM (ước lượng ngoại tuyến trên gold unseen 187, ba bản đã có kết quả)
| | hash đúng |
|---|---|
| 3 epoch (E19) | 151 |
| 1 epoch `para-q35b` | 150 |
| 1 epoch `para-q35b-time` | 151 |
| Bỏ phiếu 3 bản (>= 2 đúng) | **155** (0.8289 hash; +4 mẫu, ~+0.02 điểm) |
| Trần (ít nhất 1 bản đúng) | 168 |
- Hai bản 3 epoch và 1 epoch: cả hai đúng 137, chỉ 3 epoch đúng 14, chỉ 1 epoch đúng 13, cả hai sai 23 (trần 2 bản 164). Lỗi khá khác nhau giữa các bản, nhưng bản `time` và bản 1 epoch tương quan (cùng dữ liệu) nên bỏ phiếu chỉ thêm 4 mẫu.
- 155 là cận trên (phiếu đồng ý có thể trùng cả khi cùng sai). Dưới ngưỡng đặt trước (>= 158); chi phí 3 lần chạy LLM mỗi mẫu. Không theo hướng này.

## E32: Gipformer 1.5 (68M Zipformer transducer, MIT) thay hoặc ghép với PhoWhisper (ai1, `scripts/gipformer_wer.py`)
Lý do: model card báo WER tele-hard-middle 33.31 so với 59.44 của PhoWhisper-large, ViMD (đa giọng vùng) 7.00 so với 11.18.
- WER 150 clip holdout (cùng tập với E6/E30): Gipformer zero-shot **0.165** (0.145 trên clip không có chữ số trong gold), `asr_ft` **0.095**, PhoWhisper gốc 0.235, oracle chọn bản tốt hơn mỗi clip 0.083. Gipformer xuất chữ HOA, không dấu câu, số đọc thành chữ.
- Pipeline đầy đủ trên unseen 187 (LLM 3 epoch `para-q35e3`, `asr-cache` của Gipformer):
| ASR | điểm | tool-call | hash đúng |
|---|---|---|---|
| `asr_ft` (E19) | 0.6054 | 0.7194 | 130/187 |
| Gipformer, giữ nguyên chữ HOA | 0.3683 | 0.5727 | 82/187 |
| Gipformer, viết thường + hoa đầu câu | 0.4871 | 0.6488 | 108/187 |
- Chữ HOA phá LLM (chưa thấy khi train): train_0450, 1036, 0868, 1717 chép đúng gần hết mà vẫn sai. Sau khi chuẩn hóa vẫn thua `asr_ft`.
- So từng mẫu (bản chuẩn hóa): cả hai đúng 93, chỉ `asr_ft` đúng 37, chỉ Gipformer đúng 15, cả hai sai 42; trần chọn hoàn hảo 145/187 so với 130. Trong 52 mẫu bất đồng, `asr_ft` đúng 71%, không có tín hiệu để chọn tốt hơn.
- Kết luận: dừng. Gipformer zero-shot nghe giọng vùng tốt hơn PhoWhisper gốc nhưng chưa học từ vựng cuộc thi (số, tên thiết bị, tên riêng), và repo chỉ có mã suy luận nên không fine-tune được trong thời gian còn lại. Điều kiện mở lại: nếu có cách fine-tune (icefall) thì đáng thử vì mô hình nhỏ (68M).

## E33: fine-tune Gipformer 1.5 (ai1, `train/gipformer_ft.py`, `src/vinum.py`)
- WER 150 clip holdout (so cùng tập với E6/E30/E32; WER tính trên dạng đọc: chữ thường, số bằng chữ):
| Mô hình | WER | clip không chữ số |
|---|---|---|
| Gipformer zero-shot (cùng metric) | 0.133 | 0.145 |
| epoch 1 / 2 / 3 / 4 | 0.103 / 0.093 / 0.082 / 0.073 | 0.117 / 0.106 / 0.094 / 0.085 |
| epoch 5 / 6 / 7 / **8** | 0.072 / 0.069 / 0.070 / **0.065** | 0.084 / 0.080 / 0.082 / **0.076** |
| `asr_ft` (mốc) | 0.095 | 0.094 |
- Vượt ngưỡng đặt trước (clip không chữ số <= 0.085) từ epoch 4. WER còn giảm ở epoch 8 (chưa bão hòa).
- Pipeline unseen 187 (LLM `para-q35e3`):
| ASR | điểm | tool-call | hash đúng |
|---|---|---|---|
| `asr_ft` (E19) | 0.6054 | 0.7194 | 130/187 |
| Gipformer-ft, số bằng chữ | 0.5772 | 0.7055 | 122/187 |
| Gipformer-ft + `digitize` | **0.6227** | 0.7367 | **131/187** |
- Vì sao bản đầu thua dù WER thấp hơn: trong 23 mẫu `asr_ft` đúng mà Gipformer sai, 9 là kịch bản giá vàng ("một trăm hai mươi bảy triệu" thay vì "127 triệu", LLM chỉ học số bằng chữ số), 3 là nhiễu LLM (transcript gần như trùng gold), 11 là lỗi ASR thật (tên riêng, từ tiếng Anh, nuốt/chèn từ). `digitize` chữa nhóm số (+9 mẫu).
- Kết luận: +0.0173 điểm, +1 hash so với `asr_ft`; nằm trong nhiễu chấm của web (±1.8) nên chưa chứng minh tốt hơn. Hai ASR sai ở chỗ khác nhau, mở ra khả năng ghép. Bước sau: train thêm epoch, đo trần ghép hai ASR.

## E34: Gipformer-ft 15 epoch (ai1)
- WER 150 clip: epoch 11/12/13/14/15 = 0.062/0.064/0.063/**0.061**/0.064 (clip không chữ số 0.074/0.076/0.075/**0.073**/0.076). Bão hòa từ epoch 8 (0.065); chênh 0.004 nằm trong nhiễu.
- Pipeline unseen 187 (LLM `para-q35e3`, `digitize`):
| ASR | điểm | tool-call | hash đúng |
|---|---|---|---|
| `asr_ft` (E19) | 0.6054 | 0.7194 | 130/187 |
| Gipformer-ft 8 epoch (E33) | 0.6227 | 0.7367 | 131/187 |
| Gipformer-ft 15 epoch | **0.6293** | 0.7469 | **132/187** |
- So từng mẫu với `asr_ft`: cả hai đúng 110, chỉ `asr_ft` 20, chỉ Gipformer 22, trần 152/187 (so với 145 ở E32). Hai bên sai khác nhau, gần cân bằng (20 so với 22), chưa có tín hiệu để chọn.
- Kết luận: +0.024 điểm, +2 mẫu hash; trong nhiễu web (±1.8) nhưng cùng chiều với WER (0.061 so với 0.095). Gipformer-ft nhỏ hơn PhoWhisper-large (68M so với 1.5B), nên đáng thay `asr_ft` nếu đóng gói được.

## E35: ONNX và đường asr.py (ai1)
| Kiểm tra | kết quả |
|---|---|
| ONNX fp32, WER 150 clip (metric cũ phạt chữ số) | 0.093; clip không chữ số **0.074** (PyTorch 0.073) |
| ONNX int8 | 0.101; 0.081 (kém hơn, bỏ) |
| zero-shot cùng metric (E32) | 0.165; 0.145 |
| Pipeline unseen 187 qua `asr.py` + `gipformer_ft15_onnx` | **0.6293 (132/187)**, tool-call 0.7469, trùng hoàn toàn bản `asr-cache` (E34) |
- Bản nộp: `models/gipformer_final_onnx` (train trên toàn bộ audio, 14 epoch, fp32). Không đo được trên holdout vì đã học holdout; độ tin cậy dựa vào việc cùng công thức với bản 15 epoch có holdout.
- Tổng tham số gửi đi: LLM 4B + Gipformer 0.068B (PhoWhisper không còn trong image), thấp hơn ngân sách 6B.

## E36: web, bản Gipformer-ft
| Bản nộp | ASR | LLM | điểm web |
|---|---|---|---|
| `submission_para-q35e3.jsonl` | PhoWhisper `asr_final` | `para-q35e3` | 58.41 |
| `submission_gipfinal.jsonl` | Gipformer-ft ONNX `gipformer_final_onnx` | `para-q35e3` | **58.93** |
- +0.52 điểm, trong nhiễu web (±1.8). Holdout unseen dự đoán +1.7 đến +2.4 (0.6054 thành 0.6293). Hướng đúng nhưng nhỏ: ASR chỉ chiếm một phần khoảng cách giữa gold (0.7385) và ASR (0.63).
- Lợi ích chắc chắn: thay PhoWhisper-large (1.5B) bằng Gipformer (68M), image nhẹ hơn, ASR chạy CPU.

## E37: LLM huấn luyện thêm transcript Gipformer out-of-fold
- Holdout unseen 187, ASR `gipformer_ft15_onnx` (qua `asr.py`):
| LLM | điểm | tool-call | hash đúng |
|---|---|---|---|
| `para-q35e3` (E34) | **0.6293** | **0.7469** | 132/187 |
| `gip-q35e3` (E37) | 0.6130 | 0.7314 | 133/187 |
- Không cải thiện: điểm trung bình thấp hơn 0.016, hash hơn 1 mẫu; cả hai nằm trong nhiễu (±0.04 trên 187 mẫu). Phù hợp với E20 (thêm transcript ASR nhiễu chỉ +0.7 trên web). Bản nộp public_test `out/submission_gip-q35e3.jsonl` đang chạy; điểm web quyết định dùng bản nào.
- Web (public_test 634 mẫu, ASR `gipformer_final_onnx`): `gip-q35e3` **59.49**, `para-q35e3` 58.93, `para-q35e3` + PhoWhisper `asr_final` 58.41. Chênh +0.56 giữa hai LLM nằm trong nhiễu (±1.8), cùng chiều với hash holdout (133 so với 132) nhưng ngược chiều với điểm trung bình holdout (0.6130 so với 0.6293): hai bản coi như hòa. Chọn `gip-q35e3` cho bản nộp vì cao nhất và không có chi phí đổi.

## E38: ARG_FIXES (holdout unseen 187, `gip-q35e3`, ASR `gipformer_ft15_onnx`)
| Cấu hình | điểm | tool-call | hash đúng |
|---|---|---|---|
| E37, không sửa | 0.6130 | 0.7314 | 133/187 |
| `ARG_FIXES=1` | **0.6172** | **0.7378** | 133/187 |
- Quy tắc từ chối 0/217 lần hỏi đúng của gold trên train. Lợi ích +0.004 (khoảng một mẫu được cộng điểm một phần), nằm trong nhiễu, không có hại; bật mặc định trong `src/runtime_defaults.py` cho bản nộp.
- Phân rã 60 mẫu tệ nhất: ngày/giờ khoảng 11, hỏi lại hay làm khoảng 10, điều kiện giá vàng khoảng 8, khác khoảng 31 (chọn nhầm đối tượng, gọi thừa, thiếu bước, nghe sai). Không nhóm nào sửa được bằng mã quá khoảng 1 mẫu.

## E39: COND_HINT=1 chỉ ở lúc suy luận (holdout unseen 187, `gip-q35e3`, ASR `gipformer_ft15_onnx`, ARG_FIXES=1)
| Cấu hình | điểm | tool-call | hash đúng |
|---|---|---|---|
| E38, COND_HINT=0 | **0.6172** | **0.7378** | 133/187 |
| COND_HINT=1 (LLM chưa train với hint) | 0.6130 | 0.7287 | 133/187 |
- Chênh -0.004, hash không đổi, trong nhiễu (±0.04). LLM chưa từng thấy hint nên không dùng được; muốn thử đúng phải train lại với `COND_HINT=1` (khoảng 13 giờ), hiện chưa làm. Giữ `COND_HINT=0`.
