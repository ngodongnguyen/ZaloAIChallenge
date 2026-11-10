# Zalo AI Challenge 2026 – LifeMate: Báo cáo tổng hợp

*Cập nhật: 2026-11-09 23:45. Hạn chót: 2026-11-16.*

Tài liệu này tổng hợp toàn bộ dự án: bài toán, dữ liệu, pipeline, các thực nghiệm đã có kết quả, phân tích lỗi và điểm yếu (có số liệu), các hướng đã loại bỏ kèm lý do, và việc còn lại.

---

## 1. Bài toán và ràng buộc

- **Đầu vào:** giọng nói tiếng Việt, thường kèm lịch sử hội thoại (các lượt trước, có thể ở dạng audio) và ngữ cảnh: app đã cài, thời gian.
- **Đầu ra:** chuỗi tool call. Chấm theo kết quả gọi tool và `state_hash`. Một lệnh ghi (write) sai làm sample mất trắng.
- **Pipeline:** ASR (audio → văn bản) → LLM agent (chọn tool, điền tham số, nhiều bước) → tool calls.
- **Ràng buộc:**
  - LLM ≤ 5B tham số, tổng hệ thống ≤ 6B.
  - Chấm offline trên 1× A30 24 GB, 30 giây/sample (quá giờ thì 0 điểm). Chỉ tính độ chính xác.
  - Không được gán nhãn public/private test. Dữ liệu synthetic phải tạo trước 26/10 và không dựa trên catalog của public test.
- **Leaderboard:** public test 634 sample, giới hạn số lượt nộp mỗi tuần.

## 2. Dữ liệu (số liệu)

| Mục | Số liệu |
|---|---|
| Public test | 634 sample, 36 app, 122 tool |
| App/tool có trong test nhưng không có trong train | **11/36 app, 34/122 tool** |
| Sample test chạm tới app chưa thấy trong train | **~285–290/634 (≈45%)** |
| Trajectory gold trong train | 1545 |
| Lịch sử public test chỉ có audio, không có text | 419/634 sample |
| Tập đo app lạ (`splits/unseen_apps.json`, holdout 6 app của Nguyên) | 187 sample |

**Hệ quả:** gần một nửa public test dùng app chưa thấy khi train, nhưng dev 127 sample ban đầu không có app lạ nào. Đây là lý do dev cũ bám LB rất kém (dev tăng 0.235 → 0.295 trong khi LB tăng 15.8 → 35.9).

## 3. Pipeline tốt nhất hiện tại

| Thành phần | Pipeline Kiệt (LB 62.69) | Bản dựng lại của mình (k015, LB 62.51) |
|---|---|---|
| LLM | Qwen3.5-4B LoRA (r16/α32, 10 module), 2 epoch trên toàn bộ train | Như Kiệt (L1), cộng thêm 1 epoch warm-start với transcript lỗi ASR thật (noisy OOF) và masking 33% |
| ASR chính | PhoWhisper-large FT, beam 5 + prompt lượt trước | Như Kiệt |
| ASR phụ | Gipformer-68M RNN-T, fusion bằng bộ chọn logistic theo từ | Như Kiệt |
| Agent | Từng bước: sinh 1 action → validate → gọi tool | Như Kiệt |
| Tổng tham số | 5.749B | như trên |

Lịch sử LB của Kiệt: 053 (Whisper-large FT + beam5_prompt) 60.11 → 054 (fusion Gipformer + trigram LM) 60.36 → 060 (bộ chọn logistic) **62.69**.

Lịch sử LB của Nguyên: E16 trên Qwen3-4B 50.55 → Qwen3.5-4B 56.32 → 3 epoch **58.41** (E19). Các thay đổi data/teacher/synth từ E20 đến E27 đều nằm trong nhiễu.

## 4. Lịch sử leaderboard (các bài mình nộp)

| Ngày | Run | Nội dung | LB |
|---|---|---|---|
| 10-29 | r012c-v3 | Qwen2.5-3B, prompt v2, SFT 2 epoch | 35.94 |
| 10-29 | r014 | + ASR cho các lượt lịch sử (sửa bug lượt lịch sử trống) | 38.11 |
| 10-30 | r015 | Qwen3-4B + history ASR + sửa OOM sdpa | 46.94 |
| 10-31 | r016 | Prompt v1 + token loss | 45.91 |
| 11-01 | r017 | Dựng lại E16 (bỏ holdout) | 49.71 |
| 11-01 | r018 | E16 trên toàn bộ train | 51.64 |
| 11-01 | r019 | + đổi tên tool (aug 0.5) | 48.40 |
| 11-01 | r020 | r018, chỉ đổi seed | 50.21 |
| 11-02 | r021 | E16 + 672 kịch bản synth (Codex) | 51.45 |
| 11-02 | u004 | LLM r021 + ASR a003 (WER thấp hơn) | 50.65 |
| 11-04 | r028 | Toàn bộ train + synth + DATE_TABLE | 51.42 |
| 11-04 | s101 | Soup r018 + r020 | 51.45 |
| 11-05 | s102 | Soup r021 + r026 | 52.88 |
| 11-08 | k011 (L1) | Dựng lại pipeline Kiệt | 61.26 |
| 11-08 | k012 (C1) | L1 + 1 epoch warm-start (đối chứng) | 61.52 |
| 11-08 | k013 | Soup L1 + C1 | 61.50 |
| 11-09 | k022 (X2) | ASR có prompt tên app/catalog | 60.97 |
| 11-09 | k023 | Hybrid: X2 chỉ trên sample app lạ | 60.93 |
| 11-09 | **k015 (X1)** | **C1 + transcript noisy + masking 33%** | **62.51** |
| 11-09 | k016 | Hybrid: X1 chỉ trên sample app lạ | 61.34 |
| 11-09 | k017 (N1) | C1 + chỉ transcript noisy | 62.05 |
| 11-09 | k018 | Hybrid: N1 chỉ trên sample app lạ | 61.47 |
| 11-09 | k019 (M1) | C1 + chỉ masking | 58.52 |
| 11-09 | k020 | Hybrid: M1 chỉ trên sample app lạ | 59.15 |
| 11-03 | t101 (hạng mục API) | gpt-6-luna + quy ước tool + 8 ví dụ, trên transcript a002 | 77.73 (tham chiếu) |

**Độ nhiễu khi đo:**
- Cùng công thức, chỉ đổi seed: LB lệch khoảng **±1.4** (r018 51.64 so với r020 50.21; 169/634 `state_hash` khác nhau).
- Trên 187 sample app lạ, paired bootstrap chỉ phát hiện được chênh lệch cỡ **±0.05–0.06**.
- So sánh cùng trọng số, chỉ đổi cách suy luận (inference), thì ít nhiễu hơn nhiều.

## 5. Thực nghiệm theo nhóm

### 5.1 Base model và công thức huấn luyện
| Thay đổi | Kết quả | Kết luận |
|---|---|---|
| Qwen2.5-3B → Qwen3-4B | LB 38.11 → 46.94 | Base mạnh hơn: lợi lớn |
| Qwen3-4B → Qwen3.5-4B (Nguyên) | 50.55 → 56.32 | **+5.8**: đòn bẩy lớn nhất của cả đội |
| 1 → 3 epoch (Nguyên) | 56.32 → 58.41 | +2.1 |
| Prompt v1 + token loss | 45.91 so với 46.94 | Hòa |
| Đổi tên tool (r019) | LB 48.40; app lạ 0.545 so với 0.538 | Không có tác dụng |
| Rebuild pipeline Kiệt (L1) | 61.26 (Kiệt 62.69) | Thấp hơn bản gốc ~1.4, nằm trong nhiễu |
| Thêm 1 epoch warm-start (C1) | 61.52 | Hòa với L1 |

### 5.2 Dữ liệu synthetic (Codex gpt-6.1-sol, app tự nghĩ ra, không dựa trên public test)
Đo trên 187 sample app lạ, có ASR, so với r021 = 0.589:

| Run | Dữ liệu | Điểm | Δ (CI95) |
|---|---|---|---|
| r017 | Không synth | 0.538 | — |
| **r021** | + 672 kịch bản v1 | **0.589** | +0.051 so với r017 [−0.005, +0.107] |
| r026 | + 601 kịch bản v2 có mục tiêu (27% synth) | 0.5895 | +0.001 [−0.049, +0.052] |
| r027 | + 1190 kịch bản v2 "real-style" (40% synth) | 0.532 | **−0.057 [−0.110, −0.004]** |
| r031 | + dòng "thought" tính toán | 0.528 | **−0.061 [−0.122, −0.003]** |

**Kết luận:**
- Synth v1 giúp, cả trên app lạ lẫn LB (51.45).
- Thêm synth có mục tiêu thì không giúp thêm.
- Tỉ lệ synth quá cao (40%) làm giảm điểm.
- Dòng suy luận tường minh đã thất bại 2 lần (E13 và r031). Model chỉ viết thought ở 48/683 bước.

### 5.3 Kỹ thuật lúc suy luận và kết hợp model
| Thử nghiệm | Kết quả | Kết luận |
|---|---|---|
| DATE_TABLE (bảng ngày lúc suy luận), local, gold text | 0.651 so với 0.641, +0.010 [−0.021, +0.041] | Không có ý nghĩa thống kê |
| Vote từng bước, greedy + 4 mẫu T=0.7 | 0.626 so với 0.644, −0.018 [−0.039, 0.000] | **Có hại**: 16 lần đổi lựa chọn đều làm hỏng |
| Vote cả episode (vote@4) | 0.679 so với 0.684 | Không giúp |
| Best-of-K oracle (chọn đúng tuyệt đối) | oracle@4 = 0.736 (+0.052) | Trần thấp; chỉ 17/187 sample có mẫu tốt hơn greedy |
| Soup r021 + r026, local gold | 0.684 so với 0.641, **+0.043 [+0.001, +0.088]** | Có ý nghĩa trên gold text… |
| … cùng soup đó, có ASR (s102) | 0.598 so với 0.589, +0.010 [−0.024, +0.046] | …nhưng mất gần hết khi có ASR; LB 52.88 |
| Soup 4 model (gồm model yếu) | 0.647, −0.037 so với soup 2 | Chỉ soup các model ngang nhau |
| Soup L1 + C1 (pipeline Kiệt) | 61.50 | Hòa |
| DPO trên lỗi của chính model (b001) | 0.602 so với 0.589, +0.013 [−0.016, +0.043] | Tín hiệu yếu, không có ý nghĩa thống kê |

### 5.4 ASR
| Thử nghiệm | Kết quả | Kết luận |
|---|---|---|
| PhoWhisper FT a002 | WER dev 0.134 (base 0.258) | — |
| a003 (thêm audio các lượt lịch sử) | WER 0.110, nhưng LB 50.65 so với 51.45 (cùng LLM) | WER thấp hơn mà LB không tăng |
| Shallow fusion n-gram LM | WER giảm ~2% tương đối | Bỏ |
| **X2: prompt từ khóa tên app/catalog cho Whisper** | k022 60.97 so với 61.26; hybrid app lạ 60.93 | **Không giúp app lạ** |
| Fusion Whisper + Gipformer (Kiệt) | 60.11 → 62.69 | Đã có sẵn trong pipeline |

Lưu ý: a002 đã train trên audio của 158/187 sample app lạ, nên mọi số "app lạ có ASR" trước 11-06 đều lạc quan hơn thực tế.

### 5.5 Nhắm vào app lạ (sau khi dựng lại pipeline Kiệt; đối chứng C1 = 61.52)
| Run | Thay đổi | LB toàn bộ | Hybrid (chỉ thay sample app lạ) |
|---|---|---|---|
| X1 | Noisy + masking | **62.51 (+1.0)** | 61.34 (−0.2) |
| N1 | Chỉ noisy transcript | 62.05 (+0.5) | 61.47 (−0.05) |
| M1 | Chỉ masking (Hammer) | 58.52 (**−3.0**) | 59.15 (−2.4) |
| X2 | Prompt từ khóa ASR | 60.97 (so với L1 61.26) | 60.93 |

**Kết luận:**
- Train với transcript lỗi ASR thật giúp được +0.5 đến +1.0 điểm, nhưng phần lợi nằm ở **app đã thấy**.
- Masking đơn lẻ có hại, chủ yếu trên app lạ.
- **Chưa có thay đổi nào làm tăng điểm trên app lạ.**

### 5.6 Trần tham chiếu (model lớn qua API, chỉ dùng id của train, không bao giờ dùng để train model nhỏ)
| Run | Trên | Điểm |
|---|---|---|
| c001 sol, ASR thường | 187 app lạ | 0.681 |
| c002 sol, gold text | 60 id | 0.822 (r017: 0.572) |
| a101 luna + 8 ví dụ | 60 id | 0.830 |
| a102 luna + quy ước từng tool | 60 id | **0.911** |
| t101 luna + quy ước, public test | LB | **77.73** (model nhỏ cùng transcript: 51.45) |

**Ý nghĩa:**
- Trên cùng transcript, khoảng cách từ LLM nhỏ đến model API là ~26 điểm LB. Phần lớn nút thắt nằm ở LLM.
- Khi có gold text, model API chỉ còn sai ở **quy ước gán nhãn** (title tùy chọn, filter thừa…), không sai logic.

## 6. Phân tích lỗi (có số liệu)

### 6.1 Ngân sách điểm mất theo từng tầng (Nguyên E19, Qwen3.5-4B 3 epoch)
| | Gold text | ASR thật | Mất do ASR |
|---|---|---|---|
| App đã thấy | 0.867 | 0.769 | −9.8 |
| App lạ | 0.739 | 0.605 | **−13.4** |
| Chênh lệch app lạ so với app đã thấy | −12.8 | −16.4 | |

### 6.2 "App lạ" khó vì sample khó, không phải vì tool lạ
Trên split giữ lại 6 app (u001, u002, s102):
- Call gold thuộc **app bị giữ lại** sai **23–27%**.
- Call gold thuộc **app đã thấy, trong cùng các sample đó** sai **30–35%**, tức còn cao hơn.

→ Các sample này mất điểm vì chuỗi nhiều bước dài, trạng thái smart-home, tính ngày, chọn device_id, soạn nội dung tin nhắn. Model đọc tool mới không có vấn đề.

LB xác nhận điều này: masking (−3), prompt tên app cho ASR (−0.3) và noisy transcript đều không làm tăng điểm trên sample app lạ.

### 6.3 Điểm mất theo loại lỗi (pipeline cũ, % trên tổng số sample)
| Loại lỗi | Điểm mất |
|---|---|
| Sai tool / thiếu bước | 6–11 |
| Đúng một phần (nội dung chữ, thiếu key tùy chọn, đọc thừa) | 7–8 |
| Hỏi lại thay vì làm, hoặc ngược lại | 3–6 |
| Sai giá trị dạng chữ tự do | 3–10 |
| Sai id/tham chiếu | 3–5 |
| Thiếu key tùy chọn (vd `title` của create_rule) | 3–4 |
| Sai ngày/giờ | 1.6–3.7 |

**Phân bố phẳng: không có loại lỗi nào đủ lớn để đáng sửa riêng.**

Taxonomy của r021 trên 187 sample: 81 đúng hoàn toàn, 43 đúng một phần. Trong số mất trắng: 32 sai tham số, 15 sai tool (phần lớn bỏ bước đọc trước một hành động có điều kiện), 12 nhầm giữa hỏi và làm. Chạy lại với gold text vẫn ra wrong_args 27 và wrong_tool 14, tức ASR chỉ giải thích một phần nhỏ của các lỗi này.

### 6.4 Lỗi do ASR (soup cũ, 187 sample app lạ: gold 0.684 → ASR 0.598, tức −8.6)
| Loại lỗi | Tỉ lệ điểm mất | Ví dụ |
|---|---|---|
| **Sai cả kế hoạch gọi tool** | **65%** | "cắt điện" → "có điện"; "tạm dừng nhạc" → "tạm dừng"; "tiệm vàng…vàng miếng" → "tiền vàng…vàng biển" |
| Sai id | 16% | `chat_891` thay vì `chat_986` |
| Sai ngày/giờ | 12% | Lệch 1 ngày |
| Sai nội dung chữ | 8% | Diễn đạt khác |

- Sửa thực thể dựa trên kết quả tool chỉ gỡ lại được tối đa khoảng 2 điểm.
- 6/21 sample bị mất điểm vì ASR được ASR kiểu hiện tại nghe đúng từng chữ. Vậy một phần số điểm mất là do ASR cũ, hoặc do model vốn chập chờn.
- Chỉ **36%** (560/1545) yêu cầu trong noisy cache được nghe đúng từng chữ.

### 6.5 Lỗi là hệ thống, không phải ngẫu nhiên
- Lấy mẫu 4 lần ở T=0.7: mỗi lần chỉ đạt 0.59–0.64. any_ok@4 = 0.588; oracle@4 chỉ tăng +5.2.
- Trên câu khó, model đưa ra **cùng một quyết định sai ở mọi lần lấy mẫu**. Vì vậy vote, rerank hay verifier đều không có gì để chọn.

### 6.6 Model fit được dữ liệu đã thấy
- u003 (r021 trên 120 id đã train, gold text) đạt 0.862. Vậy 0.589 trên app lạ là khoảng cách tổng quát hóa, không phải thiếu năng lực fit.
- Riêng với app lạ, quy ước gán nhãn của từng tool (vd khi nào điền `title`, `end`; tool đọc thì không dùng filter) chỉ học được qua ví dụ.

## 7. Điểm yếu hiện tại (tóm tắt bằng số)

1. **LLM là nút thắt chính.** Trên cùng transcript, model nhỏ 51.45 so với API 77.73. Lỗi phân tán, không có loại nào chiếm trên 16%.
2. **ASR mất 10–13 điểm.** 65% trong số đó là nghe sai một từ khóa làm đổi kế hoạch. Lỗi thực thể chỉ chiếm khoảng 2 điểm.
3. **App lạ.** Điểm thấp hơn app đã thấy khoảng 13 điểm ở cả gold lẫn ASR. Nguyên nhân là sample nhiều bước khó hơn. Chưa thay đổi nào làm tăng điểm phần này trên LB.
4. **Đo lường.** LB nhiễu ±1.4. Tập 187 sample chỉ phát hiện được chênh lệch ≥0.05–0.06. Pipeline Kiệt train trên toàn bộ train nên không còn tập giữ lại để đo, mà train thêm một model trên tập giữ lại thì tốn quota.
5. **Lợi còn lại nhỏ.** Các cải thiện đo được gần đây chỉ cỡ +0.5 đến +1.0, ngang mức nhiễu.

## 8. Hướng đã loại bỏ (kèm bằng chứng)

| Hướng | Bằng chứng loại bỏ |
|---|---|
| Masking / đổi tên tool | M1 −3.0; r019 +0.007 trên app lạ |
| Prompt tên app cho ASR | X2 −0.3, hybrid app lạ −0.3 |
| Synth thêm app mới hoặc có mục tiêu | r026 +0.001; r027 −0.057 |
| Dòng suy luận tính toán | r031 −0.061; E13 cũng giảm |
| Self-consistency / vote từ lấy mẫu | −0.018 (từng bước), −0.005 (cả episode); trần oracle +5.2 |
| Constrained decoding | 0 call sai schema trong các bài nộp; tài liệu cho thấy nó chỉ sửa cú pháp |
| Sửa thực thể ASR theo kết quả tool | Trần ~2 điểm |
| Shallow fusion LM vào Whisper | WER −2% tương đối |
| GRPO / RL | Cần rollout, không khả thi trên quota T4 |
| Logit KD | Không có bằng chứng cho bài toán gọi tool |
| Ensemble Qwen3-4B cũ / soup model yếu | Soup 4 model −0.037 |

## 9. Đang chạy và còn lại

**Đang chạy:**
- k026 (N1 seed 3) và k029 (N1 seed 4) đã train xong. Bước public k027 và k030 đang `QUEUED` vì Kaggle đang sự cố (notebook không khởi động được). Script tự chờ đến khoảng 10:00 ngày 11-10.

**Chờ nộp LB:**
- k025: vote giữa X1, N1, C1. Ở 300 sample cả 3 model trùng nhau.
- k024: vote 5 model. Chỉ nộp nếu k025 > 62.51.

**Quyết định sau khi có kết quả:**
- Nếu cả 3 seed noisy (N1, k027, k030) đều hơn C1 → công thức noisy là thật. Bước tiếp theo có cơ sở là tăng liều nhiễu: mỗi sample có nhiều bản transcript lỗi khác nhau, từ cả Gipformer lẫn Whisper.
- Nếu k025 hơn X1 → model cuối là vote giữa nhiều seed của công thức tốt nhất. Cần kiểm tra thời gian chạy trên A30 (30 s/sample).
- Soft self-consistency (chọn theo logprob trung bình) đã code xong và test trên CPU, nhưng chưa chạy. Kỳ vọng chỉ 0 đến +1.
- DPO trên lỗi của chính model, với noisy transcript: ứng viên cho bước train, bằng chứng ở mức trung bình (b001 +0.013, không có ý nghĩa thống kê).

**Đóng gói:** Docker cho bài nộp cuối, trong đó `make_fuse_cache` phải đọc catalog của split đang chấm.

## 10. Bài học về phương pháp

1. **Bắt đầu từ công thức mạnh nhất đã biết trong đội, rồi đổi từng thứ một.** Khoảng 30 run tối ưu bậc hai trên base Qwen3-4B yếu đều nằm trong nhiễu. Trong khi đó đổi base sang Qwen3.5 cho +5.8 và fusion ASR cho +2.6.
2. **Ước lượng trần (oracle) và chênh lệch nhỏ nhất phát hiện được (MDE) trước khi chạy.** Bỏ những gì có trần dưới ~5 điểm trên 187 sample.
3. **Phân tích lỗi phải làm trên transcript ASR thật, không chỉ gold text.** Phân tích trên gold từng khiến ASR trông như không đáng kể.
4. **Kiểm tra giả thuyết bằng dữ liệu nội bộ trước khi đề xuất.** Ví dụ, giả thuyết "app lạ khó vì tool lạ" bị chính số liệu nội bộ bác bỏ (mục 6.2).
5. **So sánh cùng trọng số mà chỉ đổi cách suy luận thì gần như không nhiễu.** Ưu tiên kiểu thử nghiệm này khi quota LB hạn chế.

---

## 11. Cập nhật 10–11/11

### 11.1 Kết quả LB mới (đối chứng C1 = 61.52)
| Run | Nội dung | LB |
|---|---|---|
| k025 | Vote 3 model (X1, N1, C1) | 62.35 (kém X1 0.16: vote không giúp, lại có rủi ro vượt giới hạn 5B/6B) |
| k027 | N1 seed 3 | 61.86 |
| k030 | N1 seed 4 | 62.42 |

**Công thức transcript noisy là thật:** nhóm noisy (N1, k027, k030, X1) = 62.05 / 61.86 / 62.42 / 62.51, trung bình 62.21;
nhóm không noisy (L1, C1, soup) = 61.26 / 61.52 / 61.50, trung bình 61.43. Cả 4 lần đo của nhóm noisy cao hơn cả 3 lần của nhóm kia
(xác suất ngẫu nhiên 1/35). Lợi ~+0.8 đến từ việc khớp dạng đầu vào: L1 học trên 50% câu chuẩn + 50% Gipformer gốc viết hoa, WER 17–18%;
noisy cache có cùng dạng chữ với transcript fusion lúc chạy (WER 7.3%).

### 11.2 Tìm kiếm trả về rỗng (phân tích trace X1 trên public, không dùng nhãn; `research/analysis/`)
- Nhãn train: lượt đọc trả về danh sách rỗng 4/1599 (0.3%). X1 trên public: 9.1% lượt đọc ở mẫu app đã thấy, 18.6% ở mẫu gọi app mới.
  55 mẫu có lượt rỗng, 31 mẫu kết thúc không ghi gì và không hỏi lại.
- **Ngày khi tìm vé** (`flights.search`, `train_bus_tickets.search`): ở câu có đúng một cụm ngày, ngày model điền lệch ngày do bộ phân tích
  của luật 035 tính ra ở 22/31 lượt; cả 23/23 lượt lệch đều trả về rỗng, lượt trùng thì 13/17 tìm thấy chuyến.
- **Tìm theo tên bị nghe sai** (`event_tickets.search`, `contacts.search`…): model "sửa" tên nghe sai ("đen quỹ" → "Đen Vâu") rồi bỏ cuộc.
- Luật `searchfix.py` (sửa ngày trước khi gọi + liệt kê lại khi tìm theo tên rỗng): trên chuỗi gọi đúng của 1545 mẫu train không kích hoạt
  lần nào; trên các lượt gọi của X1 ở public tác động 23 mẫu (8 mẫu tìm ra chuyến, 14 mẫu tìm ra kết quả). **Chưa chạy trên LB.**

### 11.3 Docker (`docker/`)
- Bản X1: Qwen3.5-4B + LoRA X1 merge sẵn, PhoWhisper-large FT (beam 5 + prompt), Gipformer FT qua sherpa-onnx (198/200 transcript giống cache
  icefall), fusion theo từng mẫu (1933/1933 transcript giống cache của k015), luật 035 áp dụng ngay trước mỗi call (một ToolEnv mỗi mẫu).
- Kiểm tra trong container trên CPU: Whisper, Gipformer, fusion ra đúng từng chữ như cache của LB 62.51.
- Image 18.07 GB (nén), đã nộp Test Solution 11/11. Việc còn lại cho bản cuối: `docker/NEXT_PACKAGING.md`.
