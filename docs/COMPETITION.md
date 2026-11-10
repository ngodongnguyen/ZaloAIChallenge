# Zalo AI Challenge 2026 - LifeMate (đề bài đầy đủ)

Nguồn: trang cuộc thi (Overview / Evaluation / Data / Rule / Submission Guidance). Dùng file này để đối chiếu khi implement.

## 1. Tổng quan
Agent biến yêu cầu bằng giọng nói tiếng Việt (có thể lẫn tiếng Anh thông dụng) thành hành động qua các app đã cài (smart home, banking, ride, food delivery, email, ...). Chấm theo **hành động và trạng thái cuối**, không chấm lời nói.

### Input
- Audio: yêu cầu mới nhất của người dùng (tiếng Việt, có thể lẫn từ tiếng Anh).
- User context: current_time, timezone, location, user_profile (vd. home, work).
- Available apps: các app kết nối với thiết bị, mỗi app có tool mô tả bằng JSON schema.
- Conversation history: các lượt trước (nếu có).
- Môi trường giả lập chứa dữ liệu app (thiết bị, tài khoản, nhắc nhở, danh bạ, ...), chỉ đọc/ghi qua tool call.

### Output: danh sách tool call có thứ tự (tên + arguments). Agent có thể:
- **Thực thi**: gọi các tool theo trình tự để đạt trạng thái cuối mong muốn.
- **Hỏi thông tin thiếu**: gọi `sys.ask_missing_info` (chỉ rõ tool định gọi và các tham số thiếu). Có thể xảy ra sau khi đã gọi các tool khác.
- **Ngoài phạm vi**: trả `[]` nếu không app nào xử lý được.
- **state_hash**: nộp kèm `env.get_state_hash()` do môi trường sinh ra.

### Ví dụ
Audio: "Tôi sắp về nhà, bật điều hòa phòng khách 26 độ và đặt xe đón tôi." Ngữ cảnh: đang ở cơ quan (227 Nguyễn Văn Cừ, Quận 5, TP.HCM), `user_profile.home` = 123 Trần Hưng Đạo, Quận 5, TP.HCM; app: smart_home, ride, banking, email.
```json
{"id": "s_000123", "tool_calls": [{"name": "smart_home.get_status", "arguments": {}},
  {"name": "smart_home.climate_set", "arguments": {"device_id": "ac_living_room", "mode": "cool", "temperature": 26}},
  {"name": "ride.book", "arguments": {"from": "227 Nguyễn Văn Cừ, Quận 5, TP.HCM", "to": "123 Trần Hưng Đạo, Quận 5, TP.HCM"}}],
 "state_hash": "9f2c4e7a1b8d3f60"}
```

## 2. Đánh giá (Evaluation)
Mỗi mẫu được chấm theo 2 tiêu chí: trạng thái cuối của dữ liệu app và mức khớp của tool call với gold.

- **State match**: `state_hash` nộp phải bằng `state_hash` gold, nếu không mẫu được **0 điểm**. Trường free-text (fuzzy) không ảnh hưởng hash. Hash phải do `zaic_tools` (`env.get_state_hash()`) sinh; BTC replay các `tool_calls` theo thứ tự bằng đúng phiên bản `zaic_tools`; nếu khác kết quả thì kết quả của BTC là cuối cùng.
- **Tool-call match**: call nộp khớp call gold khi cùng tên tool, mọi tham số non-fuzzy giống hệt, mọi tham số fuzzy có token-F1 > 0.6 (sau lowercase + Unicode NFC). Mỗi call khớp tối đa một call; không xét thứ tự.
- **Out-of-scope**: gold rỗng thì được 1 điểm chỉ khi list nộp cũng rỗng.
- **Missing information**: `sys.ask_missing_info` được chấm như mọi tool khác.
- **Công thức** (đã đối chiếu với ảnh công thức gốc):
  - Gold rỗng: điểm 1 nếu list nộp cũng rỗng, ngược lại 0.
  - Gold không rỗng: `Score = 0` nếu `hash_sys ≠ hash_gold` **hoặc M = 0**; ngược lại `Score = 2·P·R / (P+R)`.
  - `P = M/(M+U)`, `R = M/|G|`.
  - `Final score = (100/N) · Σ Score_i`.
  - M = số call khớp, |G| = số call gold, U = số call nộp không khớp (kể cả call bị từ chối do lỗi schema), N = số mẫu test.
  - Cài đặt trong `src/eval.py`.

## 3. Dữ liệu (Data)
3 split cùng cấu trúc: `train` (~1.600 mẫu có nhãn), `public_test` (~600 mẫu, cho public leaderboard), `private_test` (~600 mẫu, phát hành sau khi đóng băng Docker).

```
<split>/                                  # train | public_test | private_test
├── audio/<id>/<id>.wav                   # audio yêu cầu của từng mẫu
├── <split>.jsonl                         # mỗi dòng một mẫu
├── <split>_tools_catalog.json            # schema mọi tool của các app
├── <split>_environment/<id>/state.json   # dữ liệu app ban đầu của từng mẫu
├── sample_submission.jsonl               # chỉ public_test
└── zaic_tools/                           # thư viện môi trường thực thi của split
```

- **Audio**: yêu cầu mới nhất và mọi lượt user trước trong history; tiếng Việt xen vài từ tiếng Anh ("book", "AC"). WAV 16 kHz mono 16-bit; ~100% do người thật thu (nhiều tuổi, giới, vùng Bắc/Trung/Nam).
- **`<split>.jsonl`**: `id`, `audio`, `context` (current_time, timezone, current location, user_profile, installed_apps), `history`. Train có thêm `audio_text` (transcript mọi lượt user) và `label`: `tool_calls` gold, `tool_results`, `final_state` (toàn bộ dữ liệu app mà gold call đã đổi).
- **`<split>_tools_catalog.json`**: các app của split + schema từng tool: `name` (app.tool), `description`, `kind` (read | write | meta cho `sys.ask_missing_info`), `parameters` (JSON Schema), `returns` (tóm tắt trường trả về).
  - Tham số có thể có `x-ref` (phải là ID hợp lệ trong dữ liệu app), `x-match: "fuzzy"` (free text, chấm token-F1), `x-one-of` (cần ít nhất một nhóm, vd. contact_id hoặc phone_number).
  - Catalog bao phủ cả split; tool một mẫu được gọi là tool thuộc `context.installed_apps`.
- **`state.json`**: dữ liệu app ban đầu (đã áp dụng các action trong history) + khối `_meta` (question_id, current_time, tools). Do môi trường nạp; **agent không được đọc trực tiếp**.

Ví dụ record, tool trong catalog và state.json:
```json
{"id": "train_xxxx", "audio": "audio/train_xxxx/train_xxxx.wav",
 "context": {"current_time": "2026-11-16T17:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh",
  "user_profile": {"home_address": "123 Trần Hưng Đạo, Quận 5, TP.HCM"},
  "installed_apps": {"smart_home": {"tools": [...]}, "ride": {"tools": [...]}}},
 "history": [],
 "label": {"tool_calls": [...], "tool_results": [...], "final_state": {...}}}
```
```json
{"name": "smart_home.light_set", "kind": "write", "description": "Bật/tắt/chỉnh sáng đèn",
 "parameters": {"type": "object", "properties": {
   "device_id": {"type": "string", "description": "ID thiết bị, lấy từ smart_home.get_status", "x-ref": "smart_home.devices"},
   "power": {"type": "string", "enum": ["on", "off"]},
   "brightness": {"type": "integer"}, "color": {"type": "string"}},
  "required": ["device_id"]}, "returns": "", "app": "smart_home"}
```

### Môi trường thực thi (zaic_tools)
BTC cung cấp thư viện `zaic_tools` mô phỏng app cục bộ. Mỗi mẫu chạy trong một `ToolEnv` riêng, **chỉ được tạo một lần**. Môi trường kiểm tra call theo schema, thực thi, cập nhật dữ liệu và trả kết quả. Call lỗi trả `"ok": false` + thông báo (tool không tồn tại, sai kiểu dữ liệu). Chỉ được gọi tool của app trong `context.installed_apps` (cộng `sys.ask_missing_info`). Mọi call (thành công hay lỗi) đều được log; call log + state hash cuối là bài nộp. Mỗi split có phiên bản `zaic_tools` riêng.

```python
import sys
sys.path.insert(0, "public_test")              # zaic_tools của split
from zaic_tools import ToolEnv

env = ToolEnv("public_test", "public_0001", root=".")   # root = thư mục chứa các split
env.validate("smart_home.light_set", {"power": "off"})  # kiểm tra schema, không thực thi
# -> {"ok": false, "error": "thiếu tham số bắt buộc: device_id"}
env.call("smart_home.get_status", {})                   # thực thi
env.get_tool_calls(), env.get_state_hash()              # call log + hash để nộp
```

**Rule**: agent/giải pháp không được đọc, copy hay parse bất kỳ file nào trong `<split>_environment/` (kể cả `state.json`); mọi dữ liệu app chỉ truy cập qua `zaic_tools`, đúng một `ToolEnv` mỗi mẫu, và mọi call trên đó phải xuất hiện trong bài nộp.

### Template inference và nộp bài
Chạy từ thư mục chứa `public_test/`. Tạo đúng một `ToolEnv` mỗi mẫu trong `infer()`.
```python
import json, sys
from pathlib import Path

ROOT = Path(".")
SPLIT = "public_test"
sys.path.insert(0, str(ROOT / SPLIT))
from zaic_tools import ToolEnv

def infer(item):
    env = ToolEnv(SPLIT, item["id"], root=ROOT)   # một environment mỗi mẫu
    # Pipeline: ASR (ROOT / SPLIT / item["audio"]) -> LLM -> env.call(tool, arguments) -> LLM -> ...
    return env.get_tool_calls(), env.get_state_hash()

with open(ROOT / SPLIT / f"{SPLIT}.jsonl", encoding="utf-8") as fin, \
     open("submission.jsonl", "w", encoding="utf-8") as fout:
    for line in fin:
        item = json.loads(line)
        tool_calls, state_hash = infer(item)
        fout.write(json.dumps({"id": item["id"], "tool_calls": tool_calls, "state_hash": state_hash}, ensure_ascii=False) + "\n")
```

### Định dạng file nộp
UTF-8 JSON Lines, đúng một dòng mỗi mẫu của split (xem `sample_submission.jsonl`):
```
{"id": "public_0039", "tool_calls": [{"name": "alarm.list", "arguments": {}}, {"name": "alarm.create", "arguments": {"time": "2026-11-11T05:30:00+07:00"}}], "state_hash": "461fcd40…"}
{"id": "public_0001", "tool_calls": [{"name": "sys.ask_missing_info", "arguments": {"tool_name": "music.add_to_playlist", "params": ["playlist_id", "track_id"]}}], "state_hash": "c83200c2…"}
{"id": "public_0002", "tool_calls": [], "state_hash": "0c9a2ec0…"}
```
Các ghi chú khác nằm trong `README.md` của gói dữ liệu.

## 4. Luật (Rule)
### Các vòng thi
- **Vòng 1 - Public Test**: phát triển, chạy trên public_test và nộp kết quả. Điểm hiện trên public leaderboard, chỉ để tham khảo.
- **Nộp giải pháp cuối**: Docker image theo hướng dẫn riêng của BTC. BTC mount thư mục private test (cùng cấu trúc public_test) vào container ở `/data`, chạy inference script, lấy kết quả ở `result/submission.jsonl`. Container chạy **hoàn toàn offline**.
- **Vòng 2 - Private Test**: sau khi đóng băng giải pháp, BTC phát private_test + môi trường. Đội chạy giải pháp đã đóng băng với `zaic_tools` được cấp rồi nộp kết quả. BTC chạy lại Docker image để xác minh; xếp hạng cuối theo điểm private_test.

### Yêu cầu kỹ thuật (phải thỏa tất cả)
- **Kích thước model**: toàn hệ thống (ASR, LLM, thành phần khác) **< 6B tham số tổng**. LLM **< 5B** tham số và context **≤ 16K (16.384) token**.
- **Truy cập dữ liệu**: không đọc `state.json` trực tiếp; mọi đọc/ghi qua môi trường thực thi.
- **Dữ liệu/tài nguyên được phép**: dữ liệu công khai và model open-source phát hành **trước 26/10/2026**, nếu license cho phép. Dữ liệu synthetic có thể tạo bằng dịch vụ/model khác (LLM, TTS, ...) trong lúc phát triển, nhưng **không dùng lúc inference**. **Cấm** gán nhãn public_test hoặc private_test (thủ công hoặc bằng dịch vụ/model ngoài) để train hay tune.
- **Thời gian và phần cứng**: mỗi mẫu xử lý trong **30 giây**; quá giờ hoặc lỗi thực thi = 0 điểm. Phần cứng chấm: **1× NVIDIA A30**, CPU Intel Xeon Gold 6442Y 16 nhân, RAM 64 GB. Chạy offline, không API/dịch vụ ngoài lúc inference.
- **Tái lập**: cố định mọi seed (Python, NumPy, PyTorch, ...) và decode xác định cho ASR và LLM (greedy hoặc temperature = 0). Nếu chạy lại khác kết quả đã nộp, BTC chạy Docker 5 lần và lấy điểm trung bình làm điểm chính thức.
- **Không** đọc/copy/parse file trong `<split>_environment/`; đúng một `ToolEnv` mỗi mẫu; mọi call phải có trong bài nộp.
- **Phân định thứ hạng**: nếu bằng điểm, BTC chấm lại `tool_calls` bằng công thức F1 bỏ qua kiểm tra state_hash. Vẫn hòa thì đội có thời gian xử lý trung bình mỗi mẫu thấp hơn xếp trên.

## 5. Mốc thời gian và nộp bài
### Vòng Public Test (26/10 - 16/11)
- Đội tự xây giải pháp, chạy trên public test và nộp file JSONL ở mục Submission trên portal Zalo AI Challenge. **Tối đa 5 lượt nộp mỗi ngày**, hạn mức reset cuối ngày.
- **16/11**: nộp giải pháp hoàn chỉnh (code training, code inference, dữ liệu) dưới dạng **Docker package** qua form "Solution Submission". Vì Docker thường lớn, cần cung cấp **checksum** và link Google Drive công khai. Mỗi đội tối đa **2 lượt nộp**; BTC chỉ chấm lượt cuối. Hạn: **23:59 (GMT+7)**.

### Vòng Private Test (20/11 - 23/11)
- **9:00 sáng 20/11**: BTC phát private test. Đội chạy giải pháp đã nộp trên tập này và nộp file JSONL ở mục Submission, hạn **23:59 (GMT+7) 23/11**. Private leaderboard hiển thị theo thứ tự thời gian (theo giờ nộp).
- BTC kiểm tra giải pháp, rà soát source code, phát hiện gian lận. **Top 2 đội được công bố ngày 2/12.**

## 6. Checklist nhanh khi implement
- [ ] Tổng tham số < 6B (PhoWhisper ~1.55B + Qwen3-4B ~4.0B ≈ 5.6B); LLM < 5B, context ≤ 16K.
- [ ] ≤ 30 s mỗi mẫu trên A30 (gồm ASR + mọi vòng LLM + tool call).
- [ ] Offline hoàn toàn; không tải model lúc chạy (đặt `ASR_MODEL`, `LLM_MODEL` vào đường dẫn local trong image).
- [ ] Greedy decode; cố định seed.
- [ ] Không đọc `*_environment/`; đúng một `ToolEnv` mỗi mẫu; mọi call đều có trong `tool_calls`.
- [ ] Chỉ gọi tool thuộc `installed_apps` (+ `sys.ask_missing_info`); call lỗi schema vẫn tính vào U.
- [ ] Không train/tune bằng nhãn của public_test hay private_test.
- [ ] Docker: mount dữ liệu ở `/data`, ghi kết quả ở `result/submission.jsonl`; nộp trước 23:59 16/11 kèm checksum + link Drive.
- [ ] Model dùng phải phát hành trước 26/10/2026 và license cho phép.

## 7. Điều khoản trong Regulations (PDF `zalo-ai-challenge-regulations-en.pdf`) ảnh hưởng tới cách làm
- **4.3 Data Security (quan trọng):** *"you may not transmit, copy for provision, publish, redistribute, or provide the Competition Data ... to any third party."* Competition Data = train, public test, private test. => **Không gửi dữ liệu cuộc thi (transcript, schema, tool result, audio) cho API LLM ngoài** để sinh thêm dữ liệu. Điều khoản Rule "synthetic data may be generated with other services" xung đột với 4.3 nếu đầu vào là dữ liệu cuộc thi; chưa xin BTC xác nhận thì không làm. Model chạy local trên máy mình (Qwen, PhoWhisper) thì không vi phạm.
- **4.1:** dữ liệu chỉ dùng cho mục đích phi thương mại và học thuật (tham gia cuộc thi, diễn đàn, nghiên cứu học thuật/giáo dục); khi dùng phải trích dẫn "challenge.zalo.ai"; hết cuộc thi phải xoá Personal Data. => viết bài báo học thuật được, nhưng không đưa dữ liệu thô vào bài/kho công khai.
- **4.2:** được thêm sub-label/annotation vào **train**; không dùng nhãn thủ công hay dự đoán của người trên validation/test để tạo Submission.
- **4.4 External Data:** dữ liệu ngoài phải hợp pháp và được khai báo (declare); có thể bị yêu cầu cung cấp tài liệu chứng minh.
- **4.5:** thư viện/mã nguồn mở phải dùng license OSI cho phép thương mại; cần kiểm tra license model (Qwen3 Apache-2.0, PhoWhisper) trước khi nộp.
- **5.1:** tối đa 5 submission mỗi ngày; chỉ chọn **1** submission cuối để chấm. Nộp muộn không tính.
- **5.2:** trước khi phát private test phải đóng băng model và nộp giải pháp (training code, testing code, model, mô tả phương pháp, hướng dẫn chạy).
- **6.2:** BTC đối chiếu kết quả private test với kết quả sinh từ model đã đóng băng; có thể yêu cầu source code và tài liệu.
- **9:** gian lận hoặc vi phạm có thể bị loại ngay, kể cả sau khi trao giải.
- **FAQ:** nhóm tối đa 5 người, mỗi người một nhóm; khoá thêm/bớt thành viên từ 17/11; hỗ trợ kỹ thuật qua aichallenge@zalo.me; bảng xếp hạng chung cuộc công bố 12/12 (dựa trên private test).
