---
name: codex-orchestrator
description: Claude (Opus) điều phối N worker Codex Luna (`gpt-6-luna`, high) hoặc Terra 6.1 (`gpt-6.1-terra`, medium) chạy song song qua `codex exec`. Dùng khi user yêu cầu dùng / chia việc cho "codex", "luna", "terra", "subagent codex", "N worker codex", hoặc gõ /codex-orchestrator. Số worker do user chọn.
argument-hint: "[số worker] [luna|terra] <mô tả task>"
model: opus
allowed-tools: Bash(codex exec:*)
---

# Codex Orchestrator — Opus điều phối worker Codex Luna / Terra 6.1

Claude (Opus) là **điều phối viên**: chia việc, viết prompt, chạy worker, review, tích hợp, báo user.
Worker là **Codex CLI**, chạy bằng `codex exec` (tiến trình riêng, không phải subagent native). Chọn model / effort theo bảng dưới; dùng đúng cặp đã chọn cho cả chạy mới và resume.

| Lựa chọn | Model CLI | Reasoning effort |
| --- | --- | --- |
| `luna` (mặc định khi không nêu model) | `gpt-6-luna` | `high` |
| `terra`, `terra 6.1`, `gpt-6.1-terra` | `gpt-6.1-terra` | `medium` |

Đầu vào: `$ARGUMENTS` (ví dụ `3 viết test cho các notebook lifemate` hoặc `2 terra review code lifemate`).

## 1. Số worker

- User nêu số (`3`, "3 worker", "dùng 4 codex") → dùng đúng số đó, kể cả khi ít/nhiều hơn số phần việc (gộp hoặc tách nhỏ task cho khớp).
- Không nêu → tự chọn theo số phần việc độc lập (tối đa 4), nói 1 dòng "dùng N worker vì ..." rồi chạy luôn.
- Một phần việc không chia được thì chỉ dùng 1 worker và nói lý do.
- User chọn `terra` mà không nêu effort → dùng `gpt-6.1-terra` với `medium`; chọn `luna` → dùng `gpt-6-luna` với `high`.
- User nói model / effort khác (vd `terra high`, `xhigh`, `gpt-6.1-sol`) → lựa chọn tường minh của user ghi đè giá trị mặc định cho task này.

## 2. Chia việc

- Mỗi worker một mục tiêu rõ, **file sở hữu riêng** (không 2 worker sửa cùng file). Việc phụ thuộc nhau thì chạy tuần tự hoặc để Opus làm phần ghép.
- Nghiên cứu / review / phân tích → sandbox `read-only`. Có sửa file → `workspace-write`.
- Sửa chồng chéo khó tách → thêm `--worktree` cho worker đó, sau đó review diff trong worktree rồi Opus tự áp vào repo.
- Việc nhỏ, nhanh hơn tự làm → Opus tự làm, không spawn worker.

## 3. Prompt mỗi worker

Viết bằng Write vào `<JOB>/w<i>/prompt.md`, `<JOB>` = `<scratchpad>/codex-jobs/<yyyymmdd-HHMM>-<slug>` (không có scratchpad thì `/tmp/codex-jobs/...`). Prompt phải tự đủ (worker không thấy hội thoại):

```markdown
# Vai trò
Bạn là worker <i>/<N> do Claude điều phối, làm việc trong repo <đường dẫn tuyệt đối>. Không spawn agent khác.

# Mục tiêu
<1-3 câu, kết quả cụ thể cần có>

# Bối cảnh
<file liên quan, kết luận đã biết, run_id, ràng buộc kỹ thuật>

# Phạm vi
- Được sửa: <danh sách file/thư mục>   (read-only: "không sửa file nào")
- Không đụng: mọi file khác, `dataset/`, `.vscode/docs/`, `question-zaic-2026/`.

# Quy tắc repo (bắt buộc)
- Đọc và tuân thủ AGENTS.md. Không commit, không push git.
- Không chạy `kaggle kernels push`, `kaggle datasets create/version`, không nộp bài, không thuê/huỷ máy Vast.
- Không dùng public test (câu hỏi, audio, state, catalog, zaic_tools public) để sinh dữ liệu, viết rule hay chẩn đoán.
- Không ghi username / email Kaggle vào file. File tạm để ngoài repo.

# Kết quả trả về (tin nhắn cuối)
- Đã làm gì; file đã sửa (đường dẫn).
- Lệnh kiểm tra đã chạy + kết quả thật (pass/fail, số liệu).
- Việc chưa xong / rủi ro / chỗ không chắc.
```

## 4. Chạy

Mỗi worker một lệnh Bash **`run_in_background: true`**, gửi tất cả trong cùng một lượt để chạy song song. Lệnh phải bắt đầu bằng `codex exec` (đúng rule allow), đường dẫn literal tuyệt đối:

```bash
codex exec -m gpt-6-luna -c 'model_reasoning_effort="high"' -s workspace-write -C /abs/repo -o /abs/JOB/w1/result.md - < /abs/JOB/w1/prompt.md > /abs/JOB/w1/log.txt 2>&1
```

Ví dụ chọn Terra 6.1 medium:

```bash
codex exec -m gpt-6.1-terra -c 'model_reasoning_effort="medium"' -s workspace-write -C /abs/repo -o /abs/JOB/w1/result.md - < /abs/JOB/w1/prompt.md > /abs/JOB/w1/log.txt 2>&1
```

- Read-only: `-s read-only`. Cần mạng (pip, HF, kaggle đọc): thêm `-c 'sandbox_workspace_write.network_access=true'`.
- Cần ghi ngoài repo: `--add-dir /abs/dir`.
- Không dùng `--dangerously-bypass-approvals-and-sandbox`.
- Báo user 1 dòng: N worker đã chạy, mỗi worker làm gì.
- Chờ thông báo kết thúc (không poll, không sleep). Trong lúc chờ có thể làm phần việc của Opus không đụng file của worker.

## 5. Review và tích hợp

Khi một worker xong:
1. Exit code ≠ 0 hoặc `result.md` rỗng → đọc `tail -50 log.txt`, sửa prompt và chạy lại tối đa 1 lần; vẫn lỗi thì báo user, làm tiếp phần khác.
2. Đọc `result.md`. Không tin lời worker: `git diff` / `git status --short -uall` để kiểm file đã sửa nằm đúng phạm vi; worker sửa ngoài phạm vi → hoàn tác phần đó (xem trước khi xoá).
3. Tự chạy lại verification (test, script, check) — với notebook: `python3 notebook-kaggle/check_internet.py` phải `OK`.
4. Cần làm thêm cùng ngữ cảnh → `codex exec resume <session_id> -m gpt-6-luna -c 'model_reasoning_effort="high"' - < /abs/JOB/w<i>/followup.md > ... 2>&1` (ví dụ Luna; nếu worker dùng Terra thì thay bằng `-m gpt-6.1-terra -c 'model_reasoning_effort="medium"'`; luôn giữ model / effort thực tế của worker, dòng `session id:` ở đầu `log.txt`); task mới → worker mới.
5. Dữ liệu synthetic do worker sinh → ghi dòng "Dữ liệu synthetic" trong `.vscode/history_plan/<track>.md` (Opus ghi model / effort thực tế, ví dụ "Codex gpt-6-luna high" hoặc "Codex gpt-6.1-terra medium").

## 6. Báo user (ngắn)

- Mỗi worker: kết quả 1 dòng (OK / lỗi / phải làm lại), file đã đổi.
- Verification Opus tự chạy + kết quả thật.
- Việc còn lại / cần user quyết.
- Dọn `<JOB>` khi xong (giữ lại nếu user cần xem log).
