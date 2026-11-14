"""LifeMate agent loop: transcript + context + history (with tool_results) + installed-app schemas -> the LLM emits
one JSON action per step -> schema check (env.validate) -> env.call -> result goes into the next step.

Stops on {"done": true}, after sys.ask_missing_info, on a repeated identical call, after `max_invalid` rejected
proposals, at `max_steps`, or when the per-sample time budget runs out. The budget counts the sample's own share of
generation time (llm_s) + ASR, not wall-clock: samples are stepped together, so one batched step takes minutes on a
T4 and a wall-clock budget cut every sample after its first call (lm-B-004). The A30 SLA is measured separately. Every env.call is final (one ToolEnv per
sample); invalid proposals are never sent to env.call. Samples are stepped in batches so vLLM can batch them.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .llm import GenOut

SYSTEM = """Bạn là trợ lý ảo điều khiển các ứng dụng trên điện thoại của người dùng Việt Nam bằng cách gọi tool.
Mỗi lượt bạn chỉ trả về ĐÚNG MỘT đối tượng JSON, không giải thích:
- gọi tool:   {"name": "<app>.<tool>", "arguments": {...}}
- kết thúc:   {"done": true}

Quy tắc:
1. Chỉ gọi tool có trong DANH SÁCH TOOL bên dưới (thuộc app đã cài) hoặc sys.ask_missing_info. Đúng tên tham số, kiểu, enum.
2. Không bao giờ bịa ID (contact_id, device_id, event_id...). Muốn có ID thì gọi tool đọc (read) trước rồi lấy ID từ kết quả.
3. Chỉ gọi tool đọc khi thật sự cần cho yêu cầu cuối. Nếu lịch sử (tool_results) đã có thông tin trả lời được thì dùng lại, không gọi lại.
4. Thiếu thông tin bắt buộc mà người dùng phải tự nói (giờ, số tiền, người nhận...) và không suy ra được, hoặc kết quả
   tìm kiếm mơ hồ (nhiều người/đồ vật khớp): gọi
   {"name": "sys.ask_missing_info", "arguments": {"tool_name": "<tool ghi cần gọi>", "params": ["<tham số thiếu>"]}} rồi dừng.
   Không hỏi tham số của tool đọc (search/list/get): cứ gọi tool đọc với thông tin đã có, bỏ tham số tuỳ chọn.
   Không hỏi ID: ID lấy từ kết quả tool đọc.
5. Yêu cầu ngoài khả năng của các app đã cài, tán gẫu, người dùng tự huỷ ("thôi khỏi"), hoặc yêu cầu xấu: trả về {"done": true} ngay, không gọi tool nào.
6. Thời gian dạng ISO 8601 có múi giờ +07:00 (vd 2026-11-28T07:30:00+07:00), ngày dạng YYYY-MM-DD; tính "mai", "tối nay", "thứ sáu tuần sau"... theo current_time.
7. Tham số tìm kiếm (query, tên người...) dùng đúng cụm từ người dùng nói. Văn bản tự do (nội dung tin nhắn, tiêu đề, ghi chú) viết ngắn gọn đúng ý người dùng.
8. Làm đủ mọi việc người dùng yêu cầu ở lượt cuối (có thể nhiều tool liên tiếp), xong thì {"done": true}.
9. Phần VÍ DỤ TƯƠNG TỰ (nếu có) là các yêu cầu khác đã làm đúng: học cách chọn tool, thứ tự bước, cách ghi tham số.
   ID và dữ liệu trong ví dụ thuộc người dùng khác, không dùng cho yêu cầu này.
"""


def _short(v, n: int) -> str:
    s = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return s if len(s) <= n else s[: n - 1] + "…"


def _param_spec(name: str, p: dict, required: set) -> str:
    t = p.get("type", "")
    if t == "array":
        t = f"array<{(p.get('items') or {}).get('type', '')}>"
    bits = [f"{name}{'*' if name in required else ''}:{t}"]
    if p.get("enum"):
        bits.append("enum=" + "|".join(map(str, p["enum"])))
    if p.get("format"):
        bits.append(f"format={p['format']}")
    if "minimum" in p or "maximum" in p:
        bits.append(f"range=[{p.get('minimum', '')},{p.get('maximum', '')}]")
    if p.get("x-ref"):
        bits.append(f"id từ {p['x-ref']}")
    if p.get("x-match") == "fuzzy":
        bits.append("văn bản tự do")
    if p.get("description"):
        bits.append(p["description"])
    return " ".join(bits)


class Catalog:
    def __init__(self, catalog: dict):
        self.tools = {}
        self.app_desc = {}
        for app in catalog["apps"]:
            self.app_desc[app["id"]] = f"{app.get('name_vi', '')}: {app.get('description', '')}"
            for t in app["tools"]:
                self.tools[t["name"]] = t
        self._render: dict[str, str] = {}

    def fuzzy_params(self, name: str) -> set[str]:
        props = ((self.tools.get(name) or {}).get("parameters") or {}).get("properties", {})
        return {k for k, v in props.items() if v.get("x-match") == "fuzzy"}

    def render_tool(self, name: str) -> str:
        if name not in self._render:
            t = self.tools[name]
            ps = t.get("parameters") or {}
            req = set(ps.get("required", []))
            params = "; ".join(_param_spec(k, v, req) for k, v in (ps.get("properties") or {}).items()) or "không tham số"
            one = ps.get("x-one-of")
            extra = f" | bắt buộc một trong: {one}" if one else ""
            self._render[name] = f"- {name} [{t.get('kind')}] {t.get('description', '')} | {params}{extra}"
        return self._render[name]

    def render_apps(self, installed: dict) -> str:
        lines = []
        for app, a in installed.items():
            lines.append(f"## {app} — {self.app_desc.get(app, '')}")
            lines += [self.render_tool(n) for n in a.get("tools", []) if n in self.tools]
        lines.append("## sys")
        if "sys.ask_missing_info" in self.tools:
            lines.append(self.render_tool("sys.ask_missing_info"))
        return "\n".join(lines)


def render_history(row: dict, transcripts: dict[str, str], result_chars: int) -> str:
    out = []
    for t in row.get("history", []):
        if t.get("role") == "user":
            out.append(f"Người dùng: {transcripts.get(t.get('audio'), t.get('audio_text') or '(không nghe rõ)')}")
        else:
            out.append(f"Trợ lý: {t.get('text', '')}")
            for c, r in zip(t.get("tool_calls") or [], (t.get("tool_results") or []) + [None] * 10):
                out.append(f"  đã gọi {_short(c, 400)}")
                if r is not None:
                    out.append(f"  kết quả {_short(r, result_chars)}")
    return "\n".join(out) or "(không có)"


def build_messages(row: dict, request_text: str, catalog: Catalog, transcripts: dict, steps: list[dict], result_chars: int = 1500,
                   examples: str = "") -> list[dict]:
    ctx = row["context"]
    head = {k: ctx.get(k) for k in ("current_time", "timezone", "location", "user_profile")}
    parts = [
        "# NGỮ CẢNH\n" + json.dumps(head, ensure_ascii=False),
        "# DANH SÁCH TOOL (app đã cài)\n" + catalog.render_apps(ctx.get("installed_apps", {})),
        *(["# VÍ DỤ TƯƠNG TỰ (người dùng khác)\n" + examples] if examples else []),
        "# LỊCH SỬ HỘI THOẠI\n" + render_history(row, transcripts, result_chars),
        f"# YÊU CẦU CUỐI CỦA NGƯỜI DÙNG\n{request_text}",
    ]
    if steps:
        lines = []
        for i, s in enumerate(steps, 1):
            if s["kind"] == "call":
                lines.append(f"{i}. đã gọi {_short({'name': s['name'], 'arguments': s['arguments']}, 600)}\n   kết quả {_short(s['result'], result_chars)}")
            else:
                label = "hệ thống nhắc" if s.get("guard") else "đề xuất bị từ chối"
                lines.append(f"{i}. {label} (không gọi): {_short(s.get('proposal'), 300)} — lỗi: {s['error']}")
        parts.append("# CÁC BƯỚC ĐÃ LÀM CHO YÊU CẦU CUỐI\n" + "\n".join(lines))
    parts.append("Trả về JSON cho bước tiếp theo:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def _first_json_object(text: str):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if m:
        text = m.group(1)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_action(text: str):
    """('call', name, args) | ('done', None, None) | ('invalid', None, reason)."""
    obj = _first_json_object(text)
    if not isinstance(obj, dict):
        return ("invalid", None, "không đọc được JSON")
    if obj.get("done") is True or obj.get("name") in ("done", "finish"):
        return ("done", None, None)
    name = obj.get("name") or obj.get("tool")
    args = obj.get("arguments", obj.get("args", obj.get("parameters", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return ("invalid", None, "arguments không phải JSON object")
    if not isinstance(name, str) or not isinstance(args, dict):
        return ("invalid", None, "thiếu name hoặc arguments")
    return ("call", name, args)


@dataclass
class AgentConfig:
    max_steps: int = 8
    max_new_tokens: int = 256
    max_invalid: int = 2
    sample_budget_s: float = 30.0
    result_chars: int = 1500
    budget_mode: str = "amortized"  # legacy public proxy; strict paired-dev uses admitted wall time
    block_read_ask: bool = True  # reject sys.ask_missing_info aimed at a read tool (gold: 210/217 asks target write tools)
    # Guards (lm-B-015). A guard refuses one proposal and feeds the reason back as a step; after `max_guard` refusals
    # the sample falls back to the plain behaviour, so a guard can delay the model's final choice but never block it.
    block_xref_ask: bool = False  # ask for an x-ref (ID) param before any read call here or in the history
    read_repeat_feedback: bool = False  # identical repeated read call -> refused, pointing at the earlier result
    nudge_done_after_read: bool = False  # first done after read calls only (no write): re-check the request once
    # call with an x-ref (ID) value that no earlier tool result (here or in the history) contains. Gold train: 1277/1278
    # x-ref args are grounded; lm-sft-016 dev: 20 samples use an unseen ID, 18 of them fail.
    ground_xref: bool = False
    max_guard: int = 3
    vote_loras: bool = False  # lm-B-116: base + every loaded LoRA answer each step, majority call wins (ties: the base)


@dataclass
class Episode:
    row: dict
    request: str
    env: object
    t0: float
    asr_s: float = 0.0
    steps: list = field(default_factory=list)
    invalid: int = 0
    finished: str | None = None  # done | ask | repeat | max_steps | invalid | budget | too_long
    gen_tokens: int = 0
    llm_s: float = 0.0
    examples: str = ""  # rendered few-shot block (lmlib.fewshot), fixed for the episode
    guard_rejects: int = 0
    guards: dict = field(default_factory=dict)  # guard name -> times it refused a proposal


NUDGE_DONE = ("bạn mới chỉ gọi tool đọc, chưa làm thao tác nào. Đọc lại YÊU CẦU CUỐI: người dùng muốn làm gì (gửi, đặt, "
              "tạo, bật/tắt, chuyển tiền, huỷ...) thì gọi tool ghi tương ứng, thiếu thông tin thì sys.ask_missing_info; "
              "chỉ hỏi thông tin hoặc không cần làm gì thêm thì trả lại {\"done\": true}")


def _kind(catalog: Catalog, name) -> str | None:
    return (catalog.tools.get(name) or {}).get("kind")


def _only_reads(e: Episode, catalog: Catalog) -> bool:
    calls = [s["name"] for s in e.steps if s["kind"] == "call"]
    return bool(calls) and all(_kind(catalog, n) == "read" for n in calls)


def _read_seen(e: Episode, catalog: Catalog) -> bool:
    """A read call in this request or in the history. Gold x-ref asks (train): 114/131 come after a read in the
    request, the other 17 after one in the history; none without any."""
    if any(s["kind"] == "call" and _kind(catalog, s["name"]) == "read" for s in e.steps):
        return True
    return any(_kind(catalog, c.get("name")) == "read" for t in e.row.get("history", []) if t.get("role") == "assistant"
               for c in t.get("tool_calls") or [] if isinstance(c, dict))


def _xref_params(catalog: Catalog, tool_name, params) -> dict:
    props = ((catalog.tools.get(tool_name) or {}).get("parameters") or {}).get("properties", {})
    return {p: props[p]["x-ref"] for p in params if isinstance(p, str) and (props.get(p) or {}).get("x-ref")}


def _scalars(x, out: set) -> set:
    if isinstance(x, dict):
        for v in x.values():
            _scalars(v, out)
    elif isinstance(x, list):
        for v in x:
            _scalars(v, out)
    elif x is not None:
        out.add(str(x))
    return out


def _seen_values(e: Episode) -> set:
    """Every scalar in the tool results of the history and of the calls made so far for this request."""
    seen = set()
    for t in e.row.get("history", []):
        if t.get("role") == "assistant":
            _scalars(t.get("tool_results") or [], seen)
    for s in e.steps:
        if s["kind"] == "call":
            _scalars(s.get("result"), seen)
    return seen


def _read_hint(e: Episode, catalog: Catalog, refs) -> str:
    installed = e.row["context"].get("installed_apps", {})
    reads = [n for a in dict.fromkeys(str(r).split(".")[0] for r in refs)
             for n in (installed.get(a) or {}).get("tools", []) if _kind(catalog, n) == "read"][:4]
    return f" (vd {', '.join(reads)})" if reads else ""


def _guard(e: Episode, key: str, proposal, msg: str) -> None:
    e.steps.append({"kind": "invalid", "guard": key, "proposal": proposal, "error": msg})
    e.guard_rejects += 1
    e.guards[key] = e.guards.get(key, 0) + 1


def _canon(x):
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_canon(v) for v in x]
    return x.strip() if isinstance(x, str) else x


def vote_key(text: str):
    """What a candidate answer votes for: ('done',), ('call', name, canonical args) or None (unreadable)."""
    kind, name, args = parse_action(text)
    if kind == "done":
        return ("done",)
    if kind == "call":
        return ("call", name, json.dumps(_canon(args), ensure_ascii=False, sort_keys=True))
    return None


def pick_vote(cands: list) -> tuple:
    """cands[0] is the base answer. Returns (chosen GenOut, overrode the base?). Most votes wins; ties keep the base."""
    keys = [vote_key(c.text) for c in cands]
    counts = {}
    for k in keys:
        if k is not None:
            counts[k] = counts.get(k, 0) + 1
    if not counts or cands[0].finish == "too_long":
        return cands[0], False
    best = max(counts.values())
    if keys[0] is not None and counts[keys[0]] == best:
        return cands[0], False
    j = next(j for j, k in enumerate(keys) if k is not None and counts[k] == best)
    return cands[j], True


def run_episodes(episodes: list[Episode], llm, catalog: Catalog, transcripts: dict, cfg: AgentConfig) -> None:
    for step in range(cfg.max_steps + cfg.max_invalid + cfg.max_guard + 1):
        active = [e for e in episodes if e.finished is None]
        if not active:
            return
        for e in active:
            n_calls = sum(s["kind"] == "call" for s in e.steps)
            if n_calls >= cfg.max_steps:
                e.finished = "max_steps"
            elif (time.time() - e.t0 if cfg.budget_mode == "wall" else e.llm_s + e.asr_s) > cfg.sample_budget_s:
                e.finished = "budget"
        active = [e for e in active if e.finished is None]
        if not active:
            return
        convs = [build_messages(e.row, e.request, catalog, transcripts, e.steps, cfg.result_chars, e.examples) for e in active]
        t = time.time()
        if cfg.vote_loras:
            groups = llm.generate_loras(convs, cfg.max_new_tokens)
            if len(groups) != len(active):
                raise RuntimeError("LLM backend returned the wrong number of outputs")
            outs = []
            for e, g in zip(active, groups):
                o, overrode = pick_vote(g)
                e.guards["vote_steps"] = e.guards.get("vote_steps", 0) + 1
                if overrode:
                    e.guards["vote_override"] = e.guards.get("vote_override", 0) + 1
                outs.append(GenOut(o.text, o.prompt_tokens, sum(c.output_tokens for c in g), o.finish))
        else:
            outs = llm.generate(convs, cfg.max_new_tokens)
        if len(outs) != len(active) or any(o.finish == "error" for o in outs):
            raise RuntimeError("LLM backend failed or returned the wrong number of outputs")
        dt = (time.time() - t) / len(active)
        for e, o in zip(active, outs):
            e.llm_s += dt
            e.gen_tokens += o.output_tokens
            if o.finish == "too_long":
                e.finished = "too_long"
                continue
            kind, name, args = parse_action(o.text)
            if kind == "done":
                if (cfg.nudge_done_after_read and not e.guards.get("nudge_done") and e.guard_rejects < cfg.max_guard
                        and _only_reads(e, catalog)):
                    _guard(e, "nudge_done", {"done": True}, NUDGE_DONE)
                    continue
                e.finished = "done"
                continue
            if kind == "invalid":
                e.steps.append({"kind": "invalid", "proposal": o.text[:300], "error": args})
                e.invalid += 1
                if e.invalid >= cfg.max_invalid:
                    e.finished = "invalid"
                continue
            same = [i for i, s in enumerate(e.steps, 1) if s["kind"] == "call" and s["name"] == name and s["arguments"] == args]
            if same:
                if cfg.read_repeat_feedback and _kind(catalog, name) == "read" and e.guard_rejects < cfg.max_guard:
                    _guard(e, "repeat_read", {"name": name, "arguments": args},
                           f"đã gọi đúng lệnh này ở bước {same[0]}, kết quả ở trên: dùng lại kết quả đó, làm bước tiếp theo "
                           "hoặc trả {\"done\": true}")
                    continue
                e.finished = "repeat"
                continue
            if cfg.block_read_ask and name == "sys.ask_missing_info" and (catalog.tools.get(args.get("tool_name")) or {}).get("kind") == "read":
                e.steps.append({"kind": "invalid", "proposal": {"name": name, "arguments": args},
                                "error": "không hỏi tham số của tool đọc: hãy tự gọi tool đọc với thông tin đã có"})
                e.invalid += 1
                if e.invalid >= cfg.max_invalid:
                    e.finished = "invalid"
                continue
            if cfg.block_xref_ask and name == "sys.ask_missing_info" and e.guard_rejects < cfg.max_guard:
                asked = args.get("params") if isinstance(args.get("params"), list) else []
                refs = _xref_params(catalog, args.get("tool_name"), asked)
                if refs and not _read_seen(e, catalog):
                    installed = e.row["context"].get("installed_apps", {})
                    reads = [n for a in dict.fromkeys(str(r).split(".")[0] for r in refs.values())
                             for n in (installed.get(a) or {}).get("tools", []) if _kind(catalog, n) == "read"][:4]
                    hint = f" (vd {', '.join(reads)})" if reads else ""
                    _guard(e, "xref_ask", {"name": name, "arguments": args},
                           f"không hỏi {', '.join(refs)}: đó là ID, lấy từ kết quả tool đọc. Gọi tool đọc trước{hint} với "
                           "thông tin người dùng đã nói; chỉ hỏi lại khi không tìm thấy hoặc có nhiều kết quả khớp")
                    continue
            if cfg.ground_xref and isinstance(args, dict) and not str(name).startswith("sys.") and e.guard_rejects < cfg.max_guard:
                props = ((catalog.tools.get(name) or {}).get("parameters") or {}).get("properties", {})
                seen = _seen_values(e)
                bad = {p: v for p, v in args.items() if (props.get(p) or {}).get("x-ref")
                       and any(str(x) not in seen for x in (v if isinstance(v, list) else [v]))}
                if bad:
                    hint = _read_hint(e, catalog, [props[p]["x-ref"] for p in bad])
                    _guard(e, "ground_xref", {"name": name, "arguments": args},
                           f"{', '.join(f'{p}={v}' for p, v in bad.items())} không có trong kết quả tool nào: ID phải lấy từ "
                           f"kết quả tool đọc. Gọi tool đọc trước{hint} rồi dùng đúng ID trong kết quả")
                    continue
            chk = e.env.validate(name, args)
            if not chk.get("ok"):
                e.steps.append({"kind": "invalid", "proposal": {"name": name, "arguments": args}, "error": chk.get("error")})
                e.invalid += 1
                if e.invalid >= cfg.max_invalid:
                    e.finished = "invalid"
                continue
            result = e.env.call(name, args)
            e.steps.append({"kind": "call", "name": name, "arguments": args, "result": result})
            if name == "sys.ask_missing_info":
                e.finished = "ask"
    for e in episodes:
        if e.finished is None:
            e.finished = "max_steps"