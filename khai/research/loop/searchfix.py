"""Search recovery for the LifeMate agent: a ToolEnv wrapper that repairs two read-call failures seen in the X1 public traces.

Train gold reads return an empty list in 4 of 1599 calls; the X1 agent on public gets one in 9-19% of reads, and then stops.
  1. Trip searches (read tools whose required parameters include origin, destination, date): the model's date is replaced,
     before the call, by the date rule 035 parses from the request (action_normalizer._date, copied below unchanged) when
     the request holds exactly one date phrase and no self-correction. If that search finds nothing, the model's own date
     is tried too. In the X1 public traces the model's date differed from the parser in 22 of 31 such calls, and all 23
     differing calls returned nothing while 13 of 17 agreeing ones found trips.
  2. Name searches (read tools with an optional `query`): when the result is empty, the call is repeated without the query,
     i.e. the list-then-pick form 13% of the train contacts.search calls use.
The arguments dict is edited in place, so the agent's step shows the call whose result it is given. Uses only the request,
the context time and tool results; never labels or state files.
"""
from __future__ import annotations

import copy
import json
import re
import unicodedata
from datetime import datetime, timedelta

# ---- copied unchanged from action_normalizer.py (rule 035) ----
WORDS = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4,
         "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
NUMBER = r"(?:\d{1,3}|(?:(?:không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|mươi|trăm|linh|lẻ)\s*){1,7})"


def text(s):
    return " ".join(unicodedata.normalize("NFC", s or "").lower().split())


def number(s):
    tokens = text(s).split()
    if not tokens:
        return None
    if len(tokens) == 1 and tokens[0].isdigit():
        return int(tokens[0])
    tokens = [t for t in tokens if t not in {"linh", "lẻ"}]
    if "trăm" in tokens:
        i = tokens.index("trăm")
        if i != 1 or tokens[0] not in WORDS:
            return None
        tail = number(" ".join(tokens[2:])) if tokens[2:] else 0
        return WORDS[tokens[0]] * 100 + tail if tail is not None else None
    if tokens[0] == "mười":
        return 10 + WORDS[tokens[1]] if len(tokens) == 2 and tokens[1] in WORDS else 10 if len(tokens) == 1 else None
    if "mươi" in tokens:
        if len(tokens) not in (2, 3) or tokens[1] != "mươi" or tokens[0] not in WORDS:
            return None
        return WORDS[tokens[0]] * 10 + (WORDS.get(tokens[2], 0) if len(tokens) == 3 else 0)
    if len(tokens) == 1:
        return WORDS.get(tokens[0])
    if len(tokens) == 2 and tokens[0] in WORDS and tokens[1] == "lăm":
        return WORDS[tokens[0]] * 10 + 5
    return None


def _datetime(value):
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result if result.tzinfo else None
    except (ValueError, AttributeError, TypeError):
        return None


def _date(request, now):
    # ASR lowercases names too: "cô Mai" is a person, not a date word.
    request = re.sub(r"\b(?:cô(?: giáo)?|chị|anh|bạn|chú|bác|dì|ông|bà|gọi)\s+mai\b", "người được nhắc", request)
    match = re.search(rf"ngày\s+({NUMBER})\s+tháng\s+({NUMBER})", request)
    if match:
        day, month = number(match[1]), number(match[2])
        if day is not None and month is not None:
            try:
                return now.replace(month=month, day=day).date()
            except ValueError:
                return None
    if re.search(r"\b(?:ngày|hôm|sáng|chiều|trưa|tối|đêm)\s+mai\b", request):
        return (now + timedelta(days=1)).date()
    if re.search(rf"(?:^|[,.;]\s*)mai\s+(?:lúc\s+)?{NUMBER}\s*giờ", request):
        return (now + timedelta(days=1)).date()
    if re.search(r"(?:hôm|sáng|chiều|trưa|tối|đêm) nay", request):
        return now.date()
    weekdays = {"hai": 0, "2": 0, "ba": 1, "3": 1, "tư": 2, "4": 2,
                "năm": 3, "5": 3, "sáu": 4, "6": 4, "bảy": 5, "7": 5}
    match = re.search(r"thứ\s+(hai|ba|tư|năm|sáu|bảy|[2-7])|chủ nhật", request)
    if match:
        weekday = weekdays[match[1]] if match[1] else 6
        if "tuần sau" in request:
            return (now + timedelta(days=7 - now.weekday() + weekday)).date()
        if "tuần này" in request:
            return (now + timedelta(days=weekday - now.weekday())).date()
        return (now + timedelta(days=(weekday - now.weekday()) % 7)).date()
    return None


# ---- end of copy ----

_PERSON_MAI = r"\b(?:cô(?: giáo)?|chị|anh|bạn|chú|bác|dì|ông|bà|gọi)\s+mai\b"
_DATE_PHRASES = [
    rf"ngày\s+{NUMBER}\s+tháng\s+{NUMBER}",
    rf"(?:mùng|mồng)\s+{NUMBER}",
    r"\bmai\b",
    r"(?:hôm|sáng|chiều|trưa|tối|đêm) nay",
    r"thứ\s+(?:hai|ba|tư|năm|sáu|bảy|[2-7])\b|chủ nhật",
    r"\b(?:ngày )?(?:mốt|kia)\b|hôm qua|hôm kia",
]


def date_phrases(request: str) -> int:
    """How many date expressions the request holds (a weekday next to 'ngày d tháng m' counts as two)."""
    req = re.sub(_PERSON_MAI, "người được nhắc", text(request))
    return sum(len(re.findall(p, req)) for p in _DATE_PHRASES)


def request_date(request: str, current_time) -> str | None:
    """YYYY-MM-DD the request names, only when it names exactly one date and does not correct itself."""
    req = text(request)
    now = _datetime(current_time)
    if now is None or re.search(r"à không|ý là|không phải", req) or date_phrases(req) != 1:
        return None
    d = _date(req, now)
    return str(d) if d is not None else None


def is_empty(result) -> bool:
    """A successful read whose list fields are all empty (and it has at least one)."""
    if not isinstance(result, dict) or result.get("ok") is not True:
        return False
    lists = [v for v in result.values() if isinstance(v, list)]
    return bool(lists) and all(len(v) == 0 for v in lists)


def _params(tool: dict):
    ps = tool.get("parameters") or {}
    return ps.get("properties") or {}, set(ps.get("required") or [])


def is_trip_search(tool: dict) -> bool:
    props, req = _params(tool)
    return tool.get("kind") == "read" and {"origin", "destination", "date"} <= req


def has_optional_query(tool: dict) -> bool:
    props, req = _params(tool)
    return tool.get("kind") == "read" and "query" in props and "query" not in req


class SearchFixEnv:
    """Wraps the sample's ToolEnv (or another wrapper of it). `tools`: {tool name: catalog entry}."""

    def __init__(self, env, row: dict, request: str, tools: dict):
        self.env, self.row, self.request, self.tools = env, row, request, tools
        self.events: list[dict] = []  # audit of every rule that fired
        self._memo: dict[str, tuple] = {}  # model call that was rewritten -> (final arguments, result)

    def __getattr__(self, name):  # edits / steps of an inner NormalizingEnv
        return getattr(self.env, name)

    def validate(self, name, args):
        return self.env.validate(name, args)

    def get_tool_calls(self):
        return self.env.get_tool_calls()

    def get_state_hash(self):
        return self.env.get_state_hash()

    def _valid(self, name, args) -> bool:
        try:
            return bool(self.env.validate(name, args).get("ok"))
        except Exception:
            return False

    def call(self, name, args):
        tool = self.tools.get(name) or {}
        if tool.get("kind") != "read" or not isinstance(args, dict):
            if tool.get("kind") == "write":
                self._memo.clear()
            return self.env.call(name, args)
        try:
            return self._read(name, tool, args)
        except Exception as e:  # a rule bug must never lose the model's call
            self.events.append({"rule": "error", "name": name, "error": f"{type(e).__name__}: {e}"})
            return self.env.call(name, args)

    def _read(self, name, tool, args):
        key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
        if key in self._memo:  # the model repeats a call that was already rewritten: same answer, no second tool call
            final, result = self._memo[key]
            args.clear()
            args.update(copy.deepcopy(final))
            self.events.append({"rule": "memo", "name": name})
            return copy.deepcopy(result)
        orig = copy.deepcopy(args)
        final, result = orig, None
        if is_trip_search(tool):
            want = request_date(self.request, (self.row.get("context") or {}).get("current_time"))
            if want and isinstance(orig.get("date"), str) and orig["date"] != want:
                fixed = dict(orig, date=want)
                if self._valid(name, fixed):
                    first = self.env.call(name, fixed)
                    if is_empty(first):  # the parsed date finds nothing: the model's own date gets its chance
                        result = self.env.call(name, orig)
                        self.events.append({"rule": "date", "name": name, "model": orig["date"], "parsed": want,
                                            "outcome": "parsed_empty_model_" + ("empty" if is_empty(result) else "found")})
                    else:
                        final, result = fixed, first
                        self.events.append({"rule": "date", "name": name, "model": orig["date"], "parsed": want, "outcome": "parsed_found"})
        if result is None:
            result = self.env.call(name, orig)
        if is_empty(result) and has_optional_query(tool) and isinstance(final.get("query"), str) and final["query"].strip():
            alt = {k: v for k, v in final.items() if k != "query"}
            if self._valid(name, alt):
                listed = self.env.call(name, alt)
                found = not is_empty(listed)
                self.events.append({"rule": "relist", "name": name, "query": final["query"], "outcome": "found" if found else "empty"})
                if found:
                    final, result = alt, listed
        if final != orig:
            self._memo[key] = (copy.deepcopy(final), copy.deepcopy(result))
            args.clear()
            args.update(copy.deepcopy(final))
        return result
