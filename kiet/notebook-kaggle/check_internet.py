#!/usr/bin/env python3
"""Kiểm (và sửa) cờ Internet On cho mọi notebook Kaggle trong notebook-kaggle/.

- .ipynb: metadata.kaggle.isInternetEnabled = true
- kernel-metadata.json: enable_internet = true
- Cảnh báo notebook thiếu cell kiểm mạng (socket.create_connection) — chỉ cảnh báo.

Dùng:
  python3 notebook-kaggle/check_internet.py            # kiểm, exit 1 nếu thiếu cờ
  python3 notebook-kaggle/check_internet.py --fix      # bật cờ còn thiếu
  python3 notebook-kaggle/check_internet.py --hook     # hook Claude Code (tự --fix, báo lại model)
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def _indent(text):
    lines = text.split("\n", 2)
    if len(lines) > 1:
        stripped = lines[1].lstrip(" ")
        n = len(lines[1]) - len(stripped)
        if n:
            return n
    return None


def _write(path, data, text):
    out = json.dumps(data, indent=_indent(text), ensure_ascii=False)
    if text.endswith("\n"):
        out += "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)


def check(fix):
    missing, fixed, no_netcheck = [], [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "**", "*.ipynb"), recursive=True)):
        if "/.ipynb_checkpoints/" in path or "/output" in path or "/results/" in path:
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        try:
            nb = json.loads(text)
        except ValueError:
            continue
        kaggle = nb.setdefault("metadata", {}).setdefault("kaggle", {})
        if kaggle.get("isInternetEnabled") is not True:
            if fix:
                kaggle["isInternetEnabled"] = True
                _write(path, nb, text)
                fixed.append(path)
            else:
                missing.append(path)
        src = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code")
        if "create_connection" not in src:
            no_netcheck.append(path)
    for path in sorted(glob.glob(os.path.join(ROOT, "**", "kernel-metadata.json"), recursive=True)):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        try:
            meta = json.loads(text)
        except ValueError:
            continue
        if meta.get("enable_internet") is not True:
            if fix:
                meta["enable_internet"] = True
                _write(path, meta, text)
                fixed.append(path)
            else:
                missing.append(path)
    return missing, fixed, no_netcheck


def rel(paths):
    return [os.path.relpath(p, os.path.dirname(ROOT)) for p in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--hook", action="store_true")
    args = ap.parse_args()

    if args.hook:
        try:
            event = json.load(sys.stdin).get("hook_event_name", "PostToolUse")
        except (ValueError, AttributeError):
            event = "PostToolUse"
        _, fixed, _ = check(fix=True)
        if fixed:
            msg = ("Internet On: đã tự bật isInternetEnabled / enable_internet cho: "
                   + ", ".join(rel(fixed))
                   + ". Kiểm cell setup có kiểm mạng dừng sớm, nhắc user bật Settings → Internet On.")
            print(json.dumps({"systemMessage": msg, "hookSpecificOutput": {
                "hookEventName": event, "additionalContext": msg}}, ensure_ascii=False))
        return 0

    missing, fixed, no_netcheck = check(fix=args.fix)
    for p in rel(fixed):
        print("FIXED", p)
    for p in rel(missing):
        print("THIẾU INTERNET", p)
    for p in rel(no_netcheck):
        print("cảnh báo: chưa có cell kiểm mạng", p)
    if not missing and not fixed:
        print("OK: mọi notebook / kernel-metadata.json đều Internet On")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
