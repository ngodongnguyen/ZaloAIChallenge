"""X2: catalog keywords for Whisper prompts (contextual biasing by prompt, Jogi et al. 2024 style).

The keywords come from the tool catalog of the split being decoded (an input at run time, like the installed apps),
never from audio_text: for each installed app, its Vietnamese name. They go at the END of the prompt,
because whisper_decode.prompt_ids keeps the last PROMPT_TOKENS tokens, so the conversation context is what gets cut.
"""

KW_CHARS = 150  # Vietnamese costs ~2 chars per Whisper token: <= ~75 of the 180 prompt tokens


def app_keywords(row: dict, catalog_json: dict, max_chars: int = KW_CHARS) -> str:
    apps = {a["id"]: a for a in catalog_json["apps"]}
    parts = []
    for a in (row.get("context") or {}).get("installed_apps", {}):
        app = apps.get(a)
        if not app or a == "sys":
            continue
        name = (app.get("name_vi") or "").strip()  # names only: every installed app fits; descriptions did not
        if name and name not in parts:
            parts.append(name)
    out = ""
    for p in parts:
        nxt = (out + ", " + p) if out else p
        if len(nxt) > max_chars:
            break
        out = nxt
    return out


def keyword_prompt(context: str, keywords: str) -> str:
    return ". ".join(s for s in (context.strip(), keywords.strip()) if s)
