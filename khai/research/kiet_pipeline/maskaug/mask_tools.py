"""Hammer-style function masking (Lin et al. 2024, arXiv 2410.04587) for Kiet's SFT rows.

For a sampled fraction of training rows, every installed app id, tool name and parameter name is replaced by a random
string, consistently in the catalog the prompt shows, in the history calls, in the label calls and inside
sys.ask_missing_info arguments (tool_name, params) and x-ref / x-one-of references. Descriptions, kinds, enums, values and
tool results stay as they are, so the model has to read descriptions instead of memorising names. sys tools are never
masked. Training data only: inference always sees the real catalog. No public data is read.
"""
import copy
import random
import re
import string

SYS = "sys"


def _rand(rng: random.Random, n: int, used: set) -> str:
    while True:
        s = rng.choice(string.ascii_lowercase) + "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(n - 1))
        if s not in used:
            used.add(s)
            return s


def mask_row(row: dict, catalog_json: dict, rng: random.Random):
    """-> (masked row, masked catalog json restricted to sys + the row's installed apps)."""
    apps = {a["id"]: a for a in catalog_json["apps"]}
    inst = row["context"].get("installed_apps", {})
    used: set = set()
    app_map = {a: _rand(rng, 6, used) for a in inst if a != SYS and a in apps}
    tool_map, param_map = {}, {}  # tool_map: old full name -> new full name; param_map: old full name -> {old: new}
    new_apps = [apps[SYS]] if SYS in apps else []
    for a, na in app_map.items():
        app = copy.deepcopy(apps[a])
        app["id"] = na
        for t in app["tools"]:
            old = t["name"]
            new = f"{na}.{_rand(rng, 8, used)}"
            tool_map[old] = new
            t["name"], t["app"] = new, na
            ps = t.get("parameters") or {}
            props = ps.get("properties") or {}
            pm = {k: _rand(rng, 6, used) for k in props}
            param_map[old] = pm
            ps["properties"] = {pm[k]: v for k, v in props.items()}
            if "required" in ps:
                ps["required"] = [pm.get(k, k) for k in ps["required"]]
            if ps.get("x-one-of"):
                ps["x-one-of"] = [[pm.get(k, k) for k in grp] for grp in ps["x-one-of"]]
        new_apps.append(app)
    # descriptions name other tools ("ID đơn, lấy từ food_delivery.order_history"): rename those too, consistently;
    # a tool of an app that is not installed in this row gets a fresh random name
    all_tools = sorted({t["name"] for a in catalog_json["apps"] if a["id"] != SYS for t in a["tools"]}, key=len, reverse=True)
    all_set = set(all_tools)
    pat = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, all_tools)) + r")(?![\w])")

    def ref_name(m):
        return tname(m.group(1))

    def tname(old):
        if old not in tool_map and old in all_set:
            a = old.split(".", 1)[0]
            if a not in app_map:
                app_map[a] = _rand(rng, 6, used)
            tool_map[old] = f"{app_map[a]}.{_rand(rng, 8, used)}"
        return tool_map.get(old, old)

    def fix(s):
        return pat.sub(ref_name, s) if isinstance(s, str) else s

    for app in new_apps:
        if app["id"] == SYS:
            continue
        app["description"] = fix(app.get("description", ""))
        for t in app["tools"]:
            t["description"] = fix(t.get("description", ""))
            for p in ((t.get("parameters") or {}).get("properties") or {}).values():
                if "description" in p:
                    p["description"] = fix(p["description"])
    # x-ref points at "<app>.<collection>": rename the app part, keep the collection noun (it describes the id)
    for app in new_apps:
        for t in app["tools"]:
            for p in ((t.get("parameters") or {}).get("properties") or {}).values():
                ref = p.get("x-ref")
                if isinstance(ref, str) and "." in ref:
                    a, rest = ref.split(".", 1)
                    if a in app_map:
                        p["x-ref"] = f"{app_map[a]}.{rest}"

    def call(c):
        if not isinstance(c, dict):
            return c
        name, args = c.get("name", ""), dict(c.get("arguments") or {})
        if name == "sys.ask_missing_info":
            tn = args.get("tool_name")
            if tn in all_set:
                pm = param_map.get(tn, {})
                args["tool_name"] = tname(tn)
                if isinstance(args.get("params"), list):
                    args["params"] = [pm.get(x, x) for x in args["params"]]
            return dict(c, arguments=args)
        if name in all_set:
            pm = param_map.get(name, {})
            return dict(c, name=tname(name), arguments={pm.get(k, k): v for k, v in args.items()})
        return c

    out = copy.deepcopy(row)
    out["context"]["installed_apps"] = {
        app_map.get(a, a): dict(v, tools=[tool_map.get(n, n) for n in v.get("tools", [])]) for a, v in inst.items()}
    out["label"]["tool_calls"] = [call(c) for c in row["label"]["tool_calls"]]
    for t in out.get("history", []):
        if t.get("role") == "assistant" and t.get("tool_calls"):
            t["tool_calls"] = [call(c) for c in t["tool_calls"]]
    return out, dict(catalog_json, apps=new_apps)


def build_masked_examples(build_examples, Catalog, rows, catalog_json, frac: float, seed: int, **kw):
    """build_examples over all rows, with a seeded `frac` of rows masked (each masked row gets its own catalog).
    Keeps the row order, so the number of examples is the same as without masking."""
    plain = Catalog(catalog_json)
    out, n_masked = [], 0
    for r in rows:
        rng = random.Random(f"mask:{seed}:{r['id']}")
        if rng.random() < frac:
            mr, mc = mask_row(r, catalog_json, rng)
            out += build_examples([mr], Catalog(mc), seed=seed, **kw)
            n_masked += 1
        else:
            out += build_examples([r], plain, seed=seed, **kw)
    return out, n_masked
