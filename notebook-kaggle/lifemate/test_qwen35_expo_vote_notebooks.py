"""CPU checks for lm-B-109 (ExPO / task arithmetic on the 096, 101, 107 LoRAs) and lm-B-110 (per-step vote on dev).

The soup test needs torch (skipped otherwise)."""
import ast
import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
EXPO = ROOT / "agent-qwen35-expo/lifemate_qwen35_expo.ipynb"
SOUP = ROOT / "agent-qwen35-soup/lifemate_qwen35_soup.ipynb"
VOTE = ROOT / "agent-qwen35-vote-dev/lifemate_qwen35_vote_dev.ipynb"
CAL = ROOT / "agent-qwen35-calendar-dev/lifemate_qwen35_calendar_dev.ipynb"
TRAIN = ROOT.parent.parent / "dataset/lifemate/train+public_test/train"
sys.dont_write_bytecode = True


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources(path):
    return ["".join(c["source"]) for c in load(path)["cells"] if c["cell_type"] == "code"]


def config(path):
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(next(s for s in sources(path) if s.startswith("CONFIG = {")), ns)
    return ns


def libs(path):
    return {s.splitlines()[0]: s for s in sources(path) if s.startswith("%%writefile")}


def import_libs(path, pkg_name, names):
    d = tempfile.mkdtemp()
    pkg = Path(d) / pkg_name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    for head, body in libs(path).items():
        name = Path(head.split()[1]).name
        if name in names:
            (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
    sys.path.insert(0, d)
    return {n[:-3]: importlib.import_module(f"{pkg_name}.{n[:-3]}") for n in names}


def has_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


class ExpoNotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(EXPO):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_public_side_is_096(self):
        new, old = config(EXPO), config(SOUP)
        for key in ("llm", "agent", "fewshot", "asr_backend", "split", "seed", "mode", "expected_public_samples", "expected_public_audio"):
            self.assertEqual(new["CONFIG"][key], old["CONFIG"][key], key)
        self.assertEqual(new["EXPECT"], old["EXPECT"])

    def test_variants(self):
        ns = config(EXPO)
        self.assertEqual(list(ns["VARIANTS"]), ["expo05", "arith", "expo10"])
        for name, w in ns["VARIANTS"].items():
            self.assertAlmostEqual(sum(w.values()), 1.0, msg=name)
            self.assertTrue(set(w) <= set(ns["ADAPTERS"]), name)
        self.assertEqual(ns["VARIANTS"]["expo05"], {"107": 1.5, "096": -0.5})
        self.assertEqual(ns["VARIANTS"]["arith"], {"101": 1.0, "107": 1.0, "096": -1.0})
        sha = {k: a["sha256"][:8] for k, a in ns["ADAPTERS"].items()}
        self.assertEqual(sha, {"096": "24e3f325", "101": "320fe2de", "107": "58c1a0b2"})

    def test_libs_are_soup_notebook_plus_negative_weights(self):
        new, old = libs(EXPO), libs(SOUP)
        key = "%%writefile /kaggle/working/lib/lmlib/soup.py"
        self.assertEqual({k: v for k, v in new.items() if k != key}, {k: v for k, v in old.items() if k != key})
        self.assertIn("allow_negative", new[key])

    def test_kaggle_metadata(self):
        k = load(EXPO)["metadata"]["kaggle"]
        self.assertTrue(k["isInternetEnabled"] and k["isGpuEnabled"])
        self.assertIn(12872794, [d.get("datasetId") for d in k["dataSources"]])
        self.assertEqual({d["sourceId"] for d in k["dataSources"] if d["sourceType"] == "kernelVersion"},
                         {363490930, 368337383, 368636159, 368637997})
        meta = json.loads((EXPO.parent / "kernel-metadata.json").read_text())
        self.assertEqual((meta["id"], meta["code_file"], meta["enable_internet"]), ("kitnehi1211/lifemate-qwen35-expo", EXPO.name, True))

    @unittest.skipUnless(has_torch(), "needs torch")
    def test_soup_negative_weights_exact(self):
        import torch
        soup = import_libs(EXPO, "expolib", ("common.py", "soup.py"))["soup"]
        g = torch.Generator().manual_seed(0)

        def adapter(r):
            st = {"m.lora_A.weight": torch.randn(r, 8, generator=g), "m.lora_B.weight": torch.randn(6, r, generator=g)}
            return st, {"r": r, "lora_alpha": 2 * r, "target_modules": ["m"], "peft_type": "LORA"}

        a, b, c = adapter(16), adapter(16), adapter(16)
        delta = lambda s, cfg: (cfg["lora_alpha"] / cfg["r"]) * s["m.lora_B.weight"] @ s["m.lora_A.weight"]
        parts = [(a[0], a[1], 1.0), (b[0], b[1], 1.0), (c[0], c[1], -1.0)]
        state, cfg = soup.soup(parts, allow_negative=True)
        self.assertEqual(cfg["r"], 48)
        got = delta(state, cfg)
        want = delta(*a) + delta(*b) - delta(*c)
        self.assertLess(float((got - want).abs().max()), 1e-4)
        with self.assertRaises(ValueError):
            soup.soup(parts)  # negative weights need allow_negative
        with self.assertRaises(ValueError):
            soup.soup([(a[0], a[1], 1.5), (c[0], c[1], -0.4)], allow_negative=True)  # weights must sum to 1


class FakeEnv:
    def validate(self, name, args):
        return {"ok": True}

    def call(self, name, args):
        return {"ok": True}


class VoteNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mods = import_libs(VOTE, "votelib", ("common.py", "data.py", "llm.py", "agent.py"))
        cls.agent, cls.llm = mods["agent"], mods["llm"]
        cls.rows = [json.loads(l) for l in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.catalog = cls.agent.Catalog(json.loads((TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8")))

    def test_every_code_cell_parses(self):
        for s in sources(VOTE):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_agent_llm_and_variants_change(self):
        new, old = libs(VOTE), libs(CAL)
        changed = {"%%writefile /kaggle/working/lib/lmlib/agent.py", "%%writefile /kaggle/working/lib/lmlib/llm.py"}
        self.assertEqual({k: v for k, v in new.items() if k not in changed}, {k: v for k, v in old.items() if k not in changed})
        a, b = config(VOTE)["CONFIG"], config(CAL)["CONFIG"]
        self.assertEqual({k: v for k, v in a.items() if k not in ("experiment", "out_dir")},
                         {k: v for k, v in b.items() if k not in ("experiment", "out_dir")})
        run = next(s for s in sources(VOTE) if 'VARIANTS = {' in s)
        self.assertIn('VARIANTS = {"eval_dual": {}, "eval_vote4": {"vote_n": 4, "vote_temperature": 0.7, "vote_top_p": 0.95}}', run)
        self.assertEqual(self.agent.AgentConfig().vote_n, 0)

    def g(self, text, n=10, finish="stop"):
        return self.llm.GenOut(text, 100, n, finish)

    def test_pick_vote(self):
        a = '{"name": "x.y", "arguments": {"q": "Lan"}}'
        a2 = '{"arguments": {"q": " Lan "}, "name": "x.y"}'  # same call, other key order / spaces
        b = '{"name": "x.z", "arguments": {}}'
        pick = self.agent.pick_vote
        self.assertEqual(pick([self.g(a), self.g(b), self.g(b), self.g(a2)]), (self.g(a), False))  # tie 2-2 keeps greedy
        out, over = pick([self.g(a), self.g(b), self.g(b), self.g("rác")])
        self.assertEqual((out.text, over), (b, True))
        self.assertEqual(pick([self.g("rác"), self.g('{"done": true}')])[0].text, '{"done": true}')
        self.assertFalse(pick([self.g("rác"), self.g("rác 2")])[1])

    def test_vote_changes_the_executed_call(self):
        row = next(r for r in self.rows if not r.get("history"))
        A, B = '{"name": "app.a", "arguments": {"k": 1}}', '{"name": "app.b", "arguments": {"k": 2}}'
        test = self

        class LLM(self.llm.BaseLLM):
            def __init__(self):
                self.many = 0

            def generate(self, convs, max_tokens):
                return [test.g(A if "app.a" not in c[-1]["content"] and "app.b" not in c[-1]["content"] else '{"done": true}') for c in convs]

            def generate_many(self, convs, max_tokens, n, temperature, top_p):
                self.many += 1
                greedy = self.generate(convs, max_tokens)
                return [[x] + [test.g(B if x.text == A else x.text)] * n for x in greedy]

        for vote_n, want in ((0, "app.a"), (3, "app.b")):
            llm = LLM()
            e = self.agent.Episode(row, row["audio_text"], FakeEnv(), 0.0)
            self.agent.run_episodes([e], llm, self.catalog, {}, self.agent.AgentConfig(vote_n=vote_n, sample_budget_s=1e9))
            calls = [s["name"] for s in e.steps if s["kind"] == "call"]
            self.assertEqual((calls, e.finished), ([want], "done"), vote_n)
            self.assertEqual(llm.many > 0, vote_n > 0)
            if vote_n:
                self.assertEqual(e.guards, {"vote_steps": 2, "vote_override": 1})
                self.assertEqual(e.gen_tokens, 2 * 10 * (vote_n + 1))


if __name__ == "__main__":
    unittest.main()
