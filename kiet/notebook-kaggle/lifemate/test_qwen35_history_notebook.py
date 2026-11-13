"""CPU checks for the history-turn notebook: lm-sft-064 plus history turns with a write or ask call, on train_fit only."""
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
NOTEBOOK = ROOT / "agent-qwen35-history/lifemate_qwen35_history.ipynb"
NOISE = ROOT / "agent-qwen35-noise/lifemate_qwen35_noise.ipynb"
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


def code(path):
    return "\n".join(s for s in sources(path) if not s.startswith("%%writefile"))


def history_rows():
    tree = ast.parse(code(NOTEBOOK))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "history_rows")
    ns = {}
    exec(ast.get_source_segment(code(NOTEBOOK), fn), ns)
    return ns["history_rows"]


class HistoryNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        pkg = Path(d) / "histlib"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        for head, body in libs(NOTEBOOK).items():
            name = Path(head.split()[1]).name
            if name in ("agent.py", "sft.py", "asr.py", "common.py", "data.py"):
                (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
        sys.path.insert(0, d)
        cls.agent = importlib.import_module("histlib.agent")
        cls.sft = importlib.import_module("histlib.sft")
        cls.data = importlib.import_module("histlib.data")
        cls.rows = [json.loads(l) for l in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.raw = json.loads((TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8"))
        cls.catalog = cls.agent.Catalog(cls.raw)
        cls.kinds = {t["name"]: t["kind"] for a in cls.raw["apps"] for t in a["tools"]}
        cls.ids = cls.data.make_manifest(cls.rows, seed=2026)["ids"]
        cls.fit = [r for r in cls.rows if r["id"] in set(cls.ids["train_fit"])]
        cls.hist = history_rows()(cls.fit, cls.kinds)

    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_inputs_same_as_dev_run(self):
        self.assertEqual(load(NOTEBOOK)["metadata"]["kaggle"], load(NOISE)["metadata"]["kaggle"])
        meta, old = [json.loads((p.parent / "kernel-metadata.json").read_text()) for p in (NOTEBOOK, NOISE)]
        self.assertEqual(meta["code_file"], NOTEBOOK.name)
        self.assertEqual((meta["dataset_sources"], meta["kernel_sources"]), (old["dataset_sources"], old["kernel_sources"]))

    def test_only_the_data_changes_from_dev_run(self):
        new, old = config(NOTEBOOK), config(NOISE)
        self.assertEqual(new["SFT"], old["SFT"])
        self.assertEqual(new["CHECKPOINT_SHA"], old["CHECKPOINT_SHA"])
        self.assertEqual(new["NOISY"], old["NOISY"])
        for key in ("llm", "agent", "fewshot", "subset", "asr_backend", "split", "seed", "expected_samples", "expected_audio", "session_limit_s", "eval_reserve_s"):
            self.assertEqual(new["CONFIG"][key], old["CONFIG"][key], key)
        self.assertEqual(libs(NOTEBOOK), libs(NOISE))

    def test_no_dev_sample_or_held_out_app_enters_training(self):
        dev = set().union(*(set(v) for k, v in self.ids.items() if k != "train_fit"))
        self.assertFalse({r["id"].split("~")[0] for r in self.hist} & dev)
        used = {c["name"].split(".")[0] for r in self.hist for c in r["label"]["tool_calls"]}
        self.assertFalse(used & {"fitness", "flights", "music", "tv"})

    def test_context_holds_only_earlier_turns(self):
        by_id = {r["id"]: r for r in self.fit}
        for r in self.hist:
            base_id, j = r["id"].split("~h")
            full = by_id[base_id]["history"]
            self.assertEqual(r["history"], full[: int(j)])
            self.assertEqual(r["audio"], full[int(j)]["audio"])
            self.assertEqual(r["label"]["tool_calls"], full[int(j) + 1]["tool_calls"])
            self.assertTrue(any(self.kinds[c["name"]] != "read" for c in r["label"]["tool_calls"]))
            self.assertEqual(len(r["label"]["tool_calls"]), len(r["label"]["tool_results"]))

    def test_prompt_has_this_turn_but_no_later_turn(self):
        r = next(x for x in self.hist if x["history"] and len(x["audio_text"]) > 20)
        full = next(x for x in self.fit if x["id"] == r["id"].split("~")[0])
        ex = self.sft.build_examples([r], self.catalog, seed=2)
        prompt = ex[0]["messages"][1]["content"]
        self.assertEqual(json.loads(ex[0]["target"])["name"], r["label"]["tool_calls"][0]["name"])
        self.assertIn(r["audio_text"], prompt)
        for t in full["history"][len(r["history"]) + 2:]:
            if t.get("role") == "user" and len(t["audio_text"]) > 30:
                self.assertNotIn(t["audio_text"], prompt)
        self.assertNotIn(full["audio_text"], prompt)

    def test_example_count_and_time_budget(self):
        ns = config(NOTEBOOK)
        spec = ns["SFT"]
        real = self.sft.build_examples(self.fit, self.catalog, 1500, aug=spec["aug"], drop_p=spec["drop_p"], seed=spec["seed"], shuffle_p=spec["shuffle_p"])
        hist = self.sft.build_examples(self.hist, self.catalog, 1500, aug=spec["aug"], drop_p=spec["drop_p"], seed=spec["seed"], shuffle_p=spec["shuffle_p"])
        self.assertEqual({"real": len(real), "history": len(hist)}, ns["EXAMPLES"])
        steps = -(-(len(real) + len(hist)) // spec["grad_accum"])
        self.assertIn(f'!= "ckpt-{steps:06d}"', code(NOTEBOOK))
        budget = (ns["CONFIG"]["session_limit_s"] - ns["CONFIG"]["eval_reserve_s"]) / 3600 - 0.2
        self.assertLess(steps * 96.7 / 3600, budget)

    def test_paths_do_not_touch_dev_run(self):
        text = code(NOTEBOOK)
        self.assertIn('SFT_DIR = OUT / "sft_q35_hist"', text)
        self.assertIn('**/sft_q35_hist"', text)
        self.assertIn("init_adapter=str(INIT_DIR)", text)
        self.assertNotIn("sft_q35_noise", text)
        self.assertNotIn("lifemate-qwen35-noise", text)

    def test_no_cached_outputs(self):
        for cell in load(NOTEBOOK)["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
