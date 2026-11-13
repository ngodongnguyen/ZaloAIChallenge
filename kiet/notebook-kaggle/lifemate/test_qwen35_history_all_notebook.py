"""CPU checks for the all-history notebook: lm-sft-073 with every history turn of train_fit instead of write and ask turns only."""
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
NOTEBOOK = ROOT / "agent-qwen35-history-all/lifemate_qwen35_history_all.ipynb"
HISTORY = ROOT / "agent-qwen35-history/lifemate_qwen35_history.ipynb"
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


def history_rows(path):
    text = code(path)
    ns = {}
    exec(ast.get_source_segment(text, next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "history_rows")), ns)
    return ns["history_rows"]


class HistoryAllNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        pkg = Path(d) / "halllib"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        for head, body in libs(NOTEBOOK).items():
            name = Path(head.split()[1]).name
            if name in ("agent.py", "sft.py", "asr.py", "common.py", "data.py"):
                (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
        sys.path.insert(0, d)
        cls.agent = importlib.import_module("halllib.agent")
        cls.sft = importlib.import_module("halllib.sft")
        cls.data = importlib.import_module("halllib.data")
        cls.rows = [json.loads(l) for l in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.raw = json.loads((TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8"))
        cls.catalog = cls.agent.Catalog(cls.raw)
        cls.ids = cls.data.make_manifest(cls.rows, seed=2026)["ids"]
        cls.fit = [r for r in cls.rows if r["id"] in set(cls.ids["train_fit"])]
        cls.hist = history_rows(NOTEBOOK)(cls.fit)

    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_selection_changes_from_history_run(self):
        new, old = config(NOTEBOOK), config(HISTORY)
        self.assertEqual(new["SFT"], old["SFT"])
        self.assertEqual(new["CHECKPOINT_SHA"], old["CHECKPOINT_SHA"])
        self.assertEqual(new["NOISY"], old["NOISY"])
        self.assertEqual(new["EXAMPLES"]["real"], old["EXAMPLES"]["real"])
        for key in ("llm", "agent", "fewshot", "subset", "asr_backend", "split", "seed", "expected_samples", "expected_audio", "session_limit_s", "eval_reserve_s"):
            self.assertEqual(new["CONFIG"][key], old["CONFIG"][key], key)
        self.assertEqual(libs(NOTEBOOK), libs(HISTORY))
        self.assertEqual(load(NOTEBOOK)["metadata"]["kaggle"], load(HISTORY)["metadata"]["kaggle"])

    def test_contains_every_turn_of_the_earlier_selection(self):
        kinds = {t["name"]: t["kind"] for a in self.raw["apps"] for t in a["tools"]}
        old = history_rows(HISTORY)(self.fit, kinds)
        new = {r["id"]: r for r in self.hist}
        self.assertLess(len(old), len(new))
        for r in old:
            self.assertEqual(new[r["id"]], r)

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

    def test_example_count_and_checkpoint_name(self):
        ns = config(NOTEBOOK)
        spec = ns["SFT"]
        real = self.sft.build_examples(self.fit, self.catalog, 1500, aug=spec["aug"], drop_p=spec["drop_p"], seed=spec["seed"], shuffle_p=spec["shuffle_p"])
        hist = self.sft.build_examples(self.hist, self.catalog, 1500, aug=spec["aug"], drop_p=spec["drop_p"], seed=spec["seed"], shuffle_p=spec["shuffle_p"])
        self.assertEqual({"real": len(real), "history": len(hist)}, ns["EXAMPLES"])
        steps = -(-(len(real) + len(hist)) // spec["grad_accum"])
        self.assertIn(f'!= "ckpt-{steps:06d}"', code(NOTEBOOK))

    def test_paths_do_not_touch_earlier_runs(self):
        text = code(NOTEBOOK)
        self.assertIn('SFT_DIR = OUT / "sft_q35_hall"', text)
        self.assertIn('**/sft_q35_hall"', text)
        self.assertIn("init_adapter=str(INIT_DIR)", text)
        self.assertNotIn("sft_q35_hist", text)

    def test_no_cached_outputs(self):
        for cell in load(NOTEBOOK)["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
