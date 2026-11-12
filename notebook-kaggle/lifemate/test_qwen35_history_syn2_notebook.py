"""CPU checks for lm-sft-099: lm-sft-073 plus the train-only synthetic release, dev eval."""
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
NOTEBOOK = ROOT / "agent-qwen35-history-syn2/lifemate_qwen35_history_syn2.ipynb"
BASE = ROOT / "agent-qwen35-history/lifemate_qwen35_history.ipynb"
TRAIN = ROOT.parent.parent / "dataset/lifemate/train+public_test/train"
SYN = ROOT.parent.parent / "synthetic-data-llm-generate/train/releases/f4f0c30bb2066a2b86ddc4f2cc4d57ad8b5dc10a6ec2c9deae8230681ce56e29/train.jsonl"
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


class HistorySynNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        pkg = Path(d) / "hsynlib"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        for head, body in libs(NOTEBOOK).items():
            name = Path(head.split()[1]).name
            if name in ("agent.py", "sft.py", "asr.py", "common.py", "data.py"):
                (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
        sys.path.insert(0, d)
        cls.agent = importlib.import_module("hsynlib.agent")
        cls.sft = importlib.import_module("hsynlib.sft")
        cls.common = importlib.import_module("hsynlib.common")
        cls.data = importlib.import_module("hsynlib.data")
        cls.rows = [json.loads(l) for l in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.raw = json.loads((TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8"))
        cls.catalog = cls.agent.Catalog(cls.raw)
        cls.syn = [json.loads(l) for l in SYN.read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_synthetic_changes_from_073(self):
        new, old = config(NOTEBOOK), config(BASE)
        self.assertEqual(new["SFT"], old["SFT"])
        self.assertEqual(new["CHECKPOINT_SHA"], old["CHECKPOINT_SHA"])
        self.assertEqual(new["NOISY"], old["NOISY"])
        self.assertEqual({k: v for k, v in new["EXAMPLES"].items() if k != "syn"}, old["EXAMPLES"])
        for key in ("llm", "agent", "fewshot", "subset", "asr_backend", "split", "seed", "expected_samples", "expected_audio", "session_limit_s"):
            self.assertEqual(new["CONFIG"][key], old["CONFIG"][key], key)
        self.assertEqual(libs(NOTEBOOK), libs(BASE))

    def test_release_is_the_pinned_one(self):
        ns = config(NOTEBOOK)
        self.assertEqual(self.common.sha256_file(SYN), ns["SYN"]["sha256"])
        self.assertEqual(len(self.syn), ns["SYN"]["samples"])

    def test_synthetic_is_train_only(self):
        tools = {t["name"] for a in self.raw["apps"] for t in a["tools"]}
        calls = {c["name"] for r in self.syn for c in r["label"]["tool_calls"]}
        self.assertFalse({c for c in calls if not c.startswith("sys.")} - tools)
        used = {a for r in self.syn for a in self.data.label_apps(r)}
        self.assertFalse(used & {"fitness", "flights", "music", "tv"})
        self.assertFalse({r["id"] for r in self.syn} & {r["id"] for r in self.rows})

    def test_example_count_and_time_budget(self):
        ns = config(NOTEBOOK)
        spec = ns["SFT"]
        ex = self.sft.build_examples(self.syn, self.catalog, 1500, texts=None, aug=spec["aug"], drop_p=spec["drop_p"], seed=spec["seed"], shuffle_p=spec["shuffle_p"])
        self.assertEqual(len(ex), ns["EXAMPLES"]["syn"])
        steps = -(-sum(ns["EXAMPLES"].values()) // spec["grad_accum"])
        self.assertEqual(steps, ns["TOTAL_STEPS"])
        self.assertIn('!= f"ckpt-{TOTAL_STEPS:06d}"', code(NOTEBOOK))
        budget = (ns["CONFIG"]["session_limit_s"] - ns["CONFIG"]["eval_reserve_s"]) / 3600 - 0.4
        self.assertLess(steps * 97.0 / 3600, budget)

    def test_paths_do_not_touch_other_runs(self):
        text = code(NOTEBOOK)
        self.assertIn('SFT_DIR = OUT / "sft_q35_hsyn2"', text)
        self.assertIn('**/sft_q35_hsyn2"', text)
        self.assertNotIn("sft_q35_hist", text)
        self.assertNotIn('"sft_q35_hsyn"', text)

    def test_kaggle_inputs(self):
        meta = json.loads((NOTEBOOK.parent / "kernel-metadata.json").read_text())
        self.assertEqual(meta["code_file"], NOTEBOOK.name)
        self.assertTrue(meta["enable_internet"])
        self.assertTrue(any(s.endswith("/lifemate-syn-train265") for s in meta["dataset_sources"]))
        kg = load(NOTEBOOK)["metadata"]["kaggle"]
        self.assertTrue(kg["isInternetEnabled"] and kg["isGpuEnabled"])
        self.assertIn(12872794, [d.get("datasetId") for d in kg["dataSources"]])

    def test_no_cached_outputs(self):
        for cell in load(NOTEBOOK)["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
