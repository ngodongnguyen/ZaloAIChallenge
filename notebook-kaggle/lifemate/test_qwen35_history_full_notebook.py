"""CPU checks for the public run with history turns: lm-sft-073's recipe on all of train, from model 046, with the transcripts of LB 63.65."""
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
NOTEBOOK = ROOT / "agent-qwen35-history-full/lifemate_qwen35_history_full.ipynb"
NFULL = ROOT / "agent-qwen35-noise-full/lifemate_qwen35_noise_full.ipynb"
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


def function(path, name):
    text = code(path)
    return ast.get_source_segment(text, next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name))


class HistoryFullNotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_inputs_same_as_noise_full(self):
        self.assertEqual(load(NOTEBOOK)["metadata"]["kaggle"], load(NFULL)["metadata"]["kaggle"])
        meta, old = [json.loads((p.parent / "kernel-metadata.json").read_text()) for p in (NOTEBOOK, NFULL)]
        self.assertEqual(meta["code_file"], NOTEBOOK.name)
        self.assertEqual((meta["dataset_sources"], meta["kernel_sources"]), (old["dataset_sources"], old["kernel_sources"]))

    def test_only_the_data_changes_from_noise_full(self):
        new, old = config(NOTEBOOK), config(NFULL)
        self.assertEqual(new["SFT"], old["SFT"])
        for key in ("init_adapter_sha256", "noisy_identity", "noisy_sha256", "fuse_identity", "fuse_cache_sha256"):
            self.assertEqual(new["EXPECT"][key], old["EXPECT"][key], key)
        for key in ("llm", "agent", "fewshot", "mode", "split", "subset", "asr_backend", "seed", "batch_size", "session_limit_s", "eval_reserve_s"):
            self.assertEqual(new["CONFIG"][key], old["CONFIG"][key], key)
        self.assertEqual(libs(NOTEBOOK), libs(NFULL))

    def test_same_selection_as_dev_run(self):
        self.assertEqual(function(NOTEBOOK, "history_rows"), function(HISTORY, "history_rows"))

    def test_paths_do_not_touch_earlier_runs(self):
        text = code(NOTEBOOK)
        self.assertIn("SFT_DIR = OUT / 'sft_q35_hfull'", text)
        self.assertIn("**/sft_q35_hfull'", text)
        self.assertIn("INIT_DIR = one('**/sft_q35_full'", text)
        self.assertIn("init_adapter=str(INIT_DIR)", text)
        self.assertIn("'warm start from' not in", text)
        self.assertNotIn("nfull", text)

    def test_cell_order(self):
        text = code(NOTEBOOK)
        steps = ["EXPECT['noisy_sha256']", "EXPECT['fuse_cache_sha256']", "history_rows(train_rows", "'lmlib.q35ddp'", "'lmlib.qwen35smoke', 'merge'", "launch(str(path)", "run_replay("]
        for a, b in zip(steps, steps[1:]):
            self.assertLess(text.index(a), text.index(b), (a, b))

    def test_example_count_and_two_sessions(self):
        d = tempfile.mkdtemp()
        pkg = Path(d) / "hfulllib"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        for head, body in libs(NOTEBOOK).items():
            name = Path(head.split()[1]).name
            if "/lmlib/" in head and name in ("agent.py", "sft.py", "asr.py", "common.py", "data.py"):
                (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
        sys.path.insert(0, d)
        agent = importlib.import_module("hfulllib.agent")
        sft = importlib.import_module("hfulllib.sft")
        rows = [json.loads(l) for l in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        raw = json.loads((TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8"))
        kinds = {t["name"]: t["kind"] for a in raw["apps"] for t in a["tools"]}
        ns = {}
        exec(function(NOTEBOOK, "history_rows"), ns)
        hist = ns["history_rows"](rows, kinds)
        spec = config(NOTEBOOK)["SFT"]
        catalog = agent.Catalog(raw)
        real, extra = [sft.build_examples(p, catalog, 1500, aug=spec["aug"], drop_p=spec["drop_p"], seed=spec["seed"], shuffle_p=spec["shuffle_p"]) for p in (rows, hist)]
        self.assertEqual({"real": len(real), "history": len(extra)}, config(NOTEBOOK)["EXPECT"]["examples"])
        conf = config(NOTEBOOK)["CONFIG"]
        hours = -(-(len(real) + len(extra)) // spec["grad_accum"]) * 97 / 3600
        self.assertLess(hours, 2 * (conf["session_limit_s"] - conf["eval_reserve_s"]) / 3600 - 1)

    def test_no_cached_outputs(self):
        for cell in load(NOTEBOOK)["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
