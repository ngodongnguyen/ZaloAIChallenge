"""CPU checks for the public warm start: lm-sft-064's recipe on all of train, from model 046, with the transcripts of LB 63.65."""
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
NOTEBOOK = ROOT / "agent-qwen35-noise-full/lifemate_qwen35_noise_full.ipynb"
NOISE = ROOT / "agent-qwen35-noise/lifemate_qwen35_noise.ipynb"
FUSE3 = ROOT / "agent-qwen35-fuse3/lifemate_qwen35_fuse3.ipynb"
SYN = ROOT / "agent-qwen35-syn/lifemate_qwen35_syn.ipynb"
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


class NoiseFullNotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_inputs_pinned(self):
        kaggle = load(NOTEBOOK)["metadata"]["kaggle"]
        self.assertEqual([d["sourceId"] for d in kaggle["dataSources"]], [21271194, 363490930, 365775452])
        self.assertTrue(kaggle["isGpuEnabled"] and kaggle["isInternetEnabled"])

    def test_metadata_attaches_private_datasets(self):
        meta = json.loads((NOTEBOOK.parent / "kernel-metadata.json").read_text())
        self.assertEqual(meta["code_file"], NOTEBOOK.name)
        names = {d.split("/")[1] for d in meta["dataset_sources"]}
        self.assertEqual(names, {"zaloai-lifemate-dataset", "lifemate-asr-noisy", "lifemate-asr-fuse3"})
        self.assertEqual({k.split("/")[1] for k in meta["kernel_sources"]}, {"lifemate-qwen35-full", "build-wheels"})

    def test_same_agent_as_the_public_baseline(self):
        new, old = config(NOTEBOOK)["CONFIG"], config(FUSE3)["CONFIG"]
        for key in ("llm", "agent", "fewshot", "mode", "split", "subset", "asr_backend", "seed", "batch_size"):
            self.assertEqual(new[key], old[key], key)

    def test_recipe_same_as_dev_run_except_data_selection(self):
        new, old = dict(config(NOTEBOOK)["SFT"]), dict(config(NOISE)["SFT"])
        self.assertEqual(old.pop("train_subset"), "train_fit")
        self.assertEqual(new, old)

    def test_expected_inputs(self):
        new, fuse = config(NOTEBOOK)["EXPECT"], config(FUSE3)["EXPECT"]
        report = json.loads((ROOT / "agent-qwen35-noise/results/noisy_report.json").read_text())
        self.assertEqual(new["init_adapter_sha256"], fuse["checkpoint_sha256"])
        self.assertEqual((new["fuse_identity"], new["fuse_cache_sha256"]), (fuse["fuse_identity"], fuse["fuse_cache_sha256"]))
        self.assertEqual((new["noisy_identity"], new["noisy_sha256"]), (report["identity"], report["cache_sha256"]))

    def test_libraries_same_as_dev_run(self):
        new = {k: v for k, v in libs(NOTEBOOK).items() if "/lmlib/" in k}
        self.assertEqual(new, libs(NOISE))

    def test_replay_files_same_as_baseline(self):
        for name in ("action_normalizer.py", "replay_actions.py"):
            head = f"%%writefile /kaggle/working/{name}"
            self.assertEqual(libs(NOTEBOOK)[head], libs(FUSE3)[head])

    def test_warm_start_and_resume_paths_do_not_mix(self):
        text = code(NOTEBOOK)
        self.assertIn("INIT_DIR = one('**/sft_q35_full'", text)
        self.assertIn("SFT_DIR = OUT / 'sft_q35_nfull'", text)
        self.assertIn("**/sft_q35_nfull'", text)
        self.assertIn("init_adapter=str(INIT_DIR)", text)
        self.assertIn("'warm start from' not in", text)
        self.assertIn("!= 'ckpt-000610'", text)
        self.assertIn("shuffle_p=SFT['shuffle_p']", text)
        self.assertIn("texts=TRAIN_NOISY", text)

    def test_no_synthetic_or_old_transcripts_left(self):
        text = code(NOTEBOOK)
        for gone in ("syn_", "SYN", "TRAIN_GIP", "lm_whisper_full", "lm_agent/", "EXPECT['asr_", "q35_syn"):
            self.assertNotIn(gone, text)

    def test_cell_order(self):
        text = code(NOTEBOOK)
        steps = ["EXPECT['noisy_sha256']", "EXPECT['fuse_cache_sha256']", "'lmlib.q35ddp'", "'lmlib.qwen35smoke', 'merge'", "launch(str(path)", "run_replay("]
        for a, b in zip(steps, steps[1:]):
            self.assertLess(text.index(a), text.index(b), (a, b))

    def test_example_count_and_step_budget(self):
        d = tempfile.mkdtemp()
        pkg = Path(d) / "nfulllib"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        for head, body in libs(NOTEBOOK).items():
            name = Path(head.split()[1]).name
            if name in ("agent.py", "sft.py", "asr.py", "common.py", "data.py"):
                (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
        sys.path.insert(0, d)
        agent = importlib.import_module("nfulllib.agent")
        sft = importlib.import_module("nfulllib.sft")
        rows = [json.loads(l) for l in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        catalog = agent.Catalog(json.loads((TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8")))
        ns = config(NOTEBOOK)
        spec = ns["SFT"]
        ex = sft.build_examples(rows, catalog, ns["CONFIG"]["agent"]["result_chars"], aug=spec["aug"], drop_p=spec["drop_p"], seed=spec["seed"], shuffle_p=spec["shuffle_p"])
        self.assertEqual(len(ex), ns["EXPECT"]["examples"])
        steps = -(-len(ex) // spec["grad_accum"])
        self.assertEqual(steps, 305)
        hours = steps * 96.7 / 3600
        self.assertLess(hours, ns["CONFIG"]["session_limit_s"] / 3600 - ns["CONFIG"]["eval_reserve_s"] / 3600 - 0.5)

    def test_no_cached_outputs(self):
        for cell in load(NOTEBOOK)["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
