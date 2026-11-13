"""CPU checks for lm-B-106: lm-sft-096 public run plus the lm-B-105 calendar flags (calendar_days, annotate_dates)."""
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
NOTEBOOK = ROOT / "agent-qwen35-096-cal/lifemate_qwen35_096_cal.ipynb"
BASE = ROOT / "agent-qwen35-soup/lifemate_qwen35_soup.ipynb"  # public cells of 096 (merge, agent, replay)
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


class Cal096NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        pkg = Path(d) / "cal096lib"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        for head, body in libs(NOTEBOOK).items():
            name = Path(head.split()[1]).name
            if name in ("agent.py", "common.py", "data.py"):
                (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
        sys.path.insert(0, d)
        cls.agent = importlib.import_module("cal096lib.agent")
        cls.rows = [json.loads(l) for l in (TRAIN / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.catalog = cls.agent.Catalog(json.loads((TRAIN / "train_tools_catalog.json").read_text(encoding="utf-8")))

    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_calendar_flags_change(self):
        new, old = config(NOTEBOOK)["CONFIG"], config(BASE)["CONFIG"]
        self.assertEqual({k: v for k, v in new["agent"].items() if k not in ("calendar_days", "annotate_dates")}, old["agent"])
        self.assertEqual((new["agent"]["calendar_days"], new["agent"]["annotate_dates"]), (14, True))
        for key in ("llm", "fewshot", "asr_backend", "split", "seed", "mode", "expected_public_samples", "expected_public_audio"):
            self.assertEqual(new[key], old[key], key)
        self.assertEqual(config(NOTEBOOK)["EXPECT"]["dual_cache_sha256"], config(BASE)["EXPECT"]["dual_cache_sha256"])

    def test_libs_are_soup_minus_soup_plus_calendar_agent(self):
        new, old, cal = libs(NOTEBOOK), libs(BASE), libs(CAL)
        agent = "%%writefile /kaggle/working/lib/lmlib/agent.py"
        self.assertEqual(new[agent], cal[agent])
        old.pop("%%writefile /kaggle/working/lib/lmlib/soup.py")
        self.assertEqual({k: v for k, v in new.items() if k != agent}, {k: v for k, v in old.items() if k != agent})

    def test_no_soup_left_in_driver_cells(self):
        for s in sources(NOTEBOOK):
            if not s.startswith("%%writefile"):
                self.assertNotIn("SOUP", s)

    def test_agent_config_and_prompt(self):
        acfg = self.agent.AgentConfig(**config(NOTEBOOK)["CONFIG"]["agent"])
        self.assertEqual((acfg.calendar_days, acfg.annotate_dates), (14, True))
        row = next(r for r in self.rows if r.get("history"))
        req = row["audio_text"]
        on = self.agent.build_messages(row, req, self.catalog, {}, [], 1500, "", 14, True)
        off = self.agent.build_messages(row, req, self.catalog, {}, [], 1500, "")
        self.assertIn("# LỊCH (tính sẵn từ current_time)", on[1]["content"])
        self.assertNotIn("# LỊCH (tính sẵn", off[1]["content"])
        self.assertEqual(on[0], off[0])

    def test_kaggle_metadata(self):
        k = load(NOTEBOOK)["metadata"]["kaggle"]
        self.assertTrue(k["isInternetEnabled"] and k["isGpuEnabled"])
        self.assertIn(12872794, [d.get("datasetId") for d in k["dataSources"]])
        self.assertEqual({d["sourceId"] for d in k["dataSources"] if d["sourceType"] == "kernelVersion"}, {363490930, 368337383})


if __name__ == "__main__":
    unittest.main()
