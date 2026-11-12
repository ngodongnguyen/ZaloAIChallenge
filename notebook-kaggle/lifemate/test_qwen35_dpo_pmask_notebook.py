"""CPU checks for lm-sft-108: lm-sft-107 (DPO + NLL on the lm-B-103 pairs) started from the 101 pmask LoRA instead of 096."""
import ast
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
NOTEBOOK = ROOT / "dpo-pmask/lifemate_qwen35_dpo_pmask.ipynb"
BASE = ROOT / "dpo-train/lifemate_qwen35_dpo.ipynb"
PMASK = ROOT / "agent-qwen35-pmask/lifemate_qwen35_pmask.ipynb"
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


class DpoPmaskNotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_only_start_model_changes(self):
        new, old = config(NOTEBOOK), config(BASE)
        self.assertEqual(new["DPO"], old["DPO"])
        self.assertEqual(new["AUG"], old["AUG"])
        self.assertEqual({k: v for k, v in new["EXPECT"].items() if k != "policy_adapter_sha256"},
                         {k: v for k, v in old["EXPECT"].items() if k != "policy_adapter_sha256"})
        skip = ("experiment", "parent_run", "out_dir", "notes")
        self.assertEqual({k: v for k, v in new["CONFIG"].items() if k not in skip},
                         {k: v for k, v in old["CONFIG"].items() if k not in skip})
        self.assertEqual(new["EXPECT"]["policy_adapter_sha256"], "320fe2de19fca113f8138ef4bed61edcf139c2832880bb7dde39818c5150af86")
        self.assertEqual(new["CONFIG"]["out_dir"], "/kaggle/working/lm_q35_dpo101")

    def test_libs_identical_to_107(self):
        lib = lambda p: [s for s in sources(p) if s.startswith("%%writefile")]
        self.assertEqual(lib(NOTEBOOK), lib(BASE))

    def test_policy_is_101_and_resume_is_own_dir(self):
        code = "\n".join(s for s in sources(NOTEBOOK) if not s.startswith("%%writefile"))
        self.assertIn("'**/lm_q35_pmask/sft_q35_pmask/ckpt-000494'", code)
        self.assertIn("/**/lm_q35_dpo101/dpo_q35'", code)
        for old in ("lm_q35_rename/", "/**/lm_q35_dpo/dpo_q35'", "24e3f325"):
            self.assertNotIn(old, code)
        # the glob matches the folder 101 trains into
        self.assertIn("'out_dir': '/kaggle/working/lm_q35_pmask'", "".join(sources(PMASK)))

    def test_kaggle_metadata(self):
        k = load(NOTEBOOK)["metadata"]["kaggle"]
        self.assertTrue(k["isInternetEnabled"] and k["isGpuEnabled"])
        self.assertIn(12872794, [d.get("datasetId") for d in k["dataSources"]])
        self.assertEqual({d["sourceId"] for d in k["dataSources"] if d["sourceType"] == "kernelVersion"}, {363490930, 368636159})
        meta = json.loads((NOTEBOOK.parent / "kernel-metadata.json").read_text())
        self.assertEqual((meta["id"], meta["code_file"], meta["enable_internet"]),
                         ("kitnehi1211/lifemate-qwen35-dpo-pmask", NOTEBOOK.name, True))
        self.assertIn("kitnehi1211/lifemate-qwen35-pmask", meta["kernel_sources"])
        self.assertIn("kitnehi1211/lifemate-dpo-gen", meta["kernel_sources"])


if __name__ == "__main__":
    unittest.main()
