"""CPU checks for lm-sft-107: DPO + NLL(chosen) from the 096 LoRA on the lm-B-103 pairs, then the 096 public run.

The training test needs torch + peft + transformers (skipped otherwise): tiny Llama, fake chat tokenizer, one process."""
import ast
import contextlib
import importlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
NOTEBOOK = ROOT / "dpo-train/lifemate_qwen35_dpo.ipynb"
BASE = ROOT / "agent-qwen35-rename/lifemate_qwen35_rename.ipynb"
GEN = ROOT / "dpo-gen/lifemate_dpo_gen.ipynb"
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


def has_torch():
    try:
        import peft, torch, transformers  # noqa: F401
        return True
    except ImportError:
        return False


class DpoNotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        for s in sources(NOTEBOOK):
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s)

    def test_public_side_is_096(self):
        new, old = config(NOTEBOOK)["CONFIG"], config(BASE)["CONFIG"]
        for key in ("llm", "agent", "fewshot", "asr_backend", "split", "seed", "mode", "expected_public_samples",
                    "expected_public_audio", "session_limit_s", "eval_reserve_s"):
            self.assertEqual(new[key], old[key], key)
        self.assertEqual(config(NOTEBOOK)["EXPECT"]["dual_cache_sha256"], config(BASE)["EXPECT"]["dual_cache_sha256"])

    def test_prompts_rebuilt_like_dpo_gen(self):
        ns, gen = config(NOTEBOOK), config(GEN)
        for k in ("asr_prob", "aug", "drop_p", "shuffle_p", "rename_p"):
            self.assertEqual(ns["AUG"][k], gen["SFT"][k], k)
        self.assertEqual(ns["AUG"]["seed"], gen["GEN"]["seed"])
        self.assertEqual(ns["EXPECT"]["policy_adapter_sha256"], gen["EXPECT"]["policy_adapter_sha256"])
        self.assertEqual(ns["EXPECT"]["examples"], gen["EXPECT"]["examples"])
        self.assertEqual((ns["DPO"]["lora_r"], ns["DPO"]["lora_alpha"], ns["DPO"]["target_modules"]),
                         (gen["SFT"]["lora_r"], gen["SFT"]["lora_alpha"], gen["SFT"]["target_modules"]))
        self.assertEqual(ns["DPO"]["lora_dropout"], 0.0)
        # helper code that shapes the prompts is the same text as in dpo-gen
        rebuild = next(s for s in sources(NOTEBOOK) if s.startswith("def history_rows"))
        gen_rebuild = next(s for s in sources(GEN) if s.startswith("def history_rows"))
        for fn in ("def history_rows", "def rename_examples"):
            self.assertEqual(rebuild.split(fn, 1)[1].split("\n\n\n", 1)[0], gen_rebuild.split(fn, 1)[1].split("\n\n\n", 1)[0], fn)
        self.assertIn('random.Random(f"dpogen:{AUG[\'seed\']}").shuffle(ex)', rebuild)

    def test_libs_are_096_plus_dpo(self):
        new, old = libs(NOTEBOOK), libs(BASE)
        dpo = "%%writefile /kaggle/working/lib/lmlib/dpo.py"
        self.assertIn(dpo, new)
        self.assertEqual({k: v for k, v in new.items() if k != dpo}, old)

    def test_kaggle_metadata(self):
        k = load(NOTEBOOK)["metadata"]["kaggle"]
        self.assertTrue(k["isInternetEnabled"] and k["isGpuEnabled"])
        self.assertIn(12872794, [d.get("datasetId") for d in k["dataSources"]])
        self.assertEqual({d["sourceId"] for d in k["dataSources"] if d["sourceType"] == "kernelVersion"}, {363490930, 368337383})


class FakeTok:
    """Chat template = joined contents; one token per character (ids 3..), eos id 2."""
    eos_token = "\x02"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_):
        return "|".join(m["content"] for m in messages) + ">"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 if ch == "\x02" else 3 + ord(ch) % 60 for ch in text]}


@unittest.skipUnless(has_torch(), "needs torch + peft + transformers")
class DpoTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        pkg = Path(d) / "dpolib"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        for head, body in libs(NOTEBOOK).items():
            name = Path(head.split()[1]).name
            if name in ("common.py", "sft.py", "q35ddp.py", "dpo.py", "agent.py", "data.py", "asr.py"):
                (pkg / name).write_text(body.split("\n", 1)[1], encoding="utf-8")
        sys.path.insert(0, d)
        cls.dpo = importlib.import_module("dpolib.dpo")
        cls.sft = importlib.import_module("dpolib.sft")

    def model(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(0)
        return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                            num_attention_heads=4, num_key_value_heads=2, use_cache=False))

    def init_adapter(self, root):
        """A non-zero LoRA saved in the lmlib.sft checkpoint format, standing in for 096."""
        import torch
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(self.model(), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.data.normal_(0, 0.05)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        return self.sft.save_checkpoint(Path(root), m, opt, sched, None,
                                        {"global_step": 494, "epoch": 1, "cursor": 0, "losses": [], "config_hash": "x"})

    def cfg(self, root, init):
        return {"lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "lr": 5e-3, "warmup_ratio": 0.1, "beta": 0.1, "rpo_alpha": 1.0,
                "grad_accum": 4, "max_len": 256, "gradient_checkpointing": False, "epochs": 1, "seed": 2, "ckpt_every_steps": 1,
                "target_modules": ["q_proj", "v_proj"], "out_dir": str(Path(root) / "dpo"), "init_adapter": str(init),
                "resume_dirs": [], "wallclock_s": 3600}

    def pairs(self, n=8):
        return [{"id": f"p{i}", "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": f"yeu cau {i}"}],
                 "chosen": '{"name": "a.b", "arguments": {"x": %d}}' % i, "rejected": '{"name": "a.c", "arguments": {}}'} for i in range(n)]

    def test_step0_is_log2_and_training_moves_margin(self):
        import torch
        root = tempfile.mkdtemp()
        init = self.init_adapter(Path(root) / "init" / "sft")
        cfg = self.cfg(root, init.parent)
        s = self.dpo.train_dpo(cfg, self.pairs(), model=self.model(), tok=FakeTok(), log=lambda *_: None)
        self.assertEqual((s["stop_reason"], s["global_step"], s["total_steps"], s["pairs"]), ("finished", 2, 2, 8))
        self.assertAlmostEqual(s["first_stats"][0]["dpo"], math.log(2), places=4)  # policy == reference at step 0
        refs = self.dpo.read_ref(self.dpo.ref_files(cfg))
        self.assertEqual(set(refs), {f"p{i}" for i in range(8)})
        ck = self.sft.latest_checkpoint([cfg["out_dir"]])
        self.assertEqual(ck.name, "ckpt-000002")
        a = torch.load(ck / "adapter_state.pt"); b = torch.load(init / "adapter_state.pt")
        self.assertEqual(set(a), set(b))
        self.assertTrue(any(not torch.equal(a[k].float(), b[k].float()) for k in a))

    def test_second_session_resumes_without_new_reference(self):
        root = tempfile.mkdtemp()
        init = self.init_adapter(Path(root) / "init" / "sft")
        cfg = dict(self.cfg(root, init.parent), max_steps_this_session=1)
        s1 = self.dpo.train_dpo(cfg, self.pairs(), model=self.model(), tok=FakeTok(), log=lambda *_: None)
        self.assertEqual((s1["stop_reason"], s1["global_step"]), ("session_step_limit", 1))
        # phiên 2: output phiên 1 là input chỉ đọc, out_dir mới
        cfg2 = dict(self.cfg(root, init.parent), out_dir=str(Path(root) / "dpo2"), resume_dirs=[str(Path(root) / "dpo")])
        logs = []
        s2 = self.dpo.train_dpo(cfg2, self.pairs(), model=self.model(), tok=FakeTok(), log=logs.append)
        self.assertEqual((s2["stop_reason"], s2["global_step"], s2["session_steps"]), ("finished", 2, 1))
        self.assertTrue(any("resumed from" in l for l in logs))
        self.assertFalse(list((Path(root) / "dpo2").glob("ref.rank0.jsonl")))  # no new reference pass
        self.assertTrue((Path(root) / "dpo2" / "ref.rank-all.jsonl").exists())

    def test_too_long_pairs_dropped(self):
        long = dict(self.pairs(1)[0], id="long", rejected="x" * 400)
        out = self.dpo.encode(self.pairs(2) + [long], FakeTok(), 256)
        self.assertEqual([d["id"] for d in out], ["p0", "p1"])


if __name__ == "__main__":
    unittest.main()
