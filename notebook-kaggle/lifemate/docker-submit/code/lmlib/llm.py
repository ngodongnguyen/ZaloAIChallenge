"""Greedy chat generation behind one interface: vLLM (fast, Kaggle T4 in fp16), HF transformers (fallback) or a mock.

Prompts are rendered with the model's own chat template (enable_thinking passed when the template knows it) and
prompts that do not fit `max_model_len - max_tokens` are not generated but returned with finish='too_long'.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Callable


@dataclass
class GenOut:
    text: str
    prompt_tokens: int
    output_tokens: int
    finish: str  # stop | length | too_long | error


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class BaseLLM:
    max_model_len: int = 16384

    def render(self, conv: list[dict]) -> str:
        raise NotImplementedError

    def count_tokens(self, conv: list[dict]) -> int:
        raise NotImplementedError

    def generate(self, convs: list[list[dict]], max_tokens: int) -> list[GenOut]:
        raise NotImplementedError

    def generate_loras(self, convs: list[list[dict]], max_tokens: int) -> list[list[GenOut]]:
        """Per conv: the greedy answer of the base model, then of every loaded LoRA. Backends without LoRAs return one answer."""
        return [[g] for g in self.generate(convs, max_tokens)]


def _apply_template(tok, conv, thinking: bool) -> str:
    try:
        return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)


class VLLM(BaseLLM):
    def __init__(self, model: str, revision: str | None = None, dtype: str = "half", max_model_len: int = 16384,
                 gpu_memory_utilization: float = 0.90, quantization: str | None = None, seed: int = 0,
                 enable_thinking: bool = False, tensor_parallel_size: int = 1, enforce_eager: bool = False,
                 max_num_seqs: int | None = None, max_num_batched_tokens: int | None = None,
                 enable_chunked_prefill: bool | None = None, language_model_only: bool | None = None,
                 compilation_config: dict | None = None, speculative_config: dict | None = None,
                 prompt_token_ids: bool = False, loras: list | None = None, max_lora_rank: int = 16, **_):
        from vllm import LLM, SamplingParams  # noqa: F401

        self._SamplingParams = SamplingParams
        scheduling = {k:v for k,v in {"max_num_seqs":max_num_seqs,"max_num_batched_tokens":max_num_batched_tokens,
                      "enable_chunked_prefill":enable_chunked_prefill,
                      "language_model_only":language_model_only,"compilation_config":compilation_config,
                      "speculative_config":speculative_config}.items() if v is not None}
        # lm-B-116 vote: PEFT LoRA dirs on top of the base model; generate() uses the base, generate_loras() asks all
        self.lora_requests = []
        if loras:
            from vllm.lora.request import LoRARequest

            self.lora_requests = [LoRARequest(f"lora{i}", i + 1, str(p)) for i, p in enumerate(loras)]
            scheduling.update(enable_lora=True, max_loras=len(loras), max_cpu_loras=len(loras), max_lora_rank=max_lora_rank)
        self.llm = LLM(model=model, revision=revision, dtype=dtype, max_model_len=max_model_len, seed=seed,
                       gpu_memory_utilization=gpu_memory_utilization, quantization=quantization,
                       tensor_parallel_size=tensor_parallel_size, enable_prefix_caching=True, enforce_eager=enforce_eager,
                       **scheduling)
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = max_model_len
        self.thinking = enable_thinking
        self.prompt_token_ids = prompt_token_ids  # hand vLLM the ids counted below instead of re-tokenising the text

    def render(self, conv):
        return _apply_template(self.tok, conv, self.thinking)

    def count_tokens(self, conv):
        return len(self.tok(self.render(conv), add_special_tokens=False)["input_ids"])

    def generate(self, convs, max_tokens):
        prompts = [self.render(c) for c in convs]
        ids = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        lens = [len(x) for x in ids]
        todo = [i for i, n in enumerate(lens) if n + max_tokens <= self.max_model_len]
        outs = [GenOut("", n, 0, "too_long") for n in lens]
        if todo:
            sp = self._SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=0)
            inputs = [{"prompt_token_ids": ids[i]} if self.prompt_token_ids else prompts[i] for i in todo]
            res = self.llm.generate(inputs, sp, use_tqdm=False)
            for i, r in zip(todo, res):
                o = r.outputs[0]
                outs[i] = GenOut(o.text, lens[i], len(o.token_ids), "length" if o.finish_reason == "length" else "stop")
        return outs

    def generate_loras(self, convs, max_tokens):
        if not self.lora_requests:
            return [[g] for g in self.generate(convs, max_tokens)]
        prompts = [self.render(c) for c in convs]
        ids = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        lens = [len(x) for x in ids]
        todo = [i for i, n in enumerate(lens) if n + max_tokens <= self.max_model_len]
        out = [[GenOut("", n, 0, "too_long")] for n in lens]
        if todo:
            sp = self._SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=0)
            members = [None] + self.lora_requests  # base first: ties keep its answer
            k = len(members)
            # one call, every prompt once per member: the prefix cache is per LoRA, decoding is batched
            inputs = [{"prompt_token_ids": ids[i]} if self.prompt_token_ids else prompts[i] for i in todo for _ in members]
            res = self.llm.generate(inputs, sp, use_tqdm=False, lora_request=[m for _ in todo for m in members])
            for j, i in enumerate(todo):
                out[i] = [GenOut(r.outputs[0].text, lens[i], len(r.outputs[0].token_ids),
                                 "length" if r.outputs[0].finish_reason == "length" else "stop") for r in res[j * k:(j + 1) * k]]
        return out


class HFLLM(BaseLLM):
    def __init__(self, model: str, revision: str | None = None, dtype: str = "half", max_model_len: int = 16384,
                 load_in_4bit: bool = False, enable_thinking: bool = False, batch_size: int = 4, device_map="auto", **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"revision": revision, "device_map": device_map}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        else:
            kw["torch_dtype"] = torch.float16 if dtype in ("half", "float16") else (torch.bfloat16 if dtype == "bfloat16" else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
        self.max_model_len = max_model_len
        self.thinking = enable_thinking
        self.batch_size = batch_size

    def render(self, conv):
        return _apply_template(self.tok, conv, self.thinking)

    def count_tokens(self, conv):
        return len(self.tok(self.render(conv), add_special_tokens=False)["input_ids"])

    def generate(self, convs, max_tokens):
        prompts = [self.render(c) for c in convs]
        lens = [len(self.tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        outs = [GenOut("", n, 0, "too_long") for n in lens]
        todo = [i for i, n in enumerate(lens) if n + max_tokens <= self.max_model_len]
        todo.sort(key=lambda i: lens[i])
        for b in range(0, len(todo), self.batch_size):
            idx = todo[b : b + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, temperature=None, top_p=None,
                                          top_k=None, pad_token_id=self.tok.pad_token_id)
            for row, i in zip(gen, idx):
                new = row[enc["input_ids"].shape[1] :]
                n_out = int((new != self.tok.pad_token_id).sum())
                text = self.tok.decode(new, skip_special_tokens=True)
                outs[i] = GenOut(text, lens[i], n_out, "length" if n_out >= max_tokens else "stop")
        return outs


class MockLLM(BaseLLM):
    """Deterministic stand-in for tests and CPU dry-runs: fn(conv) -> text."""

    def __init__(self, fn: Callable[[list[dict]], str], max_model_len: int = 16384, **_):
        self.fn = fn
        self.max_model_len = max_model_len

    def render(self, conv):
        return "\n".join(f"<{m['role']}>{m['content']}" for m in conv)

    def count_tokens(self, conv):
        return len(self.render(conv)) // 3

    def generate(self, convs, max_tokens):
        out = []
        for c in convs:
            n = self.count_tokens(c)
            out.append(GenOut("", n, 0, "too_long") if n + max_tokens > self.max_model_len else GenOut(self.fn(c), n, 1, "stop"))
        return out


def make_llm(cfg: dict, mock_fn: Callable | None = None) -> BaseLLM:
    """cfg: backend (auto|vllm|hf|mock), model, revision, dtype, max_model_len, gpu_memory_utilization, quantization,
    load_in_4bit, enable_thinking, seed."""
    backend = cfg.get("backend", "auto")
    seed_everything(int(cfg.get("seed", 0)))
    if backend == "mock":
        return MockLLM(mock_fn or (lambda conv: "{\"done\": true}"), **cfg)
    if backend in ("auto", "vllm"):
        try:
            return VLLM(**{k: v for k, v in cfg.items() if k != "backend"})
        except Exception as e:  # not installed, or no kernel for this GPU (e.g. T4): fall back to transformers
            if backend == "vllm":
                raise
            print(f"[llm] vLLM unavailable ({type(e).__name__}: {e}); using transformers", flush=True)
    return HFLLM(**{k: v for k, v in cfg.items() if k != "backend"})