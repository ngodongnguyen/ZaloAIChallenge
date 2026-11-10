"""Settings of the submitted solution, set as defaults before config.py reads the environment.

The prompt switches must equal the ones the shipped LLM was trained with (all off, E16/E19 recipe), models live under
/code/saved_models, and nothing may be downloaded at run time. predict.py and predict_notebook.ipynb both import this
module first, so they behave identically; the organisers do not change these after submission."""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
for k, v in {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "PYTHONHASHSEED": "42",
    "ASR_MODEL": str(CODE / "saved_models" / "gipformer_final_onnx"),  # Gipformer 1.5 fine-tuned, ONNX, sherpa-onnx on CPU
    "LLM_MODEL": str(CODE / "saved_models" / "lifemate-llm-final"),     # Qwen3.5-4B fine-tuned and merged
    "MONEY_HINT": "0",
    "COND_HINT": "0",
    "RESULT_DIGEST": "0",
    "TIME_HINT": "0",
    "ARG_FIXES": "1",  # E38: no sys.ask_missing_info for optional parameters (holdout 0.6130 -> 0.6172)
    "TIME_BUDGET_S": "26",  # hard limit is 30 s per sample
}.items():
    os.environ.setdefault(k, v)
