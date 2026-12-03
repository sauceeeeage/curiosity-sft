"""Download the models and datasets M0 needs into the Hugging Face cache.

Uses the cached `hf auth login` token implicitly (never printed or logged).
Usage: uv run python scripts/download.py [--with-teacher]
"""

import argparse
import shutil
import time

from huggingface_hub import list_repo_files, snapshot_download

MODELS = [
    "allenai/OLMo-2-0425-1B",
    "allenai/OLMo-2-0425-1B-SFT",
    "BAAI/bge-small-en-v1.5",
]
DATASETS = [
    "allenai/tulu-3-sft-mixture",
    "KodCode/KodCode-V1",
    "openai/gsm8k",
    # benchmarks (M2): evaluation + decontamination
    "HuggingFaceH4/MATH-500",
    "google/IFEval",
    "evalplus/humanevalplus",
    "evalplus/mbppplus",
]
TEACHER = "allenai/OLMo-2-1124-7B-SFT"

# Skip duplicate weight formats; safetensors + tokenizer/config files are enough.
MODEL_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.jinja"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-teacher", action="store_true")
    args = ap.parse_args()
    models = MODELS + ([TEACHER] if args.with_teacher else [])
    free_gb = shutil.disk_usage("/home").free / 1e9
    print(f"free disk on /home: {free_gb:.0f} GB", flush=True)
    for rid in models:
        t = time.time()
        files = list_repo_files(rid)
        patterns = list(MODEL_PATTERNS)
        if not any(f.endswith(".safetensors") for f in files):
            # e.g. the OLMo-2 SFT checkpoints ship only pytorch_model*.bin;
            # they are loaded with torch.load(weights_only=True).
            patterns.append("pytorch_model*.bin*")
        path = snapshot_download(rid, allow_patterns=patterns)
        print(f"model {rid} -> {path} ({time.time() - t:.0f}s)", flush=True)
    for rid in DATASETS:
        t = time.time()
        path = snapshot_download(rid, repo_type="dataset")
        print(f"dataset {rid} -> {path} ({time.time() - t:.0f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
