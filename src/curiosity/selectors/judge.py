"""The LLM judge behind T-LLM and T-LLM-BLIND (PLAN §7; STATUS decision 27.4).

The judge (allenai/Olmo-3-7B-Instruct, 4-bit by default) doesn't fit on the GPU next to
training, so it is loaded at each scoring round, asked once, and unloaded. Its replies
are greedy (deterministic). Loading time is logged separately; the judge's generation is
charged to the run as `teacher` FLOPs (2·N per prompt and generated token, N = the judge's
matmul weights, decision 15) and GPU-seconds.

A reply must be JSON naming exactly k different cluster ids from the shortlist. Invalid
replies are retried up to 2 times, each time telling the judge what was wrong; after that
the round falls back to uniform over the shortlist. Failures are counted and logged.
"""

from __future__ import annotations

import gc
import json
import re
import time

import torch

MAX_NEW_TOKENS = 200


def parse_picks(text: str, shortlist: list[int], k: int) -> tuple[list[int] | None, str]:
    """(picks, "") if `text` holds JSON {"topics": [k distinct ids from the shortlist]},
    else (None, what was wrong)."""
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None, "no JSON object found"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, "the JSON could not be parsed"
    ids = obj.get("topics") if isinstance(obj, dict) else None
    if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        return None, 'the JSON needs a "topics" list of integer ids'
    if len(set(ids)) != len(ids):
        return None, "the ids must be different"
    if len(ids) != k:
        return None, f"exactly {k} ids are needed, got {len(ids)}"
    bad = [i for i in ids if i not in shortlist]
    if bad:
        return None, f"ids {bad} are not in the list"
    return [int(i) for i in ids], ""


class Judge:
    """Loads the judge model on demand; `ask` runs one validated choice with retries."""

    def __init__(self, model_name: str, precision: str = "4bit", retries: int = 2):
        self.model_name, self.precision, self.retries = model_name, precision, retries
        self.model = self.tok = None
        self.n_mm = None
        self.costs = {"flops": 0.0, "tokens": 0, "gpu_s": 0.0, "load_s": 0.0}

    def load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from curiosity.compute import matmul_params

        t = time.time()
        kw = {"local_files_only": True, "attn_implementation": "sdpa"}
        if self.precision == "4bit":
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map="cuda", **kw)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, dtype=torch.bfloat16, **kw).cuda()
        self.model.eval()
        self.tok = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        if self.n_mm is None:  # 4-bit weights are packed: count from the config's shapes
            from accelerate import init_empty_weights
            from transformers import AutoConfig

            with init_empty_weights():
                meta = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(self.model_name))
            self.n_mm = matmul_params(meta)
        torch.cuda.synchronize()
        self.costs["load_s"] += time.time() - t

    def unload(self) -> None:
        t = time.time()
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        self.costs["load_s"] += time.time() - t

    @torch.no_grad()
    def generate(self, messages: list[dict]) -> str:
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True)
        ids = {k: v.cuda() for k, v in ids.items()}
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = self.model.generate(**ids, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                  pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        end.record()
        end.synchronize()
        n_in = ids["input_ids"].shape[1]
        gen = out[0, n_in:]
        self.costs["gpu_s"] += start.elapsed_time(end) / 1000.0
        self.costs["tokens"] += n_in + len(gen)
        self.costs["flops"] += 2.0 * self.n_mm * (n_in + len(gen))
        return self.tok.decode(gen, skip_special_tokens=True)

    def ask(self, prompt: str, shortlist: list[int], k: int) -> dict:
        """One validated choice. Returns picks (or None after all retries) and a log."""
        self.load()
        try:
            msgs = [{"role": "user", "content": prompt}]
            attempts = []
            for _ in range(self.retries + 1):
                reply = self.generate(msgs)
                picks, err = parse_picks(reply, shortlist, k)
                attempts.append({"reply": reply, "error": err})
                if picks is not None:
                    return {"picks": picks, "attempts": attempts}
                msgs += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"That answer is not valid: {err}. Reply again "
                          f'with JSON only, exactly {k} different ids from the list: {{"topics": [...]}}'}]
            return {"picks": None, "attempts": attempts}
        finally:
            self.unload()

    def pop_costs(self) -> dict:
        c = self.costs
        self.costs = {"flops": 0.0, "tokens": 0, "gpu_s": 0.0, "load_s": 0.0}
        return c
