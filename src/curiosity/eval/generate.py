"""Batched greedy generation with Hugging Face transformers."""

from __future__ import annotations

import time

import torch

from curiosity.data.chat import prompt_ids


def _trim_at_stop(text: str, stop: list[str]) -> str:
    cut = min((text.find(s) for s in stop if s in text), default=-1)
    return text[:cut] if cut >= 0 else text


@torch.no_grad()
def generate_ids(model, tokenizer, prompts: list[list[int]], max_new_tokens: int = 512,
                 batch_size: int = 32, stop: list[str] | None = None) -> tuple[list[str], dict]:
    """Greedy replies for prompts given as token ids. Prompts are sorted by length and
    left-padded per batch; replies end at the end-of-text token or the first stop string.
    Returns replies in input order and stats (token counts, seconds)."""
    device = next(model.parameters()).device
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    replies: list[str] = [""] * len(prompts)
    n_prompt = n_gen = 0
    extra = {"stop_strings": stop, "tokenizer": tokenizer} if stop else {}
    torch.cuda.synchronize()
    t0 = time.time()
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, i in enumerate(idx):
            p = prompts[i]
            ids[row, width - len(p):] = torch.tensor(p)
            mask[row, width - len(p):] = 1
        out = model.generate(
            input_ids=ids.to(device), attention_mask=mask.to(device), do_sample=False,
            max_new_tokens=max_new_tokens, eos_token_id=eos_id, pad_token_id=pad_id,
            use_cache=True, **extra,
        )
        gen = out[:, width:].cpu()
        for row, i in enumerate(idx):
            g = gen[row].tolist()
            if eos_id in g:
                g = g[: g.index(eos_id) + 1]
            else:
                g = [t for t in g if t != pad_id]
            n_gen += len(g)
            n_prompt += len(prompts[i])
            text = tokenizer.decode(g, skip_special_tokens=True)
            replies[i] = _trim_at_stop(text, stop) if stop else text
    torch.cuda.synchronize()
    secs = time.time() - t0
    return replies, {"n": len(prompts), "prompt_tokens": n_prompt, "generated_tokens": n_gen,
                     "seconds": secs, "gen_tokens_per_s": n_gen / max(secs, 1e-9)}


def generate_greedy(model, tokenizer, conversations: list[list[dict]], max_new_tokens: int = 512,
                    batch_size: int = 32) -> tuple[list[str], dict]:
    """Greedy replies for each conversation (each ends with a user turn)."""
    prompts = [prompt_ids(c, tokenizer) for c in conversations]
    return generate_ids(model, tokenizer, prompts, max_new_tokens, batch_size)
