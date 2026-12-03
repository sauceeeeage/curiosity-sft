"""Batched greedy generation with Hugging Face transformers."""

from __future__ import annotations

import time

import torch

from curiosity.data.chat import prompt_ids


@torch.no_grad()
def generate_greedy(model, tokenizer, conversations: list[list[dict]], max_new_tokens: int = 512,
                    batch_size: int = 32) -> tuple[list[str], dict]:
    """Greedy replies for each conversation (each ends with a user turn).

    Prompts are sorted by length and left-padded per batch. Returns the replies (in input
    order) and stats: prompt/generated token counts and wall-clock seconds.
    """
    device = next(model.parameters()).device
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    prompts = [prompt_ids(c, tokenizer) for c in conversations]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    replies: list[str] = [""] * len(prompts)
    n_prompt = n_gen = 0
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
            max_new_tokens=max_new_tokens, eos_token_id=eos_id, pad_token_id=pad_id, use_cache=True,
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
            replies[i] = tokenizer.decode(g, skip_special_tokens=True)
    torch.cuda.synchronize()
    secs = time.time() - t0
    return replies, {"n": len(prompts), "prompt_tokens": n_prompt, "generated_tokens": n_gen,
                     "seconds": secs, "gen_tokens_per_s": n_gen / secs}
