"""Micro-batching within one optimizer step.

Each step has ~64 examples. We sort them by length and group them into micro-batches
whose padded size (count × longest length) stays under a token budget, so little
compute is wasted on padding. Each micro-batch's summed token loss is divided by the
total number of trained tokens in the *whole step*, so the gradient is the same
however the step is split (see tests/test_batching.py).
"""

from __future__ import annotations

import torch

from curiosity.data.chat import IGNORE


def pack_microbatches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Group indices (sorted by length) so that len(group) * max length <= max_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    groups: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > max_tokens:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def collate(seqs: list[list[int]], labels: list[list[int]], pad_id: int, device="cuda"):
    """Right-pad to the longest sequence; returns input_ids, attention_mask, labels."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    lab = torch.full((len(seqs), width), IGNORE, dtype=torch.long)
    for r, (s, l) in enumerate(zip(seqs, labels)):
        ids[r, : len(s)] = torch.tensor(s)
        mask[r, : len(s)] = 1
        lab[r, : len(l)] = torch.tensor(l)
    return ids.to(device), mask.to(device), lab.to(device)
