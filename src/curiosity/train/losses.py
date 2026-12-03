"""Per-token losses on assistant tokens only, memory-efficiently.

The vocabulary has ~100k entries, so full logits for a 16×1024 micro-batch would take
~6.5 GB in fp32. We instead (1) run the decoder to get hidden states, (2) keep only
the positions whose next token is an assistant token, and (3) apply the output layer
and cross-entropy in chunks. During training each chunk is checkpointed, so only one
chunk's logits are alive at a time (the output layer is recomputed in backward).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from curiosity.data.chat import IGNORE

CE_CHUNK = 4096


def causal_lm_parts(model):
    """(decoder, lm_head) for a plain HF causal LM or a PEFT-wrapped one."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head


def _ce(head, hs, tgt):
    return F.cross_entropy(head(hs).float(), tgt, reduction="none")


def token_losses(model, input_ids, attention_mask, labels, chunk: int = CE_CHUNK):
    """Loss for every trained token, and the row (example) each token belongs to.

    Returns (losses [M], rows [M]) where M = number of positions with a label.
    """
    decoder, head = causal_lm_parts(model)
    h = decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    tgt = labels[:, 1:]
    mask = tgt != IGNORE
    hs = h[:, :-1][mask]
    t = tgt[mask]
    rows = torch.nonzero(mask, as_tuple=True)[0]
    out = []
    for s in range(0, hs.shape[0], chunk):
        if torch.is_grad_enabled():
            out.append(checkpoint(_ce, head, hs[s:s + chunk], t[s:s + chunk], use_reentrant=False))
        else:
            out.append(_ce(head, hs[s:s + chunk], t[s:s + chunk]))
    losses = torch.cat(out) if out else hs.new_zeros(0, dtype=torch.float32)
    return losses, rows


def per_example_loss_sums(model, input_ids, attention_mask, labels):
    """(sum of token losses, number of trained tokens) per example, as float tensors.

    Sums are taken over a padded [batch, positions] matrix rather than with index_add_,
    whose atomic adds on GPU are not deterministic."""
    losses, _ = token_losses(model, input_ids, attention_mask, labels)
    mask = labels[:, 1:] != IGNORE
    full = torch.zeros(mask.shape, dtype=losses.dtype, device=losses.device)
    full[mask] = losses
    return full.sum(dim=1), mask.sum(dim=1).to(losses.dtype)
