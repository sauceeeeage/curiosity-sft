"""Chat formatting and tokenization with assistant-only loss masks.

We use the chat template of `allenai/OLMo-2-0425-1B-SFT` (the Tulu template):

    <|endoftext|><|user|>\\n{user}\\n<|assistant|>\\n{assistant}<|endoftext|>

with `\\n` after the end-of-text token between turns, and `<|system|>\\n{system}\\n`
for system messages. The base model has no template, so we hardcode this one and a
unit test checks it matches the SFT tokenizer's template string.

Tokenization is done segment by segment: everything up to and including
`<|assistant|>\\n` is one segment (not trained on), and each assistant reply is its
own segment followed by the end-of-text token (both trained on). This matches
generation exactly: at inference the prompt ends with `<|assistant|>\\n` and the
model produces the reply tokens from there.
"""

from __future__ import annotations

from dataclasses import dataclass

IGNORE = -100


@dataclass
class Tokenized:
    input_ids: list[int]
    labels: list[int]  # IGNORE for non-assistant tokens

    @property
    def n_assistant_tokens(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE)


def _role_prefix(role: str) -> str:
    return f"<|{role}|>\n"


def render(messages: list[dict], add_generation_prompt: bool = False, bos: str = "<|endoftext|>",
           eos: str = "<|endoftext|>") -> str:
    """String form of the template (used for prompts and for the template test)."""
    out = [bos]
    for i, m in enumerate(messages):
        last = i == len(messages) - 1
        if m["role"] in ("system", "user"):
            out.append(_role_prefix(m["role"]) + m["content"] + "\n")
        elif m["role"] == "assistant":
            out.append(_role_prefix("assistant") + m["content"] + eos + ("" if last else "\n"))
        if last and add_generation_prompt:
            out.append(_role_prefix("assistant"))
    return "".join(out)


def tokenize_chat(messages: list[dict], tokenizer) -> Tokenized:
    """Token ids and labels; only assistant replies (plus their end token) are trained on."""
    bos_id, eos_id = tokenizer.bos_token_id, tokenizer.eos_token_id
    ids: list[int] = [bos_id]
    labels: list[int] = [IGNORE]
    pending = ""  # non-trained text waiting to be tokenized
    for m in messages:
        role = m["role"]
        if role in ("system", "user"):
            pending += _role_prefix(role) + m["content"] + "\n"
        elif role == "assistant":
            pending += _role_prefix("assistant")
            p = tokenizer(pending, add_special_tokens=False)["input_ids"]
            ids += p
            labels += [IGNORE] * len(p)
            a = tokenizer(m["content"], add_special_tokens=False)["input_ids"] + [eos_id]
            ids += a
            labels += a
            pending = "\n"
        else:
            raise ValueError(f"unknown role {role!r}")
    # trailing user text after the last assistant reply is dropped (nothing to train on)
    return Tokenized(ids, labels)


def prompt_ids(messages: list[dict], tokenizer, assistant_prefix: str = "") -> list[int]:
    """Token ids of a generation prompt (messages end with a user turn), optionally with
    the start of the assistant reply pre-filled (e.g. "Answer:" for OLMES-style GSM8K)."""
    text = render(messages, add_generation_prompt=True) + assistant_prefix
    body = text[len("<|endoftext|>"):]
    return [tokenizer.bos_token_id] + tokenizer(body, add_special_tokens=False)["input_ids"]
