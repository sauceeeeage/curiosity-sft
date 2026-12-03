import pytest
from transformers import AutoTokenizer

from curiosity.data.chat import IGNORE, prompt_ids, render, tokenize_chat

SFT = "allenai/OLMo-2-0425-1B-SFT"


@pytest.fixture(scope="module")
def tok():
    try:
        return AutoTokenizer.from_pretrained(SFT, local_files_only=True)
    except OSError:
        pytest.skip("SFT tokenizer not downloaded")


CONV = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hi there"},
    {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "  4\n\nDone."},
]


def test_render_matches_sft_template(tok):
    assert render(CONV) == tok.apply_chat_template(CONV, tokenize=False)
    assert render(CONV[:2], add_generation_prompt=True) == tok.apply_chat_template(
        CONV[:2], tokenize=False, add_generation_prompt=True
    )


def test_labels_cover_only_assistant_replies(tok):
    t = tokenize_chat(CONV, tok)
    assert len(t.input_ids) == len(t.labels)
    trained = [i for i, l in zip(t.input_ids, t.labels) if l != IGNORE]
    text = tok.decode(trained)
    assert text == "Hello!<|endoftext|>  4\n\nDone.<|endoftext|>"
    # decoding everything reproduces the rendered template
    assert tok.decode(t.input_ids) == render(CONV)


def test_prompt_is_prefix_of_training_sequence(tok):
    conv = CONV[1:3]
    p = prompt_ids(conv[:1], tok)
    t = tokenize_chat(conv, tok)
    assert t.input_ids[: len(p)] == p
    assert all(l == IGNORE for l in t.labels[: len(p)])
    assert all(l != IGNORE for l in t.labels[len(p):])
