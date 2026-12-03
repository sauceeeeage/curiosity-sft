import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

from curiosity.data.chat import IGNORE
from curiosity.train.batching import collate, pack_microbatches
from curiosity.train.losses import per_example_loss_sums, token_losses


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = Olmo2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
                      pad_token_id=0)
    return Olmo2ForCausalLM(cfg).float()


def fake_step(n=7, seed=1):
    g = torch.Generator().manual_seed(seed)
    seqs, labels = [], []
    for i in range(n):
        L = int(torch.randint(5, 30, (1,), generator=g))
        s = torch.randint(1, 50, (L,), generator=g).tolist()
        p = int(torch.randint(1, L - 1, (1,), generator=g))  # prompt length
        seqs.append(s)
        labels.append([IGNORE] * p + s[p:])
    return seqs, labels


def step_grads(model, seqs, labels, groups):
    """Gradient of (sum of token losses over the step) / (trained tokens in the step)."""
    model.zero_grad()
    n_step = sum(sum(1 for x in l[1:] if x != IGNORE) for l in labels)
    for grp in groups:
        ids, mask, lab = collate([seqs[i] for i in grp], [labels[i] for i in grp], 0, "cpu")
        losses, _ = token_losses(model, ids, mask, lab, chunk=8)
        (losses.sum() / n_step).backward()
    return [p.grad.clone() for p in model.parameters()]


def test_pack_respects_budget_and_covers_all():
    lengths = [5, 100, 30, 30, 7, 64, 200, 1]
    groups = pack_microbatches(lengths, max_tokens=200)
    assert sorted(i for g in groups for i in g) == list(range(len(lengths)))
    for g in groups:
        assert len(g) * max(lengths[i] for i in g) <= 200 or len(g) == 1


def test_gradient_independent_of_microbatch_split():
    model = tiny_model()
    seqs, labels = fake_step()
    one = step_grads(model, seqs, labels, [list(range(len(seqs)))])
    lengths = [len(s) for s in seqs]
    split = step_grads(model, seqs, labels, pack_microbatches(lengths, max_tokens=40))
    singles = step_grads(model, seqs, labels, [[i] for i in range(len(seqs))])
    assert len(pack_microbatches(lengths, max_tokens=40)) > 1
    for a, b, c in zip(one, split, singles):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
        assert torch.allclose(a, c, atol=1e-6, rtol=1e-5)


def test_token_losses_match_hf_loss():
    model = tiny_model()
    seqs, labels = fake_step(n=3)
    ids, mask, lab = collate(seqs, labels, 0, "cpu")
    with torch.no_grad():
        losses, rows = token_losses(model, ids, mask, lab, chunk=5)
        ref = model(input_ids=ids, attention_mask=mask, labels=lab).loss
        sums, counts = per_example_loss_sums(model, ids, mask, lab)
    assert torch.allclose(losses.mean(), ref, atol=1e-5)
    assert torch.allclose(sums.sum() / counts.sum(), ref, atol=1e-5)
    assert counts.tolist() == [sum(1 for x in l[1:] if x != IGNORE) for l in labels]
