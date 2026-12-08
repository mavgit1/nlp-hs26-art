import pytest
import torch
from transformers import AutoTokenizer, RobertaConfig, RobertaForMaskedLM

from art_nlp.data import Example
from art_nlp.transformer import ChoiceModel, collate, encode, one_cycle, sequence

EX = Example("Tim went out.", "He came home wet.", ("It rained.", "The sun was shining all day."), 0)


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("FacebookAI/roberta-base")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A tiny pretrained checkpoint without pooler and classifier, like roberta-base."""
    path = tmp_path_factory.mktemp("tiny")
    cfg = RobertaConfig(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=40)
    RobertaForMaskedLM(cfg).save_pretrained(path)
    return str(path)


def text(tok, ids):
    return tok.decode(ids)


def test_layouts(tok):
    assert text(tok, sequence(EX, EX.hyps[0], tok, "context")) == "<s>Tim went out. He came home wet.</s></s>It rained.</s>"
    assert text(tok, sequence(EX, EX.hyps[0], tok, "story")) == "<s>Tim went out.</s></s>It rained.</s>He came home wet.</s>"
    assert text(tok, sequence(EX, EX.hyps[1], tok, "story", hyp_only=True)) == "<s>The sun was shining all day.</s>"
    with pytest.raises(ValueError):
        sequence(EX, EX.hyps[0], tok, "other")


def test_no_silent_truncation(tok):
    long = Example("word " * 600, "", ("a", "b"), 0)
    with pytest.raises(ValueError):
        sequence(long, "a", tok, "context")


def test_collate_pads_and_masks(tok):
    batch = collate(encode([EX, EX], tok, "context"), tok)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    assert ids.shape == mask.shape and ids.shape[:2] == (2, 2)
    assert batch["label"].tolist() == [0, 0]
    assert ((ids == tok.pad_token_id) == (mask == 0)).all()  # exactly the padding is masked
    assert mask[:, 1].all() and not mask[:, 0].all()  # the longer hypothesis sets the length


def test_same_architecture_for_both_models(checkpoint):
    scratch, pretrained = ChoiceModel(checkpoint, False), ChoiceModel(checkpoint, True)
    shapes = lambda m: {n: p.shape for n, p in m.named_parameters()}
    assert shapes(scratch) == shapes(pretrained)
    arch = lambda m: {k: v for k, v in m.net.config.to_dict().items() if k not in ("architectures", "dtype")}
    assert arch(scratch) == arch(pretrained)
    emb = "net.roberta.embeddings.word_embeddings.weight"
    assert not torch.equal(scratch.state_dict()[emb], pretrained.state_dict()[emb])  # only the weights differ


def test_param_groups(checkpoint):
    pretrained = ChoiceModel(checkpoint, True)
    assert pretrained.new == {"roberta.pooler.dense.weight", "roberta.pooler.dense.bias",
                              "classifier.weight", "classifier.bias"}
    body, head = pretrained.param_groups(1e-5, 10)
    assert (body["lr"], head["lr"]) == (1e-5, 1e-4)
    count = lambda g: sum(p.numel() for p in g["params"])
    assert count(body) + count(head) == sum(p.numel() for p in pretrained.parameters())
    assert count(head) == 16 * 16 + 16 + 16 + 1
    (single,) = ChoiceModel(checkpoint, False).param_groups(1e-4, 10)  # random init: one rate for all
    assert single["lr"] == 1e-4


def test_scores_do_not_depend_on_hypothesis_order(checkpoint):
    model = ChoiceModel(checkpoint, False).eval()
    ids = torch.randint(3, 50, (4, 2, 9))
    mask = torch.ones_like(ids)
    out = model(ids, mask)
    assert out.shape == (4, 2)
    assert torch.allclose(model(ids.flip(1), mask), out.flip(1), atol=1e-5)


def test_one_cycle_schedule():
    opt = torch.optim.AdamW([{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 1e-5},
                             {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 1e-4}])
    sched = one_cycle(opt, total_steps=100, warmup=0.1)
    lrs = []
    for _ in range(100):
        lrs.append(sched.get_last_lr())
        opt.step()
        sched.step()
    body, head = zip(*lrs)
    assert body[0] == pytest.approx(1e-7) and max(body) == pytest.approx(1e-5)  # start = peak / 100
    assert body.index(max(body)) == 9  # peak after 10 % of the steps
    assert body[-1] < 1e-8  # decays towards peak / 10000
    assert all(h == pytest.approx(10 * b) for b, h in zip(body, head))  # head stays at 10x
