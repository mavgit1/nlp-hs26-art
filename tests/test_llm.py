import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from art_nlp.data import Example
from art_nlp.llm import (VERDICTS, Config, answer_ids, hypothesis_scores, messages, messages_each, parse_answer,
                         pick_shots, question, render, score, shown_label, statement)

EX = Example("Tim went out.", "He came home wet.", ("It rained.", "It was sunny."), 0)


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(Config().checkpoint, padding_side="left")


def test_question_shows_story_and_numbered_hypotheses():
    q = question(EX, Config())
    assert q.startswith("Beginning: Tim went out.\nEnding: He came home wet.\n\n")
    assert "\n1: It rained.\n2: It was sunny.\n\n" in q and q.endswith("Answer with 1 or 2 only.")


def test_probes_change_only_what_they_should():
    hidden = question(EX, Config(hyp_only=True))
    assert "Tim" not in hidden and "wet" not in hidden and "1: It rained." in hidden
    swapped = Config(swap=True)
    assert "1: It was sunny.\n2: It rained." in question(EX, swapped)
    assert (shown_label(EX, Config()), shown_label(EX, swapped)) == (0, 1)  # the gold position moves along
    assert "Answer: 1" in question(EX, Config(cot=True))


def test_pick_shots_is_seeded_and_balanced():
    train = [Example("a", "b", ("c", "d"), i % 3 == 0) for i in range(60)]
    picked = pick_shots(train, 4, seed=1)
    assert picked == pick_shots(train, 4, seed=1) and picked != pick_shots(train, 4, seed=2)
    assert len(set(picked)) == 4 and sorted(int(train[i].label) for i in picked) == [0, 0, 1, 1]
    assert pick_shots(train, 0, seed=1) == []


def test_messages_put_solved_examples_before_the_question():
    shot = Example("o1", "o2", ("h1", "h2"), 1)
    chat = messages(EX, [shot], Config(shots=1))
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "user"]
    assert chat[2]["content"] == "2" and chat[3]["content"] == question(EX, Config(shots=1))


def test_parse_answer():
    assert parse_answer("Rain makes you wet. Answer: 1") == 0
    assert parse_answer("Answer: 1 ... no, wait. Answer:2") == 1  # the last one counts
    assert parse_answer("I think it is the first.") == -1


def test_prompt_is_the_same_every_day(tok):
    text = tok.apply_chat_template(messages(EX, [], Config()), tokenize=False, add_generation_prompt=True)
    assert "date" not in text.lower() and text.endswith("<|assistant_start|>")


def test_render_leaves_the_frozen_prompt_unchanged(tok):
    chat = messages(EX, [], Config())  # the thinking switch must not alter a template that has no thinking mode
    assert render(tok, chat) == tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


@pytest.fixture(scope="module")
def model(tok):
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)).eval()


def test_each_mode_asks_about_one_hypothesis(tok):
    assert len(answer_ids(tok, VERDICTS)) == 2
    text = statement(EX, EX.hyps[1], Config(mode="each"))
    assert "Middle: It was sunny." in text and "It rained." not in text and text.endswith("Answer with Yes or No only.")
    assert "Tim" not in statement(EX, EX.hyps[1], Config(mode="each", hyp_only=True))
    shot = Example("o1", "o2", ("good", "bad"), 0)
    chat = messages_each(EX, EX.hyps[0], [shot, shot], Config(mode="each", shots=2))
    assert [m["content"] for m in chat if m["role"] == "assistant"] == ["Yes", "No", "No", "Yes"]
    assert "Middle: good" in chat[1]["content"] and "Middle: bad" in chat[3]["content"]


def test_swap_leaves_solved_examples_alone():
    shot = Example("o1", "o2", ("good", "bad"), 0)
    plain, swapped = (messages(EX, [shot], Config(shots=1, swap=s)) for s in (False, True))
    assert plain[:-1] == swapped[:-1]  # same solved example, same answer
    assert "1: It rained." in plain[-1]["content"] and "2: It rained." in swapped[-1]["content"]


def test_scores_that_cannot_prefer_a_position(tok, model):
    data = [EX, Example("A dog barked.", "The cat ran.", ("It was loud.", "It was quiet."), 1)]
    shot = Example("o1", "o2", ("good", "bad"), 1)
    for cfg in (Config(mode="each"), Config(both_orders=True), Config(both_orders=True, shots=1)):
        shots = [shot] * cfg.shots
        shown, _, _, once = hypothesis_scores(model, tok, data, shots, cfg)
        swapped, _, _, _ = hypothesis_scores(model, tok, data, shots, Config(**{**cfg.__dict__, "swap": True}))
        assert (once is None) == (cfg.mode == "each")  # the first pass is kept when both orders are asked
        assert torch.allclose(shown, swapped.flip(1), atol=1e-4)  # each hypothesis keeps its score


def test_score_reads_the_answer_slot_despite_padding(tok, model):
    assert len(answer_ids(tok)) == 2
    short, long = "Is it 1 or 2?", "Here is a much longer question. " * 5 + "Is it 1 or 2?"
    alone, _ = score(model, tok, [short], batch_size=1)
    batched, mass = score(model, tok, [short, long], batch_size=2)
    assert batched.shape == (2, 2) and ((mass > 0) & (mass < 1)).all()
    assert torch.allclose(alone[0], batched[0], atol=1e-4)  # padding must not change the scores
