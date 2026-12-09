import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from art_nlp.data import Example
from art_nlp.llm import Config, answer_ids, messages, parse_answer, pick_shots, question, score, shown_label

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


def test_score_reads_the_answer_slot_despite_padding(tok):
    assert len(answer_ids(tok)) == 2
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)).eval()
    short, long = "Is it 1 or 2?", "Here is a much longer question. " * 5 + "Is it 1 or 2?"
    alone, _ = score(model, tok, [short], batch_size=1)
    batched, mass = score(model, tok, [short, long], batch_size=2)
    assert batched.shape == (2, 2) and ((mass > 0) & (mass < 1)).all()
    assert torch.allclose(alone[0], batched[0], atol=1e-4)  # padding must not change the scores
