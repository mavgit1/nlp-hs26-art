from art_nlp import followup as F
from art_nlp.data import Example, load_split, save_jsonl, split_name
from art_nlp.transformer import Config

EX = Example("Tim went out.", "He came home wet.", ("It rained.", "It was sunny."), 0)


def test_samples_are_fixed_and_do_not_overlap():
    assert (len(F.VAL_500), len(F.TEST_DESCRIBE), len(F.TEST_EVAL), len(F.TRAIN_5000)) == (500, 100, 1432, 5000)
    assert not set(F.VAL_500) & set(F.VAL_DESCRIBE)
    assert not set(F.TEST_DESCRIBE) & set(F.TEST_EVAL)  # no described test example is evaluated
    assert F.sample("test", 100) == F.TEST_DESCRIBE and set(F.TEST_ORDER_CHECK) <= set(range(F.SIZE["test"]))


def test_parse_choice():
    assert [F.parse_choice(t) for t in ("1", "2.", "**2**", " Answer: 1")] == [0, 1, 1, 0]
    assert [F.parse_choice(t) for t in ("", "1 or 2 cannot be determined", "Neither.")] == [-1, -1, -1]


def test_describe_prompt_shows_no_label():
    flipped = Example(EX.obs1, EX.obs2, EX.hyps, 1)
    assert F.describe_prompt([EX], [EX]) == F.describe_prompt([flipped], [flipped])


def test_rewrite_keeps_label_position():
    prompt = F.rewrite_prompt("Do it.", [(7, EX)])
    assert "id 7" in prompt and "Plausible middle: It rained." in prompt and "Implausible middle: It was sunny." in prompt
    second = Example(EX.obs1, EX.obs2, EX.hyps[::-1], 1)
    assert F.rewritten(EX, "good", "bad").hyps == ("good", "bad")
    assert F.rewritten(second, "good", "bad").hyps == ("bad", "good") and F.rewritten(second, "good", "bad").label == 1


def test_jsonl_files_load_like_splits(tmp_path):
    path = tmp_path / "some_set.jsonl"
    save_jsonl(path, [EX, EX], [3, 9])
    assert load_split(str(path)) == [EX, EX] and split_name(str(path)) == "some_set" and split_name("test") == "test"
    assert Config(train_data=str(path)).run_name().endswith("-some_set-s0")
    assert Config().run_name() == "pretrained-roberta-base-context-lr1e-05-e4-s0"  # names of old runs unchanged
