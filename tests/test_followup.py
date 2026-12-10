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


RATES = {"error": 0.0, "lowercase_start": 0.0, "no_final_mark": 0.0}


def test_tag_prompt_shows_no_label_and_no_example():
    flipped = Example(EX.obs1, EX.obs2, EX.hyps, 1)
    assert F.tag_prompt([(3, EX)]) == F.tag_prompt([(3, flipped)])
    assert all(name in F.tag_prompt([(3, EX)]) for name in F.TYPES)


def test_assignments_are_fixed_and_independent_of_the_label():
    weights, lengths = {"off_path": 0.5, "vague": 0.2, "negation": 0.2, "substitution": 0.1}, [5, 8, 12]
    words, tasks = F.assignments("train_5000-7", weights, lengths)
    assert (words, tasks) == F.assignments("train_5000-7", weights, lengths)  # the key decides, nothing else
    assert len(tasks) == F.CANDIDATES == len({kind for kind, _ in tasks}) and words in lengths
    prompt = F.candidates_prompt([(7, EX, words, tasks)])
    assert f"about {words} words" in prompt and "Plausible middle: It rained." in prompt and "It was sunny" not in prompt


def test_noise_is_fixed_by_its_key_and_off_at_rate_zero():
    text = "Tim quickly walked home through the rain."
    assert F.noisy(text, "k", RATES) == text
    assert F.noisy(text, "k", RATES | {"lowercase_start": 1.0, "no_final_mark": 1.0}) == text[0].lower() + text[1:-1]
    changed = F.noisy(text, "k", RATES | {"error": 1.0})
    assert changed != text and changed == F.noisy(text, "k", RATES | {"error": 1.0})
    assert F.surface_rates([Example("a", "b", ("it rained", "It was sunny."), 0)]) == {
        "lowercase_start": 0.5, "no_final_mark": 0.5}


def test_candidate_pairs_share_the_plausible_sentence_and_keep_the_label():
    second = Example(EX.obs1, EX.obs2, EX.hyps[::-1], 1)
    pairs = F.candidate_pairs(second, "It poured.", ["He swam.", "He slept.", "He ran."], "key", RATES)
    assert [p.hyps for p in pairs] == [("He swam.", "It poured."), ("He slept.", "It poured."), ("He ran.", "It poured.")]
    assert all(p.label == 1 for p in pairs)


def test_hardest_keeps_one_pair_per_story():
    pairs = F.candidate_pairs(EX, "It poured.", ["He swam.", "He slept.", "He ran."], "key", RATES) * 2
    chosen, ids, which = F.hardest(pairs, [4, 4, 4, 9, 9, 9], [0.9, 0.2, 0.6, 0.1, 0.8, 0.7])
    assert ids == [4, 9] and which == [1, 0] and [c.hyps[1] for c in chosen] == ["He slept.", "He swam."]
