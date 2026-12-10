"""Follow-up experiments, run after the final evaluation: fixed samples, prompts and parsing.

Nothing here feeds into the three models of Project 2. The rewrite experiment looks at test inputs
(never at test labels) on purpose, so its test numbers are a diagnostic, not a performance estimate.
"""
import random
import re
from pathlib import Path

from .data import Example

DATA = Path("followup/data")
SIZE = {"train": 16801, "validation": 1000, "test": 1532}


def sample(split: str, k: int, seed: int = 0, exclude=()) -> list[int]:
    """k fixed example positions of a split, sorted."""
    taken = set(exclude)
    return sorted(random.Random(seed).sample([i for i in range(SIZE[split]) if i not in taken], k))


VAL_500 = sample("validation", 500)  # validation subset for the API model and for the rewritten validation set
VAL_DESCRIBE = sample("validation", 100, exclude=VAL_500)  # shown to the model that describes the difference
TEST_DESCRIBE = sample("test", 100)  # test inputs shown to that model; excluded from TEST_EVAL
TEST_EVAL = [i for i in range(SIZE["test"]) if i not in set(TEST_DESCRIBE)]
TEST_ORDER_CHECK = sample("test", 200, seed=1)  # asked again with the hypotheses exchanged
TRAIN_5000 = sample("train", 5000)

DESCRIBE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["differences", "instructions"],
                   "properties": {"differences": {"type": "string"}, "instructions": {"type": "string"}}}
REWRITE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["pairs"],
    "properties": {"pairs": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "plausible", "implausible"],
        "properties": {"id": {"type": "integer"}, "plausible": {"type": "string"}, "implausible": {"type": "string"}}}}}}


def parse_choice(text: str) -> int:
    """0 or 1 for an answer of '1' or '2'; -1 if the text does not name exactly one of them."""
    start = re.match(r"\W*([12])\b(?!\s*(?:or|and|/))", text)  # "1 or 2 cannot be determined" is no answer
    if start:
        return int(start.group(1)) - 1
    named = set(re.findall(r"\b([12])\b", text))
    return int(named.pop()) - 1 if len(named) == 1 else -1


def unlabelled(ex: Example) -> str:
    return f"Beginning: {ex.obs1}\nEnding: {ex.obs2}\nMiddle A: {ex.hyps[0]}\nMiddle B: {ex.hyps[1]}"


def describe_prompt(first: list[Example], second: list[Example]) -> str:
    """Asks how the hypothesis pairs of two sets differ in the way they are written. No labels are shown."""
    block = lambda exs: "\n\n".join(f"[{n + 1}]\n{unlabelled(e)}" for n, e in enumerate(exs))
    return (
        "Below are two sets of items from a story-reasoning task. Each item has the beginning and the ending of a "
        "short story and two candidate middle sentences. One candidate is more plausible than the other; you are not "
        "told which.\n\n"
        f"<set_1>\n{block(first)}\n</set_1>\n\n<set_2>\n{block(second)}\n</set_2>\n\n"
        "First, describe concretely how the pairs of candidate middles in set 2 differ from those in set 1 in the way "
        "they are written: how the two candidates of a pair relate to each other, their length, wording and style, "
        "and how the less plausible one tends to be made. Describe the pairs, not the stories.\n\n"
        "Then write instructions for a writer who gets a set-1 item, knows which middle is the plausible one, and has "
        "to rewrite both middles so that the pair reads like a set-2 pair. The instructions must be general, must not "
        "quote any item, and must be at most 200 words.")


def rewrite_prompt(instructions: str, items: list[tuple[int, Example]]) -> str:
    """Asks for both hypotheses of each item rewritten in the described style; ids are positions in the split."""
    shown = "\n\n".join(
        f"id {i}\nBeginning: {e.obs1}\nEnding: {e.obs2}\nPlausible middle: {e.hyps[e.label]}\n"
        f"Implausible middle: {e.hyps[1 - e.label]}" for i, e in items)
    return (
        "You rewrite candidate middle sentences for a story-reasoning dataset. Each item has the beginning and the "
        "ending of a short story, a plausible middle and an implausible middle.\n\n"
        f"Rewrite both middles of every item following these instructions:\n\n<instructions>\n{instructions}\n"
        "</instructions>\n\n"
        "Rules that always hold:\n"
        "- The rewritten plausible middle must still explain how the story gets from its beginning to its ending.\n"
        "- The rewritten implausible middle must remain clearly less plausible than the plausible one, given the "
        "beginning and the ending.\n"
        "- Each middle is one natural English sentence. Do not change the beginning or the ending.\n\n"
        f"<items>\n{shown}\n</items>\n\n"
        "Return one entry per item, with the item's id.")


def rewritten(ex: Example, plausible: str, implausible: str) -> Example:
    """The example with both hypotheses replaced; the plausible one keeps its position."""
    hyps = (plausible, implausible) if ex.label == 0 else (implausible, plausible)
    return Example(ex.obs1, ex.obs2, hyps, ex.label)
