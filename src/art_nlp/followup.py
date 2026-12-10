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


# ---- Second attempt: candidates per story, described in linguistic terms, selected by a model ----

TYPES = {  # how a less plausible middle fails
    "negation": "the plausible sentence with its polarity reversed: a negation added or removed, or one word "
                "replaced by its antonym",
    "substitution": "the frame of the plausible sentence with one constituent (a participant, an object, a place "
                    "or the verb) replaced by another",
    "contradicts_ending": "an independently worded event whose outcome is incompatible with the ending",
    "contradicts_beginning": "an independently worded event that is incompatible with the beginning",
    "off_path": "an independently worded event that is coherent with the beginning and ordinary in itself, but "
                "does not bring about a specific element of the ending",
    "role_or_order": "the right event with the roles of the participants exchanged or the order of events reversed",
    "vague": "a statement compatible with the beginning and the ending that is too unspecific to explain the ending",
}
DEFINITIONS = "\n".join(f"- {name}: {text}" for name, text in TYPES.items())
TAG_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["id", "less_plausible", "type", "odd_alone", "error_a", "error_b"],
        "properties": {"id": {"type": "integer"}, "less_plausible": {"type": "string", "enum": ["A", "B", "unclear"]},
                       "type": {"type": "string", "enum": [*TYPES, "unclear"]}, "odd_alone": {"type": "boolean"},
                       "error_a": {"type": "boolean"}, "error_b": {"type": "boolean"}}}}}}
CANDIDATE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "plausible", "distractors"],
        "properties": {"id": {"type": "integer"}, "plausible": {"type": "string"},
                       "distractors": {"type": "array", "items": {"type": "string"}}}}}}}
CANDIDATES = 3  # distractors written per story; a model then picks the one it finds hardest


def tag_prompt(items: list[tuple[int, Example]]) -> str:
    """Asks which middle is less plausible and how it fails. No labels are shown."""
    shown = "\n\n".join(f"id {i}\n{unlabelled(e)}" for i, e in items)
    return (
        "Each item below has the beginning and the ending of a short story and two candidate middle sentences. "
        "For every item decide which middle is less plausible (A, B, or unclear if you cannot tell), and classify "
        f"how the less plausible one fails:\n{DEFINITIONS}\n- unclear: none of these, or both middles are about "
        "equally plausible\n\n"
        "Also report: odd_alone, whether the less plausible middle is implausible or absurd even when read without "
        "the story; error_a and error_b, whether middle A and middle B contain a spelling or grammar error.\n\n"
        f"<items>\n{shown}\n</items>")


def assignments(key: str, type_weights: dict[str, float], lengths: list[int]) -> tuple[int, list[tuple[str, int]]]:
    """Fixed random writing assignment for one story: words of the plausible sentence, then (type, words) per
    distractor. Lengths are drawn independently, so which sentence is longer cannot depend on the label."""
    rng, left, kinds = random.Random(key), dict(type_weights), []
    for _ in range(CANDIDATES):  # weighted, without repeating a type
        kinds.append(rng.choices(list(left), weights=list(left.values()))[0])
        del left[kinds[-1]]
    return rng.choice(lengths), [(kind, rng.choice(lengths)) for kind in kinds]


def candidates_prompt(items: list[tuple[int, Example, int, list[tuple[str, int]]]]) -> str:
    """Asks for a reworded plausible middle and one distractor per assignment. Contains no solved example."""
    def show(i, e, words, tasks):
        tasks = "\n".join(f"Distractor {n + 1}: {kind}, about {w} words" for n, (kind, w) in enumerate(tasks))
        return (f"id {i}\nBeginning: {e.obs1}\nEnding: {e.obs2}\nPlausible middle: {e.hyps[e.label]}\n"
                f"Your plausible sentence: about {words} words\n{tasks}")
    return (
        "You write candidate middle sentences for a story-reasoning dataset. Each item has the beginning and the "
        "ending of a short story, a plausible middle written by a crowd worker, and writing assignments.\n\n"
        "For every item write:\n"
        "- plausible: a sentence with the same role as the given plausible middle (it explains how the story gets "
        "from the beginning to the ending), worded independently of it.\n"
        "- distractors: one sentence per assignment, in order. A distractor is a middle that is less plausible than "
        "your plausible sentence, given the beginning and the ending. Its assignment names how it fails:\n"
        f"{DEFINITIONS}\n\n"
        "Requirements for every sentence:\n"
        "- Register of a crowd worker typing quickly: everyday vocabulary, one or two simple declarative clauses, "
        "past tense, no figurative language, no adverbs of manner or evaluation.\n"
        "- Refer to people as the story does, by name or pronoun.\n"
        "- Stay within two words of the assigned length.\n"
        "- Read without the story, a distractor must be as ordinary as the plausible sentence: no absurd or "
        "impossible content, no added negation words, and no more negative or emotional vocabulary than the "
        "plausible sentence has. Only negation and substitution distractors may share the syntactic frame of the "
        "plausible sentence.\n"
        "- The plausible sentence must not be more specific, more detailed or more vivid than the distractors.\n"
        "- The plausible sentence explains the ending through an inference the reader has to make. It does not "
        "repeat content words of the ending.\n"
        "- A distractor is tempting: a careless reader would accept it. It stays on the topic of the story and may "
        "reuse content words of the beginning or the ending, so that on the surface it is at least as closely "
        "associated with the ending as the plausible sentence is.\n\n"
        f"<items>\n{chr(10).join(chr(10) + show(*item) for item in items)}\n</items>")


def noisy(text: str, key: str, rates: dict[str, float]) -> str:
    """Surface errors added by script at fixed rates. The label is not an input, so errors cannot depend on it."""
    rng, words = random.Random(key), text.split()
    if rng.random() < rates["error"] and len(words) > 3:
        long_words = [n for n, w in enumerate(words) if len(w) > 4 and w.isalpha()]
        if long_words and rng.random() < 0.5:  # exchange two neighbouring letters inside a word
            n = rng.choice(long_words); k = rng.randrange(1, len(words[n]) - 2)
            words[n] = words[n][:k] + words[n][k + 1] + words[n][k] + words[n][k + 2:]
        else:  # drop one word that is not the first
            del words[rng.randrange(1, len(words))]
    text = " ".join(words)
    if rng.random() < rates["lowercase_start"]:
        text = text[:1].lower() + text[1:]
    if rng.random() < rates["no_final_mark"]:
        text = text.rstrip(".!?")
    return text


def surface_rates(examples: list[Example]) -> dict[str, float]:
    """Countable surface properties of hypotheses: share starting in lowercase and share without a final mark."""
    hyps = [h.strip() for e in examples for h in e.hyps]
    return {"lowercase_start": sum(h[:1].islower() for h in hyps) / len(hyps),
            "no_final_mark": sum(h[-1:] not in ".!?" for h in hyps) / len(hyps)}


def candidate_pairs(ex: Example, plausible: str, distractors: list[str], key: str, rates: dict) -> list[Example]:
    """One example per distractor, sharing the plausible sentence; script noise applied to every sentence."""
    good = noisy(plausible, f"{key}-plausible", rates)
    return [rewritten(ex, good, noisy(d, f"{key}-{n}", rates)) for n, d in enumerate(distractors)]


def hardest(examples: list[Example], stories: list[int], gold: list[float]) -> tuple[list[Example], list[int], list[int]]:
    """Per story the pair whose gold hypothesis got the lowest probability from the adversary.
    Returns the chosen pairs, their story ids, and which candidate of the story each one was."""
    best = {}
    for n, story in enumerate(stories):
        if story not in best or gold[n] < gold[best[story]]:
            best[story] = n
    return [examples[n] for n in best.values()], list(best), [n - stories.index(s) for s, n in best.items()]
