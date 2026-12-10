"""Follow-up, second attempt at the oracle experiment: candidates by Claude, selection by a model.

As the first attempt it looks at 100 test inputs (no labels), so its test numbers are a diagnostic.
Differences: the target is described in linguistic terms (distractor types) and measured rates, not in
free text; lengths and types are assigned at random per story; surface errors are added by script;
three distractors are written per story and followup/adversary.py keeps the one a model finds hardest.

  tag      Claude classifies the less plausible middle of 100 validation and 100 test pairs -> data/types.json
  pilot    candidates for the first stories, directly -> artifacts/followup/candidates_pilot.json
  submit   candidates for the 5 000 train and 500 validation stories, as a batch
  collect  -> data/candidates.json
  check-submit, check-collect   measure (not enforce) label quality: Claude Fable 5.2 answers the frozen
           question in both orders for a sample of pilot candidates or of the selected pairs
"""
import argparse
import json
from collections import Counter

import api

from art_nlp import followup as F
from art_nlp.data import load_split
from art_nlp.llm import SYSTEM, Config, question

MODEL = "claude-opus-5-5"
TYPES, CANDIDATES = F.DATA / "types.json", F.DATA / "candidates.json"
SETS = (("train", "train_5000", F.TRAIN_5000), ("validation", "val_500", F.VAL_500))
GROUP = 20


def request(prompt: str, schema: dict, effort: str) -> dict:
    return {"model": MODEL, "max_tokens": 16000, "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}}}


def summarise(tags: list[dict], examples: list) -> dict:
    """Shares of distractor types and of surface properties in one set of tagged pairs."""
    kinds = Counter(t["type"] for t in tags)
    return {"n": len(tags), "types": {k: kinds[k] / len(tags) for k in [*F.TYPES, "unclear"]},
            "odd_alone": sum(t["odd_alone"] for t in tags) / len(tags),
            "error": sum(t["error_a"] + t["error_b"] for t in tags) / (2 * len(tags)),
            "lengths": sorted(len(h.split()) for e in examples for h in e.hyps), **F.surface_rates(examples)}


def target() -> tuple[dict, list[int], dict]:
    """What the candidates should look like, measured on the 100 described test pairs."""
    test = json.loads(TYPES.read_text())["test"]
    weights = {k: v for k, v in test["types"].items() if k in F.TYPES and v > 0}
    return weights, test["lengths"], {k: test[k] for k in ("error", "lowercase_start", "no_final_mark")}


def jobs(effort: str) -> dict:
    """One request per group of GROUP stories."""
    weights, lengths, _ = target()
    out = {}
    for split, name, ids in SETS:
        data = load_split(split)
        for g in range(0, len(ids), GROUP):
            items = [(i, data[i], *F.assignments(f"{name}-{i}", weights, lengths)) for i in ids[g:g + GROUP]]
            out[f"{name}-{g // GROUP}"] = request(F.candidates_prompt(items), F.CANDIDATE_SCHEMA, effort)
    return out


def candidates(messages: dict) -> dict:
    """{set name: {id: {plausible, distractors}}}; incomplete answers are skipped."""
    found = {name: {} for _, name, _ in SETS}
    for key, message in messages.items():
        try:
            for item in json.loads(api.text_of(message))["items"]:
                if item["plausible"].strip() and len(item["distractors"]) == F.CANDIDATES and all(item["distractors"]):
                    found[key.rsplit("-", 1)[0]][str(item["id"])] = {
                        "plausible": item["plausible"].strip(), "distractors": [d.strip() for d in item["distractors"]]}
        except (json.JSONDecodeError, KeyError, TypeError):
            print("unreadable answer:", key)
    return found


def sample(source: str, n: int) -> tuple[list, list[str]]:
    """Pairs to check and a tag for each: the distractor type (pilot) or 'selected'."""
    if source == "v2":
        return load_split(str(F.DATA / "train_5000_v2.jsonl"))[:n], ["selected"] * n
    from adversary import pairs_of  # needs torch; only for the pilot
    pilot = json.loads((api.STATE / "candidates_pilot.json").read_text())["train_5000"]
    ids = [i for i in F.TRAIN_5000 if str(i) in pilot][:n // F.CANDIDATES]
    weights, lengths, _ = target()
    kinds = [kind for i in ids for kind, _ in F.assignments(f"train_5000-{i}", weights, lengths)[1]]
    return pairs_of(pilot, "train_5000", load_split("train"), ids)[0], kinds


def verdicts(examples: list, messages: dict) -> list[str]:
    """agrees: the gold hypothesis is chosen in both orders; disagrees: the other one in both; else unstable."""
    out = []
    for n, ex in enumerate(examples):
        picks = [F.parse_choice(api.text_of(messages[f"{n}-{swap}"])) if f"{n}-{swap}" in messages else -1
                 for swap in (0, 1)]
        chosen = {picks[0], 1 - picks[1]} if min(picks) >= 0 else set()  # exchanged: position 1 is hypothesis 2
        out.append("agrees" if chosen == {ex.label} else "disagrees" if chosen == {1 - ex.label} else "unstable")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["tag", "pilot", "submit", "collect", "check-submit", "check-collect"])
    p.add_argument("--source", default="pilot", choices=["pilot", "v2"])
    p.add_argument("--n", type=int, default=150, help="check: number of pairs")
    p.add_argument("--effort", default="medium")
    p.add_argument("--groups", type=int, default=10, help="pilot: number of groups of 20 stories")
    args = p.parse_args()
    if args.step == "tag":
        sets = {"validation": (load_split("validation"), F.VAL_DESCRIBE), "test": (load_split("test"), F.TEST_DESCRIBE)}
        got = api.direct({name: request(F.tag_prompt([(i, data[i]) for i in ids]), F.TAG_SCHEMA, "high")
                          for name, (data, ids) in sets.items()})
        result = {name: summarise(json.loads(api.text_of(got[name]))["items"], [data[i] for i in ids])
                  for name, (data, ids) in sets.items()}
        TYPES.write_text(json.dumps(result, indent=1) + "\n")
        print(api.cost(MODEL, [m.usage for m in got.values()], batch=False))
        for name, r in result.items():
            print(name, {k: round(v, 2) for k, v in r["types"].items()},
                  {k: round(r[k], 3) for k in ("odd_alone", "error", "lowercase_start", "no_final_mark")})
    elif args.step == "pilot":
        every = jobs(args.effort)
        some = dict(list(every.items())[:args.groups])
        got = api.direct(some)
        use = api.cost(MODEL, [m.usage for m in got.values()], batch=False)
        print(f"effort {args.effort}: {use}; full job: {len(every)} requests, "
              f"about ${use['cost_usd'] / len(some) * len(every) / 2:.2f} as a batch")
        api.STATE.mkdir(parents=True, exist_ok=True)
        (api.STATE / "candidates_pilot.json").write_text(json.dumps(candidates(got), ensure_ascii=False, indent=0))
    elif args.step == "submit":
        every = jobs(args.effort)
        print("batch", api.submit(f"candidates-{args.effort}", every), len(every), "requests")
    elif args.step.startswith("check"):
        examples, kinds = sample(args.source, args.n)
        if args.step == "check-submit":
            every = {f"{n}-{swap}": {"model": "claude-fable-5-2", "max_tokens": 4096, "system": SYSTEM,
                                     "output_config": {"effort": "high"},
                                     "messages": [{"role": "user", "content": question(ex, Config(swap=bool(swap)))}]}
                     for n, ex in enumerate(examples) for swap in (0, 1)}
            print("batch", api.submit(f"check-{args.source}", every), len(every), "requests")
        elif (messages := api.collect(f"check-{args.source}")) is not None:
            result = verdicts(examples, messages)
            table = {kind: dict(Counter(v for v, k in zip(result, kinds) if k == kind)) for kind in sorted(set(kinds))}
            summary = {"pairs": len(result), "share": {v: result.count(v) / len(result) for v in set(result)},
                       "by_kind": table, **api.cost("claude-fable-5-2", [m.usage for m in messages.values()], True)}
            (F.DATA / f"label_check_{args.source}.json").write_text(json.dumps(summary, indent=1) + "\n")
            print(json.dumps(summary, indent=1))
    else:
        messages = api.collect(f"candidates-{args.effort}")
        if messages is not None:
            print(api.cost(MODEL, [m.usage for m in messages.values()], batch=True))
            found = candidates(messages)
            CANDIDATES.write_text(json.dumps(found, ensure_ascii=False, indent=0) + "\n")
            print({name: len(items) for name, items in found.items()})
