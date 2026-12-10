"""Follow-up, oracle experiment: rewrite train pairs so that they read like test pairs.

Deliberately uses test inputs (100 pairs, no labels) to describe how test pairs are written. Its
test numbers are therefore a diagnostic of the validation-to-test gap, not a result of the project;
they are computed on the other 1 432 test examples only.

  describe  one call: how do 100 test pairs differ from 100 validation pairs -> data/style.json
  pilot     rewrite a few groups directly, print token use and the projected cost
  submit    rewrite the fixed 5 000 train pairs and 500 validation pairs as a batch
  collect   save the rewritten hypotheses to data/rewrites.json (the only generated text kept in git)
  build     write data/{train_5000,val_500}_{original,rewritten}.jsonl and data/test_eval.jsonl from it
"""
import argparse
import json

import api

from art_nlp import followup as F
from art_nlp.data import load_split, save_jsonl

MODEL = "claude-opus-5-5"
STYLE, REWRITES = F.DATA / "style.json", F.DATA / "rewrites.json"
SETS = (("train", "train_5000", F.TRAIN_5000), ("validation", "val_500", F.VAL_500))
GROUP = 20


def request(prompt: str, schema: dict, effort: str) -> dict:
    return {"model": MODEL, "max_tokens": 16000, "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}}}


def jobs(effort: str) -> dict:
    """One request per group of GROUP pairs."""
    instructions, out = json.loads(STYLE.read_text())["instructions"], {}
    for split, name, ids in SETS:
        data = load_split(split)
        for g in range(0, len(ids), GROUP):
            items = [(i, data[i]) for i in ids[g:g + GROUP]]
            out[f"{name}-{g // GROUP}"] = request(F.rewrite_prompt(instructions, items), F.REWRITE_SCHEMA, effort)
    return out


def pairs(messages: dict) -> dict:
    """{(set name, id): (plausible, implausible)} from the answers; malformed answers are skipped."""
    found = {}
    for key, message in messages.items():
        try:
            for p in json.loads(api.text_of(message))["pairs"]:
                found[(key.rsplit("-", 1)[0], p["id"])] = (p["plausible"].strip(), p["implausible"].strip())
        except (json.JSONDecodeError, KeyError, TypeError):
            print("unreadable answer:", key)
    return found


def write(found: dict) -> None:
    """Original and rewritten files hold the same examples: those for which a rewrite came back."""
    for split, name, ids in SETS:
        data = load_split(split)
        kept = [i for i in ids if (name, i) in found and all(found[(name, i)])]
        save_jsonl(F.DATA / f"{name}_original.jsonl", [data[i] for i in kept], kept)
        save_jsonl(F.DATA / f"{name}_rewritten.jsonl", [F.rewritten(data[i], *found[(name, i)]) for i in kept], kept)
        print(f"{name}: {len(kept)} of {len(ids)} pairs rewritten")
    test = load_split("test")
    save_jsonl(F.DATA / "test_eval.jsonl", [test[i] for i in F.TEST_EVAL], F.TEST_EVAL)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["describe", "pilot", "submit", "collect", "build"])
    p.add_argument("--effort", default="medium")
    p.add_argument("--groups", type=int, default=3, help="pilot: number of groups")
    args = p.parse_args()
    if args.step == "describe":
        val, test = load_split("validation"), load_split("test")
        prompt = F.describe_prompt([val[i] for i in F.VAL_DESCRIBE], [test[i] for i in F.TEST_DESCRIBE])
        message = api.direct({"describe": request(prompt, F.DESCRIBE_SCHEMA, "high")})["describe"]
        STYLE.parent.mkdir(parents=True, exist_ok=True)
        STYLE.write_text(json.dumps(json.loads(api.text_of(message)), indent=2, ensure_ascii=False) + "\n")
        print(api.cost(MODEL, [message.usage], batch=False), "->", STYLE)
    elif args.step == "pilot":
        every = jobs(args.effort)
        some = dict(list(every.items())[:args.groups])
        got = api.direct(some)
        use = api.cost(MODEL, [m.usage for m in got.values()], batch=False)
        print(f"effort {args.effort}: {use}; full job: {len(every)} requests, "
              f"about ${use['cost_usd'] / len(some) * len(every) / 2:.2f} as a batch")
        (api.STATE / "rewrite_pilot.json").parent.mkdir(parents=True, exist_ok=True)
        (api.STATE / "rewrite_pilot.json").write_text(json.dumps(
            {f"{k[0]}-{k[1]}": v for k, v in pairs(got).items()}, indent=1, ensure_ascii=False))
    elif args.step == "submit":
        every = jobs(args.effort)
        print("batch", api.submit(f"rewrite-{args.effort}", every), len(every), "requests")
    elif args.step == "collect":
        messages = api.collect(f"rewrite-{args.effort}")
        if messages is not None:
            print(api.cost(MODEL, [m.usage for m in messages.values()], batch=True))
            found = pairs(messages)
            REWRITES.write_text(json.dumps({name: {str(i): found[(name, i)] for i in ids if (name, i) in found}
                                            for _, name, ids in SETS}, ensure_ascii=False, indent=0) + "\n")
            write(found)
    else:
        saved = json.loads(REWRITES.read_text())
        write({(name, int(i)): tuple(pair) for name, items in saved.items() for i, pair in items.items()})
