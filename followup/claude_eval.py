"""Follow-up: Claude Fable 5.2 on the frozen prompt of model 3, as a reference point.

The API returns no answer scores, so each example is asked once and the answer is read as text
(model 3 is asked in both orders with averaged scores). To see whether that matters, 200 test
examples are asked again with the hypotheses exchanged.

  pilot   a few direct calls, prints token use and the projected cost of the full job
  submit  the full job as a batch: fixed 500 of validation, all of test, 200 of test exchanged
  collect predictions to results/predictions, metrics to W&B (tag followup)
"""
import argparse
import csv

import api
import wandb

from art_nlp import followup as F
from art_nlp.cli import wandb_path
from art_nlp.data import load_split
from art_nlp.evaluation import PREDICTIONS
from art_nlp.llm import SYSTEM, Config, question, shown_label

MODEL = "claude-fable-5-2"
NAME = f"followup-{MODEL}-once"
PARTS = (("validation", F.VAL_500, False), ("test", list(range(F.SIZE["test"])), False),
         ("test", F.TEST_ORDER_CHECK, True))


def jobs(effort: str, limit: int = 0) -> tuple[dict, dict]:
    """Requests by id, and for each id its (split, position, exchanged, shown label)."""
    params, meta = {}, {}
    for split, ids, swap in PARTS:
        data, cfg = load_split(split), Config(swap=swap)
        for i in ids[:limit or None]:
            key = f"{split}-{i}-{'swap' if swap else 'plain'}"
            # no thinking setting: it is always on for this model; effort bounds how long it thinks
            params[key] = {"model": MODEL, "max_tokens": 4096, "system": SYSTEM,
                           "output_config": {"effort": effort},
                           "messages": [{"role": "user", "content": question(data[i], cfg)}]}
            meta[key] = (split, i, swap, shown_label(data[i], cfg))
    return params, meta


def save(messages: dict, meta: dict) -> dict:
    """Write one CSV per part and return the metrics."""
    result, picks = {}, {}
    for split, ids, swap in PARTS:
        rows = []
        for i in ids:
            key = f"{split}-{i}-{'swap' if swap else 'plain'}"
            text = api.text_of(messages[key]) if key in messages else ""
            rows.append((i, meta[key][3], "", F.parse_choice(text), text.strip()))
            picks[key] = rows[-1][3]
        tag = f"{'swap-' if swap else ''}{split}"
        PREDICTIONS.mkdir(parents=True, exist_ok=True)
        with (PREDICTIONS / f"{NAME}-{tag}.csv").open("w", newline="") as f:
            csv.writer(f).writerows([("idx", "label", "prob_h2", "pred", "text"), *rows])
        result[f"{tag}_eval/acc"] = sum(r[1] == r[3] for r in rows) / len(rows)
        result[f"{tag}_eval/invalid"] = sum(r[3] < 0 for r in rows) / len(rows)
        result[f"{tag}_eval/picks_first"] = sum(r[3] == 0 for r in rows) / len(rows)
    # same hypothesis chosen in both orders: the exchanged answer names the other position
    same = [picks[f"test-{i}-plain"] == 1 - picks[f"test-{i}-swap"] for i in F.TEST_ORDER_CHECK
            if min(picks[f"test-{i}-plain"], picks[f"test-{i}-swap"]) >= 0]
    return result | {"order_agreement": sum(same) / len(same), "order_checked": len(same)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["pilot", "submit", "collect"])
    p.add_argument("--effort", default="high")
    p.add_argument("--limit", type=int, default=50, help="pilot: examples (validation only)")
    args = p.parse_args()
    if args.step == "pilot":
        params, _ = jobs(args.effort)
        some = dict(list(params.items())[:args.limit])
        got = api.direct(some)
        use = api.cost(MODEL, [m.usage for m in got.values()], batch=False)
        full = use["cost_usd"] / len(some) * len(params) / 2
        answers = [F.parse_choice(api.text_of(m)) for m in got.values()]
        print(f"effort {args.effort}: {use}, unparsable {sum(a < 0 for a in answers)}")
        print(f"full job: {len(params)} requests, about ${full:.2f} as a batch")
    elif args.step == "submit":
        params, _ = jobs(args.effort)
        print("batch", api.submit(f"claude_eval-{args.effort}", params), len(params), "requests")
    else:
        params, meta = jobs(args.effort)
        messages = api.collect(f"claude_eval-{args.effort}")
        if messages is not None:
            result = save(messages, meta) | api.cost(MODEL, [m.usage for m in messages.values()], batch=True)
            print(result)
            entity, project = wandb_path("nlp-hs26-art-p2")
            with wandb.init(entity=entity, project=project, name=NAME, group=f"Follow-up LLM: {MODEL}, asked once",
                            tags=["followup"], config={"checkpoint": MODEL, "effort": args.effort,
                                                       "instruction": "plain", "shots": 0, "asked": "once"}) as run:
                run.summary.update(result | {"val/acc": result["validation_eval/acc"]})
