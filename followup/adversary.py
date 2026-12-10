"""Follow-up: a held-out model as adversary, as the ART authors used one to build their test split.

Every example is scored by a model that was trained on other stories (5 folds), with the recipe of model 2.

  detect FILE...  share of pairs a hypothesis-only model solves out of fold (how strong the shortcut is)
  pilot           the same for the pilot candidates, next to the same stories as written and as first rewritten
  select          per story keep the distractor a full-input model finds hardest -> data/*_v2.jsonl
  subsets         controls from the train pairs as written: by edit size, and hard for a hypothesis-only model
  rebuild         write the data files of select and subsets again from the saved choices (no GPU needed)
"""
import argparse
import json
import random
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from art_nlp import followup as F
from art_nlp.data import Example, load_split, save_jsonl
from art_nlp.training import device, evaluate, seed_everything, to
from art_nlp.transformer import ChoiceModel, Config, collate, encode, one_cycle

ROOT = Path(__file__).resolve().parent.parent
RECIPE = Config(lr=3e-5, layout="story")  # model 2 as trained in the project
FOLDS = 5


def scores(train: list[Example], held: list[Example], hyp_only: bool, seed: int = 0) -> torch.Tensor:
    """Train on `train`, return the probability given to the gold hypothesis of each example in `held`."""
    seed_everything(seed)
    tok, dev = AutoTokenizer.from_pretrained(RECIPE.checkpoint), device()
    model = ChoiceModel(RECIPE.checkpoint, pretrained=True).to(dev)
    batches = lambda examples, shuffle: DataLoader(
        encode(examples, tok, RECIPE.layout, hyp_only), RECIPE.batch_size, shuffle=shuffle,
        collate_fn=partial(collate, tok=tok), generator=torch.Generator().manual_seed(seed))
    data = batches(train, True)
    opt = torch.optim.AdamW(model.param_groups(RECIPE.lr, RECIPE.head_lr_mult), weight_decay=RECIPE.weight_decay)
    sched = one_cycle(opt, RECIPE.epochs * len(data), RECIPE.warmup)
    for _ in range(RECIPE.epochs):
        model.train()
        for batch in data:
            batch = to(batch, dev)
            loss = torch.nn.functional.cross_entropy(model(**batch), batch["label"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE.clip)
            opt.step()
            sched.step()
    second = evaluate(model, batches(held, False), dev)[2]  # probability of hypothesis 2
    gold = torch.tensor([e.label for e in held])
    return torch.where(gold == 1, second, 1 - second)


def out_of_fold(examples: list[Example], stories: list, hyp_only: bool) -> torch.Tensor:
    """Probability of the gold hypothesis for every example, from a model that saw none of its story's pairs."""
    order = sorted(set(stories), key=str)
    random.Random(0).shuffle(order)
    fold = {story: n % FOLDS for n, story in enumerate(order)}
    result = torch.zeros(len(examples))
    for k in range(FOLDS):
        inside = [n for n, s in enumerate(stories) if fold[s] == k]
        outside = [examples[n] for n, s in enumerate(stories) if fold[s] != k]
        result[inside] = scores(outside, [examples[n] for n in inside], hyp_only)
        print(f"fold {k + 1}/{FOLDS}: {len(outside)} train pairs, accuracy on {len(inside)} held out "
              f"{(result[inside] > 0.5).float().mean():.3f}", flush=True)
    return result


def shortcut(examples: list[Example], stories: list | None = None) -> float:
    """Out-of-fold accuracy of a hypothesis-only model."""
    return (out_of_fold(examples, stories or list(range(len(examples))), hyp_only=True) > 0.5).float().mean().item()


def targets() -> dict:
    test = json.loads((F.DATA / "types.json").read_text())["test"]
    return {k: test[k] for k in ("error", "lowercase_start", "no_final_mark")}


def pairs_of(candidates: dict, name: str, data: list[Example], ids: list[int]) -> tuple[list[Example], list[int]]:
    """All candidate pairs of the stories that have candidates, and the story id of each pair."""
    examples, stories, rates = [], [], targets()
    for i in ids:
        if str(i) in candidates:
            c = candidates[str(i)]
            new = F.candidate_pairs(data[i], c["plausible"], c["distractors"], f"{name}-{i}", rates)
            examples += new
            stories += [i] * len(new)
    return examples, stories


if __name__ == "__main__":
    import os
    os.chdir(ROOT)
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["detect", "pilot", "select", "subsets", "rebuild"])
    p.add_argument("files", nargs="*")
    args = p.parse_args()
    out = F.DATA / "adversary.json"
    record = json.loads(out.read_text()) if out.exists() else {}
    train = load_split("train")
    if args.step == "detect":
        for path in args.files:
            record[f"shortcut/{Path(path).stem}"] = shortcut(load_split(path))
            print(path, round(record[f"shortcut/{Path(path).stem}"], 3))
    elif args.step == "pilot":
        pilot = json.loads(Path("artifacts/followup/candidates_pilot.json").read_text())["train_5000"]
        ids = [i for i in F.TRAIN_5000 if str(i) in pilot]
        first = json.loads((F.DATA / "rewrites.json").read_text())["train_5000"]
        new, stories = pairs_of(pilot, "train_5000", train, ids)
        more = F.TRAIN_5000[len(ids):len(ids) * F.CANDIDATES]  # as many pairs as there are candidate pairs
        sets = {"pilot candidates": (new, stories),
                "as written": ([train[i] for i in ids + more], None),
                "first rewrite": ([F.rewritten(train[i], *first[str(i)]) for i in ids + more], None)}
        for name, (examples, groups) in sets.items():
            print(name, len(examples), "pairs: hypothesis-only out of fold", round(shortcut(examples, groups), 3), flush=True)
    elif args.step == "select":
        candidates = json.loads((F.DATA / "candidates.json").read_text())
        pairs, stories = pairs_of(candidates["train_5000"], "train_5000", train, F.TRAIN_5000)
        gold = out_of_fold(pairs, stories, hyp_only=False)
        chosen, ids, which = F.hardest(pairs, stories, gold.tolist())
        save_jsonl(F.DATA / "train_5000_v2.jsonl", chosen, ids)
        validation = load_split("validation")
        val_pairs, val_stories = pairs_of(candidates["val_500"], "val_500", validation, F.VAL_500)
        val_chosen, val_ids, val_which = F.hardest(val_pairs, val_stories,
                                                      scores(pairs, val_pairs, hyp_only=False).tolist())
        save_jsonl(F.DATA / "val_500_v2.jsonl", val_chosen, val_ids)
        record |= {"select/adversary_acc_all_candidates": (gold > 0.5).float().mean().item(),
                   "select/adversary_acc_chosen": sum(gold[n] > 0.5 for n in
                                                      [stories.index(s) + w for s, w in zip(ids, which)]).item() / len(ids),
                   "select/train_which": dict(zip(map(str, ids), which)),
                   "select/val_which": dict(zip(map(str, val_ids), val_which)),
                   "shortcut/train_5000_v2": shortcut(chosen)}
        print({k: round(v, 3) for k, v in record.items() if isinstance(v, float)})
    elif args.step == "rebuild":
        candidates = json.loads((F.DATA / "candidates.json").read_text())
        for name, data, key in (("train_5000", train, "select/train_which"), ("val_500", load_split("validation"), "select/val_which")):
            ids = [int(i) for i in record[key]]
            pairs = [pairs_of(candidates[name], name, data, [i])[0][record[key][str(i)]] for i in ids]
            save_jsonl(F.DATA / f"{name}_v2.jsonl", pairs, ids)
        diff = lambda e: len(set(e.hyps[0].lower().split()) ^ set(e.hyps[1].lower().split()))
        subsets = {"large_edits": [n for n, e in enumerate(train) if diff(e) >= 9],
                   "small_edits": record["subsets/small_ids"], "hard_5000": record["subsets/hard_ids"]}
        for name, ids in subsets.items():
            save_jsonl(F.DATA / f"train_{name}.jsonl", [train[n] for n in ids], ids)
    else:
        diff = lambda e: len(set(e.hyps[0].lower().split()) ^ set(e.hyps[1].lower().split()))
        large = [n for n, e in enumerate(train) if diff(e) >= 9]
        small = sorted(random.Random(0).sample([n for n, e in enumerate(train) if diff(e) <= 4], len(large)))
        save_jsonl(F.DATA / "train_large_edits.jsonl", [train[n] for n in large], large)
        save_jsonl(F.DATA / "train_small_edits.jsonl", [train[n] for n in small], small)
        gold = out_of_fold(train, list(range(len(train))), hyp_only=True)
        hard = sorted(gold.argsort()[:5000].tolist())  # the 5 000 pairs a hypothesis-only model gets most wrong
        save_jsonl(F.DATA / "train_hard_5000.jsonl", [train[n] for n in hard], hard)
        record |= {"shortcut/train": (gold > 0.5).float().mean().item(), "subsets/large_edits": len(large),
                   "subsets/hard_ids": hard, "subsets/small_ids": small,
                   "subsets/hard_solved_by_hyp_only": (gold[hard] > 0.5).float().mean().item()}
        print({k: round(v, 3) for k, v in record.items() if isinstance(v, (int, float))})
    out.write_text(json.dumps(record, indent=1) + "\n")
