"""Evaluate checkpoints on a split and save per-example predictions.

Run on test only once, for the final models.
"""
import argparse
import csv
from pathlib import Path

import torch

from art_nlp import training, transformer
from art_nlp.cli import wandb_path

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+", type=Path)
p.add_argument("--split", default="validation", choices=["train", "validation", "test"])
p.add_argument("--log-wandb", action="store_true", help="write metrics into the matching final/baseline run")
args = p.parse_args()


def load(path: Path):
    """Model, loader factory and W&B project of a Project 1 or Project 2 checkpoint."""
    if "checkpoint" in torch.load(path, map_location="cpu")["config"]:
        model, cfg, tok = transformer.load_checkpoint(path)
        return model, lambda split: transformer.loader(cfg, tok, split, shuffle=False), "nlp-hs26-art-p2"
    model, cfg, vocab, meta = training.load_checkpoint(path)
    return model, lambda split: training.loader(cfg, vocab, meta, split, shuffle=False), "nlp-hs26-art-p1"


def wandb_run(project: str, name: str):
    import wandb
    runs = [r for r in wandb.Api().runs("/".join(wandb_path(project)), filters={"display_name": name})
            if {"final", "baseline"} & set(r.tags)]
    return runs[0] if runs else None


out_dir = Path("results/predictions")
out_dir.mkdir(parents=True, exist_ok=True)
for path in args.checkpoints:
    model, make_loader, project = load(path)
    data = make_loader(args.split)
    loss, acc, probs = training.evaluate(model, data, next(model.parameters()).device)
    out = out_dir / f"{path.stem}-{args.split}.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "label", "prob_h2", "pred"])
        for i, (ex, pr) in enumerate(zip(data.dataset, probs.tolist())):
            w.writerow([i, ex.label, f"{pr:.4f}", int(pr > 0.5)])
    if args.log_wandb and (run := wandb_run(project, path.stem)):
        run.summary[f"{args.split}_eval/loss"], run.summary[f"{args.split}_eval/acc"] = loss, acc
        run.summary.update()
        run.upload_file(str(out))
    print(f"{path.stem}\t{args.split}\tloss {loss:.4f}\tacc {acc:.4f}\t-> {out}")
