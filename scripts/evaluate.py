"""Evaluate checkpoints on a split and save per-example predictions.

Run on test only once, for the final models.
"""
import argparse
from pathlib import Path

from art_nlp.cli import wandb_path
from art_nlp.evaluation import predict

p = argparse.ArgumentParser()
p.add_argument("checkpoints", nargs="+", type=Path)
p.add_argument("--split", default="validation", choices=["train", "validation", "test"])
p.add_argument("--log-wandb", action="store_true", help="write metrics into the matching final/baseline run")
args = p.parse_args()


def wandb_run(project: str, name: str):
    import wandb
    runs = [r for r in wandb.Api().runs("/".join(wandb_path(project)), filters={"display_name": name})
            if {"final", "baseline"} & set(r.tags)]
    return runs[0] if runs else None


for path in args.checkpoints:
    loss, acc, out, project = predict(path, args.split)
    if args.log_wandb and (run := wandb_run(project, path.stem)):
        run.summary[f"{args.split}_eval/loss"], run.summary[f"{args.split}_eval/acc"] = loss, acc
        run.summary.update()
        run.upload_file(str(out))
    print(f"{path.stem}\t{args.split}\tloss {loss:.4f}\tacc {acc:.4f}\t-> {out}")
