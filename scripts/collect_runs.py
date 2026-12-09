"""Export all finished W&B runs of a project (config + summary metrics) to a CSV in results/."""
import argparse

import pandas as pd
import wandb

from art_nlp.cli import wandb_path

SUMMARY = ("best/val/loss", "best/val/acc", "best/epoch", "trainable_params",
           "train_eval/acc", "validation_eval/acc", "test_eval/acc")
OUT = {"nlp-hs26-art-p1": "results/runs.csv", "nlp-hs26-art-p2": "results/runs_p2.csv"}
p = argparse.ArgumentParser()
p.add_argument("--project", default="nlp-hs26-art-p1", choices=list(OUT))
args = p.parse_args()

rows = []
for r in wandb.Api().runs("/".join(wandb_path(args.project))):
    if r.state != "finished":
        continue
    cfg = {k: v for k, v in r.config.items() if not k.startswith("_")}
    extra = {k: r.summary.get(k) for k in r.summary.keys() if k.endswith(("_eval/loss", "_eval/invalid",
             "_eval/picks_first", "_eval/answer_mass"))}
    rows.append({"name": r.name, "id": r.id, "group": r.group, "sweep": r.sweep.name if r.sweep else "",
                 "tags": " ".join(r.tags), **cfg, **{k: r.summary.get(k) for k in SUMMARY}, **extra})
df = pd.DataFrame(rows).sort_values("best/val/loss")
df.to_csv(OUT[args.project], index=False)
print(df[["name", "tags", "best/val/loss", "best/val/acc", "best/epoch"]].to_string(index=False))
