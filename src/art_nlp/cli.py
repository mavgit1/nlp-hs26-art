"""Command line shared by the training scripts: every config field is a --flag (also used by W&B sweeps)."""
import argparse
import json
import os
from dataclasses import asdict, fields
from pathlib import Path

import wandb
from dotenv import load_dotenv

from .data import split_name
from .evaluation import predict

ENTITY = "marvin-huber-hochschule-luzern"
DONE = Path("artifacts/done")  # one file per finished run, so an interrupted queue can resume


def wandb_path(project: str) -> tuple[str, str]:
    return os.environ.get("WANDB_ENTITY", ENTITY), os.environ.get("WANDB_PROJECT", project)


def main(config_cls, train, project: str, group) -> None:
    """Parse flags into config_cls, train, then optionally evaluate the best checkpoint."""
    load_dotenv()
    p = argparse.ArgumentParser()
    for f in fields(config_cls):
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if f.type is bool else f.type
        p.add_argument(f"--{f.name.replace('_', '-')}", type=kind, default=f.default)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--eval", nargs="*", default=[],
                   help="evaluate the best checkpoint on these splits or .jsonl files (test: final runs only)")
    p.add_argument("--skip-done", action="store_true", help="do nothing if this run already finished")
    args = vars(p.parse_args())
    no_wandb, tags, splits, skip_done = (args.pop(k) for k in ("no_wandb", "tags", "eval", "skip_done"))
    cfg = config_cls(**args)
    done = DONE / f"{cfg.run_name()}.json"
    if skip_done and done.exists():
        print(f"skip {cfg.run_name()}: already done")
        return

    def finish(best: dict, run=None) -> None:
        for split in splits:
            loss, acc, out, _ = predict(best["checkpoint"], split)
            scores = {f"{split_name(split)}_eval/loss": loss, f"{split_name(split)}_eval/acc": acc}
            best |= scores
            if run:
                run.summary.update(scores)
                run.save(str(out), policy="now")
        print(best)
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps({**best, "checkpoint": str(best.get("checkpoint", "")), "tags": tags,
                                    "wandb_id": run.id if run else None}))

    if no_wandb:
        finish(train(cfg))
        return
    entity, project = wandb_path(project)
    with wandb.init(entity=entity, project=project, name=cfg.run_name(), group=group(cfg), tags=tags,
                    config=asdict(cfg)) as run:
        run.define_metric("train/*", step_metric="epoch")
        run.define_metric("val/*", step_metric="epoch")
        run.define_metric("lr", step_metric="epoch")
        # sweeps may override config values
        cfg = config_cls(**{**asdict(cfg), **dict(run.config)})
        run.name = cfg.run_name()
        finish(train(cfg, run), run)
