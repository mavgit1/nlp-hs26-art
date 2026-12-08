"""Command line shared by the training scripts: every config field is a --flag (also used by W&B sweeps)."""
import argparse
import os
from dataclasses import asdict, fields

import wandb
from dotenv import load_dotenv

ENTITY = "marvin-huber-hochschule-luzern"


def wandb_path(project: str) -> tuple[str, str]:
    return os.environ.get("WANDB_ENTITY", ENTITY), os.environ.get("WANDB_PROJECT", project)


def main(config_cls, train, project: str, group) -> None:
    """Parse flags into config_cls, then train with or without a W&B run."""
    load_dotenv()
    p = argparse.ArgumentParser()
    for f in fields(config_cls):
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if f.type is bool else f.type
        p.add_argument(f"--{f.name.replace('_', '-')}", type=kind, default=f.default)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--tags", nargs="*", default=[])
    args = vars(p.parse_args())
    no_wandb, tags = args.pop("no_wandb"), args.pop("tags")
    cfg = config_cls(**args)
    if no_wandb:
        print(train(cfg))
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
        print(train(cfg, run))
