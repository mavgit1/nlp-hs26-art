"""Evaluate a saved checkpoint of either project on one split."""
import csv
from pathlib import Path

import torch

from . import training, transformer
from .data import split_name

PREDICTIONS = Path("results/predictions")


def load(path: Path):
    """Model, loader factory and W&B project of a checkpoint."""
    if "checkpoint" in torch.load(path, map_location="cpu")["config"]:  # Project 2
        model, cfg, tok = transformer.load_checkpoint(path)
        return model, lambda split: transformer.loader(cfg, tok, split, shuffle=False), "nlp-hs26-art-p2"
    model, cfg, vocab, meta = training.load_checkpoint(path)
    return model, lambda split: training.loader(cfg, vocab, meta, split, shuffle=False), "nlp-hs26-art-p1"


def predict(path: Path, split: str) -> tuple[float, float, Path, str]:
    """Loss, accuracy, CSV with per-example predictions, W&B project."""
    model, make_loader, project = load(path)
    data = make_loader(split)
    loss, acc, probs = training.evaluate(model, data, next(model.parameters()).device)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    out = PREDICTIONS / f"{path.stem}-{split_name(split)}.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "label", "prob_h2", "pred"])
        for i, (ex, pr) in enumerate(zip(data.dataset, probs.tolist())):
            w.writerow([i, ex.label, f"{pr:.4f}", int(pr > 0.5)])
    return loss, acc, out, project
