"""Create (or update in place) the W&B saved workspace views for Project 1.

Re-run after new runs: pass the view URLs to keep the links stable.

final view: only runs tagged final/baseline, grouped by model (mean ± std over seeds).
sweeps view: every sweep run visible, to compare hyperparameters.
"""
import argparse

import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws

from art_nlp.cli import wandb_path
from art_nlp.views import SEED_BAND, SETTINGS, curves, finished_runs, runset, save

PROJECT = "nlp-hs26-art-p1"
p = argparse.ArgumentParser()
p.add_argument("--final-url", help="existing final view to update")
p.add_argument("--sweeps-url", help="existing sweeps view to update")
args = p.parse_args()
entity, project = wandb_path(PROJECT)
runs = finished_runs(PROJECT)

COLORS = {"Model 1: avg. embeddings": "#2f5fd0", "Model 2: bi-GRU": "#e07b28",
          "Baseline: hypothesis only": "#9aa3b2"}  # same as the result figures


def variant(r) -> str:
    if r.config.get("hyp_only"):
        return "Baseline: hypothesis only"
    return "Model 1: avg. embeddings" if r.config["model"] == "bag" else "Model 2: bi-GRU"


for r in runs:  # readable group labels for the final view
    if {"final", "baseline"} & set(r.tags) and r.config.get("variant") != variant(r):
        r.config["variant"] = variant(r)
        r.update()

final = ws.Workspace(
    entity=entity, project=project, name="Project 1: final models",
    sections=[curves("Validation", train=False, grouped=True), curves("Training", train=True, grouped=True),
              ws.Section(name="Final evaluation", is_open=True, panels=[
                  wr.BarPlot(title="validation vs test accuracy", metrics=["validation_eval/acc", "test_eval/acc"],
                             orientation="h", **SEED_BAND)])],
    settings=SETTINGS,
    # one group per model: 3 seeds each
    runset_settings=runset(runs, lambda r: bool({"final", "baseline"} & set(r.tags)),
                           groupby=[ws.Config("variant")],
                           filters=[ws.Tags().isin(["final", "baseline"])], group_colors=COLORS))

sweeps = ws.Workspace(
    entity=entity, project=project, name="Project 1: sweeps",
    sections=[ws.Section(name="Learning rate", is_open=True, panels=[
                  wr.ScatterPlot(title="lr vs best val loss", x="lr", y="best/val/loss", log_x=True),
                  wr.ParallelCoordinatesPlot(title="hyperparameters", columns=[
                      wr.ParallelCoordinatesPlotColumn(metric=wr.Config(c)) for c in
                      ("model", "format", "interactions", "cell", "hidden", "lr")] + [
                      wr.ParallelCoordinatesPlotColumn(metric=wr.SummaryMetric("best/val/loss"))])]),
              curves("Validation", train=False), curves("Training", train=True)],
    settings=SETTINGS, runset_settings=runset(runs, lambda r: "sweep" in r.tags))

save(final, args.final_url)
save(sweeps, args.sweeps_url)
