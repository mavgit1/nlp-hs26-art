"""Create (or update in place) the W&B saved workspace views for Project 2.

Re-run after new runs: pass the view URLs to keep the links stable.

final view: runs tagged final/baseline, one group per model (3 seeds each for the trained models).
sweeps view: learning-rate sweeps and comparisons of models 1 and 2, and the LLM prompt variants.
follow-up view: runs made after the final evaluation (tag followup).
"""
import argparse

import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws

from art_nlp.cli import wandb_path
from art_nlp.views import SEED_BAND, SETTINGS, curves, finished_runs, runset, save

PROJECT = "nlp-hs26-art-p2"
p = argparse.ArgumentParser()
p.add_argument("--final-url", help="existing final view to update")
p.add_argument("--sweeps-url", help="existing sweeps view to update")
p.add_argument("--followup-url", help="existing follow-up view to update")
args = p.parse_args()
entity, project = wandb_path(PROJECT)
runs = finished_runs(PROJECT)

COLORS = {"Model 1: random init": "#2f5fd0", "Model 2: pretrained": "#e07b28", "Model 3: LLM, prompted": "#2a9d6f",
          "Model 1: random init, hypothesis only": "#9db4ea", "Model 2: pretrained, hypothesis only": "#f0c39a",
          "Model 3: LLM, prompted, hypothesis only": "#a9d8c4"}
by_group = [ws.Metric("Group")]  # the run group is the readable model name
wide = lambda rows: ws.SectionLayoutSettings(columns=1, rows=rows)  # one panel per row, full width


def bars(title: str, metric: str, seeds: bool = True, upright: bool = True) -> wr.BarPlot:
    """One metric per chart, so every bar is one model (or one run) and the title names the metric."""
    return wr.BarPlot(title=title, metrics=[metric], orientation="v" if upright else "h", max_bars_to_show=20,
                      font_size="medium", **(SEED_BAND if seeds else {}))


final = ws.Workspace(
    entity=entity, project=project, name="Project 2: final models",
    sections=[ws.Section(name="Final evaluation (mean ± std over 3 seeds; the LLM is one run)", is_open=True,
                         layout_settings=wide(3), panels=[
                             bars("test accuracy", "test_eval/acc"), bars("validation accuracy", "validation_eval/acc"),
                             bars("train accuracy", "train_eval/acc")]),
              curves("Validation (models 1 and 2)", train=False, grouped=True),
              curves("Training (models 1 and 2)", train=True, grouped=True)],
    settings=SETTINGS,
    runset_settings=runset(runs, lambda r: bool({"final", "baseline"} & set(r.tags)), groupby=by_group,
                           filters=[ws.Tags().isin(["final", "baseline"])], group_colors=COLORS,
                           columns=("best/val/loss", "best/val/acc", "test_eval/acc")))

sweeps = ws.Workspace(
    entity=entity, project=project, name="Project 2: sweeps and prompts",
    sections=[ws.Section(name="Models 1 and 2: peak learning rate (seed 0)", is_open=True, panels=[
                  wr.ScatterPlot(title="peak lr vs best val loss", x="lr", y="best/val/loss", log_x=True),
                  wr.ParallelCoordinatesPlot(title="hyperparameters", columns=[
                      wr.ParallelCoordinatesPlotColumn(metric=wr.Config(c)) for c in
                      ("pretrained", "layout", "batch_size", "lr")] + [
                      wr.ParallelCoordinatesPlotColumn(metric=wr.SummaryMetric("best/val/loss"))])]),
              # twelve prompts with long names: bars stay horizontal so the names can be read
              ws.Section(name="Model 3: prompt variants on validation", is_open=True, layout_settings=wide(2), panels=[
                  bars("validation accuracy per prompt", "val/acc", seeds=False, upright=False),
                  bars("validation loss per prompt", "val/loss", seeds=False, upright=False)]),
              curves("Validation (models 1 and 2)", train=False),
              curves("Training (models 1 and 2)", train=True)],
    settings=SETTINGS,
    runset_settings=runset(runs, lambda r: "sweep" in r.tags, groupby=by_group, group_colors=COLORS))

REWRITE = ["val_500_original_eval/acc", "val_500_rewritten_eval/acc", "val_500_v2_eval/acc", "test_eval_eval/acc"]
followup = ws.Workspace(
    entity=entity, project=project, name="Project 2: follow-up after the final evaluation",
    sections=[ws.Section(name="A. The frozen prompt on other LLMs (16-bit weights; Claude asked once)", is_open=True,
                         layout_settings=wide(2), panels=[
                             bars("test accuracy (Claude: asked once; others: both orders)", "test_eval/acc", seeds=False),
                             bars("test accuracy when asked once (local models)", "test_eval/acc_once", seeds=False)]),
              ws.Section(name="B. Model 2 on other training pairs: rewritten, selected, controls (mean ± std, 3 seeds)",
                         is_open=True, layout_settings=wide(2), panels=[
                             bars("accuracy on the 1 432 test examples", "test_eval_eval/acc"),
                             bars("accuracy on the 500 validation pairs as written", "val_500_original_eval/acc")]),
              curves("Validation (rewrite experiment)", train=False, grouped=True)],
    settings=SETTINGS,
    runset_settings=runset(runs, lambda r: "followup" in r.tags, groupby=by_group,
                           filters=[ws.Tags().isin(["followup"])], columns=("best/val/acc", "test_eval/acc", *REWRITE)))

save(final, args.final_url)
save(sweeps, args.sweeps_url)
save(followup, args.followup_url)
