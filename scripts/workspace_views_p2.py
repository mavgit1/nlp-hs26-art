"""Create (or update in place) the W&B saved workspace views for Project 2.

Re-run after new runs: pass the view URLs to keep the links stable.

final view: runs tagged final/baseline, one group per model (3 seeds each for the trained models).
sweeps view: learning-rate sweeps and comparisons of models 1 and 2 (one run per setting, not grouped).
prompts view: the LLM prompt variants on validation (one run per prompt).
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
p.add_argument("--prompts-url", help="existing prompts view to update")
p.add_argument("--followup-url", help="existing follow-up view to update")
args = p.parse_args()
entity, project = wandb_path(PROJECT)
runs = finished_runs(PROJECT)

COLORS = {"Model 1: random init": "#2f5fd0", "Model 2: pretrained": "#e07b28", "Model 3: LLM, prompted": "#2a9d6f",
          "Model 1: random init, hypothesis only": "#9db4ea", "Model 2: pretrained, hypothesis only": "#f0c39a",
          "Model 3: LLM, prompted, hypothesis only": "#a9d8c4"}
by_group = [ws.Metric("Group")]  # the run group is the readable model name


def wide(rows: int, height: int = 300) -> ws.SectionLayoutSettings:
    """One panel per row, full width. The library sets only columns and rows, so the panel height (px) is added here."""
    class Rows(ws.SectionLayoutSettings):
        def _to_model(self):
            model = super()._to_model()
            model.box_height = height
            return model
    return Rows(columns=1, rows=rows)


NAME = "${run:group}"  # legend text: the group name alone, without W&B's "group: " prefix
by_name = ws.Metric("Group")  # order: models side by side with their hypothesis-only baseline


def bars(title: str, metric: str, seeds: bool = True) -> wr.BarPlot:
    """One metric per chart, so every bar is one model (or one run) and the title names the metric.
    Horizontal: upright bars cut the names to about ten characters."""
    return wr.BarPlot(title=title, metrics=[metric], orientation="h", max_bars_to_show=20, font_size="medium",
                      legend_template=NAME if seeds else None, **(SEED_BAND if seeds else {}))


final = ws.Workspace(
    entity=entity, project=project, name="Project 2: final models",
    sections=[ws.Section(name="Final evaluation (mean ± std over 3 seeds; the LLM is one run)", is_open=True,
                         layout_settings=wide(3), panels=[
                             bars("test accuracy", "test_eval/acc"), bars("validation accuracy", "validation_eval/acc"),
                             bars("train accuracy", "train_eval/acc")]),
              curves("Validation (models 1 and 2)", train=False, grouped=True, legend=NAME),
              curves("Training (models 1 and 2)", train=True, grouped=True, legend=NAME)],
    settings=SETTINGS,
    runset_settings=runset(runs, lambda r: bool({"final", "baseline"} & set(r.tags)), groupby=by_group, order=by_name,
                           filters=[ws.Tags().isin(["final", "baseline"])], group_colors=COLORS,
                           columns=("best/val/loss", "best/val/acc", "test_eval/acc")))

LLM = "Model 3: LLM, prompted"
sweeps = ws.Workspace(
    entity=entity, project=project, name="Project 2: sweeps (models 1 and 2)",
    sections=[ws.Section(name="Peak learning rate and comparisons (seed 0, one run per setting)", is_open=True, panels=[
                  wr.ScatterPlot(title="peak lr vs best val loss", x="lr", y="best/val/loss", log_x=True),
                  wr.ParallelCoordinatesPlot(title="hyperparameters", columns=[
                      wr.ParallelCoordinatesPlotColumn(metric=wr.Config(c)) for c in
                      ("pretrained", "layout", "batch_size", "lr")] + [
                      wr.ParallelCoordinatesPlotColumn(metric=wr.SummaryMetric("best/val/loss"))])]),
              ws.Section(name="Best epoch of every run", is_open=True, layout_settings=wide(1, 560), panels=[
                  bars("best validation loss", "best/val/loss", seeds=False)]),
              curves("Validation", train=False),
              curves("Training", train=True)],
    settings=SETTINGS,
    runset_settings=runset(runs, lambda r: "sweep" in r.tags and r.group != LLM,
                           filters=[ws.Tags().isin(["sweep"]), ws.Metric("Group") != LLM]))

prompts = ws.Workspace(
    entity=entity, project=project, name="Project 2: prompts (model 3)",
    sections=[ws.Section(name="Prompt variants on validation (1 000 examples, one run per prompt)", is_open=True,
                         layout_settings=wide(3, 460), panels=[
                             bars("validation accuracy", "validation_eval/acc", seeds=False),
                             bars("validation loss", "validation_eval/loss", seeds=False),
                             bars("share of answers that name the first hypothesis (0.5 = no position bias)",
                                  "validation_eval/picks_first", seeds=False)])],
    settings=SETTINGS,
    runset_settings=runset(runs, lambda r: "sweep" in r.tags and r.group == LLM, order="validation_eval/loss",
                           filters=[ws.Tags().isin(["sweep"]), ws.Metric("Group") == LLM],
                           columns=("validation_eval/acc", "validation_eval/loss", "validation_eval/picks_first")))

# one hue per training set, the pale one for its hypothesis-only baseline; all LLMs in the colour of model 3
HUES = {"train_5000_original": ("#e07b28", "#f0c39a"), "train_5000_rewritten": ("#2f5fd0", "#9db4ea"),
        "train_5000_v2": ("#7b52c7", "#c9b6ec"), "train_hard_5000": ("#c9463d", "#eeb0aa"),
        "train_large_edits": ("#5f6b7a", "#c2c9d2"), "train_small_edits": ("#8c6d3f", "#d9c7a6")}


def followup_color(group: str) -> str:
    if "LLM" in group:
        return "#2a9d6f"
    full, pale = next(pair for name, pair in HUES.items() if name in group)
    return pale if "hypothesis only" in group else full


REWRITE = ["val_500_original_eval/acc", "val_500_rewritten_eval/acc", "val_500_v2_eval/acc", "test_eval_eval/acc"]
followup = ws.Workspace(
    entity=entity, project=project, name="Project 2: follow-up after the final evaluation",
    sections=[ws.Section(name="A. The frozen prompt on other LLMs (one run each; 16-bit weights; Claude asked once)",
                         is_open=True, layout_settings=wide(2), panels=[
                             bars("test accuracy (Claude: asked once; others: both orders)", "test_eval/acc"),
                             bars("test accuracy when asked once (local models)", "test_eval/acc_once")]),
              ws.Section(name="B. Model 2 on other training pairs: rewritten, selected, controls (mean ± std, 3 seeds)",
                         is_open=True, layout_settings=wide(2, 460), panels=[
                             bars("accuracy on the 1 432 test examples", "test_eval_eval/acc"),
                             bars("accuracy on the 500 validation pairs as written", "val_500_original_eval/acc")]),
              curves("Validation (rewrite experiment)", train=False, grouped=True, legend=NAME)],
    settings=SETTINGS,
    runset_settings=runset(runs, lambda r: "followup" in r.tags, groupby=by_group, order=by_name,
                           group_colors={g: followup_color(g) for g in {r.group for r in runs if "followup" in r.tags}},
                           filters=[ws.Tags().isin(["followup"])], columns=("best/val/acc", "test_eval/acc", *REWRITE)))

save(final, args.final_url)
save(sweeps, args.sweeps_url)
save(prompts, args.prompts_url)
save(followup, args.followup_url)
