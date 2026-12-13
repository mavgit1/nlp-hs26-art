"""Building blocks for the W&B saved workspace views of both projects."""
import wandb
import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws

from .cli import wandb_path

SEED_BAND = {"groupby_aggfunc": "mean", "groupby_rangefunc": "stddev"}  # mean curve, ±std over seeds
SETTINGS = ws.WorkspaceSettings(x_axis="epoch", max_runs=20, tooltip_number_of_runs="default")


def finished_runs(project: str) -> list:
    return [r for r in wandb.Api().runs("/".join(wandb_path(project))) if r.state == "finished"]


def curves(title: str, train: bool, grouped: bool = False, legend: str | None = None) -> ws.Section:
    # train is logged every 50 steps and noisy; validation once per epoch, unsmoothed
    opts = {"smoothing_type": "exponential", "smoothing_factor": 0.6} if train else {"smoothing_type": "none"}
    opts |= SEED_BAND if grouped else {}
    opts |= {"legend_template": legend} if legend else {}
    split = "train" if train else "val"
    return ws.Section(name=title, is_open=True, layout_settings=ws.SectionLayoutSettings(columns=2, rows=1), panels=[
        wr.LinePlot(title=f"{split} loss", x="epoch", y=[f"{split}/loss"], **opts),
        wr.LinePlot(title=f"{split} accuracy", x="epoch", y=[f"{split}/acc"], **opts)])


def runset(runs: list, visible, groupby=(), filters="", group_colors=None, order="best/val/loss",
           columns=("best/val/loss", "best/val/acc", "best/epoch")) -> ws.RunsetSettings:
    """Runs sorted by a validation metric (or by group name, if order is a ws.Metric); runs that are not
    visible are switched off."""
    return ws.RunsetSettings(
        groupby=list(groupby), filters=filters, group_colors=group_colors or {},
        order=[ws.Ordering(ws.Summary(order) if isinstance(order, str) else order, ascending=True)],
        pinned_columns=["run:displayName"] + [f"summary:{c}" for c in columns],
        run_settings={r.id: ws.RunSettings(disabled=not visible(r)) for r in runs})


def save(view: ws.Workspace, url: str | None = None) -> None:
    """Create the saved view, or replace the contents of an existing one so its link stays stable."""
    if url:
        old = ws.Workspace.from_url(url.replace("forge.coreweave.com/wandb/", "forge.coreweave.com/", 1))  # browser form
        old.name, old.sections, old.settings, old.runset_settings = (
            view.name, view.sections, view.settings, view.runset_settings)
        view = old
    url = view.save().url  # forge serves the app under /wandb/
    print(view.name, url.replace("forge.coreweave.com/", "forge.coreweave.com/wandb/", 1) if "/wandb/" not in url else url)
