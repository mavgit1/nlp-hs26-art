"""Project 2, models 1 and 2: one Transformer, randomly initialised or pretrained."""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForMultipleChoice, AutoTokenizer

from .data import Example, load_split, split_name
from .training import device, fit, seed_everything

LAYOUTS = ("context", "story")


@dataclass
class Config:
    checkpoint: str = "FacebookAI/roberta-base"  # architecture and tokenizer of both models
    pretrained: bool = True  # False: same architecture, random weights (model 1)
    layout: str = "context"  # context | story
    hyp_only: bool = False  # baseline: ignore the observations
    lr: float = 1e-5  # peak rate of the pretrained weights; of all weights if random
    head_lr_mult: float = 10.0  # pretrained only: factor for the newly initialised weights
    weight_decay: float = 0.01
    batch_size: int = 32
    epochs: int = 4
    patience: int = 0  # no early stop: the one-cycle schedule needs all steps
    warmup: float = 0.1  # share of steps with rising rate
    clip: float = 1.0
    seed: int = 0
    log_every: int = 50
    train_limit: int = 0  # >0: use only the first N train examples (sanity checks)
    train_data: str = "train"  # follow-up experiments: a .jsonl file instead of the course split
    val_data: str = "validation"

    def run_name(self) -> str:
        init = "pretrained" if self.pretrained else "scratch"
        extra = "" if self.batch_size == 32 else f"-b{self.batch_size}"
        extra += "" if self.train_data == "train" else f"-{split_name(self.train_data)}"
        return (f"{init}-{self.checkpoint.split('/')[-1]}-{'hyponly' if self.hyp_only else self.layout}"
                f"-lr{self.lr:g}-e{self.epochs}{extra}-s{self.seed}")

    def group(self) -> str:
        model = "Model 2: pretrained" if self.pretrained else "Model 1: random init"
        if self.train_data != "train":
            model = f"Follow-up: {model.lower()} on {split_name(self.train_data)}"
        return f"{model}{', hypothesis only' if self.hyp_only else ''}"


class ChoiceModel(nn.Module):
    """One score per hypothesis sequence; returns logits [B, 2]."""

    def __init__(self, checkpoint: str, pretrained: bool):
        super().__init__()
        if pretrained:
            self.net, info = AutoModelForMultipleChoice.from_pretrained(checkpoint, output_loading_info=True)
            self.new = set(info["missing_keys"])  # weights the checkpoint does not contain
        else:
            self.net = AutoModelForMultipleChoice.from_config(AutoConfig.from_pretrained(checkpoint))
            self.new = set()

    def forward(self, input_ids, attention_mask, **_) -> torch.Tensor:
        return self.net(input_ids=input_ids, attention_mask=attention_mask).logits

    def param_groups(self, lr: float, head_lr_mult: float) -> list[dict]:
        """Pretrained weights at lr, newly initialised ones at lr * head_lr_mult."""
        named = list(self.net.named_parameters())
        if not self.new:
            return [{"params": [p for _, p in named], "lr": lr}]
        return [{"params": [p for n, p in named if n not in self.new], "lr": lr},
                {"params": [p for n, p in named if n in self.new], "lr": lr * head_lr_mult}]


@dataclass(frozen=True)
class Encoded:
    seqs: tuple[list[int], list[int]]  # token ids, one sequence per hypothesis
    label: int


def sequence(ex: Example, hyp: str, tok, layout: str, hyp_only: bool = False) -> list[int]:
    """Token ids for one hypothesis.

    context: [CLS] O1 O2 [SEP] H [SEP], the observations as context, the hypothesis as answer
    story:   [CLS] O1 [SEP] H [SEP] O2 [SEP], in narrative order
    """
    if hyp_only:
        ids = tok(hyp)["input_ids"]
    elif layout == "context":
        ids = tok(f"{ex.obs1} {ex.obs2}", hyp)["input_ids"]
    elif layout == "story":
        ids = tok(ex.obs1, hyp)["input_ids"] + tok(ex.obs2, add_special_tokens=False)["input_ids"] + [tok.sep_token_id]
    else:
        raise ValueError(f"unknown layout {layout!r}")
    if len(ids) > tok.model_max_length:
        raise ValueError(f"{len(ids)} tokens exceed the model limit; no truncation is configured")
    return ids


def encode(examples: list[Example], tok, layout: str, hyp_only: bool = False) -> list[Encoded]:
    return [Encoded(tuple(sequence(e, h, tok, layout, hyp_only) for h in e.hyps), e.label) for e in examples]


def collate(batch: list[Encoded], tok) -> dict[str, torch.Tensor]:
    """input_ids and attention_mask [B, 2, L], padded to the longest sequence of the batch."""
    padded = tok.pad({"input_ids": [s for b in batch for s in b.seqs]}, return_tensors="pt")
    out = {k: v.view(len(batch), 2, -1) for k, v in padded.items()}
    return {**out, "label": torch.tensor([b.label for b in batch])}


def loader(cfg: Config, tok, split: str, shuffle: bool, limit: int = 0) -> DataLoader:
    data = encode(load_split(split)[:limit or None], tok, cfg.layout, cfg.hyp_only)
    gen = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(data, cfg.batch_size, shuffle=shuffle, collate_fn=partial(collate, tok=tok), generator=gen)


def one_cycle(opt, total_steps: int, warmup: float) -> torch.optim.lr_scheduler.OneCycleLR:
    """Linear warmup from peak/100, then linear decay to peak/10000."""
    return torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=total_steps, pct_start=warmup,
        anneal_strategy="linear", div_factor=100, final_div_factor=100, cycle_momentum=False)


def load_checkpoint(path: Path, dev=None) -> tuple[ChoiceModel, Config, AutoTokenizer]:
    ckpt = torch.load(path, map_location="cpu")
    cfg = Config(**ckpt["config"])
    model = ChoiceModel(cfg.checkpoint, pretrained=False)
    model.load_state_dict(ckpt["state"])
    return model.to(dev or device()), cfg, AutoTokenizer.from_pretrained(cfg.checkpoint)


def train(cfg: Config, run=None) -> dict:
    """AdamW with a one-cycle schedule; the best validation checkpoint is kept."""
    seed_everything(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.checkpoint)
    train_dl, val_dl = loader(cfg, tok, cfg.train_data, True, cfg.train_limit), loader(cfg, tok, cfg.val_data, False)
    model = ChoiceModel(cfg.checkpoint, cfg.pretrained).to(device())
    opt = torch.optim.AdamW(model.param_groups(cfg.lr, cfg.head_lr_mult), weight_decay=cfg.weight_decay)
    sched = one_cycle(opt, cfg.epochs * len(train_dl), cfg.warmup)
    return fit(model, train_dl, val_dl, opt, cfg, sched=sched, run=run)
