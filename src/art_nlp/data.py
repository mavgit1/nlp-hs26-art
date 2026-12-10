import json
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset

DATASET = "amarfurt/art-nlp-hs26"
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Example:
    obs1: str
    obs2: str
    hyps: tuple[str, str]
    label: int  # index of the plausible hypothesis: 0 or 1


def load_split(split: str) -> list[Example]:
    """A course split by name, or examples from a .jsonl file written by save_jsonl."""
    if split.endswith(".jsonl"):
        rows = [json.loads(line) for line in Path(split).read_text().splitlines()]
        return [Example(r["obs1"], r["obs2"], (r["hyp1"], r["hyp2"]), r["label"]) for r in rows]
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return [
        Example(r["observation_1"], r["observation_2"],
                (r["hypothesis_1"], r["hypothesis_2"]), int(r["label"]) - 1)
        for r in load_dataset(DATASET, split=split)
    ]


def save_jsonl(path: Path, examples: list[Example], ids: list[int]) -> None:
    """ids: position of each example in its original split."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"idx": i, "obs1": e.obs1, "obs2": e.obs2, "hyp1": e.hyps[0], "hyp2": e.hyps[1], "label": e.label}
            for i, e in zip(ids, examples)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def split_name(split: str) -> str:
    """Short name for file names and metric keys: the split itself, or the stem of a data file."""
    return Path(split).stem if split.endswith(".jsonl") else split
