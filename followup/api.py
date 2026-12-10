"""Claude API plumbing for the follow-up scripts: direct calls for pilots, batches for the full jobs."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import load_dotenv

PRICE = {"claude-fable-5-2": (8.0, 40.0), "claude-opus-5-5": (4.0, 20.0)}  # $ per million input, output tokens
STATE = Path("artifacts/followup")
os.chdir(Path(__file__).resolve().parent.parent)  # all paths are relative to the repository root


def client() -> anthropic.Anthropic:
    load_dotenv()
    return anthropic.Anthropic()


def text_of(message) -> str:
    """The answer text; empty if the model declined."""
    if message.stop_reason == "refusal":
        return ""
    return "".join(b.text for b in message.content if b.type == "text")


def cost(model: str, usage: list, batch: bool) -> dict:
    """Token totals and dollars for a list of usage objects."""
    tin, tout = sum(u.input_tokens for u in usage), sum(u.output_tokens for u in usage)
    dollars = (tin * PRICE[model][0] + tout * PRICE[model][1]) / 1e6 * (0.5 if batch else 1.0)
    return {"requests": len(usage), "input_tokens": tin, "output_tokens": tout, "cost_usd": round(dollars, 2)}


def direct(jobs: dict[str, dict], workers: int = 8) -> dict:
    """Run a few requests right away (pilots). Returns {custom_id: message}."""
    api = client()
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(jobs, pool.map(lambda params: api.messages.create(**params), jobs.values())))


def submit(name: str, jobs: dict[str, dict]) -> str:
    """Send all requests as one batch (half price) and remember its id under artifacts/followup."""
    batch = client().messages.batches.create(requests=[{"custom_id": k, "params": v} for k, v in jobs.items()])
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / f"{name}.json").write_text(json.dumps({"batch": batch.id, "requests": len(jobs)}))
    return batch.id


def collect(name: str) -> dict | None:
    """{custom_id: message} of a finished batch; None while it is still running. Failed requests are left out."""
    api, batch_id = client(), json.loads((STATE / f"{name}.json").read_text())["batch"]
    batch = api.messages.batches.retrieve(batch_id)
    print(name, batch.processing_status, batch.request_counts)
    if batch.processing_status != "ended":
        return None
    return {r.custom_id: r.result.message for r in api.messages.batches.results(batch_id)
            if r.result.type == "succeeded"}
