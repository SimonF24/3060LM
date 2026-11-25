"""
Post-training time used by a checkpoint's lineage, against the 24-hour budget: wall-clock time while each training
process runs, from process start, without the step-0 eval. Follows each stage's init back to
the pretrained base, summing every stage's training and eval time (results/sft.jsonl, results/rl.jsonl, which carry
time over resumes) plus the relabelling behind any SFT or RL replay trained on relabelled QA (results/relabel.jsonl). Time lost to a
crash after the last checkpoint isn't in these files; the supervisor logs show it.

Before starting a new stage from a checkpoint, check what's left: python budget.py rl-v3

Usage: python budget.py <stage name> [more ...]
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).parent.parent
BUDGET_H = 24.0


def load(name: str) -> list[dict]:
    path = ROOT / name
    return [json.loads(line) for line in open(path)] if path.exists() else []


def lineage(stage: str) -> list[tuple[str, float]]:
    """(stage, minutes) from the given stage back to the first post-training stage."""
    runs = {r["name"]: r for r in load("results/sft.jsonl") + load("results/rl.jsonl")}  # the last record of a name wins
    relabels = {r["out"]: r for r in load("results/relabel.jsonl")}
    chain, counted = [], set()
    while stage in runs:
        r = runs[stage]
        minutes = r["train_min"] + r.get("eval_s", 0) / 60
        config = r.get("config", {})
        for data_dir in filter(None, [config.get("data_dir"), config.get("replay_data")]):  # SFT data, RL replay
            if (meta := (ROOT / "3060lm" / data_dir / "meta.json")).exists():
                meta = json.loads(meta.read_text())
                # relabelled QA (qa_demos) and generated message sets (selfvote.py), each counted once per lineage
                for name in [meta.get("qa_demos")] + meta.get("messages", []):
                    if name in relabels and name not in counted:
                        counted.add(name)
                        chain.append((f"relabel {name}", relabels[name]["minutes"]))
        chain.append((stage, minutes))
        stage = Path(r["init"]).parent.name
    return chain


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        chain = lineage(stage)
        for name, minutes in reversed(chain):
            print(f"  {name:28s} {minutes / 60:6.2f} h")
        used = sum(m for _, m in chain) / 60
        print(f"{stage}: {used:.2f} h used, {BUDGET_H - used:.2f} h left of {BUDGET_H:.0f} h")
