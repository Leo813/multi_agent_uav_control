"""Generate four validated retrospective plans offline in a new directory."""

import argparse
import json
from pathlib import Path

from uav_control._curriculum_runs import read
from uav_control.controllers import CONTROLLERS
from uav_control.curriculum import resolve_curriculum


def plan(task):
    source = Path(__file__).resolve().parents[1] / "examples" / "comparison" / f"{task}.json"
    doc = read(source)
    doc.update(name=f"recovery-v1-{task}", retrospective="v1", moving_window=20 if task == "SARL" else 30)
    doc["common"]["runtime"]["checkpoint_interval"] = 16 if task == "SARL" else 24
    for stage in doc["stages"]:
        stage["block_transitions"] = 786432
    return doc


def generate(destination):
    plans = {task: plan(task) for task in CONTROLLERS}
    resolved = {task: resolve_curriculum(doc) for task, doc in plans.items()}
    destination.mkdir(parents=True)
    for folder, documents in (("inputs", plans), ("resolved", resolved)):
        (destination / folder).mkdir()
        for task, doc in documents.items():
            (destination / folder / f"{task}.json").write_text(
                json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    generate(parser.parse_args().destination)
