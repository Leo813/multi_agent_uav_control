"""Generate four validated retrospective plans offline in a new directory."""

import argparse
import json
from pathlib import Path

from uav_control._curriculum_runs import read
from uav_control.controllers import CONTROLLERS
from uav_control.curriculum import resolve_curriculum


def plan(task, num_envs=512, *, pause_after_first=False):
    if type(num_envs) is not int or num_envs not in (512, 1024):
        raise ValueError("num_envs must be 512 or 1024")
    source = Path(__file__).resolve().parents[1] / "examples" / "comparison" / f"{task}.json"
    doc = read(source)
    doc.update(name=f"recovery-v1-{task}", retrospective="v1", moving_window=20 if task == "SARL" else 30)
    if num_envs == 1024:
        doc["name"] += "-1024"
    doc["common"]["runtime"].update(num_envs=num_envs, checkpoint_interval=16 if task == "SARL" else 24)
    block = 1536 * num_envs
    for stage, cap in zip(doc["stages"], (10, 10, 10, 20), strict=True):
        stage.update(block_transitions=block, max_transitions=block * cap)
    if pause_after_first:
        doc["stages"][0]["pause_after"] = True
    return doc


def generate(destination, num_envs=512, *, pause_after_first=False):
    plans = {task: plan(task, num_envs, pause_after_first=pause_after_first) for task in CONTROLLERS}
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
    parser.add_argument("--num-envs", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--pause-after-first", action="store_true", help="Pause after passing Stage 1")
    args = parser.parse_args()
    generate(args.destination, args.num_envs, pause_after_first=args.pause_after_first)
