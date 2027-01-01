"""Print a dry Stage 2B plan, or run the verified local native backend explicitly."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from uav_control import precision


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--execute", type=Path, metavar="VALIDATION_DIR")
    args = parser.parse_args()
    if args.execute is None:
        print(json.dumps(dict(source=precision.SOURCE, probes=[
            precision.plan(name, "dry", seed=0)["precision"] for name in precision.PROBES],
            phases=precision.PHASES, seeds=[0, 1], shared_updates=precision.CAP,
            training=2949120, evaluations=1408000, combined=4357120), indent=2))
        return

    root = Path(__file__).resolve().parents[1]
    path = args.execute.resolve()
    if not __debug__ or not path.is_relative_to(root / "outputs" / "validation"):
        parser.error("Use a prepared validation directory with assertions enabled")
    manifest = json.loads((path / "source.json").read_text(encoding="utf8"))
    for name in ("campaign.py", "common.py", "verify.py", "native.py"):
        file = path / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != manifest["files"][file.relative_to(root).as_posix()]:
            parser.error("Backend differs from the verified manifest")
    sys.path.insert(0, str(path))
    import campaign
    campaign.execute(precision.run)


if __name__ == "__main__":
    main()
