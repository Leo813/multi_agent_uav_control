"""Print a dry D+ wind plan, or run the verified local native backend explicitly."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from uav_control import wind_curriculum


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--execute", type=Path, metavar="VALIDATION_DIR")
    args = parser.parse_args()
    if args.execute is None:
        print(json.dumps(dict(source=wind_curriculum.SOURCE, probes=[
            wind_curriculum.plan(name, "dry", seed=0)["wind_stage"] for name in wind_curriculum.PROBES],
            stages=wind_curriculum.CAPS, seeds=[0, 1], shared_updates=sum(wind_curriculum.CAPS.values()),
            training=35389440, evaluations=9600000, combined=44989440), indent=2))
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
    campaign.execute(wind_curriculum.run)


if __name__ == "__main__":
    main()
