"""Inspect validated experiment profiles without starting a campaign."""

import argparse
import dataclasses
import json
import pathlib

from runtime import experiment_config
from runtime import source_identity


def main() -> int:
    """Prints a complete profile and release identity, with no external I/O."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=pathlib.Path)
    args = parser.parse_args()
    config = experiment_config.read_config(args.profile)
    print(
        json.dumps(
            {
                "parameters": dataclasses.asdict(config),
                "source": dataclasses.asdict(
                    source_identity.identify(
                        pathlib.Path(__file__).resolve().parents[1]
                    )
                ),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
