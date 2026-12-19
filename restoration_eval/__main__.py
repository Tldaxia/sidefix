"""Offline benchmark CLI. Never starts a policy or simulator."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .catalog import PROTOCOL, catalog, plan
from .prompts import prompts
from .report import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preview = sub.add_parser(
        "plan", help="Validate the catalog and show the experiment design"
    )
    preview.add_argument(
        "--list", action="store_true", help="Include scene mappings and all trial IDs"
    )
    score = sub.add_parser("score", help="Score JSON Lines records offline")
    score.add_argument("input", type=Path)
    score.add_argument("--out", type=Path, required=True, help="New JSON report file")
    args = parser.parse_args()
    try:
        scenes = catalog()
        if args.command == "plan":
            trials = list(plan(scenes))
            output = {
                "protocol": PROTOCOL,
                "scene_count": len(scenes),
                "per_policy": len(scenes) * len(PROTOCOL["seeds"]),
                "total": len(trials),
            }
            if args.list:
                output.update(
                    scenes=[
                        {**asdict(s), "prompts": prompts(s)} for s in scenes.values()
                    ],
                    trials=trials,
                )
        else:
            with args.input.open(encoding="utf-8") as stream:
                result = report(
                    scenes, (json.loads(line) for line in stream if line.strip())
                )
            if not result["episodes"]:
                parser.error("No records to score")
            payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
            with args.out.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
            output = {p: data["overall"] for p, data in result["policies"].items()}
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
