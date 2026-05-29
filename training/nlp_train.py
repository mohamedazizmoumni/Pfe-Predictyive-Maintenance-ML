"""Train and persist the NLP failure classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from services.nlp_service import NLPService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the maintenance NLP model")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional CSV file with text,label columns",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write the training summary as JSON",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    service = NLPService()
    result = service.train({"datasetPath": args.dataset} if args.dataset else None)

    print(result.model_dump_json(indent=2))
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(result.model_dump(), handle, indent=2)


if __name__ == "__main__":
    main()
