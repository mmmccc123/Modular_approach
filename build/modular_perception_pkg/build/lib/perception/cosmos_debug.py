#!/usr/bin/env python3
"""Quick CLI to test Cosmos Reason2 debug/live modes without ROS2."""

import argparse
import json

from perception.cosmos_client import CosmosMode, load_settings, query_cosmos


def main():
    parser = argparse.ArgumentParser(description="Test Cosmos Reason2 perception modes")
    parser.add_argument(
        "--mode",
        choices=[m.value for m in CosmosMode],
        help="Override cosmos_mode from perception_settings.yaml",
    )
    parser.add_argument(
        "--fixture",
        help="Override cosmos_fixture (e.g. instruction_navigate.json)",
    )
    parser.add_argument(
        "--prompt",
        default="Go to the red brick after passing the blue brick.",
        help="Navigation instruction to parse",
    )
    args = parser.parse_args()

    settings = load_settings()
    mode = args.mode or settings.get("cosmos_mode", CosmosMode.DEBUG.value)
    fixture = args.fixture or settings.get("cosmos_fixture")

    print(f"Mode: {mode}")
    if mode == CosmosMode.DEBUG.value:
        print(f"Fixture: {fixture}")

    result = query_cosmos(
        prompt=args.prompt,
        mode=mode,
        fixture_name=fixture,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
