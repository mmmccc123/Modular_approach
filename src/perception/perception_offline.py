#!/usr/bin/env python3
"""Run full perception tick offline (no ROS, no camera)."""

import argparse
import json

from perception.perception_pipeline import bundle_to_json, run_offline_tick


def main():
    parser = argparse.ArgumentParser(description="Offline full perception tick with Cosmos debug")
    parser.add_argument(
        "--instruction",
        default=None,
        help="Navigation instruction (defaults to perception_settings.yaml)",
    )
    args = parser.parse_args()

    bundle = run_offline_tick(instruction=args.instruction)
    print(bundle_to_json(bundle))


if __name__ == "__main__":
    main()
