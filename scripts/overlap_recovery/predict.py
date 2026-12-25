"""Export proposed joins without reading truth or changing the source store."""

import argparse
import csv
from pathlib import Path

from .bridge import propose
from .reference import load_reference
from .support import path_evidence


def ranked(xyz, edges, evidence, weight):
    return propose(
        xyz, edges, min_gap=1, max_gap=2, gate=30, appearance=evidence, weight=weight
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Four-view 8-bit splitter run")
    parser.add_argument("output", type=Path, help="New CSV file")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument(
        "--budget", type=int, required=True, help="Maximum number of joins"
    )
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("budget must be nonnegative")
    xyz, edges, pixels = load_reference(args.run_dir, args.first, args.last)
    result = ranked(xyz, edges, path_evidence(args.run_dir, pixels), 5)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cost", "frame", "row", "next_frame", "next_row"])
        writer.writerows(result[: args.budget])


if __name__ == "__main__":
    main()
