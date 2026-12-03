"""Paired MuJoCo trials for adaptive gait, PPO ablation and passage perception."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .benchmark import run
from .world import Passage

SEEDS = (1307, 1601, 2141, 3229, 4523, 5021, 7351, 8369)
OPENINGS = ((60, 25), (46, 25), (60, 15), (50, 17), (46, 16), (44, 15), (42, 14))
STOP_CASES = ((35, 16), (46, 12))
FIELDS = (
    "course",
    "width_cm",
    "height_cm",
    "seed",
    "controller",
    "accepted",
    "outcome",
    "seconds",
    "body_height_cm",
    "foot_span_cm",
    "x_m",
    "max_lateral_m",
    "max_tilt_deg",
    "obstacle_contacts",
)


def trials():
    for seed in SEEDS:
        for course in ("narrow", "low", "mixed"):
            for name in ("neural", "adaptive", "no-ppo", "baseline"):
                yield course, None, seed, name
        for dims in OPENINGS:
            names = ["neural", "blind"]
            if dims in ((46, 16), (44, 15)):
                names.extend(["adaptive", "no-ppo", "baseline"])
            for name in names:
                yield "passage", dims, seed, name
        for dims in STOP_CASES:
            yield "passage", dims, seed, "neural"


def evaluate(trial):
    course, dims, seed, name = trial
    row = run(course, seed, controller=name, passage=Passage(*dims) if dims else None)
    row["obstacle_contacts"] = "|".join(row["obstacle_contacts"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("runs/direct.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.output.open(
        "w", encoding="utf-8", newline=""
    ) as out:
        writer = csv.DictWriter(
            out, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        for row in pool.map(evaluate, trials()):
            writer.writerow(row)
            if row["controller"] != "neural":
                continue
            if (row.get("width_cm"), row.get("height_cm")) in STOP_CASES:
                ok = (
                    row["outcome"] == "blocked"
                    and not row["obstacle_contacts"]
                    and row["x_m"] < 0.63
                )
            else:
                ok = row["accepted"]
            if not ok:
                failures.append(row)
    if failures:
        raise SystemExit(f"Failed neural trials: {failures}")


if __name__ == "__main__":
    main()
