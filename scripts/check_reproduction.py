"""Compare regenerated evaluation results with the published ones.

    python scripts/check_reproduction.py --published DIR --reproduced DIR

Greedy decoding with fixed seeds makes compile/correctness outcomes
reproducible on the same GPU type and software stack. Speedups are physical
measurements, so they are compared with a tolerance rather than exactly.
Exit code 1 means a correctness-level metric differs.
"""

import argparse
import json
import sys
from pathlib import Path

EXACT = ["compile_rate", "correctness_rate"]
MEASURED = ["fast_1_0_rate", "median_speedup", "best_speedup"]
SPEEDUP_TOLERANCE = 0.15  # relative


def load(directory: Path):
    results = {}
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "correctness_rate" in data:
            results[path.stem] = data
    return results


def close(a, b):
    if a is None or b is None:
        return a == b
    if a == b:
        return True
    return abs(a - b) <= SPEEDUP_TOLERANCE * max(abs(a), abs(b))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--reproduced", type=Path, required=True)
    args = parser.parse_args()

    published, reproduced = load(args.published), load(args.reproduced)
    shared = sorted(set(published) & set(reproduced))
    if not shared:
        print("No evaluation files in common; nothing to compare.")
        return 1

    mismatches = 0
    header = f"{'result':<24}{'metric':<20}{'published':>12}{'reproduced':>12}  match"
    print(header)
    print("-" * len(header))
    for name in shared:
        for metric in EXACT + MEASURED:
            p, r = published[name].get(metric), reproduced[name].get(metric)
            ok = p == r if metric in EXACT else close(p, r)
            mismatches += metric in EXACT and not ok
            mark = "yes" if ok else ("NO" if metric in EXACT else "~ (timing noise)")
            print(f"{name:<24}{metric:<20}{str(p):>12}{str(r):>12}  {mark}")
    skipped = sorted(set(published) - set(reproduced))
    if skipped:
        print(f"\nNot regenerated in this mode: {', '.join(skipped)}")
    verdict = "All correctness metrics match." if not mismatches else (
        f"{mismatches} correctness mismatches."
    )
    print(f"\n{verdict}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
