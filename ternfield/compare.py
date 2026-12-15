"""Compare two runs made on the same seeds.

python -m ternfield.compare runs/a/report.json runs/b/report.json
"""

import argparse

from ternfield.record import load_report
from ternfield.stats import mcnemar_exact, paired_difference, wilson_interval

MUST_MATCH = ("suite_version", "task", "split", "seed_commitment")


def compare(report_a: dict, report_b: dict) -> dict:
    a, b = report_a["contract"], report_b["contract"]
    differing = [key for key in MUST_MATCH if a[key] != b[key]]
    if a.get("task_version", 1) != b.get("task_version", 1):
        differing.append("task_version")
    if differing:
        raise SystemExit(f"runs are not comparable: they differ in {differing}")
    outcomes_a = {e["slot"]: e["success"] for e in report_a["episodes"]}
    outcomes_b = {e["slot"]: e["success"] for e in report_b["episodes"]}
    slots = sorted(set(outcomes_a) & set(outcomes_b))
    if not slots:
        raise SystemExit("runs share no completed episodes")
    wins_a = [outcomes_a[s] for s in slots]
    wins_b = [outcomes_b[s] for s in slots]
    only_a = sum(x and not y for x, y in zip(wins_a, wins_b))
    only_b = sum(y and not x for x, y in zip(wins_a, wins_b))
    difference, low, high = paired_difference(wins_a, wins_b)
    return {
        "n": len(slots),
        "successes_a": sum(wins_a),
        "successes_b": sum(wins_b),
        "interval_a": wilson_interval(sum(wins_a), len(slots)),
        "interval_b": wilson_interval(sum(wins_b), len(slots)),
        "only_a": only_a,
        "only_b": only_b,
        "difference": difference,
        "difference_interval": (low, high),
        "mcnemar_p": mcnemar_exact(only_a, only_b),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("report_a")
    p.add_argument("report_b")
    args = p.parse_args()
    r = compare(load_report(args.report_a), load_report(args.report_b))
    n = r["n"]
    for label, key in (("A", "a"), ("B", "b")):
        k = r[f"successes_{key}"]
        low, high = r[f"interval_{key}"]
        print(f"{label}: {k}/{n} = {k / n:.1%}  (95% Wilson {low:.1%} to {high:.1%})")
    low, high = r["difference_interval"]
    print(f"A - B: {r['difference']:+.1%}  (95% paired bootstrap {low:+.1%} to {high:+.1%})")
    print(f"discordant episodes: {r['only_a']} only A, {r['only_b']} only B; exact McNemar p = {r['mcnemar_p']:.4g}")


if __name__ == "__main__":
    main()
