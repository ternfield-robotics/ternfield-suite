"""Build a Markdown summary table from every report under a directory.

python -m ternfield.summary runs/validation-0.2
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from ternfield.stats import wilson_interval
from ternfield.tasks import TASKS

HEADER = (
    "| run | task | interface | controller | mode | noise mm | success | units | rate | 95% Wilson | mean calls/steps "
    "| mean wall s | failures | mean yield | belt mm/s | think scale | mean think s | median latency s |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
)
# Mode: of a run on the general robot interface (code, manual, full), beside the controller and its model. Units,
# fridge only: units placed of units wanted, summed over the episodes. Mean yield, belt_stream only: the share of the wanted cubes that ended in the tray. The last four columns:
# carrier speed of a belt task; the run's think time scale; think time per episode (model latency, or what
# --think-time charged); median latency of one completion in a model run.


def _failure_label(episode: dict) -> str:
    category, diagnosis = episode["failure_category"], episode["diagnosis"]
    return category if category == diagnosis else f"{category}/{diagnosis}"


def _clock_columns(contract: dict, episodes: list[dict]) -> str:
    spec = TASKS.get(contract["task"])
    belt = f"{spec.belt_speed * 1000:g}" if spec and spec.belt_speed else "-"
    scale = contract.get("think_time_scale")
    think = [e["think_time_s"] for e in episodes if "think_time_s" in e]
    latencies = [latency for e in episodes for latency in e.get("latencies_s", [])]
    return " | ".join(
        [
            belt,
            "-" if scale is None else f"{scale:g}",
            f"{sum(think) / len(think):.2f}" if think else "-",
            f"{median(latencies):.2f}" if latencies else "-",
        ]
    )


def _mean_yield(episodes: list[dict]) -> str:
    yields = [e["metrics"]["yield"] for e in episodes if "yield" in e.get("metrics", {})]
    return f"{sum(yields) / len(yields):.2f}" if yields else "-"


def _units(episodes: list[dict]) -> str:
    counted = [e["metrics"] for e in episodes if "units_wanted" in e.get("metrics", {})]
    if not counted:
        return "-"
    return f"{sum(m['units_placed'] for m in counted)}/{sum(m['units_wanted'] for m in counted)}"


def _row(name: str, report: dict) -> str:
    contract, episodes = report["contract"], report["episodes"]
    n = len(episodes)
    successes = sum(e["success"] for e in episodes)
    failures = Counter(_failure_label(e) for e in episodes if not e["success"])
    failure_text = ", ".join(f"{category} {count}" for category, count in failures.most_common()) or "-"
    if report["infra_errors"]:
        failure_text += f" (plus {len(report['infra_errors'])} infra_error, not counted)"
    controller = contract["controller"]
    if contract["llm"]:
        controller += f" {contract['llm']['model']}"
    noise = f"{contract['perturbation']['obs_noise_mm']:g}"
    mode = contract.get("policy_type", "-")
    start = f"| {name} | {contract['task']} | {contract['interface']} | {controller} | {mode} | {noise} "
    end = f"| {_mean_yield(episodes)} | {_clock_columns(contract, episodes)} |\n"
    if n == 0:
        return start + f"| 0/0 | - | - | - | - | - | {failure_text} " + end
    low, high = wilson_interval(successes, n)
    effort = sum(e.get("tool_calls", e.get("steps")) for e in episodes) / n
    wall = sum(e["wall_seconds"] for e in episodes) / n
    return (
        start + f"| {successes}/{n} | {_units(episodes)} | {successes / n:.0%} | {low:.0%} to {high:.0%} | {effort:.1f} | {wall:.2f} "
        f"| {failure_text} " + end
    )


def build_summary(directory: Path) -> str:
    reports = {p.parent.name: json.loads(p.read_text()) for p in sorted(directory.glob("*/report.json"))}
    if not reports:
        raise SystemExit(f"no reports under {directory}")
    first = next(iter(reports.values()))["contract"]
    lines = [
        f"# Validation summary ({first['suite_version']})\n\n",
        f"MuJoCo {first['mujoco_version']}, Python {first['python_version']}, "
        f"source digest `{first['source_sha256'][:16]}`.\n\n",
        HEADER,
    ]
    lines += [_row(name, report) for name, report in reports.items()]
    return "".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    text = build_summary(args.directory)
    (args.directory / "SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
