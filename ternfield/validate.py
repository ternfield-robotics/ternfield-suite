"""Run the full baseline validation matrix and summarise it.

python -m ternfield.validate runs/validation-0.4
python -m ternfield.validate runs/validation-0.4 --tasks belt_pick_50 --only think
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ternfield import families
from ternfield import run as run_module
from ternfield.summary import build_summary
from ternfield.tasks import TASKS

AGENT_EPISODES = 50
STREAM_EPISODES = 20  # belt_stream: an episode is minutes of simulated time
POLICY_EPISODES = 20
NOISE_LEVELS_MM = (0, 2, 5, 10, 20)
THINK_TIMES_S = (0, 0.5, 1, 2, 5, 10)  # per decision, for the latency-tolerance curve of dynamic tasks


def _job(task: str, interface: str, controller: str, episodes: int, out: Path, *extra: str) -> list[str]:
    """Arguments for one run; the output directory comes last."""
    return [
        "--task",
        task,
        "--interface",
        interface,
        "--controller",
        controller,
        "--episodes",
        str(episodes),
        *extra,
        "--out",
        str(out),
    ]


def _family_jobs(task: str, family: families.Family, out: Path) -> list[list[str]]:
    """A registered family: its scripted controllers and, for a dynamic task, the reference under think time."""
    scripted = [c for c in run_module.family_controllers(family) if c not in ("llm", "program")]
    jobs = [_job(task, "agent", c, AGENT_EPISODES, out / f"{task}-agent-{c}") for c in scripted]
    for think in THINK_TIMES_S if TASKS[task].dynamic else ():
        name = f"{task}-agent-think-{think:04.1f}s"
        jobs.append(_job(task, "agent", "reference", AGENT_EPISODES, out / name, "--think-time", f"{think:g}"))
    return jobs


def task_jobs(task: str, out: Path) -> list[list[str]]:
    """Every validation run of one task."""
    spec = TASKS[task]
    family = families.of_task(task)
    if family is not None:
        return _family_jobs(task, family, out)
    controllers = ["reference", "idle", "random", "wrong_object"]
    if spec.family == "belt_pick":
        controllers.insert(1, "reference_naive")
    if spec.family == "belt_stream":
        controllers.append("take_everything")
    agent_episodes = STREAM_EPISODES if spec.family == "belt_stream" else AGENT_EPISODES
    jobs = [_job(task, "agent", c, agent_episodes, out / f"{task}-agent-{c}") for c in controllers]
    # The policy interface has no reference controller for dynamic tasks.
    for controller in ("idle",) if spec.dynamic else ("reference", "idle"):
        jobs.append(_job(task, "policy", controller, POLICY_EPISODES, out / f"{task}-policy-{controller}"))
    for noise in NOISE_LEVELS_MM:
        name = f"{task}-agent-noise-{noise:02d}mm"
        jobs.append(_job(task, "agent", "reference", agent_episodes, out / name, "--perturb", f"obs_noise_mm={noise}"))
    if spec.dynamic:
        for think in THINK_TIMES_S:
            name = f"{task}-agent-think-{think:04.1f}s"
            jobs.append(_job(task, "agent", "reference", agent_episodes, out / name, "--think-time", f"{think:g}"))
    return jobs


def matrix(out: Path, tasks=tuple(TASKS)) -> list[list[str]]:
    return [job for task in tasks for job in task_jobs(task, out)]


def _run_job(argv: list[str]) -> str:
    run_module.run(run_module.parser().parse_args(argv))
    return argv[-1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=list(TASKS), help="default: all")
    p.add_argument("--only", metavar="TEXT", help="only the runs whose directory name contains TEXT")
    p.add_argument("--episodes", type=int, help="episodes per run instead of the validation counts")
    args = p.parse_args()
    jobs = [job for job in matrix(args.directory, args.tasks) if not args.only or args.only in Path(job[-1]).name]
    if args.episodes is not None:
        for job in jobs:
            job[job.index("--episodes") + 1] = str(args.episodes)
    with ProcessPoolExecutor(args.workers) as pool:
        for finished in pool.map(_run_job, jobs):
            print("done", finished, flush=True)
    text = build_summary(args.directory)
    (args.directory / "SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
