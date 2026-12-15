"""Run reports: the contract, per-episode records and trajectory sidecars."""

import hashlib
import json
import os
import platform
from pathlib import Path

import mujoco
import numpy as np

from ternfield import VERSION, fetch_assets
from ternfield.perturb import Perturbation
from ternfield.seeds import seed_commitment
from ternfield.tasks import TASKS

PACKAGE_DIR = Path(__file__).parent
REPORT_NAME = "report.json"
AGENT_SIDECAR = "trajectories.jsonl"
TRANSCRIPT_SIDECAR = "transcripts.jsonl"
USAGE_KEYS = ("api_requests", "prompt_tokens", "completion_tokens")
OPTIONAL_USAGE_KEYS = ("reasoning_tokens", "cost_usd")
POLICY_SIDECAR_DIR = "trajectories"


def source_digest() -> tuple[str, dict[str, str]]:
    """SHA-256 of every file in the package (code and assets), and one digest over all of them."""
    files = sorted(p for p in PACKAGE_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    per_file = {p.relative_to(PACKAGE_DIR).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    combined = hashlib.sha256("".join(f"{name}:{digest}\n" for name, digest in per_file.items()).encode())
    return combined.hexdigest(), per_file


def make_contract(
    task: str,
    interface: str,
    observation_mode: str | None,
    controller: str,
    perturbation: Perturbation,
    split: str,
    master: str,
    n_episodes: int,
    llm: dict | None = None,
    policy_file: str | None = None,
    program_file: str | None = None,
    think_time_scale: float | None = None,
    scripted_think_time_s: float | None = None,
    slots: list[int] | None = None,
    policy_type: str | None = None,
) -> dict:
    """`llm` holds what identifies a model run: model, host, sampling settings and prompt digests.
    `policy_file` is the path of a submitted policy; the contract keeps its name and digest.
    `program_file` likewise for a submitted program.
    `think_time_scale` is set for agent runs, `scripted_think_time_s` for scripted agent controllers.
    `slots` is set for a run of chosen slots (--slots) and is then recorded as its first and last slot; a run of
    the first `n_episodes` slots has no such entry, as before the option existed.
    `policy_type` is set for a run in a mode of the general robot interface: the mode's name ("code", "manual",
    "full").
    `task_version` is there for a task that has changed since its first results; runs of different versions of a
    task are not comparable."""
    policy_path = Path(policy_file) if policy_file else None
    program_path = Path(program_file) if program_file else None
    combined, per_file = source_digest()
    return {
        "suite_version": VERSION,
        "task": task,
        "interface": interface,
        "observation_mode": observation_mode,
        "controller": controller,
        "perturbation": perturbation.to_dict(),
        "think_time_scale": think_time_scale,
        "scripted_think_time_s": scripted_think_time_s,
        "split": split,
        "seed_commitment": seed_commitment(master),
        "n_episodes": n_episodes,
        "llm": llm,
        "policy_file": policy_path.name if policy_path else None,
        "policy_file_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest() if policy_path else None,
        "program_file": program_path.name if program_path else None,
        "program_sha256": hashlib.sha256(program_path.read_bytes()).hexdigest() if program_path else None,
        "source_sha256": combined,
        "source_files": per_file,
        "external_assets": dict(fetch_assets.PINNED),  # pinned commits of the models fetched by fetch_assets
        "mujoco_version": mujoco.__version__,
        "python_version": platform.python_version(),
        **({} if slots is None else {"slots": [slots[0], slots[-1]]}),
        **({} if policy_type is None else {"policy_type": policy_type}),
        **({} if TASKS[task].version == 1 else {"task_version": TASKS[task].version}),
    }


def _plain(value):
    """Convert numpy scalars and arrays so the value can be written as JSON."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class RunRecorder:
    """Writes report.json after every episode so an interrupted run can resume."""

    def __init__(self, out_dir: str | Path, contract: dict):
        self.out_dir = Path(out_dir)
        self.path = self.out_dir / REPORT_NAME
        if self.path.exists():
            report = json.loads(self.path.read_text())
            if report["contract"] != contract:
                changed = sorted(k for k in contract if report["contract"].get(k) != contract[k])
                raise SystemExit(f"{self.path} was produced under a different contract (differs in: {changed})")
            self.report = report
        else:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.report = {"contract": contract, "episodes": [], "infra_errors": []}

    def completed_slots(self) -> set[int]:
        """Slots with a judged episode; slots that ended in an infrastructure error are run again."""
        return {episode["slot"] for episode in self.report["episodes"]}

    def add_infra_error(self, entry: dict) -> None:
        """Note an episode the API failed on. It is not an episode result and does not count."""
        self._forget_infra_error(entry["slot"])
        self.report["infra_errors"].append(_plain(entry))
        self._write()

    def _forget_infra_error(self, slot: int) -> None:
        self.report["infra_errors"] = [e for e in self.report["infra_errors"] if e["slot"] != slot]

    def add(self, episode: dict, trajectory, transcript: list | None = None) -> None:
        """Store the sidecars first, then commit the episode to the report."""
        slot = episode["slot"]
        self._forget_infra_error(slot)
        if transcript is not None:
            with open(self.out_dir / TRANSCRIPT_SIDECAR, "a") as sidecar:
                sidecar.write(json.dumps({"slot": slot, "messages": _plain(transcript)}) + "\n")
        if self.report["contract"]["interface"] == "agent":
            with open(self.out_dir / AGENT_SIDECAR, "a") as sidecar:
                labels = {k: episode[k] for k in ("policy_type",) if k in episode}
                sidecar.write(json.dumps({"slot": slot, **labels, "calls": _plain(trajectory)}) + "\n")
        else:
            folder = self.out_dir / POLICY_SIDECAR_DIR
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder / f"slot_{slot:04d}.npz", actions=np.asarray(trajectory, dtype=np.float64))
        self.report["episodes"].append(_plain(episode))
        self.report["episodes"].sort(key=lambda e: e["slot"])
        self._write()

    def _write(self) -> None:
        if self.report["contract"]["llm"] is not None:
            entries = self.report["episodes"] + self.report["infra_errors"]
            self.report["totals"] = {key: sum(e[key] for e in entries) for key in USAGE_KEYS}
            for key in OPTIONAL_USAGE_KEYS:  # only some servers report these; None where they did not
                reported = [e[key] for e in entries if e.get(key) is not None]
                if reported:
                    self.report["totals"][key] = sum(reported)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.report, indent=1))
        os.replace(temporary, self.path)


def load_report(path: str | Path) -> dict:
    path = Path(path)
    return json.loads((path / REPORT_NAME if path.is_dir() else path).read_text())


def load_trajectory(run_dir: str | Path, interface: str, slot: int):
    """Recorded tool calls (agent) or the full action array (policy) for one episode."""
    run_dir = Path(run_dir)
    if interface == "policy":
        return np.load(run_dir / POLICY_SIDECAR_DIR / f"slot_{slot:04d}.npz")["actions"]
    calls = None
    for line in (run_dir / AGENT_SIDECAR).read_text().splitlines():
        entry = json.loads(line)
        if entry["slot"] == slot:
            calls = entry["calls"]
    if calls is None:
        raise KeyError(f"no trajectory recorded for slot {slot}")
    return calls
