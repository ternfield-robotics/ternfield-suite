"""One attempt of one job on one seed slot: the suite's session in manual mode, the clock rule, and the records.

The clock rule is the suite's (`ternfield.controllers.llm_agent.run_llm`): the time the caller took to decide is
charged with `AgentSession.think` before the call is carried out. Here that time is what passed between handing
out the last result and receiving the next call; for the first call, since the tools were last listed."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from ternfield import families
from ternfield.agent import AgentSession
from ternfield.general import modes
from ternfield.perturb import Perturbation
from ternfield.record import REPORT_NAME, RunRecorder, make_contract
from ternfield.seeds import episode_seed, load_master
from ternfield.tasks import TASKS

MODE = modes.MANUAL
OBSERVATION_MODE = "state"  # what `ternfield.run` passes when the flag is left out; the general tools do not read it
THINK_TIME_SCALE = 1.0
CONTROLLER = "mcp"  # the run contract's `controller`
REWARD_NAME = "reward.json"
INCOMPLETE_NAME = "incomplete.json"
LEFT = "the harness closed the connection before the attempt ended"
ENDED = "episode_over"  # the status the suite gives a call after the end


class Attempt:
    def __init__(
        self, task: str, slot: int, split: str, master_file: str | None, out_dir: Path, clock=time.perf_counter
    ):
        family = families.of_task(task)
        if family is None or not family.general:
            raise SystemExit(f"{task} is not a job on the general robot interface")
        if (out_dir / REPORT_NAME).exists():
            raise SystemExit(f"{out_dir} already holds an attempt; give another --out")
        self.slot, self.split, self.out_dir = slot, split, out_dir
        self.master = load_master(split, master_file)
        seed = episode_seed(self.master, split, slot)
        self.session = AgentSession(task, seed, OBSERVATION_MODE, Perturbation(), THINK_TIME_SCALE, MODE)
        self.reward: dict | None = None  # set when the attempt has ended and its records are written
        self._clock = clock
        self._started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._started = clock()
        self._waiting_since: float | None = None  # when the caller last got what it decides on

    def tools_listed(self) -> None:
        """The caller has the tools: until its first call, its think time counts from here."""
        if not self.session.calls:
            self._waiting_since = self._clock()

    def call(self, name: str, arguments: dict) -> dict:
        """One tool call, after charging the think time before it; the suite's result, images as PNG bytes."""
        session = self.session
        if not session.done:
            session.think(0.0 if self._waiting_since is None else self._clock() - self._waiting_since)
        if session.done:  # also when the think time has just used up the time limit, as in the suite
            result = {
                "status": ENDED,
                "error": f"the attempt has ended ({session.end_reason}); nothing more can be done",
            }
        else:
            result = session.call(name, arguments)
        if session.done and self.reward is None:
            self.reward = self._write_records()
        self._waiting_since = self._clock()
        return result

    def _write_records(self) -> dict:
        """The run directory `ternfield.run` writes (report.json, trajectories.jsonl), and reward.json."""
        session, task = self.session, self.session.task
        outcome = session.result()
        robot_time_s = round(outcome["sim_time"] - outcome["think_time_s"] * THINK_TIME_SCALE, 3)
        episode = {
            "slot": self.slot,
            "started_at": self._started_at,
            **outcome,
            "wall_seconds": round(self._clock() - self._started, 3),
            "policy_type": MODE.name,
            "robot_time_s": robot_time_s,
        }
        contract = make_contract(
            task, "agent", OBSERVATION_MODE, CONTROLLER, Perturbation(), self.split, self.master, 1,
            think_time_scale=THINK_TIME_SCALE, slots=[self.slot], policy_type=MODE.name,
        )  # fmt: skip
        recorder = RunRecorder(self.out_dir, contract)
        recorder.add(episode, session.calls)
        recorded = recorder.report["episodes"][0]  # the episode as the report holds it: plain JSON values
        reward = {
            "reward": int(recorded["success"]),
            "success": recorded["success"],
            "task": task,
            "task_version": contract.get("task_version", 1),
            "split": self.split,
            "slot": self.slot,
            "end_reason": recorded["end_reason"],
            "failure_category": recorded["failure_category"],
            "diagnosis": recorded["diagnosis"],
            "sim_time_s": round(recorded["sim_time"], 3),
            "think_time_s": recorded["think_time_s"],
            "robot_time_s": robot_time_s,
            "tool_calls": recorded["tool_calls"],
            "invalid_calls": recorded["invalid_calls"],
            "metrics": recorded["metrics"],
            "trajectory_sha256": recorded["trajectory_sha256"],
        }
        (self.out_dir / REWARD_NAME).write_text(json.dumps(reward, indent=1) + "\n")
        return reward

    def _write_incomplete(self) -> None:
        """The note an attempt leaves that was given up before its end. It is not judged and has no run records:
        the suite counts an unfinished episode as unfinished, not as a failure."""
        session = self.session
        incomplete = {
            "task": session.task,
            "task_version": TASKS[session.task].version,
            "split": self.split,
            "slot": self.slot,
            "started_at": self._started_at,
            "reason": LEFT,
            "tool_calls": session.tool_calls,
            "invalid_calls": session.invalid_calls,
            "sim_time_s": round(float(session.sim.time), 3),
            "think_time_s": round(session.think_time_s, 3),
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / INCOMPLETE_NAME).write_text(json.dumps(incomplete, indent=1) + "\n")

    def close(self) -> None:
        """Stop the simulator; an attempt that has not ended leaves `incomplete.json`."""
        if self.reward is None:
            self._write_incomplete()
        self.session.close()
