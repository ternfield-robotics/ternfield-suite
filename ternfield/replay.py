"""Re-simulate recorded episodes and verify outcome and trajectory hash.

python -m ternfield.replay runs/stack-reference --slots 0 3
python -m ternfield.replay runs/stack-reference --random 5
python -m ternfield.replay runs/stack-reference --slots 0 --video out.mp4
"""

import argparse
import random

import imageio.v2 as imageio

from ternfield.agent import THINK_ENTRY, AgentSession
from ternfield.controllers.program import program_result
from ternfield.env import TabletopEnv
from ternfield.general import code, modes
from ternfield.perturb import Perturbation
from ternfield.record import load_report, load_trajectory
from ternfield.seeds import episode_seed, load_master, seed_commitment

VIDEO_SIZE = (640, 480)
VIDEO_FPS = 25
FRAME_EVERY = 2  # control steps per frame: 50 Hz / 25 fps


def _capture_with(on_frame, picture=None, speed: int = 1):
    """A step callback that hands every video frame to `on_frame`; `picture(sim)` replaces the desk camera. At
    `speed` N only every Nth frame is taken, so the video runs N times as fast as the simulated time."""

    def on_step(sim):
        if sim.steps % (FRAME_EVERY * speed) == 0:
            on_frame(sim.render("presentation", *VIDEO_SIZE) if picture is None else picture(sim))

    return on_step


def _play(session: AgentSession, call: dict, film) -> None:
    """One recorded entry, done again. A film that shows the controller's actions (it has `begin` and `end`) is
    told when each one starts and what it returned; a think period is an action too."""
    narrated = hasattr(film, "begin")
    if narrated:
        film.begin(call["tool"], call["args"], session.sim.time)
    result = {}
    if call["tool"] == THINK_ENTRY:
        session.think(call["args"]["seconds"])
    elif call["tool"] == code.TOOL:
        result = code.replay(session, call, film if narrated else None)  # the film is told of its robot calls too
    else:
        result = session.call(call["tool"], call["args"])
    if narrated:
        film.end(result, session.sim.time)


def replay_episode(
    run_dir: str, report: dict, slot: int, master: str, on_frame=None, video_speed: int = 1, video_label: str | None = None
) -> dict:
    """Run the recorded actions again, under the run's perturbation, and return the fresh result.

    `on_frame` is called with every video frame as it is rendered, so that nothing has to keep them all.
    `video_label` is the name a film gives the controller."""
    contract = report["contract"]
    perturbation = Perturbation.from_dict(contract["perturbation"])
    seed = episode_seed(master, contract["split"], slot)
    trajectory = load_trajectory(run_dir, contract["interface"], slot)
    if contract["interface"] == "agent":
        session = AgentSession(
            contract["task"], seed, contract["observation_mode"], perturbation, contract["think_time_scale"],
            modes.named(contract["policy_type"]) if "policy_type" in contract else None,
        )
        film = None
        if on_frame is not None and session.sim.cell is not None and session.sim.cell.video is not None:
            film = session.sim.cell.video(contract, video_speed, video_label)  # a family's own cell films itself
            session.sim.on_step = _capture_with(on_frame, film.frame, video_speed)
        elif on_frame is not None:
            session.sim.on_step = _capture_with(on_frame, speed=video_speed)
        for call in trajectory:
            _play(session, call, film)
        if film is not None:
            for frame in film.closing(session.sim, session.result()):
                on_frame(frame)
        session.sim.close()
        if contract["controller"] == "program" and contract.get("policy_type") != modes.PROGRAM.name:
            return program_result(session, next(e for e in report["episodes"] if e["slot"] == slot)["program_error"])
        return session.result()
    env = TabletopEnv(perturbation=perturbation)
    env.reset(contract["task"], seed)
    if on_frame is not None:
        env.sim.on_step = _capture_with(on_frame, speed=video_speed)
    for action in trajectory:
        env.step(action)
    policy_error = next(e for e in report["episodes"] if e["slot"] == slot)["policy_error"]
    if policy_error is not None:
        env.abort(policy_error)
    env.sim.close()
    return env.result()


def verify(recorded: dict, replayed: dict) -> list[str]:
    """Names of the fields in which the replay disagrees with the record."""
    return [key for key in ("success", "failure_category", "trajectory_sha256") if recorded[key] != replayed[key]]


class VideoWriter:
    """An mp4 that is encoded while the episode runs: `add` hands a frame to the encoder and keeps nothing, so the
    memory a video needs does not grow with its length."""

    def __init__(self, path: str):
        self.path = path
        self.frames = 0

    def __enter__(self):
        self._writer = imageio.get_writer(self.path, fps=VIDEO_FPS, codec="libx264", quality=6, macro_block_size=16)
        return self

    def add(self, frame) -> None:
        self._writer.append_data(frame)
        self.frames += 1

    def __exit__(self, *error) -> None:
        self._writer.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir")
    p.add_argument("--slots", type=int, nargs="*", default=[])
    p.add_argument("--random", type=int, default=0, metavar="N", help="also verify N randomly chosen episodes")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--master-file", help="file holding the hidden split's master string")
    p.add_argument("--video", help="write an mp4 of the (single) replayed episode")
    p.add_argument("--video-speed", type=int, default=1, metavar="N", help="the video shows simulated time N times as fast")
    p.add_argument("--video-label", metavar="NAME", help="the name the video gives the controller")
    args = p.parse_args()

    report = load_report(args.run_dir)
    contract = report["contract"]
    master = load_master(contract["split"], args.master_file)
    if seed_commitment(master) != contract["seed_commitment"]:
        raise SystemExit("master string does not match the report's seed commitment")
    episodes = {e["slot"]: e for e in report["episodes"]}
    slots = list(args.slots)
    if args.random:
        remaining = sorted(set(episodes) - set(slots))
        slots += random.Random(args.sample_seed).sample(remaining, min(args.random, len(remaining)))
    if args.video and len(slots) != 1:
        raise SystemExit("--video needs exactly one slot")
    if args.video_speed < 1:
        raise SystemExit("--video-speed must be 1 or more")

    failures = 0
    for slot in slots:
        if args.video:
            with VideoWriter(args.video) as video:
                replayed = replay_episode(args.run_dir, report, slot, master, video.add, args.video_speed, args.video_label)
        else:
            replayed = replay_episode(args.run_dir, report, slot, master)
        mismatches = verify(episodes[slot], replayed)
        failures += bool(mismatches)
        outcome = "success" if replayed["success"] else replayed["failure_category"]
        print(f"slot {slot}: {'MISMATCH in ' + ', '.join(mismatches) if mismatches else 'verified'} ({outcome})")
        if args.video:
            print(f"wrote {args.video} ({video.frames} frames)")
    if failures:
        raise SystemExit(f"{failures} of {len(slots)} replays did not match")


if __name__ == "__main__":
    main()
