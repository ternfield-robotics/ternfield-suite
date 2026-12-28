"""Run a baseline controller or a chat model over a split and write a resumable report.

    python -m ternfield.run --task pick_one --interface agent --controller reference \\
        --episodes 2 --out runs/pick_one-reference
    python -m ternfield.run --task shop_open_door --interface agent --controller llm --mode code \\
        --model MODEL_ID --base-url https://HOST/v1 --episodes 10 --out runs/shop_open_door-code
    python -m ternfield.run --task lab_load_one --interface agent --controller program --mode program \\
        --program-file final_program.py --slots 0-24 --out runs/lab_load_one-program
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from datetime import datetime, timezone
from urllib.parse import urlsplit

from ternfield import families, history, perturb
from ternfield.agent import AgentSession
from ternfield.chat import ChatClient
from ternfield.controllers import agent_baselines, llm_agent, policy_baselines, program, user_policy
from ternfield.env import TabletopEnv
from ternfield.general import code as general_code
from ternfield.general import modes
from ternfield.general import program as general_program
from ternfield.perturb import Perturbation
from ternfield.record import RunRecorder, make_contract
from ternfield.seeds import SPLITS, episode_seed, load_master, parse_slots
from ternfield.tasks import TASKS, spawn_region

CONTROLLERS = {
    "agent": ("reference", "reference_naive", "idle", "random", "wrong_object", "take_everything", "llm", "program"),
    "policy": ("reference", "idle", "policy"),
}
STATE_ONLY = ("reference", "reference_naive", "wrong_object", "take_everything")
# What every registered family (ternfield/families) offers on top of its own controllers.
FAMILY_CONTROLLERS = ("idle", "random", "llm", "program")


def family_controllers(family: families.Family) -> tuple[str, ...]:
    return (*family.controllers, *(c for c in FAMILY_CONTROLLERS if c not in family.controllers))


def controller_names() -> list[str]:
    """Every controller name of either interface and of any registered family."""
    names = {c for offered in CONTROLLERS.values() for c in offered}
    return sorted(names.union(*(family.controllers for family in families.FAMILIES.values())))


def checked_controller(args: argparse.Namespace) -> bool:
    """Refuse a controller the task does not have. Returns whether it is scripted and reads state observations."""
    family = families.of_task(args.task)
    if family is None:
        if args.controller not in CONTROLLERS[args.interface]:
            offered = ", ".join(CONTROLLERS[args.interface])
            raise SystemExit(f"the {args.interface} interface offers these controllers: {offered}")
        return args.controller in STATE_ONLY
    if args.interface != "agent":
        raise SystemExit(f"the {family.name} tasks have no policy interface, use --interface agent")
    if args.controller not in family_controllers(family):
        offered = ", ".join(family_controllers(family))
        raise SystemExit(f"the {family.name} tasks offer these controllers: {offered}")
    return args.controller in family.controllers


def run_agent_episode(
    task: str,
    seed: int,
    observation_mode: str,
    controller: str,
    perturbation: Perturbation,
    think_time_scale: float = 1.0,
    think_s: float = 0.0,
    mode: modes.Mode | None = None,
):
    session = AgentSession(task, seed, observation_mode, perturbation, think_time_scale, mode)
    agent_baselines.run_controller(session, controller, think_s)
    session.close()
    return session.result(), session.calls, None


def run_llm_episode(
    task: str,
    seed: int,
    observation_mode: str,
    client: ChatClient,
    perturbation: Perturbation,
    think_time_scale: float = 1.0,
    failed_attempt_time: str = "charged",
    history_option: str = history.FULL,
    token_rate: llm_agent.TokenRate | None = None,
    stated_reply_time_s: float | None = None,
    mode: modes.Mode | None = None,
):
    """Like run_agent_episode, plus the transcript; an API failure gives an `infra_error` instead of a result."""
    session = AgentSession(task, seed, observation_mode, perturbation, think_time_scale, mode)
    stats, transcript, error = llm_agent.run_llm(
        session, client, failed_attempt_time, history_option, token_rate, stated_reply_time_s
    )
    session.close()
    outcome = {"infra_error": error} if error else session.result()
    return {**outcome, **stats}, session.calls, transcript


def run_program_episode(
    task: str, seed: int, source: str, timeout: float, perturbation: Perturbation, think_time_scale: float = 1.0
):
    """Like run_agent_episode, with the calls coming from a submitted program in a child process."""
    session = AgentSession(task, seed, "state", perturbation, think_time_scale)
    error, stderr = program.run_program(session, source, timeout)
    session.sim.close()
    return {**program.program_result(session, error), "program_stderr": stderr}, session.calls, None


def run_general_program_episode(
    task: str, seed: int, source: str, perturbation: Perturbation, think_time_scale: float = 1.0
):
    """A program written beforehand, alone on a job of the general robot interface (`--mode program`). What the
    program printed, the error that ended it and what it reported go into the episode's record; the images it
    showed stay in the trajectory as their SHA-256."""
    session = AgentSession(task, seed, "state", perturbation, think_time_scale, modes.PROGRAM)
    ran = general_program.run(session, source)
    session.close()
    kept = {key: ran[key] for key in ("program_error", "program_stdout", "program_report")}
    return {**session.result(), **kept}, session.calls, None


def run_policy_episode(task: str, seed: int, controller: str, perturbation: Perturbation, policy=None):
    """`policy` is the submitted policy object when the controller is `policy`."""
    env = TabletopEnv(perturbation=perturbation)
    obs = env.reset(task, seed)
    if controller == "policy":
        actions = user_policy.run_policy(env, obs, policy)
    else:
        actions = policy_baselines.run_controller(env, obs, controller)
    return env.result(), actions, None


def make_client(args: argparse.Namespace) -> ChatClient:
    if not args.model or not args.base_url:
        raise SystemExit("the llm controller needs --model and --base-url")
    if args.api_key_env not in os.environ:
        raise SystemExit(f"the llm controller reads the API key from ${args.api_key_env}, which is not set")
    try:
        history.parse(args.history)
    except ValueError as error:
        raise SystemExit(f"--{error}") from None
    if args.max_tries < 1 or args.request_timeout <= 0:
        raise SystemExit("--max-tries must be at least 1 and --request-timeout positive")
    return ChatClient(
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ[args.api_key_env],
        auth_header=args.auth_header,
        auth_prefix=args.auth_prefix,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        request_timeout=args.request_timeout,
        max_tries=args.max_tries,
        extra_body=checked_extra_body(args.extra_body),
    )


def checked_extra_body(text: str | None) -> dict | None:
    if text is None:
        return None
    try:
        extra = json.loads(text)
    except ValueError as error:
        raise SystemExit(f"--extra-body is not valid JSON: {error}") from None
    if not isinstance(extra, dict):
        raise SystemExit("--extra-body must be a JSON object")
    return extra


def clock_contract(think_time_scale: float, token_rate: llm_agent.TokenRate | None) -> dict:
    """How think time is charged: by reply length, by measured time, or not at all."""
    if token_rate is not None:
        return {"mode": "token_rate", **asdict(token_rate)}
    return {"mode": "measured" if think_time_scale > 0 else "paused"}


def llm_contract(
    client: ChatClient,
    observation_mode: str,
    failed_attempt_time: str,
    history_option: str,
    think_time_scale: float,
    token_rate: llm_agent.TokenRate | None = None,
    stated_reply_time_s: float | None = None,
    task: str | None = None,
    mode: modes.Mode | None = None,
) -> dict:
    stated = {} if stated_reply_time_s is None else {"stated_reply_time_s": stated_reply_time_s}
    return {
        "model": client.model,
        "base_url_host": urlsplit(client.base_url).netloc,
        "temperature": client.temperature,
        "max_output_tokens": client.max_output_tokens,
        "extra_body": client.extra_body,
        "max_tries": client.max_tries,
        "request_timeout_s": client.request_timeout,
        "failed_attempt_time": failed_attempt_time,
        "history": history_option,
        "history_stub_exchanges": history.STUB_EXCHANGES,
        "clock": clock_contract(think_time_scale, token_rate),
        **stated,
        **llm_agent.prompt_digests(observation_mode, token_rate, task, mode),
    }


def checked_perturbation(args: argparse.Namespace) -> Perturbation:
    try:
        perturbation = perturb.parse(args.perturb)
        spawn_region(perturbation.spawn_scale)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if perturbation.action_delay_steps and args.interface != "policy":
        raise SystemExit("action_delay_steps applies to the policy interface only")
    return perturbation


def checked_policy(args: argparse.Namespace):
    """The submitted policy object, or None for every other controller."""
    if args.controller != "policy":
        if args.policy_file:
            raise SystemExit("--policy-file goes with --controller policy")
        return None
    if not args.policy_file:
        raise SystemExit("the policy controller needs --policy-file")
    if args.concurrency != 1:
        raise SystemExit("the policy controller runs one episode at a time; leave --concurrency at 1")
    try:
        return user_policy.load_policy(args.policy_file, args.task)
    except Exception as error:
        raise SystemExit(f"could not load the policy: {type(error).__name__}: {error}") from None


def checked_think_times(args: argparse.Namespace) -> tuple[float | None, float | None]:
    """(think_time_scale, scripted think time): the scale for agent runs, the think time for scripted agent runs."""
    scale = 1.0 if args.think_time_scale is None else args.think_time_scale
    for flag, value in (("--think-time-scale", scale), ("--think-time", args.think_time)):
        if not 0 <= value < float("inf"):
            raise SystemExit(f"{flag} must be a finite number, 0 or greater")
    scripted = args.interface == "agent" and args.controller not in ("llm", "program")
    if args.think_time and not scripted:
        raise SystemExit("--think-time goes with the scripted controllers of the agent interface")
    if scale != 1.0 and args.interface != "agent":
        raise SystemExit("--think-time-scale applies to the agent interface only")
    return (scale if args.interface == "agent" else None, args.think_time if scripted else None)


def checked_reply_clock(args: argparse.Namespace) -> tuple[llm_agent.TokenRate | None, float | None]:
    """(token-rate clock, stated reply time), each None unless its flag was given; both are for the llm controller."""
    llm = args.interface == "agent" and args.controller == "llm"
    for flag in ("--token-rate", "--first-token-delay", "--stated-reply-time"):
        if getattr(args, flag[2:].replace("-", "_")) is not None and not llm:
            raise SystemExit(f"{flag} goes with the llm controller of the agent interface")
    if args.stated_reply_time is not None and not 0 < args.stated_reply_time < float("inf"):
        raise SystemExit("--stated-reply-time must be a finite number above 0")
    if args.token_rate is None:
        if args.first_token_delay is not None:
            raise SystemExit("--first-token-delay goes with --token-rate")
        return None, args.stated_reply_time
    if not 0 < args.token_rate < float("inf"):
        raise SystemExit("--token-rate must be a finite number above 0")
    delay = args.first_token_delay or 0.0
    if not 0 <= delay < float("inf"):
        raise SystemExit("--first-token-delay must be a finite number, 0 or greater")
    if args.think_time_scale is not None:
        raise SystemExit("--token-rate sets the clock by itself; leave --think-time-scale out")
    return llm_agent.TokenRate(args.token_rate, delay), args.stated_reply_time


def on_general_interface(task: str) -> bool:
    family = families.of_task(task)
    return family is not None and family.general


def checked_mode(args: argparse.Namespace) -> modes.Mode | None:
    """The run's mode, for a task on the general robot interface: a model run must name it; a scripted controller
    makes the robot's calls itself and needs none. None for every other task, which has one set of tools."""
    if not on_general_interface(args.task):
        if args.mode is not None:
            raise SystemExit("--mode goes with the tasks on the general robot interface")
        return None
    if (args.controller == "program") != (args.mode == modes.PROGRAM.name):
        raise SystemExit("on the general robot interface --controller program and --mode program go together")
    if args.mode is None and args.controller == "llm":
        raise SystemExit(f"a model run on the general robot interface needs --mode: {', '.join(modes.NAMES)}")
    return None if args.mode is None else modes.named(args.mode)


def checked_program(args: argparse.Namespace) -> str | None:
    """The checked source of the submitted program, or None for every other controller."""
    if args.controller != "program":
        if args.program_file:
            raise SystemExit("--program-file goes with --controller program")
        return None
    if not args.program_file:
        raise SystemExit("the program controller needs --program-file")
    if on_general_interface(args.task):
        try:
            return general_program.load(args.program_file)
        except ValueError as error:
            raise SystemExit(f"could not load the program: {error}") from None
    if args.observation_mode != "state":
        raise SystemExit("programs get state observations only; images are not supported, use --observation-mode state")
    if args.program_timeout <= 0:
        raise SystemExit("--program-timeout must be positive")
    try:
        return program.load_program(args.program_file)
    except ValueError as error:
        raise SystemExit(f"could not load the program: {error}") from None


def checked_slots(args: argparse.Namespace) -> list[int]:
    """The slots of the run: those of --slots, else the first --episodes of the split."""
    if args.slots is None:
        return list(range(args.episodes))
    try:
        return parse_slots(args.slots)
    except ValueError as error:
        raise SystemExit(f"--{error}") from None


def run(args: argparse.Namespace) -> dict:
    if args.history is None:
        args.history = history.default_option(TASKS[args.task].family)
    state_only = checked_controller(args)
    if args.controller == "reference_naive" and TASKS[args.task].family != "belt_pick":
        raise SystemExit("reference_naive is a controller for the belt_pick tasks only")
    if args.controller == "take_everything" and TASKS[args.task].family != "belt_stream":
        raise SystemExit("take_everything is a controller for the belt_stream tasks only")
    if TASKS[args.task].family == "belt_stream" and args.interface == "agent" and args.observation_mode != "state":
        raise SystemExit("the belt_stream tasks give state observations only, use --observation-mode state")
    if args.interface == "policy" and args.controller == "reference" and TASKS[args.task].dynamic:
        raise SystemExit("the policy interface has no reference controller for dynamic tasks")
    think_time_scale, think_s = checked_think_times(args)
    mode = checked_mode(args)
    general = on_general_interface(args.task)
    token_rate, stated_reply_time_s = checked_reply_clock(args)
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    if state_only and args.observation_mode != "state":
        raise SystemExit(f"the {args.controller} controller needs --observation-mode state")
    perturbation = checked_perturbation(args)
    policy = checked_policy(args)
    program_source = checked_program(args)
    master = load_master(args.split, args.master_file)
    slots = checked_slots(args)
    observation_mode = args.observation_mode if args.interface == "agent" else None
    client = make_client(args) if args.controller == "llm" else None
    contract = make_contract(
        args.task,
        args.interface,
        observation_mode,
        args.controller,
        perturbation,
        args.split,
        master,
        len(slots),
        llm_contract(
            client,
            observation_mode,
            args.failed_attempt_time,
            args.history,
            think_time_scale,
            token_rate,
            stated_reply_time_s,
            args.task,
            mode,
        )
        if client
        else None,
        args.policy_file,
        args.program_file,
        think_time_scale,
        think_s,
        slots if args.slots else None,
        None if mode is None else mode.name,
    )
    recorder = RunRecorder(args.out, contract)
    done = recorder.completed_slots()

    def episode(slot: int):
        seed = episode_seed(master, args.split, slot)
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        started = time.perf_counter()
        if client:
            outcome, trajectory, transcript = run_llm_episode(
                args.task,
                seed,
                observation_mode,
                client,
                perturbation,
                think_time_scale,
                args.failed_attempt_time,
                args.history,
                token_rate,
                stated_reply_time_s,
                mode,
            )
        elif program_source is not None and general:
            outcome, trajectory, transcript = run_general_program_episode(
                args.task, seed, program_source, perturbation, think_time_scale
            )
        elif program_source is not None:
            outcome, trajectory, transcript = run_program_episode(
                args.task, seed, program_source, args.program_timeout, perturbation, think_time_scale
            )
        elif args.interface == "agent":
            outcome, trajectory, transcript = run_agent_episode(
                args.task, seed, observation_mode, args.controller, perturbation, think_time_scale, think_s, mode
            )
        else:
            outcome, trajectory, transcript = run_policy_episode(args.task, seed, args.controller, perturbation, policy)
        wall = round(time.perf_counter() - started, 3)
        record = {"slot": slot, "started_at": started_at, **outcome, "wall_seconds": wall}
        if mode is not None:
            record["policy_type"] = mode.name
        if general and "infra_error" not in outcome:
            waited = outcome["think_time_s"]
            if mode is not None and mode.code:
                record.update(general_code.totals(trajectory))
                waited += record["code_compute_time_s"]
            record["robot_time_s"] = round(outcome["sim_time"] - waited * think_time_scale, 3)
        return record, trajectory, transcript

    pending = [slot for slot in slots if slot not in done]
    with ThreadPoolExecutor(args.concurrency) as pool:
        # Episodes may run side by side; the report is only ever written from this thread.
        for record, trajectory, transcript in pool.map(episode, pending):
            if "infra_error" in record:
                recorder.add_infra_error(record)
            else:
                recorder.add(record, trajectory, transcript)
    return recorder.report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--interface", required=True, choices=("agent", "policy"))
    p.add_argument("--controller", required=True, choices=controller_names())
    p.add_argument("--policy-file", help="Python file defining make_policy(task), for --controller policy")
    p.add_argument("--program-file", help="Python file defining run(robot, instruction), for --controller program")
    p.add_argument(
        "--program-timeout",
        type=float,
        default=program.DEFAULT_TIMEOUT,
        help="seconds of its own time a program gets per episode (time inside the simulator is not counted)",
    )
    p.add_argument(
        "--mode",
        choices=modes.RUN_NAMES,
        help="general robot interface, how the model drives the robot: 'code' from Python it writes (run_code), "
        "'manual' with each robot call as a tool of its own, 'full' with both. A model run must name it; a scripted "
        "controller needs none. 'program' is no model's mode: with --controller program, the file of --program-file "
        "runs alone on every job",
    )
    p.add_argument(
        "--perturb",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=f"robustness factor, repeatable: {', '.join(f.name for f in fields(Perturbation))}",
    )
    p.add_argument("--observation-mode", default="state", choices=("state", "vision"))
    p.add_argument("--split", default="public", choices=SPLITS)
    p.add_argument("--master-file", help="file holding the hidden split's master string")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument(
        "--slots",
        metavar="A-B",
        help="run the slots A to B of the split instead of the first --episodes, for example to leave out the "
        "development jobs of a program; the contract records them",
    )
    p.add_argument(
        "--think-time-scale",
        type=float,
        metavar="X",
        help="agent interface, dynamic tasks: the world advances X seconds per second of think time; 0 freezes it. "
        "Default: 1",
    )
    p.add_argument(
        "--think-time",
        type=float,
        default=0.0,
        metavar="S",
        help="scripted agent controllers: seconds of think time charged for every decision",
    )
    p.add_argument("--out", required=True, help="run directory")
    llm = p.add_argument_group("llm controller (OpenAI-compatible chat completions with tools)")
    llm.add_argument("--model")
    llm.add_argument("--base-url", help="API base, e.g. https://host/v1; /chat/completions is appended if missing")
    llm.add_argument("--auth-header", default="Authorization")
    llm.add_argument("--auth-prefix", default="Bearer ")
    llm.add_argument("--api-key-env", default="TT1_API_KEY", help="environment variable holding the API key")
    llm.add_argument("--temperature", type=float, help="default: not sent")
    llm.add_argument("--max-output-tokens", type=int, help="sent as max_tokens; default: not sent")
    llm.add_argument("--concurrency", type=int, default=1, help="episodes run in parallel threads")
    llm.add_argument("--request-timeout", type=float, default=120.0, help="seconds the client waits per HTTP try")
    llm.add_argument("--max-tries", type=int, default=6, help="HTTP tries per completion before infra_error")
    llm.add_argument(
        "--failed-attempt-time",
        default="charged",
        choices=llm_agent.FAILED_ATTEMPT_TIME,
        help="clock running: 'charged' (default) passes the time of every failed HTTP try of a completion on the "
        "task clock, like the latency of the reply; 'excluded' charges the try that returned alone, as tt1-0.3 did",
    )
    llm.add_argument(
        "--token-rate",
        type=float,
        metavar="R",
        help="token-rate clock: charge every reply its output tokens divided by R (tokens per second) instead of "
        "its measured time; not together with --think-time-scale or --think-time",
    )
    llm.add_argument(
        "--first-token-delay",
        type=float,
        metavar="D",
        help="with --token-rate: seconds charged for every reply on top of its tokens. Default: 0",
    )
    llm.add_argument(
        "--stated-reply-time",
        type=float,
        metavar="S",
        help="tell the model in the opening message that its replies have taken about S seconds each; "
        "changes nothing else",
    )
    llm.add_argument(
        "--history",
        metavar="full|window_M",
        help="what each request carries: 'full' the whole conversation; 'window_M' the last M replies with "
        f"their results in full, the {history.STUB_EXCHANGES} before them shortened to time and status, nothing "
        f"older, and always the latest observe result. Default: full, and window_{history.DEFAULT_WINDOW} for "
        f"{', '.join(history.BOUNDED_FAMILIES)}",
    )
    llm.add_argument(
        "--extra-body",
        metavar="JSON",
        help='JSON object merged into every request, e.g. \'{"reasoning":{"effort":"high"},"usage":{"include":true}}\'',
    )
    return p


def main() -> None:
    args = parser().parse_args()
    report = run(args)
    successes = sum(e["success"] for e in report["episodes"])
    print(f"{args.task} {args.interface} {args.controller}: {successes}/{len(report['episodes'])} -> {args.out}")
    if report["infra_errors"]:
        print(f"{len(report['infra_errors'])} episodes hit infrastructure errors; run again to retry them")
    if "totals" in report:
        print(", ".join(f"{key} {value}" for key, value in report["totals"].items()))


if __name__ == "__main__":
    main()
