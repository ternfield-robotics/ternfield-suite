"""Programs written once: a chat model writes the program of a job on the general robot interface, tries it on
practice layouts and revises it; the program then runs alone on other layouts.

    python -m ternfield.develop_general --task lab_load_one --model M --base-url https://host/v1 \\
        --api-key-env TERNFIELD_API_KEY --out runs/develop-general-M

The final program is scored with `python -m ternfield.run --task lab_load_one --interface agent --controller
program --mode program --program-file runs/develop-general-M/final_program.py --slots 0-24 ...`. Described in
docs/general-interface.md.
"""

import argparse
import base64
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from urllib.parse import urlsplit

import mujoco

from ternfield import VERSION, fetch_assets
from ternfield import develop_general_spec as spec
from ternfield.chat import ChatClient, InfraError, new_stats
from ternfield.develop import FINAL_NAME, REPORT_NAME, TRANSCRIPT_NAME, TRIALS_NAME, Workbench, _append, _arguments
from ternfield.develop_general_history import windowed
from ternfield.develop_general_trial import run_trial
from ternfield.families import ToolError
from ternfield.general import modes, program
from ternfield.record import source_digest
from ternfield.run import checked_extra_body, on_general_interface
from ternfield.seeds import SPLITS, episode_seed, load_master, seed_commitment
from ternfield.tasks import TASKS, sample_scene

IMAGES_DIR = "images"
WINDOW = 8  # replies sent in full
PICTURE_TRIALS = 3  # trials whose pictures are sent
SCORING_SLOTS = range(0, 25)  # the slots a final program is scored on; no practice layout may be one of them
REFUSED = "refused"
PER_MILLION = 1e-6
TOKEN_KEYS = ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Bench(Workbench):
    """The program file and the trials of one session, and the model's tools on them. Pictures are written to the
    session's directory under their SHA-256; `pictures` holds those of the trial just run until they are sent."""

    tool_names = spec.TOOL_NAMES
    refusal = staticmethod(program.refusal)

    def __init__(self, task: str, seeds: list[int], max_trials: int, out: Path):
        super().__init__(task, seeds, max_trials, 0.0, out)
        self.pictures: list[tuple[str, dict[str, bytes]]] = []  # (caption, PNG by name) of trials not yet sent
        (out / IMAGES_DIR).mkdir()

    def _run_trial(self, args: dict) -> dict:
        layout = args.get("layout")
        if set(args) != {"layout"} or type(layout) is not int or not 0 <= layout < len(self.seeds):
            raise ToolError(f"run_trial takes one argument, layout, a whole number from 0 to {len(self.seeds) - 1}")
        if self.trials_left == 0:
            raise ToolError("no trials left")
        refused = self.refusal(self.source)
        if refused is not None:
            return {
                "layout": layout,
                "passed": False,
                "failure": REFUSED,
                "error": refused,
                "trials_left": self.trials_left,
            }
        record, kept, pictures = run_trial(self.task, self.seeds[layout], self.source)
        record = {"layout": layout, **record, "trials_left": self.trials_left - 1}
        self.trials.append(record)
        for png in pictures.values():
            (self.out / IMAGES_DIR / f"{_sha256(png)}.png").write_bytes(png)
        digests = {name: _sha256(png) for name, png in pictures.items()}
        _append(self.out / TRIALS_NAME, {**record, **kept, "pictures_sha256": digests, "program_sha256": program.sha256(self.source)})  # fmt: skip
        caption = spec.pictures_caption(layout, len(self.trials), record["pictures"], tuple(record["cameras_at_end"]))
        self.pictures.append((caption, pictures))
        return record

    def take_pictures(self) -> list[dict]:
        """The user messages that carry the pictures of the trials run since the last call, images by SHA-256."""
        taken, self.pictures = self.pictures, []
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": caption},
                    *(
                        {"type": "image_url", "image_url": {"url": f"sha256:{_sha256(png)}"}}
                        for png in pictures.values()
                    ),
                ],
            }
            for caption, pictures in taken
        ]


def with_images(messages: list[dict], images: Path) -> list[dict]:
    """The messages as the API gets them: every image named by its SHA-256 replaced by the image itself."""

    def loaded(part: dict) -> dict:
        if part["type"] != "image_url":
            return part
        png = (images / f"{part['image_url']['url'].removeprefix('sha256:')}.png").read_bytes()
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}

    return [
        {**m, "content": [loaded(part) for part in m["content"]]} if isinstance(m["content"], list) else m
        for m in messages
    ]


def cost_usd(tokens: dict, prices: dict) -> float | None:
    """What a request's tokens cost at the prices per million tokens given on the command line; None without
    prices. Cached input tokens are part of the input tokens and are charged the input price unless they have one
    of their own."""
    if prices["in"] is None or prices["out"] is None:
        return None
    cached_price = prices["in"] if prices["cached_in"] is None else prices["cached_in"]
    fresh = tokens["prompt_tokens"] - tokens["cached_prompt_tokens"]
    total = (
        fresh * prices["in"]
        + tokens["cached_prompt_tokens"] * cached_price
        + tokens["completion_tokens"] * prices["out"]
    )
    return round(total * PER_MILLION, 6)


def run_session(client: ChatClient, bench: Bench, system: str, opening: str, limits: dict, prices: dict, save) -> tuple:
    """One conversation. Returns the status, the error text of an infra error, the usage statistics and one entry
    per reply with its tokens, cost and the time the model took.

    `save(status, error, stats, requests)` is called after every reply, so that the report on disk is current.
    Every request and its reply go to the transcript as they happen, images as their SHA-256; what answered the
    last reply follows as a closing entry. The model's time is measured and recorded, and charged to nothing.
    """
    stats = {**new_stats(), "cached_prompt_tokens": 0}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": opening}]
    tools = [{"type": "function", "function": tool} for tool in spec.TOOL_SPECS]
    transcript = bench.out / TRANSCRIPT_NAME
    started = time.perf_counter()
    status, error, answered, requests = "reply_budget", None, len(messages), []
    for reply_number in range(1, limits["replies"] + 1):
        sent = windowed(messages, WINDOW, PICTURE_TRIALS)
        if reply_number > 1:
            text = spec.status_message(reply_number, limits["replies"], bench.trials_left)
            sent = [*sent, {"role": "user", "content": text}]
        before = {key: stats[key] for key in TOKEN_KEYS}
        reported_before = stats["cost_usd"]
        try:
            reply, latency = client.complete(with_images(sent, bench.out / IMAGES_DIR), tools, stats, started)
        except InfraError as failure:
            status, error = "infra_error", str(failure)
            _append(transcript, {"request": reply_number, "messages": sent, "reply": None, "infra_error": error})
            break
        tokens = {key: stats[key] - before[key] for key in TOKEN_KEYS}
        reported = stats["cost_usd"] != reported_before  # the API's own figure for the reply, where it gives one
        cost = round(stats["cost_usd"] - (reported_before or 0.0), 8) if reported else cost_usd(tokens, prices)
        requests.append({"request": reply_number, **tokens, "cost_usd": cost, "model_time_s": round(latency, 3)})
        _append(transcript, {"request": reply_number, "messages": sent, "reply": reply})
        messages.append(reply)
        answered = len(messages)
        spent = sum(request["cost_usd"] or 0.0 for request in requests)
        if limits["cost_usd"] is not None and spent > limits["cost_usd"]:
            status = "cost_budget"  # the program as it stands is final: this reply's tool calls are not carried out
            break
        calls = reply.get("tool_calls") or []
        if not calls:
            messages.append({"role": "user", "content": spec.NUDGE})
        for call in calls:
            function = call.get("function") or {}
            result = bench.call(str(function.get("name")), _arguments(function.get("arguments")))
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": json.dumps(result)})
            if bench.submitted:
                break
        messages.extend(bench.take_pictures())
        if bench.submitted:
            status = "submitted"
            break
        save("running", None, stats, requests)
    _append(transcript, {"request": None, "messages": messages[answered:]})
    return status, error, stats, requests


def make_contract(
    args: argparse.Namespace, client: ChatClient, master: str, slots: list[int], system: str, opening: str
) -> dict:
    combined, per_file = source_digest()
    return {
        "suite_version": VERSION,
        "task": args.task,
        "task_version": TASKS[args.task].version,
        "policy_type": modes.PROGRAM.name,
        "model": client.model,
        "base_url_host": urlsplit(client.base_url).netloc,
        "temperature": client.temperature,
        "max_output_tokens": client.max_output_tokens,
        "extra_body": client.extra_body,
        "max_tries": client.max_tries,
        "request_timeout_s": client.request_timeout,
        "split": args.split,
        "seed_commitment": seed_commitment(master),
        "practice_slots": slots,
        "max_replies": args.max_replies,
        "max_trials": args.max_trials,
        "max_cost_usd": args.max_cost_usd,
        "prices_usd_per_million_tokens": prices_of(args),
        "history": {"replies_in_full": WINDOW, "picture_trials": PICTURE_TRIALS},
        "system_prompt_sha256": _sha256(system.encode()),
        "opening_message_sha256": _sha256(opening.encode()),
        "tool_specs_sha256": _sha256(json.dumps(spec.TOOL_SPECS, sort_keys=True).encode()),
        "source_sha256": combined,
        "source_files": per_file,
        "external_assets": dict(fetch_assets.PINNED),
        "mujoco_version": mujoco.__version__,
        "python_version": platform.python_version(),
    }


def prices_of(args: argparse.Namespace) -> dict:
    return {"in": args.price_in, "out": args.price_out, "cached_in": args.price_cached_in}


def make_client(args: argparse.Namespace) -> ChatClient:
    if args.api_key_env not in os.environ:
        raise SystemExit(f"the API key is read from ${args.api_key_env}, which is not set")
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


def checked_practice_slots(args: argparse.Namespace) -> list[int]:
    """The slots of the practice layouts. One that a final program is scored on is refused unless forced."""
    if args.practice_layouts < 1 or args.first_practice_slot < 0:
        raise SystemExit("--practice-layouts must be at least 1 and --first-practice-slot 0 or more")
    slots = list(range(args.first_practice_slot, args.first_practice_slot + args.practice_layouts))
    scored = [slot for slot in slots if slot in SCORING_SLOTS]
    if scored and not args.allow_scoring_slots:
        raise SystemExit(
            f"practice slots {scored} are among the scoring slots {SCORING_SLOTS[0]} to {SCORING_SLOTS[-1]}: a program "
            "practised there cannot be scored there. --allow-scoring-slots forces it"
        )
    return slots


def checked_limits(args: argparse.Namespace) -> dict:
    if args.max_replies < 1 or args.max_trials < 0:
        raise SystemExit("--max-replies must be at least 1 and --max-trials at least 0")
    given = [price for price in prices_of(args).values() if price is not None]
    if any(price < 0 for price in given) or (args.max_cost_usd is not None and args.max_cost_usd <= 0):
        raise SystemExit("prices must be 0 or more and --max-cost-usd above 0")
    if args.max_cost_usd is not None and (args.price_in is None or args.price_out is None):
        raise SystemExit("--max-cost-usd needs --price-in and --price-out")
    return {"replies": args.max_replies, "cost_usd": args.max_cost_usd}


def develop(args: argparse.Namespace) -> dict:
    """Run one session and return its report, which is also in `develop.json`."""
    out = Path(args.out)
    if (out / REPORT_NAME).exists():
        raise SystemExit(f"{out / REPORT_NAME} exists: a session is not resumed, use a new directory")
    if not on_general_interface(args.task):
        raise SystemExit(
            "ternfield.develop_general is for the tasks on the general robot interface"
        )
    slots, limits, prices = checked_practice_slots(args), checked_limits(args), prices_of(args)
    try:
        master = load_master(args.split, args.master_file)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    client = make_client(args)
    seeds = [episode_seed(master, args.split, slot) for slot in slots]
    system = spec.system_message(
        len(seeds), args.max_replies, args.max_trials, WINDOW, PICTURE_TRIALS, args.max_cost_usd is not None
    )
    opening = spec.opening_message(args.task, sample_scene(args.task, seeds[0]).instruction)
    bench = Bench(args.task, seeds, args.max_trials, out)
    contract = make_contract(args, client, master, slots, system, opening)

    def save(status: str, error: str | None, stats: dict, requests: list[dict]) -> dict:
        costs = [request["cost_usd"] for request in requests]
        counts = {
            "replies": len(requests),
            "trials": len(bench.trials),
            "trials_passed": sum(trial["passed"] for trial in bench.trials),
            "program_versions": len(bench.versions),
            **{key: stats[key] for key in TOKEN_KEYS},
            "cost_usd": None if None in costs else round(sum(costs), 6),
            "model_time_s": round(sum(request["model_time_s"] for request in requests), 3),
        }
        report = {"contract": contract, "status": status, "infra_error": error, "counts": counts}
        report |= {"final_program_sha256": program.sha256(bench.source)}
        report |= {
            "usage": {**stats, "retry_wait_s": round(stats["retry_wait_s"], 3)},
            "requests": requests,
            "trials": bench.trials,
        }
        temporary = out / f"{REPORT_NAME}.tmp"
        temporary.write_text(json.dumps(report, indent=1))
        os.replace(temporary, out / REPORT_NAME)
        return report

    save("running", None, {**new_stats(), "cached_prompt_tokens": 0}, [])
    status, error, stats, requests = run_session(client, bench, system, opening, limits, prices, save)
    return save(status, error, stats, requests)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--out", required=True, help="session directory; must not hold a session yet")
    p.add_argument("--split", default="public", choices=SPLITS)
    p.add_argument("--master-file", help="file holding the hidden split's master string")
    p.add_argument("--max-replies", type=int, default=60, help="replies of the model in the session")
    p.add_argument("--max-trials", type=int, default=20, help="runs of the program on a practice layout")
    p.add_argument("--practice-layouts", type=int, default=5, help="how many practice layouts the model has")
    p.add_argument(
        "--first-practice-slot",
        type=int,
        default=30,
        help="the split's slot of practice layout 0; the others follow it",
    )
    p.add_argument(
        "--allow-scoring-slots",
        action="store_true",
        help=f"let practice layouts be among the slots {SCORING_SLOTS[0]} to {SCORING_SLOTS[-1]}, which programs are scored on",
    )
    p.add_argument(
        "--max-cost-usd", type=float, help="end the session when its cost at the prices given has passed this"
    )
    p.add_argument("--price-in", type=float, metavar="USD", help="price of a million input tokens")
    p.add_argument("--price-out", type=float, metavar="USD", help="price of a million output tokens")
    p.add_argument(
        "--price-cached-in",
        type=float,
        metavar="USD",
        help="price of a million cached input tokens; default: the input price",
    )
    model = p.add_argument_group("the model (OpenAI-compatible chat completions with tools)")
    model.add_argument("--model", required=True)
    model.add_argument("--base-url", required=True, help="API base, e.g. https://host/v1")
    model.add_argument("--auth-header", default="Authorization")
    model.add_argument("--auth-prefix", default="Bearer ")
    model.add_argument("--api-key-env", default="TERNFIELD_API_KEY", help="environment variable holding the API key")
    model.add_argument("--temperature", type=float, help="default: not sent")
    model.add_argument("--max-output-tokens", type=int, help="sent as max_tokens; default: not sent")
    model.add_argument("--extra-body", metavar="JSON", help="JSON object merged into every request")
    model.add_argument("--request-timeout", type=float, default=120.0, help="seconds the client waits per HTTP try")
    model.add_argument("--max-tries", type=int, default=6, help="HTTP tries per completion before infra_error")
    return p


def main() -> None:
    args = parser().parse_args()
    report = develop(args)
    counts = report["counts"]
    cost = "" if counts["cost_usd"] is None else f", {counts['cost_usd']:.2f} USD"
    print(
        f"{args.task} {args.model}: {report['status']} after {counts['replies']} replies and {counts['trials']} "
        f"trials ({counts['trials_passed']} passed){cost} -> {Path(args.out) / FINAL_NAME}"
    )
    if report["infra_error"]:
        print(f"infrastructure error: {report['infra_error']}")


if __name__ == "__main__":
    main()
