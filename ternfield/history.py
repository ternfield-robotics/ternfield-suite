"""What of an episode's conversation is sent to the model: all of it, or a bounded window.

`full` resends every message, so the input of a call grows with the episode.
`window_M` keeps the input of a call bounded. It sends the system prompt and the
opening message, the last M exchanges in full, the STUB_EXCHANGES exchanges
before them shortened, and nothing older. An exchange is one reply of the model
with everything that answers it: its tool results, the camera images, or the
nudge. The most recent observe result is sent in full wherever it is, with its
images; the images of every earlier observe are left out. Images another tool
returned (get_camera_image of a cell family) are sent while their exchange is
among the last M and left out after that: they do not belong to an observe
result and are never kept beyond the window.
"""

import json

from ternfield import families

FULL = "full"
WINDOW_PREFIX = "window_"
STUB_EXCHANGES = 24
# Families whose episodes are too long to resend in full: without --history they get this window, and so does
# every registered family that switches on the scratchpad (ternfield/families/notes.py).
BOUNDED_FAMILIES = ("belt_stream", "orders")
DEFAULT_WINDOW = 8
# Appended to the opening message as soon as anything is shortened; {omitted} and {window} are filled in.
SHORTENED_NOTE = (
    "Note on this conversation: to keep it short, {omitted} earlier exchanges have been left out, and tool results "
    "older than your last {window} replies are cut down to their simulated time and status. The most recent observe "
    "result is always shown in full; it is the state of the world at the time of that call. Call observe again "
    "whenever you need the current state."
)
# The same for a family on the general interface, which has no observe.
GENERAL_SHORTENED_NOTE = (
    "Note on this conversation: to keep it short, {omitted} earlier exchanges have been left out, and tool results "
    "older than your last {window} replies are cut down to their time and status, without their images."
)
OBSERVE_IMAGES = "Images from the last observe: "  # how the caption of an observe result's images starts
IMAGES_OMITTED = "The images of this earlier observe are left out."
TOOL_IMAGES_OMITTED = "The images this earlier tool call returned are left out."
NO_TOOL_CALL = "(a reply without a tool call)"


def default_option(family: str) -> str:
    """What a run of a task of `family` uses when --history is not given."""
    registered = families.get(family)
    bounded = family in BOUNDED_FAMILIES or (registered is not None and (registered.notes or registered.general))
    return f"{WINDOW_PREFIX}{DEFAULT_WINDOW}" if bounded else FULL


def parse(option: str) -> int | None:
    """The window size M of `window_M`, or None for `full`."""
    if option == FULL:
        return None
    size = option.removeprefix(WINDOW_PREFIX)
    if not option.startswith(WINDOW_PREFIX) or not size.isdecimal() or int(size) < 1:
        raise ValueError(f"history must be '{FULL}' or '{WINDOW_PREFIX}M' with M at least 1, not {option!r}")
    return int(size)


def _exchanges(messages: list[dict]) -> list[list[dict]]:
    groups = []
    for message in messages:
        if message["role"] == "assistant":
            groups.append([])
        groups[-1].append(message)
    return groups


def _has_images(message: dict) -> bool:
    return message["role"] == "user" and isinstance(message["content"], list)


def image_caption(cameras, tool: str | None = None) -> str:
    """The text that goes with camera images: those of an observe result, or those `tool` returned."""
    names = ", ".join(cameras)
    if tool is None:
        return f"{OBSERVE_IMAGES}{names}."
    return f"{'Image' if len(cameras) == 1 else 'Images'} from {tool}: {names}."


def _of_observe(message: dict) -> bool:
    caption = message["content"][0]  # a chat-completion part, or the Inspect adapter's ContentText
    text = caption["text"] if isinstance(caption, dict) else caption.text
    return text.startswith(OBSERVE_IMAGES)


def _stub(message: dict) -> dict:
    """The short form of a message of an old exchange."""
    if message["role"] == "tool":
        result = json.loads(message["content"])
        short = {"time_s": result.get("time_s"), "status": result.get("status", "ok"), "shortened": True}
        return {**message, "content": json.dumps(short)}
    if message["role"] == "assistant":
        if message.get("tool_calls"):
            return {"role": "assistant", "content": None, "tool_calls": message["tool_calls"]}
        return {"role": "assistant", "content": NO_TOOL_CALL}
    return message


def windowed(messages: list[dict], window: int, latest_observe: list[dict], note_text: str = SHORTENED_NOTE) -> list[dict]:
    """The messages to send under `window_M`.

    `messages` is the whole conversation: system prompt, opening message, then
    the exchanges. `latest_observe` holds the messages of the most recent
    observe result (the tool message and, in vision mode, the message with the
    images of that observe), which are sent as they are. Every tool message
    that is sent still follows the reply that called it, so the sequence stays
    valid for the API. `note_text` is what the opening message is told once
    anything is shortened.
    """
    system, opening = messages[:2]
    exchanges = _exchanges(messages[2:])
    kept = [id(message) for message in latest_observe]

    def without_old_images(message: dict, in_window: bool) -> dict:
        if not _has_images(message) or id(message) in kept:
            return message
        if _of_observe(message):
            return {"role": "user", "content": IMAGES_OMITTED}
        return message if in_window else {"role": "user", "content": TOOL_IMAGES_OMITTED}

    def shortened(exchange: list[dict]) -> list[dict]:
        return [message if id(message) in kept else _stub(without_old_images(message, False)) for message in exchange]

    recent = [[without_old_images(message, True) for message in exchange] for exchange in exchanges[-window:]]
    older = exchanges[:-window]
    if not older:
        return [system, opening, *(message for exchange in recent for message in exchange)]
    first_stubbed = max(0, len(older) - STUB_EXCHANGES)
    sent = [
        shortened(exchange)
        for index, exchange in enumerate(older)
        if index >= first_stubbed or any(id(message) in kept for message in exchange)
    ]
    note = note_text.format(omitted=len(older) - len(sent), window=window)
    opening = {**opening, "content": f"{opening['content']}\n\n{note}"}
    return [system, opening, *(message for exchange in sent + recent for message in exchange)]
