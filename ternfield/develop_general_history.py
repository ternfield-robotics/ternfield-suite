"""What of a `develop_general` session's conversation a request carries: the last M exchanges in full, every older
one cut down to stubs as in `develop_history`, and of the pictures those of the last few trials only. A trial's
pictures are a user message after the tool results of the reply that ran it; one that is left out is replaced by a
line saying so, inside the window, and dropped with the rest of its exchange's content outside it."""

from ternfield.develop_general_spec import PICTURES_LEFT_OUT
from ternfield.develop_history import _exchanges, _stub_exchange


def is_pictures(message: dict) -> bool:
    return message["role"] == "user" and isinstance(message["content"], list)


def windowed(messages: list[dict], window: int, picture_trials: int) -> list[dict]:
    """The messages to send: system text, opening message, the older exchanges as stubs, the last `window` in full
    with the pictures of the last `picture_trials` trials among them."""
    exchanges = _exchanges(messages[2:])
    older = [
        message
        for exchange in exchanges[:-window]
        for message in _stub_exchange([m for m in exchange if not is_pictures(m)])
    ]
    recent = [message for exchange in exchanges[-window:] for message in exchange]
    pictures = [id(message) for message in recent if is_pictures(message)]
    with_pictures = pictures[max(len(pictures) - picture_trials, 0) :]
    recent = [
        {"role": "user", "content": PICTURES_LEFT_OUT} if is_pictures(m) and id(m) not in with_pictures else m
        for m in recent
    ]
    return [*messages[:2], *older, *recent]
