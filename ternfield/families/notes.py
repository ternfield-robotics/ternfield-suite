"""The shared scratchpad a family switches on with `Family(notes=True)`.

Long episodes run with `window_M` history, where old messages drop out of the conversation. The note does not:
it is in every observe result, and the latest observe result is always sent in full (see `ternfield.history`).
"""

from ternfield.families import ToolError

TOOL = "write_note"
NOTE_LIMIT = 1500
TOOL_SPEC = {
    "name": TOOL,
    "description": (
        f"Replace your note with `text`, at most {NOTE_LIMIT} characters; longer text is cut and the status is then "
        "'truncated'. The current note comes back as `note` in every observe result. Takes no simulated time."
    ),
    "parameters": {
        "type": "object",
        "properties": {"text": {"type": "string", "description": "The new note; it replaces the previous one."}},
        "required": ["text"],
    },
}
PROMPT = (
    f"You can keep a note of at most {NOTE_LIMIT} characters with write_note; it replaces the previous note and "
    "comes back in every observe result. Older messages may be dropped from the conversation, so keep your plan and "
    "what you have done in the note."
)


def write(session, args: dict) -> dict:
    """Handler of write_note: `session.note` becomes the text, cut to NOTE_LIMIT characters."""
    text = args.get("text")
    if set(args) != {"text"} or not isinstance(text, str):
        raise ToolError("write_note takes one argument, text, a string")
    session.note = text[:NOTE_LIMIT]
    return {"status": "truncated" if len(text) > NOTE_LIMIT else "ok", "note_characters": len(session.note)}
