"""The history option: `full` resends the whole conversation, `window_M` a bounded part that stays valid."""

import json
from types import SimpleNamespace

import pytest
import test_llm

from ternfield import history

serve = test_llm.serve  # the fixture


def assert_valid(messages):
    """Every tool message answers a call of the reply before it, and every call of a reply is answered."""
    assert [message["role"] for message in messages[:2]] == ["system", "user"]
    open_calls = []
    for message in messages[2:]:
        if message["role"] == "tool":
            assert message["tool_call_id"] in open_calls
            open_calls.remove(message["tool_call_id"])
        else:
            assert open_calls == []
            if message["role"] == "assistant":
                assert message.get("tool_calls") or message["content"]
                open_calls = [call["id"] for call in message.get("tool_calls") or []]
    assert open_calls == []


def test_option_names_parse_and_bad_ones_are_refused():
    assert history.parse("full") is None and history.parse("window_8") == 8
    for bad in ("window_0", "window_", "window_x", "latest", "window_-2"):
        with pytest.raises(ValueError, match="history must be"):
            history.parse(bad)


def test_latest_observe_stays_in_full_even_when_it_is_older_than_every_kept_exchange(serve):
    conversation = [{"role": "system", "content": "s"}, {"role": "user", "content": "Instruction: x"}]

    def exchange(result):
        call = {"id": f"call_{len(conversation)}", "type": "function", "function": {"name": "t", "arguments": "{}"}}
        conversation.append({"role": "assistant", "content": "thinking aloud", "tool_calls": [call]})
        conversation.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
        return conversation[-1]

    observed = exchange({"instruction": "x", "blocks": [], "time_s": 0.0})
    for step in range(history.STUB_EXCHANGES + 10):
        exchange({"status": "invalid", "error": "long text " * 20, "time_s": float(step)})
    conversation.append({"role": "assistant", "content": "no call"})
    conversation.append({"role": "user", "content": "Call a tool or call finish."})

    sent = history.windowed(conversation, 2, [observed])
    assert_valid(sent)
    assert sent[2]["content"] is None and sent[3] is observed
    assert sum(message["role"] == "assistant" for message in sent) == 1 + history.STUB_EXCHANGES + 2
    stub = json.loads(sent[5]["content"])
    assert stub == {"time_s": 9.0, "status": "invalid", "shortened": True}
    assert sent[-4]["content"] == "thinking aloud" and sent[-2:] == conversation[-2:]
    assert "9 earlier exchanges have been left out" in sent[1]["content"]
    assert history.windowed(conversation[:8], 3, [observed]) == conversation[:8]


def test_images_of_an_earlier_observe_are_left_out_when_the_caption_is_an_object_as_in_the_inspect_adapter():
    def observe_with_images(number):
        call = {"id": f"call_{number}", "type": "function", "function": {"name": "observe", "arguments": "{}"}}
        caption = SimpleNamespace(type="text", text=history.image_caption(["overhead"]))
        return [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"instruction": "x", "time_s": 0.0})},
            {"role": "user", "content": [caption, SimpleNamespace(type="image")]},
        ]

    first, second = observe_with_images(0), observe_with_images(1)
    conversation = [{"role": "system", "content": "s"}, {"role": "user", "content": "Instruction: x"}, *first, *second]
    sent = history.windowed(conversation, 2, second[1:])
    assert sent[4] == {"role": "user", "content": history.IMAGES_OMITTED} and sent[-1] is second[-1]
