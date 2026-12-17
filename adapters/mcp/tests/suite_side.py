"""What the suite itself does for a job, printed as JSON: run as a process of its own so that a test never holds
two simulators at once.

python suite_side.py expected TASK SLOT    what manual mode offers and says
python suite_side.py reference TASK SLOT   the tool calls of the scripted reference
"""

import json
import sys

from ternfield.agent import THINK_ENTRY, AgentSession
from ternfield.agent_spec import tool_specs
from ternfield.controllers import agent_baselines, llm_agent
from ternfield.general import modes
from ternfield.seeds import PUBLIC_MASTER, episode_seed


def expected(task: str, seed: int) -> dict:
    session = AgentSession(task, seed, "state", mode=modes.MANUAL)
    texts = [llm_agent.system_prompt("state", None, task, modes.MANUAL), llm_agent.opening_message(session, None, None)]
    state = session.call("get_state", {})
    session.close()
    return {"tools": tool_specs(task, modes.MANUAL), "instruction": "\n\n".join(texts), "state_keys": sorted(state)}


def reference(task: str, seed: int) -> dict:
    session = AgentSession(task, seed, "state")
    agent_baselines.run_controller(session, "reference", 0.0)
    session.close()
    calls = [{"tool": call["tool"], "args": call["args"]} for call in session.calls if call["tool"] != THINK_ENTRY]
    return {"calls": calls, "success": session.result()["success"]}


if __name__ == "__main__":
    what, task, slot = sys.argv[1:]
    print(
        json.dumps(
            {"expected": expected, "reference": reference}[what](task, episode_seed(PUBLIC_MASTER, "public", int(slot)))
        )
    )
