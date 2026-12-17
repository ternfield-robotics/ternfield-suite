"""What a model is told before its first call: the suite's manual-mode system text and its first job message."""

from ternfield.agent import AgentSession
from ternfield.controllers import llm_agent


def system_text(session: AgentSession) -> str:
    return llm_agent.system_prompt(session.observation_mode, None, session.task, session.mode)


def job_message(session: AgentSession) -> str:
    return llm_agent.opening_message(session, None, None)


def instruction(session: AgentSession) -> str:
    """Both texts as one, for a harness that has one place for them."""
    return f"{system_text(session)}\n\n{job_message(session)}"
