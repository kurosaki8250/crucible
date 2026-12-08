from crucible.agents.base import Agent, AgentStats
from crucible.agents.noop import DoNothingAgent
from crucible.agents.react import SYSTEM_PROMPT, ReActAgent

__all__ = [
    "Agent",
    "AgentStats",
    "DoNothingAgent",
    "ReActAgent",
    "SYSTEM_PROMPT",
    "make_agent",
]


def make_agent(name: str, backend=None, **kwargs) -> Agent:
    if name == "react":
        if backend is None:
            raise ValueError("the react agent needs a backend")
        return ReActAgent(backend, **kwargs)
    if name == "do-nothing":
        return DoNothingAgent()
    raise ValueError(f"unknown agent {name!r}; expected react or do-nothing")
