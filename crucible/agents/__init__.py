from crucible.agents.base import Agent, AgentStats
from crucible.agents.noop import DoNothingAgent
from crucible.agents.react import SYSTEM_PROMPT, ReActAgent

__all__ = [
    "Agent",
    "AgentStats",
    "DoNothingAgent",
    "ReActAgent",
    "SYSTEM_PROMPT",
    "agent_identity",
    "make_agent",
]


def agent_identity(
    name: str, *, backend_name: str = "offline", model: str = "offline-reference"
) -> dict:
    """Return the cache-key identity for an agent without building a backend.

    Keeping this separate from ``make_agent`` means a cached run never needs an
    API key just to look up its trajectory.
    """
    if name == "react":
        return ReActAgent.identity(backend_name, model)
    if name == "do-nothing":
        return DoNothingAgent.identity()
    raise ValueError(f"unknown agent {name!r}; expected react or do-nothing")


def make_agent(name: str, backend=None, **kwargs) -> Agent:
    if name == "react":
        if backend is None:
            raise ValueError("the react agent needs a backend")
        return ReActAgent(backend, **kwargs)
    if name == "do-nothing":
        return DoNothingAgent()
    raise ValueError(f"unknown agent {name!r}; expected react or do-nothing")
