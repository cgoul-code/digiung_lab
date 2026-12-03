"""The server's mutable in-process state, gathered in one object.

create_app() makes one AppState, installs it here and puts it on
app.extensions["digiung"]. Request handlers reach it through current(), so
they don't need an app context. Work handed to a thread (build jobs, analyses,
LLM calls) gets the state or model from its handler instead of calling
current() itself, so installing another state can't repoint a running job.
There is one app per process (hypercorn runs a single worker).
"""
from dataclasses import dataclass, field
from typing import Optional

from server.indexes.registry import IndexRegistry
from server.jobs.registry import JobRegistry
from server.llm import LLMProvider


@dataclass
class AppState:
    llm: LLMProvider = field(default_factory=LLMProvider)
    indexes: IndexRegistry = field(default_factory=IndexRegistry)
    jobs: JobRegistry = field(default_factory=JobRegistry)


_current: Optional[AppState] = None


def install(state: AppState) -> AppState:
    global _current
    _current = state
    return state


def current() -> AppState:
    if _current is None:
        raise RuntimeError("No app state installed; call server.create_app() first.")
    return _current
