"""Explicit finite state machine enforcing legal agent lifecycle transitions."""

from __future__ import annotations

from dataclasses import dataclass

from codeforge.exceptions import InvalidStateTransitionError
from codeforge.types import AgentState

ALLOWED_TRANSITIONS: dict[AgentState, set[AgentState]] = {
    AgentState.INIT: {AgentState.REPO_INDEXING, AgentState.FAILED, AgentState.ABORTED},
    AgentState.REPO_INDEXING: {AgentState.PLANNING, AgentState.FAILED, AgentState.ABORTED},
    AgentState.PLANNING: {AgentState.EXECUTING, AgentState.FAILED, AgentState.ABORTED},
    AgentState.EXECUTING: {
        AgentState.AWAITING_APPROVAL,
        AgentState.VERIFYING,
        AgentState.REFLECTING,
        AgentState.ROLLING_BACK,
        AgentState.COMPLETED,
        AgentState.FAILED,
        AgentState.ABORTED,
    },
    AgentState.AWAITING_APPROVAL: {
        AgentState.EXECUTING,
        AgentState.FAILED,
        AgentState.ABORTED,
    },
    AgentState.VERIFYING: {
        AgentState.COMPLETED,
        AgentState.REFLECTING,
        AgentState.ROLLING_BACK,
        AgentState.EXECUTING,
        AgentState.FAILED,
        AgentState.ABORTED,
    },
    AgentState.ROLLING_BACK: {
        AgentState.REFLECTING,
        AgentState.EXECUTING,
        AgentState.FAILED,
        AgentState.ABORTED,
    },
    AgentState.REFLECTING: {
        AgentState.PLANNING,
        AgentState.EXECUTING,
        AgentState.FAILED,
        AgentState.ABORTED,
    },
    AgentState.COMPLETED: set(),
    AgentState.FAILED: set(),
    AgentState.ABORTED: set(),
}


@dataclass(frozen=True)
class StateTransitionRecord:
    source: AgentState
    target: AgentState
    reason: str


class AgentStateMachine:
    """Tracks and validates every state transition of a coding run."""

    def __init__(self, initial: AgentState = AgentState.INIT) -> None:
        self._state = initial
        self._history: list[StateTransitionRecord] = []

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def history(self) -> list[StateTransitionRecord]:
        return list(self._history)

    @property
    def is_terminal(self) -> bool:
        return self._state in {AgentState.COMPLETED, AgentState.FAILED, AgentState.ABORTED}

    def transition(self, target: AgentState, reason: str = "") -> StateTransitionRecord:
        if target == self._state:
            return StateTransitionRecord(self._state, target, reason or "noop")
        allowed = ALLOWED_TRANSITIONS.get(self._state, set())
        if target not in allowed:
            raise InvalidStateTransitionError(
                f"Illegal FSM transition: {self._state.value} -> {target.value} ({reason})"
            )
        record = StateTransitionRecord(self._state, target, reason)
        self._state = target
        self._history.append(record)
        return record
