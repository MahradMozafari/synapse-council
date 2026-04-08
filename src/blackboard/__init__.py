"""Multi-layered Blackboard system: state schemas, manager, and checkpointing."""

from src.blackboard.state_schema import (
    AbstractionMemory,
    BlackboardEntry,
    GlobalBlackboardState,
    GroupBlackboard,
    GroupType,
    PhaseBlackboard,
    PhaseType,
    RouterDecision,
    append_reducer,
    counter_reducer,
    latest_reducer,
    max_reducer,
    merge_dict_reducer,
)
from src.blackboard.manager import BlackboardManager

__all__ = [
    "AbstractionMemory",
    "BlackboardEntry",
    "BlackboardManager",
    "GlobalBlackboardState",
    "GroupBlackboard",
    "GroupType",
    "PhaseBlackboard",
    "PhaseType",
    "RouterDecision",
    "append_reducer",
    "counter_reducer",
    "latest_reducer",
    "max_reducer",
    "merge_dict_reducer",
]


def __getattr__(name: str):
    if name in ("CheckpointManager", "create_checkpointer"):
        from src.blackboard.checkpointer import (
            CheckpointManager,
            create_checkpointer,
        )
        _map = {
            "CheckpointManager": CheckpointManager,
            "create_checkpointer": create_checkpointer,
        }
        return _map[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
