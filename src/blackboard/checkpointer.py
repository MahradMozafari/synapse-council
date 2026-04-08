"""Checkpoint management for the multi-layered Blackboard system.

Wraps LangGraph's checkpoint infrastructure to provide:
- Per-run checkpointing (automatic at configured intervals)
- Named snapshots for rollback
- Version history access
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver

from src.utils.config import CheckpointConfig, get_config


def create_checkpointer(config: CheckpointConfig | None = None) -> BaseCheckpointSaver:
    """Factory: create the appropriate checkpoint saver from config."""
    cfg = config or get_config().checkpoint

    if cfg.backend == "sqlite":
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        db_path = Path(cfg.sqlite_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return AsyncSqliteSaver.from_conn_string(str(db_path))

    if cfg.backend == "postgres":
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        return AsyncPostgresSaver.from_conn_string(cfg.sqlite_path)

    raise ValueError(f"Unsupported checkpoint backend: {cfg.backend}")


class CheckpointManager:
    """High-level checkpoint operations on top of LangGraph savers."""

    def __init__(self, saver: BaseCheckpointSaver):
        self._saver = saver

    @property
    def saver(self) -> BaseCheckpointSaver:
        return self._saver

    async def list_versions(self, thread_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """List recent checkpoint versions for a thread."""
        versions = []
        config = {"configurable": {"thread_id": thread_id}}
        async for cp in self._saver.alist(config):
            versions.append({
                "checkpoint_id": cp.get("id"),
                "ts": cp.get("ts"),
            })
            if len(versions) >= limit:
                break
        return versions
