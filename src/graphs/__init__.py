"""LangGraph integration: root graph construction and composition."""


def __getattr__(name: str):
    if name == "build_root_graph":
        from src.graphs.root_graph import build_root_graph
        return build_root_graph
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "build_root_graph",
]
