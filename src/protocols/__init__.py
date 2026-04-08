"""Dynamic communication protocols: schemas, validation, and routing."""

from src.protocols.schemas import (
    AnalysisMessage,
    BaseMessage,
    DebateMessage,
    ProtocolType,
    ResearchMessage,
    ReviewMessage,
    SynthesisMessage,
    get_protocol_fields,
    get_protocol_schema,
)
from src.protocols.router import ProtocolRouter

__all__ = [
    "AnalysisMessage",
    "BaseMessage",
    "DebateMessage",
    "ProtocolRouter",
    "ProtocolType",
    "ResearchMessage",
    "ReviewMessage",
    "SynthesisMessage",
    "get_protocol_fields",
    "get_protocol_schema",
]
