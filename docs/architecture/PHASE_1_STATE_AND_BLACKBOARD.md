# Phase 1: Core State Management and Multi-Layered Blackboard System

## Objective
Design and implement the 4-tier shared state architecture that underpins every phase of the Hybrid Intelligence Council. The Blackboard system provides structured, concurrency-safe shared memory for multi-agent collaboration with LangGraph as the execution backbone.

---

## Architecture Overview

```mermaid
graph TB
    subgraph "L0 — Global Blackboard"
        G[GlobalBlackboardState<br/>TypedDict]
        G --> |prompt, final_output| IO[Input / Output]
        G --> |current_phase, completed_phases| PT[Phase Tracking]
        G --> |overall_confidence, quality_scores| QC[Quality & Confidence]
        G --> |total_tokens_used| TB[Token Budget]
    end

    subgraph "L1 — Phase Blackboards"
        PB1[Research PhaseBlackboard]
        PB2[Debate PhaseBlackboard]
        PB3[Synthesis PhaseBlackboard]
        PB4[Review PhaseBlackboard]
    end

    subgraph "L2 — Group Blackboards"
        GB1[Research Team BB]
        GB2[Debate Group BB]
        GB3[Planning Team BB]
        GB4[Synthesis Team BB]
    end

    subgraph "L3 — Abstraction Memories"
        AM1[Research Abstraction]
        AM2[Debate Abstraction]
        AM3[Planning Abstraction]
        AM4[Synthesis Abstraction]
    end

    G -->|phase_blackboards| PB1
    G -->|phase_blackboards| PB2
    G -->|phase_blackboards| PB3
    G -->|phase_blackboards| PB4

    PB1 -->|group_blackboards| GB1
    PB2 -->|group_blackboards| GB2
    PB3 -->|group_blackboards| GB3
    PB3 -->|group_blackboards| GB4

    G -->|abstraction_memories| AM1
    G -->|abstraction_memories| AM2
    G -->|abstraction_memories| AM3
    G -->|abstraction_memories| AM4
```

### Tier Summary

| Tier | Name | Scope | Access Rule | Key State |
|------|------|-------|-------------|-----------|
| L0 | Global Blackboard | Entire run | All nodes | prompt, final output, phase tracking, confidence, token budget |
| L1 | Phase Blackboards | Single phase | Nodes within that phase | entries, phase summary, quality score, iteration count |
| L2 | Group Blackboards | Single team | Team member agents only | entries, shared conclusions, group confidence |
| L3 | Abstraction Memories | Cross-phase | Read-only by downstream phases | compressed summaries, key points, token count |

### Design Rationale
- **Isolation prevents context pollution**: An agent in the Debate phase should not see raw Research entries—only the distilled Abstraction Memory. This keeps context windows focused and reduces hallucination from conflicting partial information.
- **Reducers ensure deterministic merging**: Parallel agents writing simultaneously produce a single well-defined merged state, with no lost updates.
- **Flat global + nested detail**: The LangGraph `StateGraph` operates on `GlobalBlackboardState` (a `TypedDict`). Phase and Group blackboards are serialized dicts stored inside it, enabling LangGraph's reducer machinery to handle merges at the top level.

---

## Sub-phase 1.1: Global State Schema Design

### Scope
Define the root `TypedDict` that LangGraph's `StateGraph` operates on. Every field uses `Annotated` with an explicit reducer to control how concurrent node outputs are merged.

### File: `src/blackboard/state_schema.py`

### Schema: `GlobalBlackboardState`

```python
class GlobalBlackboardState(TypedDict, total=False):

    # --- Input ---
    prompt: str                                             # Original user prompt
    router_decision: dict                                   # Meta-Router output (RouterDecision serialized)

    # --- Phase tracking ---
    current_phase: str                                      # Active phase name
    completed_phases: Annotated[list[str], append_reducer]  # Phases finished so far
    phase_index: int                                        # Index into selected_phases

    # --- Phase blackboards (keyed by phase name) ---
    phase_blackboards: Annotated[dict[str, Any], merge_dict_reducer]

    # --- Abstraction memories (keyed by domain name) ---
    abstraction_memories: Annotated[dict[str, Any], merge_dict_reducer]

    # --- Active threads ---
    active_threads: Annotated[dict[str, Any], merge_dict_reducer]
    thread_refresh_log: Annotated[list[dict], append_reducer]

    # --- Quality & confidence ---
    overall_confidence: float
    quality_scores: Annotated[dict[str, float], merge_dict_reducer]

    # --- Token budget ---
    total_tokens_used: Annotated[int, counter_reducer]
    token_budget_remaining: int

    # --- Output ---
    final_output: str
    execution_log: Annotated[list[str], append_reducer]
    error_log: Annotated[list[str], append_reducer]
```

### Field-by-Field Specification

| Field | Type | Reducer | Written By | Read By |
|-------|------|---------|-----------|---------|
| `prompt` | `str` | latest (overwrite) | Entry node | All nodes |
| `router_decision` | `dict` | latest | Meta-Router | Phase routing, Agent Factory |
| `current_phase` | `str` | latest | Orchestrator | Phase sub-graphs |
| `completed_phases` | `list[str]` | append | Phase completion nodes | Orchestrator, conditional edges |
| `phase_index` | `int` | latest | Orchestrator | Orchestrator |
| `phase_blackboards` | `dict[str, Any]` | merge_dict | All phase nodes | Phase nodes (own phase only) |
| `abstraction_memories` | `dict[str, Any]` | merge_dict | Compression nodes | Downstream phases (read-only by convention) |
| `active_threads` | `dict[str, Any]` | merge_dict | Thread Pool Manager | Meta-Router (for refresh decisions) |
| `thread_refresh_log` | `list[dict]` | append | Thread Refresh mechanism | Monitoring, Meta-Router |
| `overall_confidence` | `float` | latest | Quality gate nodes | Orchestrator (termination check) |
| `quality_scores` | `dict[str, float]` | merge_dict | Quality gate nodes | Orchestrator, Review phase |
| `total_tokens_used` | `int` | counter (additive) | All LLM-calling nodes | Token budget enforcement |
| `token_budget_remaining` | `int` | latest | Budget tracker | All LLM-calling nodes |
| `final_output` | `str` | latest | Synthesis / Review | Output node |
| `execution_log` | `list[str]` | append | All nodes | Monitoring |
| `error_log` | `list[str]` | append | Error handlers | Monitoring, retry logic |

### Key Design Decisions

1. **`total=False`**: All fields are optional. LangGraph initializes them as needed; nodes only return the fields they want to update.
2. **`TypedDict` over Pydantic for root state**: LangGraph natively operates on `TypedDict` for its `StateGraph`. Nested objects (phase BBs, group BBs) use Pydantic internally and are serialized to dicts for state storage.
3. **`router_decision` as `dict`**: Stored as a dict rather than `RouterDecision` directly so that LangGraph serialization works seamlessly. Re-validated via `RouterDecision.model_validate()` when accessed.

---

## Sub-phase 1.2: Multi-Layered Blackboard Architecture

### Scope
Define the structural relationship between the four tiers and how data flows between them during a processing run.

### Data Flow Between Tiers

```mermaid
sequenceDiagram
    participant MR as Meta-Router
    participant L0 as L0 Global
    participant L1 as L1 Phase BB
    participant L2 as L2 Group BB
    participant L3 as L3 Abstraction
    participant A as Agent

    MR->>L0: Set router_decision, allocate phases
    MR->>L1: Init phase blackboards per selected phase
    MR->>L2: Init group blackboards per team allocation

    loop For Each Phase
        A->>L2: Write findings to group BB
        L2->>L1: Group conclusions promote to phase BB
        L1->>L0: Phase summary + quality score roll up
        L1->>L3: Compress phase to abstraction memory
    end

    Note over L3: Downstream phases read L3<br/>instead of raw L1 data

    L0->>L0: Final synthesis → final_output
```

### Tier Nesting

The tiers form a containment hierarchy stored within `GlobalBlackboardState`:

```
GlobalBlackboardState (L0)
├── phase_blackboards: {
│     "research": {                    # L1 — PhaseBlackboard
│         "phase_type": "research",
│         "entries": [...],
│         "phase_summary": "...",
│         "quality_score": 0.82,
│         "group_blackboards": {
│             "research_team": {       # L2 — GroupBlackboard
│                 "group_type": "research_team",
│                 "entries": [...],
│                 "shared_conclusions": [...],
│                 "member_ids": ["agent-1", "agent-2"]
│             }
│         }
│     },
│     "debate": { ... },
│     "synthesis": { ... }
│   }
├── abstraction_memories: {
│     "research_abstraction": {        # L3 — AbstractionMemory
│         "domain": "research_abstraction",
│         "summary": "...",
│         "key_points": [...],
│         "token_count": 450
│     }
│   }
└── (other global fields)
```

### Access Control Matrix

| Accessor | L0 Global | L1 Own Phase | L1 Other Phase | L2 Own Group | L2 Other Group | L3 Any Domain |
|----------|-----------|-------------|----------------|-------------|----------------|---------------|
| Orchestrator | R/W | R | R | — | — | R |
| Meta-Router | R/W | R | R | — | — | R |
| Phase Node | R | R/W | — | — | — | R |
| Agent in Group | R (limited) | R | — | R/W | — | R |
| Quality Gate | R/W | R | R | — | — | R |
| Compression Node | R | R | — | — | — | W |

**R** = Read, **W** = Write, **—** = No access (enforced by convention; strict enforcement for L2 via membership check).

### Capacity and TTL (from `settings.yaml`)

| Tier | Max Entries | TTL / Limits | Auto-Summarize |
|------|------------|--------------|----------------|
| L0 Global | 1000 | 3600s | — |
| L1 Phase | 500 per phase | — | At 300 entries |
| L2 Group | 200 per group | Strict isolation | — |
| L3 Abstraction | — | 2000 max tokens | Compress at 5000 tokens |

---

## Sub-phase 1.3: Group-Specific Blackboard Implementation

### Scope
Define the four standard group blackboard types, their schemas, and isolation semantics.

### File: `src/blackboard/state_schema.py` (`GroupBlackboard`, `GroupType`)

### Group Types

```python
class GroupType(str, Enum):
    RESEARCH_TEAM = "research_team"
    DEBATE_GROUP = "debate_group"
    PLANNING_TEAM = "planning_team"
    SYNTHESIS_TEAM = "synthesis_team"
    REVIEW_PANEL = "review_panel"
```

### GroupBlackboard Schema

```python
class GroupBlackboard(BaseModel):
    group_type: GroupType
    entries: list[BlackboardEntry] = Field(default_factory=list)
    shared_conclusions: list[str] = Field(default_factory=list)
    internal_confidence: float = 0.0
    member_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
```

### Group-Specific Behavior

Each group type has distinct entry semantics driven by the communication protocol (Phase 4) that governs it:

| Group | Typical Phase | Entry Content | Conclusion Format | Confidence Logic |
|-------|--------------|---------------|-------------------|-----------------|
| Research Team | Research, Deep Research | Findings with sources, gaps, confidence | Prioritized list of key findings | Average of member findings confidence |
| Debate Group | Debate, Counter-Debate | Position + evidence + counterarguments | Winning positions after N rounds | Weighted by argument strength |
| Planning Team | Analysis | Action items, dependency graphs | Ordered plan with milestones | Consensus score across members |
| Synthesis Team | Synthesis | Merged drafts, conflict resolutions | Final unified narrative | Min of all source quality scores |
| Review Panel | Review | Quality assessments, issues, suggestions | Pass/fail with improvement list | Strictest reviewer's score |

### Isolation Enforcement

Group blackboard isolation is enforced in `BlackboardManager.write_to_group()`:

```python
@staticmethod
def write_to_group(
    state: GlobalBlackboardState,
    phase_name: str,
    group_name: str,
    entry: BlackboardEntry,
    agent_id: str,
) -> dict:
    phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
    group_bb = phase_bb.get("group_blackboards", {}).get(group_name, {})

    members = group_bb.get("member_ids", [])
    if members and agent_id not in members:
        raise PermissionError(
            f"Agent {agent_id} is not a member of group {group_name}"
        )

    entries = group_bb.get("entries", []) + [entry.model_dump()]
    return {
        "phase_blackboards": {
            phase_name: {
                "group_blackboards": {
                    group_name: {"entries": entries}
                }
            }
        }
    }
```

When `isolation_strict: true` (configured in `settings.yaml`), the membership check raises `PermissionError` for any agent not listed in `member_ids`. Group membership is established at allocation time by the Meta-Router (Phase 2).

### Conclusion Promotion

Group conclusions promote upward to the phase blackboard via `add_group_conclusion()`. This is the primary mechanism for groups to communicate results outward without leaking raw internal entries:

```mermaid
graph LR
    A1[Agent 1] -->|write entry| GB[Group BB]
    A2[Agent 2] -->|write entry| GB
    A3[Agent 3] -->|write entry| GB
    GB -->|shared_conclusions| PB[Phase BB]
    PB -->|phase_summary| L0[Global BB]
    PB -->|compress| AM[Abstraction Memory]
```

---

## Sub-phase 1.4: Abstraction Memory Design

### Scope
Design the compressed-summary layer that prevents context pollution between processing phases. Each domain produces an `AbstractionMemory` — a token-budgeted distillation of what a phase or group discovered.

### File: `src/blackboard/state_schema.py` (`AbstractionMemory`)

### Schema

```python
class AbstractionMemory(BaseModel):
    domain: str                                              # e.g. "research_abstraction"
    summary: str = ""                                        # Compressed narrative
    key_points: list[str] = Field(default_factory=list)      # Top-N bullet points
    token_count: int = 0                                     # Tokens in summary
    version: int = 0                                         # Incremented on re-compression
    last_updated: float = Field(default_factory=time.time)   # Unix timestamp
```

### Standard Abstraction Domains

| Domain Key | Source | When Created | Max Tokens |
|-----------|--------|-------------|------------|
| `research_abstraction` | Research phase BB | After research completes | 2000 |
| `debate_abstraction` | Debate phase BB | After debate rounds complete | 2000 |
| `planning_abstraction` | Analysis phase BB | After analysis completes | 2000 |
| `synthesis_abstraction` | Synthesis phase BB | After synthesis (for review) | 2000 |

### Compression Pipeline

```mermaid
flowchart LR
    PB["Phase BB<br/>(raw entries)"] --> TC{"Token count<br/>> threshold?"}
    TC -->|No| SKIP[Skip compression]
    TC -->|Yes| LLM["LLM Compression<br/>(abstractive_summary)"]
    LLM --> AM["Abstraction Memory<br/>(≤ 2000 tokens)"]
    AM --> VER["version++"]
```

The compression strategy is configured in `settings.yaml`:

```yaml
thread_refresh:
  state_compression_strategy: "abstractive_summary"

blackboard:
  abstraction:
    max_summary_tokens: 2000
    compression_ratio: 0.3
    auto_compress_threshold: 5000
```

### Compression Logic

The `BlackboardManager.compress_phase_to_abstraction()` method handles baseline compression. In production, this delegates to an LLM call for true abstractive summarization:

```python
@staticmethod
def compress_phase_to_abstraction(
    state: GlobalBlackboardState,
    phase_name: str,
) -> dict:
    phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
    summary = phase_bb.get("phase_summary", "")
    entries = phase_bb.get("entries", [])
    key_points = [
        e.get("content", "")[:200]
        for e in entries[-5:]
        if isinstance(e, dict)
    ]
    return BlackboardManager.write_abstraction_memory(
        domain=f"{phase_name}_abstraction",
        summary=summary,
        key_points=key_points,
        token_count=len(summary.split()),
    )
```

### Anti Context-Pollution Contract

1. **Downstream phases MUST read abstraction memories**, not raw phase blackboard entries from earlier phases.
2. **Abstraction memories are append-only per domain** — the `merge_dict_reducer` on `abstraction_memories` merges by domain key, so updating a domain overwrites that domain's memory.
3. **Token budget enforcement**: The summary must stay within `max_summary_tokens` (2000 by default). If an LLM-generated summary exceeds this, it is re-compressed at the configured `compression_ratio` (0.3).
4. **Version tracking**: Each re-compression increments `version`, enabling auditing of how many times a memory was distilled.

### Abstraction Memory Read Pattern

When a downstream phase needs context from an upstream phase:

```python
# Inside a Debate phase node
research_memory = BlackboardManager.read_abstraction_memory(state, "research_abstraction")
if research_memory:
    context = f"Research findings: {research_memory.summary}"
    # Use context in prompt — never raw research entries
```

---

## Sub-phase 1.5: LangGraph Reducers and State Merging Strategies

### Scope
Define the complete set of reducers used by `GlobalBlackboardState` and explain how they ensure deterministic merging when parallel LangGraph nodes write simultaneously.

### File: `src/blackboard/state_schema.py` (reducer functions)

### Reducer Catalog

```python
def append_reducer(existing: list, new: list) -> list:
    """Append-only: new items appended to existing list."""
    return existing + new

def merge_dict_reducer(existing: dict, new: dict) -> dict:
    """Shallow-merge: new keys override old."""
    merged = {**existing}
    merged.update(new)
    return merged

def max_reducer(existing: float, new: float) -> float:
    """Keep the higher value."""
    return max(existing, new)

def latest_reducer(existing: Any, new: Any) -> Any:
    """Always take the latest value."""
    return new

def counter_reducer(existing: int, new: int) -> int:
    """Additive counter."""
    return existing + new
```

### Reducer Assignment Rationale

| Reducer | Fields Using It | Why This Strategy |
|---------|----------------|-------------------|
| `append_reducer` | `completed_phases`, `thread_refresh_log`, `execution_log`, `error_log` | These are event streams — no update should be lost, order matters |
| `merge_dict_reducer` | `phase_blackboards`, `abstraction_memories`, `active_threads`, `quality_scores` | Keyed collections where each writer updates its own key; shallow merge preserves all keys |
| `counter_reducer` | `total_tokens_used` | Token counting is additive — parallel nodes each report their own consumption |
| `latest` (default) | `prompt`, `router_decision`, `current_phase`, `phase_index`, `overall_confidence`, `token_budget_remaining`, `final_output` | Single-writer fields; the latest value is always authoritative |

### Concurrency Scenarios

#### Scenario 1: Two agents write to different phase blackboards simultaneously

```
Agent A returns: {"phase_blackboards": {"research": {"entries": [...]}}}
Agent B returns: {"phase_blackboards": {"debate":   {"entries": [...]}}}

merge_dict_reducer merges keys:
→ {"research": {"entries": [...]}, "debate": {"entries": [...]}}
```

Both updates are preserved because they write to different keys.

#### Scenario 2: Two agents write to the same phase blackboard

```
Agent A returns: {"phase_blackboards": {"research": {"quality_score": 0.8}}}
Agent B returns: {"phase_blackboards": {"research": {"entries": [...]}}}

merge_dict_reducer shallow-merges:
→ {"research": {"entries": [...]}}  ← Agent A's quality_score is LOST
```

**Mitigation**: The `BlackboardManager` methods always construct updates that include the full nested path. When two agents write to the same phase, they should write to different sub-fields, or the orchestrator should serialize their writes. For entries specifically, `write_to_phase()` reads the existing entries list and appends, producing a complete replacement list.

#### Scenario 3: Multiple nodes report token usage

```
Node A returns: {"total_tokens_used": 1500}
Node B returns: {"total_tokens_used": 2300}

counter_reducer: 1500 + 2300 = 3800
```

Tokens are always additive, so parallel consumption is safely accumulated.

### Deep Merge Consideration

The `merge_dict_reducer` performs shallow merge only. For nested blackboard updates (e.g., updating a group blackboard inside a phase blackboard), the `BlackboardManager` methods handle the nesting:

```python
# This produces a nested structure that merge_dict_reducer handles at the top level
def init_group_blackboard(phase_name, group_type, member_ids):
    gb = GroupBlackboard(group_type=group_type, member_ids=member_ids)
    return {
        "phase_blackboards": {
            phase_name: {
                "group_blackboards": {group_type.value: gb.model_dump()}
            }
        }
    }
```

The top-level `merge_dict_reducer` on `phase_blackboards` merges by phase name. Within a single phase, the dict update replaces the phase entry — so only one node should update a given phase's internals at a time, or the `BlackboardManager` must read-then-write to avoid stomping.

---

## Sub-phase 1.6: Checkpointing, Versioning, and Concurrency Control

### Scope
Integrate LangGraph's checkpoint infrastructure to persist the entire `GlobalBlackboardState` at configurable intervals, support rollback, and manage concurrent access.

### File: `src/blackboard/checkpointer.py`

### Configuration (from `settings.yaml`)

```yaml
checkpoint:
  backend: "sqlite"                    # "sqlite" or "postgres"
  sqlite_path: "./data/checkpoints.db"
  auto_checkpoint_interval: 5          # Checkpoint every N node executions
  max_versions: 50                     # Max checkpoints to retain per thread
```

### Checkpoint Architecture

```mermaid
flowchart TB
    SG["StateGraph Execution"] -->|every N steps| CP["Checkpoint Saver"]
    CP --> SQLite["SQLite / PostgreSQL"]

    subgraph "Checkpoint Record"
        direction LR
        TID["thread_id"] --- CID["checkpoint_id"]
        CID --- TS["timestamp"]
        TS --- STATE["Serialized GlobalBlackboardState"]
    end

    SQLite --> LIST["list_versions()"]
    SQLite --> RESTORE["Restore from checkpoint_id"]
```

### Factory

```python
def create_checkpointer(config: CheckpointConfig | None = None) -> BaseCheckpointSaver:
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
```

### CheckpointManager API

```python
class CheckpointManager:
    def __init__(self, saver: BaseCheckpointSaver):
        self._saver = saver

    @property
    def saver(self) -> BaseCheckpointSaver:
        """Expose the saver for StateGraph compilation."""
        return self._saver

    async def list_versions(self, thread_id: str, limit: int = 10) -> list[dict]:
        """List recent checkpoint versions for a thread."""
        ...
```

The `saver` property is passed directly to `StateGraph.compile(checkpointer=saver)`, hooking automatic checkpointing into the LangGraph execution lifecycle.

### Integration with StateGraph

```python
from langgraph.graph import StateGraph
from src.blackboard.state_schema import GlobalBlackboardState
from src.blackboard.checkpointer import create_checkpointer

checkpointer = create_checkpointer()

graph = StateGraph(GlobalBlackboardState)
# ... add nodes and edges ...
app = graph.compile(checkpointer=checkpointer)

# Every invocation auto-checkpoints at configured intervals
result = await app.ainvoke(
    {"prompt": "Analyze the impact of quantum computing on cryptography"},
    config={"configurable": {"thread_id": "run-001"}},
)
```

### Versioning Strategy

| Aspect | Strategy |
|--------|----------|
| Checkpoint trigger | After every `auto_checkpoint_interval` node executions (default: 5) |
| Retention | Keep last `max_versions` checkpoints per thread (default: 50); oldest pruned |
| Thread ID | One thread per orchestration run; format `run-{uuid}` |
| Rollback | Restore by providing `checkpoint_id` in the LangGraph config |

### Concurrency Control

LangGraph handles concurrency at the graph level via its execution model:

1. **Fan-out nodes** (parallel agents) each receive a snapshot of the state and return partial updates.
2. **Fan-in** applies all reducers to merge partial updates into a single new state.
3. **Checkpoint** is written after the merge, creating a consistent snapshot.

Within the Blackboard system, additional concurrency considerations:

| Concern | Solution |
|---------|----------|
| Two agents writing same L2 group | Membership check + sequential writes within a group (LangGraph fan-in handles ordering) |
| Phase transition during writes | Orchestrator node is the sole writer of `current_phase` and `phase_index`; phase nodes only write to their own phase BB |
| Token budget race | `counter_reducer` accumulates all token reports; budget check happens in a dedicated sequential node before the next LLM call |
| Stale reads | LangGraph guarantees that each node invocation sees the latest merged state from all predecessors |

---

## Supporting Data Structures

### BlackboardEntry

The generic item stored on any L1 or L2 blackboard:

```python
class BlackboardEntry(BaseModel):
    entry_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_agent: str = ""         # Agent ID that produced this entry
    source_phase: str = ""         # Phase during which it was produced
    timestamp: float = Field(default_factory=time.time)
    content_type: str = "text"     # "text", "json", "table", "code"
    content: Any = None            # Actual payload
    confidence: float = 0.0        # Agent's self-assessed confidence [0, 1]
    metadata: dict[str, Any] = Field(default_factory=dict)
```

### RouterDecision

Output of the Meta-Router (Phase 2), stored on L0 as the execution blueprint:

```python
class RouterDecision(BaseModel):
    complexity: str = "medium"
    selected_phases: list[str] = Field(default_factory=list)
    roles: list[dict[str, Any]] = Field(default_factory=list)
    group_allocations: dict[str, list[str]] = Field(default_factory=dict)
    thread_config: dict[str, Any] = Field(default_factory=dict)
    estimated_rounds: int = 3
```

### PhaseBlackboard

```python
class PhaseBlackboard(BaseModel):
    phase_type: PhaseType
    entries: list[BlackboardEntry] = Field(default_factory=list)
    phase_summary: str = ""
    quality_score: float = 0.0
    iteration: int = 0
    is_complete: bool = False
    group_blackboards: dict[str, GroupBlackboard] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
```

---

## BlackboardManager API Reference

### File: `src/blackboard/manager.py`

The `BlackboardManager` is **stateless** — every method accepts the current `GlobalBlackboardState` (or nothing) and returns a partial state update dict. LangGraph's reducers handle the merge.

### Method Summary

| Category | Method | Returns | Description |
|----------|--------|---------|-------------|
| **L0** | `write_execution_log(msg)` | `{"execution_log": [...]}` | Append timestamped log entry |
| **L0** | `write_error_log(err)` | `{"error_log": [...]}` | Append timestamped error |
| **L0** | `update_confidence(score)` | `{"overall_confidence": float}` | Set overall confidence |
| **L0** | `update_quality_score(phase, score)` | `{"quality_scores": {...}}` | Set per-phase quality score |
| **L0** | `add_tokens_used(count)` | `{"total_tokens_used": int}` | Increment token counter |
| **L1** | `init_phase_blackboard(phase_type)` | `{"phase_blackboards": {...}}` | Create empty phase BB |
| **L1** | `write_to_phase(state, phase, entry)` | `{"phase_blackboards": {...}}` | Append entry to phase BB |
| **L1** | `update_phase_summary(phase, summary, quality)` | `{"phase_blackboards": {...}}` | Set summary + quality |
| **L1** | `mark_phase_complete(phase)` | `{"phase_blackboards": {...}, "completed_phases": [...]}` | Mark done, add to completed list |
| **L2** | `init_group_blackboard(phase, group, members)` | `{"phase_blackboards": {...}}` | Create group BB nested in phase |
| **L2** | `write_to_group(state, phase, group, entry, agent)` | `{"phase_blackboards": {...}}` | Write with membership check |
| **L2** | `add_group_conclusion(phase, group, conclusion)` | `{"phase_blackboards": {...}}` | Promote conclusion to group BB |
| **L3** | `write_abstraction_memory(domain, summary, points, tokens)` | `{"abstraction_memories": {...}}` | Create/overwrite abstraction |
| **L3** | `read_abstraction_memory(state, domain)` | `AbstractionMemory \| None` | Read abstraction by domain |
| **L3** | `compress_phase_to_abstraction(state, phase)` | `{"abstraction_memories": {...}}` | Extract phase → abstraction |
| **Threads** | `register_thread(id, provider, role)` | `{"active_threads": {...}}` | Register a spawned thread |
| **Threads** | `log_thread_refresh(id, reason)` | `{"thread_refresh_log": [...]}` | Log a thread refresh event |

---

## End-to-End Example: Research Phase Lifecycle

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant BM as BlackboardManager
    participant R1 as Research Agent 1<br/>(GPT-4o)
    participant R2 as Research Agent 2<br/>(Claude)
    participant CMP as Compression Node

    O->>BM: init_phase_blackboard(RESEARCH)
    O->>BM: init_group_blackboard("research", RESEARCH_TEAM, [R1, R2])
    O->>BM: register_thread(R1.id, "gpt4o", "researcher")
    O->>BM: register_thread(R2.id, "claude_sonnet", "researcher")

    par Parallel Research
        R1->>BM: write_to_group(state, "research", "research_team", entry1, R1.id)
        R2->>BM: write_to_group(state, "research", "research_team", entry2, R2.id)
    end

    R1->>BM: add_group_conclusion("research", "research_team", "Key finding: ...")
    R2->>BM: add_group_conclusion("research", "research_team", "Supporting evidence: ...")

    O->>BM: update_phase_summary("research", summary, 0.82)
    O->>BM: update_quality_score("research", 0.82)
    O->>BM: mark_phase_complete("research")

    CMP->>BM: compress_phase_to_abstraction(state, "research")

    Note over CMP: research_abstraction now available<br/>for Debate and Synthesis phases
```

---

## Dependencies on Other Phases

| Dependency | Direction | Description |
|-----------|-----------|-------------|
| Phase 0 — Foundation | **Requires** | `HICConfig`, `BlackboardConfig`, `CheckpointConfig`, config loader |
| Phase 2 — Meta-Router | **Consumed by** | Meta-Router writes `router_decision` to L0, allocates phases and groups |
| Phase 3 — Agent Framework | **Consumed by** | Agents read/write via `BlackboardManager`; thread info stored on L0 |
| Phase 4 — Protocols | **Consumed by** | Protocol definitions govern what fields are written to blackboard entries |
| Phase 5 — Pipeline | **Consumed by** | Sub-graphs operate on phase blackboards as their working memory |
| Phase 6 — LangGraph | **Consumed by** | `GlobalBlackboardState` is the state schema for the root `StateGraph` |

## Interface Contracts (Outputs)

| Output | Consumer |
|--------|----------|
| `GlobalBlackboardState` TypedDict | Phase 6 (StateGraph construction) |
| `PhaseBlackboard`, `GroupBlackboard`, `AbstractionMemory` schemas | Phase 5 (pipeline sub-graphs) |
| `BlackboardManager` API | Phase 3 (agents), Phase 5 (pipeline), Phase 7 (orchestration) |
| `BlackboardEntry` schema | Phase 4 (protocols fill entries) |
| `RouterDecision` schema | Phase 2 (Meta-Router output format) |
| Reducer functions | Phase 6 (LangGraph state merging) |
| `CheckpointManager` + `create_checkpointer()` | Phase 6 (graph compilation), Phase 7 (orchestration) |

---

## Status: COMPLETE
All sub-phases (1.1–1.6) are fully specified with schemas, code skeletons, and diagrams.
