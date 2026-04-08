# Phase 6: LangGraph Integration and Graph Composition

## Objective
Wire all components into a single executable LangGraph `StateGraph`. The graph dynamically routes through phases determined by the Meta-Router, with checkpointing and concurrent execution support.

---

## Sub-phase 6.1: Root StateGraph Construction

### Architecture
```
┌──────────────────────────────────────────────────────────────┐
│                     Root StateGraph                          │
│                                                              │
│  ┌──────────────┐    ┌───────────────┐    ┌──────────────┐  │
│  │  meta_router  │───→│ advance_phase │───→│  run_phase   │  │
│  └──────────────┘    └───────────────┘    └──────────────┘  │
│                            ↑                     │           │
│                            │                     │           │
│                            └─────────────────────┘           │
│                            │                                 │
│                     (no more phases)                         │
│                            ↓                                 │
│                     ┌──────────────┐                         │
│                     │   finalize   │───→ END                 │
│                     └──────────────┘                         │
└──────────────────────────────────────────────────────────────┘
```

### Nodes

| Node | Type | Purpose |
|------|------|---------|
| `meta_router` | async | Analyze prompt, create RouterDecision, spawn agents |
| `advance_phase` | sync | Read phase plan, advance to next unfinished phase |
| `run_phase` | async | Execute current phase (init → agents → aggregate → compress) |
| `finalize` | sync | Extract final output from synthesis blackboard |

### Entry Point
The graph always starts at `meta_router`.

### State Type
`GlobalBlackboardState` (TypedDict) from Phase 1 — all 4 blackboard tiers are encoded in this state.

---

## Sub-phase 6.2: Nested Graph Composition

### Phase Dispatcher as a Meta-Node
Instead of building separate sub-graphs for each possible phase and pre-registering them, the `run_phase` node acts as a **dynamic dispatcher**:

1. Reads `state["current_phase"]` to determine which phase to execute.
2. Creates a `PhaseNodeBuilder` on-the-fly with the phase's config.
3. Runs the init → agents → aggregate → quality-gate → compress sequence procedurally within the node.

This approach is chosen because the phase sequence is not known at compile time — it's determined by the Meta-Router at runtime.

### Alternative: Pre-compiled Sub-Graphs
For more complex systems, each phase can be compiled as a separate `StateGraph` and invoked as a nested graph. The current design favors simplicity and dynamic routing.

---

## Sub-phase 6.3: Conditional Edges and Dynamic Routing

### Phase Routing Logic
After each phase completes, control returns to `advance_phase`, which determines the next action:

```python
def route_next_phase(state):
    phase_plan = state["router_decision"]["phase_plan"]
    completed = state["completed_phases"]
    for pp in phase_plan:
        if pp["phase_name"] not in completed:
            return "run_phase"
    return "finalize"
```

### Conditional Edge Registration
```python
graph.add_conditional_edges(
    "advance_phase",
    route_next_phase,
    {
        "run_phase": "run_phase",
        "finalize": "finalize",
    },
)
```

### Edge Flow
```
meta_router → advance_phase → {run_phase | finalize}
run_phase → advance_phase (loop)
finalize → END
```

---

## Sub-phase 6.4: Checkpoint Integration

### Backend Selection
Configured in `settings.yaml`:
```yaml
checkpoint:
  backend: "sqlite"           # or "postgres"
  sqlite_path: "./data/checkpoints.db"
  auto_checkpoint_interval: 5
  max_versions: 50
```

### Compilation with Checkpointer
```python
checkpointer = create_checkpointer(cfg.checkpoint)
compiled = graph.compile(checkpointer=checkpointer)
```

### Invocation with Thread ID
```python
result = await compiled.ainvoke(
    {"prompt": "user question"},
    config={"configurable": {"thread_id": "session-123"}}
)
```

### Benefits
- **State persistence**: Every node execution is checkpointed.
- **Resumability**: Can resume from any checkpoint if interrupted.
- **Rollback**: Can revert to a prior state if a phase produces poor results.
- **Audit trail**: Complete history of state evolution.

---

## Sub-phase 6.5: Concurrency Management

### Current Approach: Sequential Phase Execution
Phases execute sequentially (each depends on prior phase outputs). Within each phase, agents execute sequentially in the `run_phase` dispatcher.

### Future Enhancement: Parallel Agent Execution
Using LangGraph's fan-out pattern:
```python
graph.add_node("agent_1", agent_1_fn)
graph.add_node("agent_2", agent_2_fn)
graph.add_edge("phase_init", "agent_1")
graph.add_edge("phase_init", "agent_2")
graph.add_edge("agent_1", "aggregate")
graph.add_edge("agent_2", "aggregate")
```
Reducers on `GlobalBlackboardState` ensure safe concurrent state merging.

### Concurrency Safety
- `append_reducer`: Multiple agents appending to logs — safe.
- `merge_dict_reducer`: Multiple agents writing to different phase keys — safe.
- `counter_reducer`: Multiple agents adding tokens — safe (additive).

---

## Dependencies
- **Depends on**: Phase 0 (config, LLM manager), Phase 1 (state schema, blackboard manager, checkpointer), Phase 2 (Meta-Router), Phase 3 (agent factory), Phase 4 (protocol router), Phase 5 (phase node builders)
- **Depended on by**: Phase 7 (orchestrator uses compiled graph), Phase 8 (testing invokes graph)

## Files Created
| File | Purpose |
|------|---------|
| `src/graphs/root_graph.py` | Root StateGraph builder, node functions, conditional routing |

---

## Status: COMPLETE
All sub-phases (6.1–6.5) are fully specified and implemented as skeleton code.
