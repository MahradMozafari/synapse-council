# Phase 7: Orchestration and Quality Control

## Objective
Provide the high-level session management layer that wraps the LangGraph execution with error handling, quality tracking, timeout management, and observability hooks.

---

## Sub-phase 7.1: End-to-End Orchestration Controller

### `CouncilOrchestrator` API

```python
orchestrator = CouncilOrchestrator(config)
result = await orchestrator.run(
    prompt="What is the future of AI?",
    session_id="session-123",
    timeout=300,
)
print(result.final_output)
print(result.summary())
```

### Session Lifecycle
1. **Initialization**: Generate session_id, prepare initial state dict.
2. **Graph Invocation**: Call `graph.ainvoke(initial_state, config)` with thread_id for checkpointing.
3. **Timeout Guard**: `asyncio.wait_for()` wraps the invocation with a configurable timeout.
4. **Result Extraction**: Parse final state into `SessionResult` with structured metrics.

### `SessionResult` Fields
| Field | Type | Purpose |
|-------|------|---------|
| `session_id` | str | Unique session identifier |
| `final_output` | str | The synthesized answer |
| `state` | dict | Complete final state (for debugging) |
| `elapsed_seconds` | float | Total execution time |
| `total_tokens` | int | Total tokens consumed |
| `phases_completed` | list[str] | Which phases ran |
| `quality_scores` | dict[str, float] | Per-phase quality scores |
| `errors` | list[str] | Error messages (empty on success) |

---

## Sub-phase 7.2: Quality Scoring and Confidence Tracking

### `QualityTracker`
Tracks quality metrics across the entire session:

| Method | Purpose |
|--------|---------|
| `record_phase_score(phase, score)` | Log a quality score for a phase iteration |
| `record_agent_score(agent_id, score)` | Log an agent's confidence score |
| `get_phase_trend(phase)` | Returns score history (detect improvement/degradation) |
| `get_agent_average(agent_id)` | Average confidence for an agent |
| `overall_quality()` | System-wide quality average |
| `passes_gate(phase)` | Check if phase meets quality threshold from config |

### Quality Gate Integration
After each phase's aggregate node computes a quality score, the quality tracker:
1. Records the score.
2. Compares against the phase-specific threshold from `settings.yaml`.
3. Returns pass/fail to the quality gate conditional edge.

### Confidence Tracking
- Each agent reports a `confidence` score in its output.
- The aggregate node averages confidences across all agents in the phase.
- The overall system confidence is updated in global state.
- Thread refresh decisions use this confidence value.

---

## Sub-phase 7.3: Error Handling, Retry Logic, and Graceful Degradation

### Error Types and Handling

| Error Type | Handling Strategy |
|-----------|------------------|
| LLM API timeout | Retry up to 2 times with exponential backoff |
| LLM parse error | Retry with a correction prompt or use fallback |
| Phase quality failure | Retry the phase (up to max_iterations) |
| Agent confidence too low | Trigger thread refresh, then retry |
| Session timeout | Return partial result with timeout error |
| Unknown exception | Log, return error SessionResult |

### Graceful Degradation
If a phase fails after all retries:
1. Log the failure in `error_log`.
2. Mark the phase as complete (with low quality).
3. Compress whatever partial results exist into abstraction memory.
4. Continue to the next phase — downstream phases will work with available data.

This ensures the system always produces some output, even if not all phases succeeded.

### Retry in Phase Dispatcher
The `run_phase` node in `root_graph.py` already implements retry via the quality gate loop:
```
for iteration in range(max_rounds):
    run agents → aggregate → check quality
    if quality >= threshold: break
```

---

## Sub-phase 7.4: Monitoring, Observability, and LangSmith Integration

### Structured Logging
Uses `structlog` for structured JSON logging:
```python
logger.info("council.session.start", session_id=session_id, prompt=prompt[:100])
logger.info("council.session.complete", summary=session_result.summary())
logger.error("council.session.timeout", session_id=session_id, elapsed=elapsed)
```

### LangSmith Integration
LangGraph natively supports LangSmith tracing. Enabled via environment variables:
```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_...
LANGCHAIN_PROJECT=hybrid-intelligence-council
```

When enabled:
- Every node execution is traced.
- LLM calls include input/output, latency, and token usage.
- The full graph execution flow is visualized.
- Quality scores and confidence values are logged as metadata.

### Execution Log
The `execution_log` field in `GlobalBlackboardState` provides a complete audit trail:
```
[10:30:01] Meta-Router: complexity=debate, roles=5, phases=6
[10:30:05] Starting phase: research
[10:30:12] [research] Agent Lead Researcher produced output (conf=0.85)
[10:30:18] [research] Agent Ethics Specialist produced output (conf=0.78)
[10:30:20] Phase research complete. Compressed to abstraction memory.
...
[10:31:45] Pipeline complete. Final output generated.
```

---

## Dependencies
- **Depends on**: Phase 6 (compiled graph), Phase 2 (ThreadRefreshMonitor)
- **Depended on by**: Phase 8 (testing uses orchestrator), `main.py` (entry point)

## Files Created
| File | Purpose |
|------|---------|
| `src/utils/orchestrator.py` | CouncilOrchestrator, SessionResult, QualityTracker |

---

## Status: COMPLETE
All sub-phases (7.1–7.4) are fully specified and implemented as skeleton code.
