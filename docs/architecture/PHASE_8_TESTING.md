# Phase 8: Testing and Optimization

## Objective
Establish a comprehensive testing strategy and optimization techniques to ensure correctness, reliability, and cost efficiency.

---

## Sub-phase 8.1: Unit Tests

### Test Coverage Matrix

| Module | Test File | Key Test Cases |
|--------|-----------|---------------|
| Blackboard reducers | `tests/test_blackboard.py` | append, merge_dict, counter reducers |
| BlackboardManager | `tests/test_blackboard.py` | Phase/group/abstraction CRUD, membership enforcement |
| Protocol schemas | `tests/test_protocols.py` | Field extraction, schema registry, message validation |
| ProtocolRouter | `tests/test_protocols.py` | Phase mapping, output validation, message transformation |
| ThreadRefreshMonitor | `tests/test_meta_router.py` | Refresh triggers, cooldown, reset |
| RouterDecision | `tests/test_meta_router.py` | Model construction, role assignment |

### Running Tests
```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

### Test Design Principles
- **No external API calls**: All unit tests use mocked LLM instances or test only pure logic.
- **State isolation**: Each test creates its own state dict; no shared mutable state.
- **Reducer testing**: Verify that all custom reducers produce correct merge results.
- **Permission testing**: Verify group blackboard isolation (unauthorized writes raise PermissionError).

---

## Sub-phase 8.2: Integration Tests

### End-to-End Test (requires API keys)
```python
async def test_full_pipeline():
    orchestrator = CouncilOrchestrator()
    result = await orchestrator.run("What are the pros and cons of remote work?")
    assert result.is_success
    assert result.final_output != ""
    assert len(result.phases_completed) >= 2
    assert result.total_tokens > 0
```

### Mock Integration Test (no API keys)
Uses `FakeListChatModel` from LangChain to simulate LLM responses:
```python
from langchain_core.language_models.fake_chat_models import FakeListChatModel

mock_llm = FakeListChatModel(responses=[
    '{"findings": ["fact1"], "sources": [], "gaps": [], "key_insights": [], "coverage_areas": [], "confidence": 0.8}'
])
```

### Graph Structure Test
Verify that the compiled graph has the correct nodes and edges:
```python
def test_graph_structure():
    graph = build_root_graph(config)
    nodes = graph.get_graph().nodes
    assert "meta_router" in nodes
    assert "run_phase" in nodes
    assert "finalize" in nodes
```

---

## Sub-phase 8.3: Cost Optimization Strategies

### Token Budgeting
The Meta-Router assigns a token budget based on complexity:
| Complexity | Budget (% of max) | Approximate Tokens |
|-----------|-------------------|-------------------|
| simple | 20% | 100,000 |
| medium | 40% | 200,000 |
| complex | 70% | 350,000 |
| research | 80% | 400,000 |
| debate | 90% | 450,000 |

### Model Routing by Cost
The Meta-Router's `select_cheapest_provider()` method routes tasks to the most cost-effective model:
- **Brainstorming/summarization**: Gemini-2.0-Flash ($0.0001/1k input)
- **Deep reasoning**: GPT-4o or Claude ($0.003–0.005/1k input)
- **Meta-routing**: GPT-4o (structured output capability)

### Cost Reduction Techniques
1. **Abstraction memory compression**: Reduce context size by 70% using compressed summaries.
2. **Early exit**: If quality threshold is met in round 1, skip remaining iterations.
3. **Tier-based routing**: Use economy models for initial exploration, premium for synthesis/review.
4. **Token tracking**: `total_tokens_used` counter enables budget enforcement.

---

## Sub-phase 8.4: Performance Tuning and Latency Reduction

### Parallel Agent Execution
When using LangGraph's fan-out, multiple agents execute concurrently, reducing wall-clock time.

### Async Everywhere
All LLM calls use `ainvoke()` for non-blocking execution. The orchestrator uses `asyncio` throughout.

### Caching Strategies
- **LLM response caching**: LangChain supports response caching for identical prompts.
- **Abstraction memory caching**: Compressed summaries are stored in state and reused across phases.

### Latency Breakdown (Expected)
| Component | Estimated Latency |
|-----------|------------------|
| Meta-Router (1 LLM call) | 2-5s |
| Research phase (2-3 agents × 2 rounds) | 10-20s |
| Analysis phase (1-2 agents × 1 round) | 5-10s |
| Debate phase (3-5 agents × 3 rounds) | 20-45s |
| Synthesis phase (1 agent × 1 round) | 5-10s |
| Review phase (1-2 agents × 1 round) | 5-10s |
| **Total (complex)** | **~60-100s** |

---

## Dependencies
- **Depends on**: All previous phases (tests validate all components)
- **Depended on by**: Phase 9 (CI/CD runs tests)

## Files Created
| File | Purpose |
|------|---------|
| `tests/test_blackboard.py` | Blackboard unit tests |
| `tests/test_protocols.py` | Protocol unit tests |
| `tests/test_meta_router.py` | Meta-Router unit tests |

---

## Status: COMPLETE
All sub-phases (8.1–8.4) are fully specified with test implementations.
