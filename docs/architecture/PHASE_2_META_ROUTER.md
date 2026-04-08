# Phase 2: Meta-Router Engine

## Objective
Build the intelligent routing engine that analyzes every incoming prompt and produces a complete `RouterDecision` governing the entire execution: complexity classification, dynamic role generation, phase sequencing, group blackboard allocation, and thread refresh scheduling.

---

## Sub-phase 2.1: Prompt Analysis and Complexity Classification

### Scope
Classify the user's prompt into a complexity taxonomy and extract key metadata that drives all downstream decisions.

### Taxonomy

| Level | Description | Typical Phase Sequence | Token Budget |
|-------|-------------|----------------------|--------------|
| `simple` | Single-domain, factual | research → synthesis | 20% |
| `medium` | Multi-aspect, moderate depth | research → analysis → synthesis → review | 40% |
| `complex` | Multi-domain, deep reasoning | research → analysis → debate → synthesis → review | 70% |
| `research` | Requires extensive investigation | research → deep_research → analysis → synthesis → review | 80% |
| `debate` | Controversial, multiple valid positions | research → analysis → debate → counter_debate → synthesis → review | 90% |
| `creative` | Open-ended, generative | research → analysis → synthesis → review | 60% |

### Implementation
Uses a dedicated LLM call (configured via `meta_router.classifier_model`, default: GPT-4o) with structured output.

```python
complexity = await meta_router._classify_complexity(prompt)
# Returns: ComplexityAnalysis(
#   complexity_level="debate",
#   reasoning="Topic has multiple valid positions...",
#   domain="ethics",
#   requires_research=True,
#   requires_debate=True,
#   estimated_depth=4,
#   key_aspects=["fairness", "efficiency", "precedent"]
# )
```

### Fallback
If the LLM call fails (timeout, parse error), defaults to `medium` complexity with `estimated_depth=3`.

---

## Sub-phase 2.2: Architecture Selection Logic

### Decision Matrix
The Meta-Router selects which architectural patterns to activate based on complexity:

| Pattern | simple | medium | complex | research | debate | creative |
|---------|--------|--------|---------|----------|--------|----------|
| Hierarchical layers | Minimal | Standard | Full | Full | Full | Standard |
| Supervisor oversight | No | Yes | Yes | Yes | Yes | Yes |
| Debate rounds | No | No | Yes | Optional | **Yes (primary)** | Optional |
| Blackboard depth | L0+L1 | L0+L1+L3 | All 4 tiers | All 4 tiers | All 4 tiers | L0+L1+L3 |
| Multi-thread | No | No | Yes | Yes | Yes | Yes |
| Thread refresh | No | No | Yes | Yes | **Aggressive** | Yes |

### How It Works
The phase_templates in `settings.yaml` map complexity levels to phase sequences. The Meta-Router reads the template and optionally augments it based on the `key_aspects` extracted in Step 1.

---

## Sub-phase 2.3: Dynamic Role Formation Engine

### Scope
Generate 2–5 agent roles dynamically based on the prompt's content, complexity, and available LLM models.

### Role Definition Schema
```python
class RoleDefinition(BaseModel):
    role_id: str                          # "researcher_1", "critic_ethics"
    role_name: str                        # "Ethics Researcher"
    description: str                      # Behavioral description
    assigned_model: str                   # Config key: "gpt4o", "claude_sonnet"
    capabilities_required: list[str]      # ["reasoning", "critique"]
    phase_assignments: list[str]          # Which phases this role participates in
    group_membership: list[str]           # Which groups this role belongs to
    thread_count: int                     # Number of parallel threads (default 1)
```

### Model Assignment Strategy
- **Diverse viewpoints**: Assign different models to different roles to prevent groupthink.
- **Capability matching**: Match model capabilities (from config) to role requirements.
- **Cost awareness**: Use economy-tier models for brainstorming/summarization, premium for deep reasoning.
- **Multi-thread**: For debate phases, spawn 2+ threads from the same model to explore different argument lines.

### Example: Prompt = "Should AI be regulated?"

Generated roles:
1. **Policy Researcher** → GPT-4o (research capabilities)
2. **Pro-Regulation Advocate** → Claude-3.5-Sonnet (strong argumentation)
3. **Anti-Regulation Advocate** → Grok-4 (alternative perspective)
4. **Neutral Analyst** → Llama-3.1-405B (open-source neutrality)
5. **Synthesis Mediator** → Gemini-2.0-Flash (fast summarization)

---

## Sub-phase 2.4: Phase Planning Engine

### Scope
Generate the ordered sequence of processing phases, each with its communication protocol, group assignments, quality thresholds, and max rounds.

### Phase Plan Schema
```python
class Phaseplan(BaseModel):
    phase_name: str           # "research", "debate"
    phase_type: str           # Maps to PhaseType enum
    protocol: str             # "explore-heavy", "critique-heavy", etc.
    groups: list[str]         # ["research_team"]
    max_rounds: int           # Configurable per complexity
    quality_threshold: float  # Must pass to proceed
```

### Quality Threshold Escalation
Later phases have higher quality thresholds:
- Research: 0.65
- Analysis: 0.70
- Debate: 0.65 (lower because disagreement is expected)
- Synthesis: 0.80
- Review: 0.85

### Round Limits
Derived from `complexity.estimated_depth`:
- Depth 1-2: max 2 rounds
- Depth 3: max 3 rounds
- Depth 4-5: max 5 rounds

---

## Sub-phase 2.5: Group Blackboard Allocation Decisions

### Scope
Determine which group blackboards to create and which roles belong to each group.

### Allocation Rules
1. Parse `role.group_membership` for each role.
2. Create a group blackboard for each unique group name.
3. Register role IDs as members of their respective groups.
4. Assign groups to phases based on `role.phase_assignments`.

### Example Allocation
```python
group_allocations = {
    "research_team": ["researcher_1", "analyst_1"],
    "debate_group": ["pro_advocate", "anti_advocate", "neutral_analyst"],
    "synthesis_team": ["synthesis_mediator"],
    "review_panel": ["neutral_analyst", "synthesis_mediator"],
}
```

---

## Sub-phase 2.6: Thread Lifecycle Management and Dynamic Thread Refresh Scheduler

### Thread Configuration
For each role, the Meta-Router determines:
- **thread_count**: How many parallel instances to spawn.
- **model**: Which LLM provider to use.
- **refresh policy**: When and how to refresh threads.

### Dynamic Thread Refresh — Decision Triggers

The `ThreadRefreshMonitor` checks after every round:

| Trigger | Condition | Action |
|---------|-----------|--------|
| Confidence drop | `confidence < threshold` (default 0.4) | Kill thread, re-spawn with compressed state |
| Repetition | Cosine similarity of consecutive outputs > 0.92 | Kill thread, re-spawn with fresh context |
| Round limit | Rounds since last spawn ≥ max_rounds (default 5) | Force refresh |
| Cooldown | Recently refreshed (within cooldown_rounds) | Skip refresh checks |

### Refresh Process
```
1. ThreadRefreshMonitor.should_refresh() → (True, "reason")
2. Extract essential state from the dying thread (summary of contributions)
3. LLMProviderManager.refresh_thread(thread_id) → new LLMThread
4. Inject compressed state into new thread's system prompt
5. Log refresh event in thread_refresh_log
6. Reset round counter and cooldown
```

### Aggressive vs Standard Refresh
- **Standard** (complexity < 4): refresh after 5 rounds, threshold 0.4
- **Aggressive** (complexity >= 4): refresh after 3 rounds, threshold 0.5, lower repetition threshold

---

## Dependencies
- **Depends on**: Phase 0 (config, LLM provider), Phase 1 (state schema for RouterDecision)
- **Depended on by**: Phase 3 (roles feed agent creation), Phase 5 (phase plan drives pipeline), Phase 6 (conditional edges driven by router decisions)

## Interface Contracts

| Output | Type | Consumer |
|--------|------|----------|
| `RouterDecision` | Pydantic model → stored in `state["router_decision"]` | All downstream phases |
| `MetaRouter` | Class | Phase 6 (called as first node in root graph) |
| `ThreadRefreshMonitor` | Class | Phase 7 (orchestrator calls after each round) |

## Files Created
| File | Purpose |
|------|---------|
| `src/meta_router/router.py` | MetaRouter class, structured prompts, ThreadRefreshMonitor |

---

## Status: COMPLETE
All sub-phases (2.1–2.6) are fully specified and implemented as skeleton code.
