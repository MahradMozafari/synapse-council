# Phase 4: Dynamic Communication Protocols

## Objective
Define per-phase structured message formats so that agents communicate in a disciplined, phase-appropriate manner. Protocols change dynamically as the pipeline moves through phases.

---

## Sub-phase 4.1: Structured Message Schema

### Base Message (shared by all protocols)
```python
class BaseMessage(BaseModel):
    message_id: str         # UUID
    sender_agent_id: str    # Agent who sent this
    sender_role: str        # Role ID
    phase: str              # Current phase
    group: str              # Group context
    iteration: int          # Round number
    timestamp: float
    confidence: float       # Self-reported confidence
    raw_content: str        # Full LLM response text
```

Every protocol-specific message inherits from `BaseMessage` and adds required fields.

---

## Sub-phase 4.2: Phase-Specific Protocol Definitions

### Protocol: `explore-heavy` (Research / Deep Research)
```python
class ResearchMessage(BaseMessage):
    findings: list[str]          # Discovered facts and information
    sources: list[str]           # Sources or references
    gaps: list[str]              # Identified knowledge gaps
    key_insights: list[str]      # High-value observations
    coverage_areas: list[str]    # Topics covered so far
```
**Purpose**: Maximize breadth. Agents should explore widely and identify gaps for further investigation.

### Protocol: `analysis-focused` (Analysis)
```python
class AnalysisMessage(BaseMessage):
    analysis_points: list[dict]  # Structured analysis items
    evidence: list[str]          # Supporting evidence
    assumptions: list[str]       # Stated assumptions
    risks: list[str]             # Identified risks
    fact_check_results: list[dict]  # Verification results
```
**Purpose**: Deep evaluation. Agents must support claims with evidence and flag assumptions.

### Protocol: `critique-heavy` (Debate / Counter-Debate)
```python
class DebateMessage(BaseMessage):
    position: str                # Agent's position on the topic
    evidence: list[str]          # Supporting evidence for position
    counterarguments: list[str]  # Arguments against opposing views
    rebuttals: list[str]         # Responses to critiques
    concessions: list[str]       # Points conceded
    strength_score: float        # Self-assessed argument strength
```
**Purpose**: Adversarial testing. Agents must argue positions, respond to critiques, and make honest concessions.

### Protocol: `merge-focused` (Synthesis)
```python
class SynthesisMessage(BaseMessage):
    merged_content: str              # Unified, coherent output
    conflicts_resolved: list[str]    # How disagreements were resolved
    consensus_level: float           # 0.0–1.0 consensus score
    remaining_disagreements: list[str]  # Unresolved points
    integrated_sources: list[str]    # Sources used in synthesis
```
**Purpose**: Integration. Merge all prior findings into a coherent whole, resolving conflicts explicitly.

### Protocol: `validation-strict` (Review)
```python
class ReviewMessage(BaseMessage):
    quality_score: float         # 0.0–1.0 overall quality
    issues: list[dict[str, str]]  # {"type": ..., "description": ...}
    suggestions: list[str]       # Improvement recommendations
    factual_errors: list[str]    # Identified errors
    completeness_score: float    # Coverage completeness
    passed: bool                 # Quality gate pass/fail
```
**Purpose**: Final validation. Quality gate that must be passed before output is finalized.

---

## Sub-phase 4.3: Protocol Router and Dynamic Switching

### Phase-to-Protocol Mapping
| Phase | Protocol | Key Behavior |
|-------|----------|-------------|
| `research` | `explore-heavy` | Broad exploration |
| `deep_research` | `explore-heavy` | Focused deep investigation |
| `analysis` | `analysis-focused` | Evidence-based evaluation |
| `debate` | `critique-heavy` | Adversarial argumentation |
| `counter_debate` | `critique-heavy` | Counter-positions |
| `synthesis` | `merge-focused` | Conflict resolution and merging |
| `review` | `validation-strict` | Quality gate validation |

### Dynamic Switching
The `ProtocolRouter` automatically selects the correct protocol when a phase begins. Agents receive the required fields in their `AgentContext.protocol_fields`, which are injected into their system prompt.

### Protocol Injection into Agent Context
```python
factory.update_agent_context_for_phase(
    agent=agent,
    phase_name="debate",
    protocol_name="critique-heavy",
    protocol_fields=["position", "evidence", "counterarguments", "rebuttals", "concessions", "strength_score"],
    group_name="debate_group",
    abstraction_memories={"research_abstraction": "..."},
)
```
The agent's system prompt then includes:
```
Your response MUST include these fields as a JSON object:
position, evidence, counterarguments, rebuttals, concessions, strength_score
```

---

## Sub-phase 4.4: Message Validation, Transformation, and Logging

### Validation
After each agent execution, the `ProtocolRouter.validate_output()` method checks:
- Are all required fields present in the agent's structured_data?
- Returns `(is_valid, missing_fields)`.
- If invalid, the orchestrator can retry the agent with a correction prompt.

### Transformation
`ProtocolRouter.transform_to_message()` converts raw `AgentOutput` into typed protocol messages for:
- Storage in blackboard entries.
- Context formatting for subsequent agents.

### Context Formatting
`ProtocolRouter.format_for_context()` renders prior round messages into a human-readable string that can be injected into the next round's task prompt:
```
[Lead Researcher | conf=0.85 | iter=1]
Based on my analysis, the key findings are...

---

[Critical Analyst | conf=0.72 | iter=1]
I disagree with the conclusion about...
```

---

## Dependencies
- **Depends on**: Phase 3 (AgentOutput structure, AgentContext.protocol_fields)
- **Depended on by**: Phase 5 (pipeline nodes use protocol router), Phase 7 (orchestrator validates outputs)

## Files Created
| File | Purpose |
|------|---------|
| `src/protocols/schemas.py` | Message schemas, protocol registry, field extraction |
| `src/protocols/router.py` | ProtocolRouter: routing, validation, transformation |

---

## Status: COMPLETE
All sub-phases (4.1–4.4) are fully specified and implemented as skeleton code.
