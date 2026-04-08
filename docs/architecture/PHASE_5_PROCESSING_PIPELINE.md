# Phase 5: Processing Pipeline Sub-Graphs

## Objective
Implement the individual processing phases as reusable LangGraph sub-graph builders. Each phase follows a standardized pattern (Init → Parallel Agents → Aggregate → Quality Gate → Compress) but with phase-specific task prompts and protocol behaviors.

---

## Sub-phase 5.1: Research Phase Sub-Graph

### Purpose
Multi-perspective exploration. Agents investigate the topic broadly, discover key aspects, identify gaps, and cite sources.

### Protocol: `explore-heavy`
Required output fields: `findings`, `sources`, `gaps`, `key_insights`, `coverage_areas`

### Flow
```
research_init → [agent_1, agent_2, ...] (parallel) → research_aggregate → quality_gate
    ↑                                                                          |
    └──── (quality < threshold AND iteration < max) ←──────────────────────────┘
                                                                               |
                                                     (quality >= threshold) → research_compress
```

### Custom Task Prompt
Includes original prompt, key aspects from Meta-Router decision, and instructions for broad exploration.

---

## Sub-phase 5.2: Analysis Phase Sub-Graph

### Purpose
Deep evaluation of research findings. Evidence-based analysis, assumption identification, and fact-checking.

### Protocol: `analysis-focused`
Required output fields: `analysis_points`, `evidence`, `assumptions`, `risks`, `fact_check_results`

### Context Injection
Receives `research_abstraction` memory — compressed summary of all research findings.

---

## Sub-phase 5.3: Debate Phase Sub-Graph

### Purpose
Structured adversarial argumentation. Agents take positions, critique each other, provide rebuttals, and identify the strongest arguments.

### Protocol: `critique-heavy`
Required output fields: `position`, `evidence`, `counterarguments`, `rebuttals`, `concessions`, `strength_score`

### Multi-Round Structure
- Each iteration is a "round" of debate.
- Agents see prior arguments from all participants.
- Quality gate checks if positions have been sufficiently tested.
- Thread Refresh Monitor checks for repetition/degradation after each round.

### Context Injection
Receives both `research_abstraction` and `analysis_abstraction`.

---

## Sub-phase 5.4: Synthesis Phase Sub-Graph

### Purpose
Merge all findings into a coherent, unified output. Resolve conflicts between different perspectives and produce the draft answer.

### Protocol: `merge-focused`
Required output fields: `merged_content`, `conflicts_resolved`, `consensus_level`, `remaining_disagreements`, `integrated_sources`

### Context Injection
Receives ALL prior abstraction memories (research, analysis, debate). This is the phase that accesses the most context.

---

## Sub-phase 5.5: Review and Refinement Sub-Graph

### Purpose
Final quality gate. Validates the synthesized output for factual accuracy, completeness, and overall quality. Must pass threshold to finalize.

### Protocol: `validation-strict`
Required output fields: `quality_score`, `issues`, `suggestions`, `factual_errors`, `completeness_score`, `passed`

### Quality Gate Behavior
- If ALL review agents set `passed: true` and average `quality_score >= 0.85`: PASS
- If FAIL and iterations remain: loop back to synthesis for refinement.
- If FAIL and max iterations reached: output with warnings.

---

## Sub-phase 5.6: Custom Phase Template

### Purpose
Extensible template for adding new phase types without modifying the core pipeline.

### Extension Pattern
1. Create a new file in `src/pipeline/` (e.g., `creative_phase.py`).
2. Define a custom `task_builder` function.
3. Use `PhaseNodeBuilder` to build standard nodes.
4. Register in the phase plan via Meta-Router config.

---

## Base Phase Pattern (shared by all phases)

### PhaseNodeBuilder
All phases use `PhaseNodeBuilder` which provides:

| Node | Purpose | Async |
|------|---------|-------|
| `build_init_node()` | Initialize phase blackboard, set current_phase | No |
| `build_agent_node(agent, task_builder)` | Execute one agent | Yes |
| `build_aggregate_node()` | Collect results, compute quality | No |
| `build_quality_gate()` | Conditional: "continue" or "exit" | No |
| `build_compress_node()` | Compress to abstraction memory, mark complete | No |

### Quality Gate Logic
```python
def check_quality(state) -> str:
    quality = phase_blackboard.quality_score
    iteration = phase_blackboard.iteration
    if quality >= threshold:
        return "exit"        # Phase complete
    if iteration >= max_iterations:
        return "exit"        # Max retries reached
    return "continue"        # Retry
```

---

## Dependencies
- **Depends on**: Phase 1 (BlackboardManager), Phase 3 (BaseAgent, AgentFactory), Phase 4 (ProtocolRouter)
- **Depended on by**: Phase 6 (graph composition wires these sub-graphs together)

## Files Created
| File | Purpose |
|------|---------|
| `src/pipeline/base_phase.py` | PhaseNodeBuilder — reusable node factory |
| `src/pipeline/research_phase.py` | Research phase task builder |
| `src/pipeline/analysis_phase.py` | Analysis phase task builder |
| `src/pipeline/debate_phase.py` | Debate phase task builder |
| `src/pipeline/synthesis_phase.py` | Synthesis phase task builder |
| `src/pipeline/review_phase.py` | Review phase task builder |
| `src/pipeline/custom_phase.py` | Extensible template for new phase types |

---

## Status: COMPLETE
All sub-phases (5.1–5.6) are fully specified and implemented as skeleton code.
