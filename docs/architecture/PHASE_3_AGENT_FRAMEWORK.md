# Phase 3: Agent Framework

## Objective
Build the agent abstraction layer that dynamically creates, configures, and manages agents. Agents are not hard-coded; their roles, behaviors, and LLM assignments are injected at runtime based on Meta-Router decisions.

---

## Sub-phase 3.1: Base Agent Abstraction

### Scope
Define `BaseAgent` — the abstract foundation for all council agents.

### Key Components

```
BaseAgent
├── agent_id: str              # Unique identifier
├── thread: LLMThread          # Bound LLM instance
├── context: AgentContext       # Runtime role/phase/protocol info
├── build_system_prompt()      # Generates prompt from context
├── execute(state, task)       # Run LLM and return AgentOutput
└── to_blackboard_entry(out)   # Convert output to BB entry
```

### AgentContext (runtime injection)
```python
class AgentContext(BaseModel):
    role_id: str                     # From RoleDefinition
    role_name: str                   # Human-readable name
    description: str                 # Behavioral description
    phase_name: str                  # Current phase
    group_name: str                  # Current group membership
    protocol_name: str               # Active communication protocol
    protocol_fields: list[str]       # Required output fields
    abstraction_memories: dict       # Compressed context from prior phases
    iteration: int                   # Current iteration within phase
    max_iterations: int              # Max iterations allowed
```

### System Prompt Construction
The system prompt is dynamically assembled from:
1. Role name and description (who the agent is)
2. Current phase and iteration (where in the pipeline)
3. Protocol rules (what fields are required in output)
4. Abstraction memories (compressed context from completed phases)
5. Group membership (team identity for collaboration)

### AgentOutput
```python
class AgentOutput(BaseModel):
    agent_id: str
    role_id: str
    phase_name: str
    content: str                    # Raw LLM response
    structured_data: dict           # Parsed JSON fields (protocol compliance)
    confidence: float               # Self-reported or extracted confidence
    tokens_used: int                # Token consumption
    timestamp: float
```

---

## Sub-phase 3.2: Dynamic Role Templates

### Scope
Roles are not pre-defined. The Meta-Router generates `RoleDefinition` objects that specify an agent's identity, assigned model, capabilities, and phase/group assignments.

### How Roles Become Agents
```
RoleDefinition (from Meta-Router)
    ↓
AgentFactory.create_agents_from_decision()
    ↓
BaseAgent(thread=LLMThread, context=AgentContext)
```

### Role Diversity Strategy
The Meta-Router is prompted to create roles with:
- **Diverse perspectives**: Different viewpoints on the same topic.
- **Complementary capabilities**: Research + critique + synthesis coverage.
- **Model diversity**: Different LLMs bring different reasoning styles.
- **Phase coverage**: Every phase must have at least one assigned agent.

---

## Sub-phase 3.3: Multi-Model Agent Factory

### Scope
`AgentFactory` takes a `RouterDecision` and produces all agents for the session.

### Factory Operations

| Method | Purpose |
|--------|---------|
| `create_agents_from_decision(decision)` | Bulk-create all agents from roles |
| `get_agents_for_phase(phase_name)` | Filter agents by phase assignment |
| `update_agent_context_for_phase(...)` | Update context when entering a new phase |
| `refresh_agent_thread(agent_id, compressed_state)` | Thread refresh with state injection |
| `get_agent(agent_id)` | Retrieve a specific agent |

### Multi-Thread Support
If `role.thread_count > 1`, the factory creates multiple agents with suffixed IDs:
```
role_id = "debater"
thread_count = 3

Creates:
  - "debater_t0" → thread on Claude-3.5-Sonnet
  - "debater_t1" → thread on Claude-3.5-Sonnet
  - "debater_t2" → thread on Claude-3.5-Sonnet
```
Each thread is an independent LLM instance that can explore different argument branches.

---

## Sub-phase 3.4: Thread Pool Manager

### Scope
The `LLMProviderManager` (from Phase 0) serves as the thread pool. The `AgentFactory` is the consumer-facing API that maps agents to threads.

### Thread Registry
```
active_threads (in GlobalBlackboardState):
{
    "researcher_1": {
        "provider": "gpt4o",
        "role": "Lead Researcher",
        "spawned_at": 1711000000,
        "round_count": 0,
        "is_alive": true
    },
    "debater_t0": { ... },
    "debater_t1": { ... },
    ...
}
```

### Thread States
- `is_alive=True`: Active and accepting requests.
- `is_alive=False`: Killed (awaiting GC or refresh).

---

## Sub-phase 3.5: Dynamic Thread Refresh Mechanism

### Scope
Implement the kill + re-spawn cycle for threads that have degraded.

### Refresh Flow
```
ThreadRefreshMonitor.should_refresh(thread_id, confidence, output)
    ↓ (True, reason)
AgentFactory.refresh_agent_thread(agent_id, compressed_state)
    ↓
LLMProviderManager.refresh_thread(thread_id)
    ↓ (kill old instance, create new instance, same thread_id)
Inject compressed_state into new agent context
    ↓
BlackboardManager.log_thread_refresh(thread_id, reason)
```

### State Compression for Refresh
When refreshing, the system:
1. Collects the agent's recent outputs (last 3-5 entries from its group blackboard).
2. Calls a cheap LLM to summarize them into a compact "prior context summary."
3. Injects this summary into the refreshed agent's description field.

This ensures the new thread retains essential knowledge without carrying stale or polluted context.

### Refresh Triggers (from Phase 2)
1. **Confidence degradation**: Agent's output confidence drops below threshold.
2. **Repetition**: Consecutive outputs are too similar (cosine similarity > 0.92).
3. **Round limit**: Too many rounds without refresh.
4. **Cooldown**: Prevents refresh storms (minimum gap between refreshes).

---

## Dependencies
- **Depends on**: Phase 0 (LLMProviderManager), Phase 1 (BlackboardManager, state schema), Phase 2 (RouterDecision, RoleDefinition, ThreadRefreshMonitor)
- **Depended on by**: Phase 5 (pipeline nodes use agents), Phase 6 (graph nodes invoke agents), Phase 7 (orchestrator manages agent lifecycle)

## Interface Contracts

| Output | Type | Consumer |
|--------|------|----------|
| `BaseAgent` | Class | Phase 5 (pipeline nodes call `agent.execute()`) |
| `AgentFactory` | Class | Phase 6 (graph setup), Phase 7 (orchestrator) |
| `AgentOutput` | Model | Phase 5 (converted to blackboard entries) |
| `AgentContext` | Model | Phase 4 (protocol fields injected) |

## Files Created
| File | Purpose |
|------|---------|
| `src/agents/base_agent.py` | BaseAgent, AgentContext, AgentOutput |
| `src/agents/factory.py` | AgentFactory |

---

## Status: COMPLETE
All sub-phases (3.1–3.5) are fully specified and implemented as skeleton code.
