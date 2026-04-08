# Data Flow Diagrams

## 1. End-to-End Data Flow — Mermaid

```mermaid
flowchart LR
    subgraph input [Input]
        UserPrompt["User Prompt\n(string)"]
    end

    subgraph metaRouter [Meta-Router]
        Classify["Classify\nComplexity"]
        GenRoles["Generate\nRoles"]
        PlanPhases["Plan\nPhases"]
    end

    subgraph execution [Phase Execution]
        Research["Research\nPhase"]
        Analysis["Analysis\nPhase"]
        Debate["Debate\nPhase"]
        Synthesis["Synthesis\nPhase"]
        Review["Review\nPhase"]
    end

    subgraph output [Output]
        FinalAnswer["Final\nAnswer"]
    end

    UserPrompt --> Classify
    Classify --> GenRoles
    GenRoles --> PlanPhases
    PlanPhases --> Research

    Research -->|"research_abstraction"| Analysis
    Analysis -->|"analysis_abstraction"| Debate
    Debate -->|"debate_abstraction"| Synthesis
    Synthesis -->|"synthesis_abstraction"| Review
    Review --> FinalAnswer
```

## 2. Blackboard Data Flow Per Phase — Mermaid

```mermaid
flowchart TD
    subgraph singlePhase [Single Phase Execution]
        Init["Phase Init"] -->|"create L1 BB"| PhaseBB["Phase\nBlackboard L1"]

        Init -->|"create L2 BBs"| GroupBB1["Group BB 1\n(L2)"]
        Init -->|"create L2 BBs"| GroupBB2["Group BB 2\n(L2)"]

        AgentA["Agent A"] -->|"write entry"| GroupBB1
        AgentB["Agent B"] -->|"write entry"| GroupBB1
        AgentC["Agent C"] -->|"write entry"| GroupBB2

        GroupBB1 -->|"conclusions"| PhaseBB
        GroupBB2 -->|"conclusions"| PhaseBB

        PhaseBB -->|"aggregate"| PhaseQuality["Phase\nQuality Score"]
        PhaseBB -->|"compress"| AbstractionMem["Abstraction\nMemory (L3)"]

        AbstractionMem -->|"inject into\nnext phase"| NextPhase["Next Phase\nAgents"]
    end
```

## 3. State Mutation Flow — Mermaid

```mermaid
flowchart TD
    NodeExec["Node Execution\n(returns partial dict)"] --> Reducer["LangGraph\nReducer Engine"]

    subgraph reducers [Reducer Types]
        AppendR["append_reducer\n(logs, completed_phases)"]
        MergeR["merge_dict_reducer\n(phase_blackboards, memories)"]
        CounterR["counter_reducer\n(total_tokens_used)"]
        LatestR["latest_reducer\n(current_phase, final_output)"]
    end

    Reducer --> AppendR
    Reducer --> MergeR
    Reducer --> CounterR
    Reducer --> LatestR

    AppendR --> MergedState["Merged\nGlobalBlackboardState"]
    MergeR --> MergedState
    CounterR --> MergedState
    LatestR --> MergedState

    MergedState --> Checkpoint["Checkpoint\n(SQLite/Postgres)"]
    MergedState --> NextNode["Next Node\nExecution"]
```

## 4. Protocol Message Lifecycle — Mermaid

```mermaid
flowchart LR
    AgentLLM["Agent LLM\nResponse"] --> Parse["Parse\nJSON Fields"]
    Parse --> AgentOutput["AgentOutput\n(content + structured_data)"]
    AgentOutput --> Validate["ProtocolRouter\n.validate_output()"]

    Validate -->|Valid| Transform["Transform to\nTyped Message"]
    Validate -->|"Invalid\n(missing fields)"| Retry["Retry Agent\nwith Correction"]

    Transform --> Store["Store in\nPhase Blackboard"]
    Transform --> Format["Format for\nContext Injection"]
    Format --> NextAgent["Next Agent's\nTask Prompt"]
```

## 5. Token Budget Flow

```
┌──────────────────────────────────────────────────────────────────┐
│                        Token Budget Flow                         │
│                                                                  │
│  Meta-Router sets budget based on complexity:                    │
│  ┌──────────┬───────────────────────────┐                       │
│  │ simple   │ 100,000 tokens (20%)      │                       │
│  │ medium   │ 200,000 tokens (40%)      │                       │
│  │ complex  │ 350,000 tokens (70%)      │                       │
│  │ research │ 400,000 tokens (80%)      │                       │
│  │ debate   │ 450,000 tokens (90%)      │                       │
│  └──────────┴───────────────────────────┘                       │
│                                                                  │
│  Each agent execution:                                           │
│    1. Calls LLM → response includes usage_metadata              │
│    2. BlackboardManager.add_tokens_used(count)                   │
│    3. counter_reducer adds to total_tokens_used                  │
│    4. Orchestrator checks: total_tokens_used < budget            │
│                                                                  │
│  If budget exceeded:                                             │
│    → Skip remaining optional phases                              │
│    → Use economy models only                                     │
│    → Force-finish current phase                                  │
└──────────────────────────────────────────────────────────────────┘
```

## 6. Cross-Phase Abstraction Memory Injection

```
Phase:        Research     Analysis     Debate       Synthesis    Review
              ────────     ────────     ──────       ─────────    ──────

Produces:     research_abs analysis_abs debate_abs   synth_abs
                  │             │           │            │
Consumes:         └──────→ ✓   │           │            │
                  └────────────┼──→ ✓      │            │
                               └──→ ✓      │            │
                  └────────────────────→ ✓  │            │
                               └────────→ ✓ │            │
                                    └───→ ✓ │            │
                  └──────────────────────────┼──→ ✓      │
                               └─────────────┼──→ ✓
                                    └────────┼──→ ✓
                                             └──→ ✓

Legend: ✓ = phase receives this abstraction memory in agent context
```
