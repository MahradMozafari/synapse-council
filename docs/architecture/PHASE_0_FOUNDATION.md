# Phase 0: Project Foundation and Setup

## Objective
Establish the complete project scaffolding, dependency management, configuration system, and LLM provider abstraction layer that all subsequent phases depend upon.

---

## Sub-phase 0.1: Project Directory Structure and Scaffolding

### Scope
Create the full directory tree following Python best-practices for a LangGraph-based multi-agent system.

### Directory Layout
```
MULTI_AI/
├── .env.example              # API key template
├── requirements.txt          # Pinned dependencies
├── config/
│   └── settings.yaml         # Central YAML configuration
├── docs/
│   ├── architecture/         # Phase documentation (one file per phase)
│   └── diagrams/             # Mermaid and ASCII architecture diagrams
├── src/
│   ├── __init__.py
│   ├── main.py               # CLI entry point
│   ├── meta_router/          # Phase 2: Meta-Router engine
│   │   └── __init__.py
│   ├── agents/               # Phase 3: Agent framework
│   │   └── __init__.py
│   ├── blackboard/           # Phase 1: Blackboard system
│   │   └── __init__.py
│   ├── protocols/            # Phase 4: Communication protocols
│   │   └── __init__.py
│   ├── pipeline/             # Phase 5: Processing pipeline sub-graphs
│   │   └── __init__.py
│   ├── graphs/               # Phase 6: LangGraph composition
│   │   └── __init__.py
│   └── utils/                # Shared utilities
│       ├── __init__.py
│       ├── config.py         # Configuration loader
│       └── llm_provider.py   # LLM abstraction layer
└── tests/
    └── __init__.py
```

### Design Decisions
- **Flat-top, deep-module** structure: each major subsystem gets its own package under `src/`.
- `graphs/` is separated from `pipeline/` because graph composition (Phase 6) is a cross-cutting concern that wires together pipeline sub-graphs.
- `utils/` houses cross-cutting concerns (config, LLM management, logging helpers).

---

## Sub-phase 0.2: Dependency Management

### File: `requirements.txt`

| Category | Key Packages | Purpose |
|----------|-------------|---------|
| Core Orchestration | `langgraph>=0.3.0`, `langchain>=0.3.0` | Graph-based agent orchestration |
| LLM Providers | `langchain-openai`, `langchain-anthropic`, `langchain-google-genai`, `langchain-groq` | Unified access to 5 LLMs |
| Data Validation | `pydantic>=2.9.0`, `pydantic-settings>=2.5.0` | Structured outputs, config validation |
| Configuration | `pyyaml>=6.0.2`, `python-dotenv>=1.0.1` | YAML config + env var management |
| Checkpointing | `langgraph-checkpoint-sqlite`, `langgraph-checkpoint-postgres` | State persistence |
| Monitoring | `langsmith>=0.2.0` | Tracing and observability |
| Similarity | `numpy>=2.1.0`, `scikit-learn>=1.5.0` | Thread refresh repetition detection |
| Logging | `structlog>=24.4.0`, `rich>=13.9.0` | Structured logging + rich console output |

### Version Strategy
All versions use `>=` lower bounds for compatibility. CI should use a lockfile for reproducibility.

---

## Sub-phase 0.3: Configuration Management System

### File: `src/utils/config.py`

### Architecture
```
settings.yaml  +  .env  →  YAML loader  →  env-var interpolation  →  Pydantic validation  →  HICConfig
```

### Key Design Points

1. **Environment variable interpolation**: `${VAR}` syntax in YAML is replaced with `os.environ[VAR]` at load time. This keeps secrets out of YAML.

2. **Pydantic validation**: Every config section maps to a strongly-typed `BaseModel`:
   - `SystemConfig` — system-wide parameters
   - `LLMProviderConfig` — per-provider settings (model, API key, cost, capabilities, tier)
   - `MetaRouterConfig` — complexity thresholds, phase templates
   - `ThreadRefreshConfig` — confidence thresholds, repetition detection
   - `BlackboardConfig` — per-tier capacity and TTL
   - `CheckpointConfig` — backend selection, path, versioning
   - `ProtocolDef` — per-phase communication rules
   - `QualityConfig` — quality gates and consensus thresholds

3. **Singleton access**: `get_config()` loads once and caches globally. Thread-safe for the sync case; async callers should pre-load at startup.

### Configuration Sections in `settings.yaml`

| Section | Purpose | Key Fields |
|---------|---------|------------|
| `system` | Global settings | `name`, `version`, `log_level`, `max_total_tokens` |
| `llm_providers` | Per-model config | `provider`, `model`, `api_key`, `cost_per_1k_*`, `capabilities`, `tier` |
| `meta_router` | Router behavior | `classifier_model`, `max/min_dynamic_roles`, `complexity_thresholds`, `phase_templates` |
| `thread_refresh` | Refresh triggers | `confidence_threshold`, `repetition_similarity_threshold`, `max_rounds_before_force_refresh` |
| `blackboard` | Memory tiers | `global`, `phase_level`, `group_level`, `abstraction` (each with capacity, TTL) |
| `checkpoint` | Persistence | `backend` (sqlite/postgres), `path`, `auto_checkpoint_interval` |
| `protocols` | Per-phase comms | `name`, `required_fields`, `max_message_tokens` |
| `quality` | Quality gates | `min_confidence_threshold`, `consensus_threshold`, `quality_gate_scores` |

---

## Sub-phase 0.4: LLM Provider Abstraction Layer

### File: `src/utils/llm_provider.py`

### Architecture

```
LLMProviderManager
├── spawn_thread(provider, id?) → LLMThread
├── kill_thread(id)
├── refresh_thread(id) → LLMThread  (kill + re-spawn)
├── get_thread(id) → LLMThread
├── list_alive_threads() → [LLMThread]
├── select_provider_by_capability(cap) → [str]
└── select_cheapest_provider(caps?) → str
```

### Supported Providers

| Config Key | Provider Class | Model |
|-----------|---------------|-------|
| `grok4` | `ChatOpenAI` (compatible) | `grok-4` |
| `claude_sonnet` | `ChatAnthropic` | `claude-3.5-sonnet-20241022` |
| `gpt4o` | `ChatOpenAI` | `gpt-4o` |
| `gemini_flash` | `ChatGoogleGenerativeAI` | `gemini-2.0-flash` |
| `llama_405b` | `ChatGroq` | `llama-3.1-405b-reasoning` |

### LLMThread Model
Each "thread" is a tracked instance of an LLM:
```python
class LLMThread(BaseModel):
    thread_id: str          # UUID
    provider_name: str      # Config key (e.g. "gpt4o")
    model_name: str         # Actual model name
    instance: Any           # LangChain BaseChatModel
    round_count: int = 0    # Rounds since last spawn
    is_alive: bool = True   # False after kill
```

### Thread Lifecycle
1. **Spawn**: `spawn_thread("gpt4o")` creates a fresh `ChatOpenAI` instance + `LLMThread` wrapper.
2. **Use**: The orchestrator calls `thread.instance.ainvoke(messages)` during pipeline execution.
3. **Kill**: `kill_thread(id)` marks it dead. GC reclaims the instance.
4. **Refresh**: `refresh_thread(id)` kills the old thread and spawns a new one with the same `thread_id`, resetting `round_count` to 0.

### Cost-Aware Selection
`select_cheapest_provider(capabilities=["reasoning"])` returns the provider with the lowest `cost_per_1k_output` that has all requested capabilities. Used by Meta-Router for budget optimization.

---

## Dependencies on Other Phases
- **None** — Phase 0 is the foundation. All other phases depend on it.

## Interface Contracts (Outputs)
| Output | Consumer |
|--------|----------|
| `HICConfig` object | All phases |
| `LLMProviderManager` | Phase 2 (Meta-Router), Phase 3 (Agent Framework) |
| Directory structure | All phases (file locations) |
| `settings.yaml` schema | Phase 7 (Orchestration), Phase 8 (Testing) |

---

## Status: COMPLETE
All sub-phases (0.1–0.4) are fully specified and implemented as skeleton code.
