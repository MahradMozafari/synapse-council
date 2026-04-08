# Phase 9: Documentation and Deployment

## Objective
Provide comprehensive documentation, deployment configuration, and scaling strategies for production use.

---

## Sub-phase 9.1: Architecture Documentation and Diagrams

### Documentation Structure
All architecture docs live in `docs/architecture/`:

| File | Phase | Content |
|------|-------|---------|
| `PHASE_0_FOUNDATION.md` | 0 | Project setup, config, LLM abstraction |
| `PHASE_1_STATE_AND_BLACKBOARD.md` | 1 | 4-tier Blackboard system |
| `PHASE_2_META_ROUTER.md` | 2 | Meta-Router engine |
| `PHASE_3_AGENT_FRAMEWORK.md` | 3 | Agent abstraction and factory |
| `PHASE_4_COMMUNICATION_PROTOCOLS.md` | 4 | Dynamic protocols |
| `PHASE_5_PROCESSING_PIPELINE.md` | 5 | Phase sub-graphs |
| `PHASE_6_LANGGRAPH_INTEGRATION.md` | 6 | Graph composition |
| `PHASE_7_ORCHESTRATION.md` | 7 | Orchestration and quality |
| `PHASE_8_TESTING.md` | 8 | Testing and optimization |
| `PHASE_9_DEPLOYMENT.md` | 9 | This document |

Diagrams in `docs/diagrams/`:

| File | Content |
|------|---------|
| `SYSTEM_OVERVIEW.md` | Full system Mermaid + ASCII diagrams |
| `DATA_FLOW.md` | Data flow through blackboard tiers |

---

## Sub-phase 9.2: API Documentation and Usage Guide

### Quick Start
```bash
# 1. Clone and setup
cd MULTI_AI
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys

# 2. Run a prompt
python -m src.main "What are the ethical implications of artificial general intelligence?"
```

### Programmatic API
```python
import asyncio
from src.utils.orchestrator import CouncilOrchestrator

async def main():
    orchestrator = CouncilOrchestrator()
    result = await orchestrator.run(
        prompt="Compare quantum computing approaches",
        session_id="my-session-001",
        timeout=120,
    )
    print(result.final_output)
    print(f"Tokens used: {result.total_tokens}")
    print(f"Phases: {result.phases_completed}")
    print(f"Quality: {result.quality_scores}")

asyncio.run(main())
```

### Configuration Override
```python
from src.utils.config import load_config

config = load_config("config/custom_settings.yaml")
orchestrator = CouncilOrchestrator(config=config)
```

### Key Configuration Knobs

| Setting | Path in YAML | Default | Effect |
|---------|-------------|---------|--------|
| Max roles | `meta_router.max_dynamic_roles` | 5 | Cap on generated agents |
| Complexity thresholds | `meta_router.complexity_thresholds` | varies | Sensitivity of classification |
| Thread refresh | `thread_refresh.enabled` | true | Enable/disable refresh |
| Refresh trigger | `thread_refresh.confidence_threshold` | 0.4 | When to refresh |
| Quality gates | `quality.quality_gate_scores` | varies | Per-phase pass thresholds |
| Token budget | `system.max_total_tokens` | 500,000 | Max tokens per session |
| Timeout | `system.default_timeout_seconds` | 300 | Session timeout |

---

## Sub-phase 9.3: Deployment Configuration

### Docker Deployment
```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app
CMD ["python", "-m", "src.main"]
```

### Docker Compose (with PostgreSQL for checkpointing)
```yaml
version: "3.9"
services:
  council:
    build: .
    env_file: .env
    environment:
      - CHECKPOINT_BACKEND=postgres
      - CHECKPOINT_URL=postgresql://user:pass@db:5432/council
    depends_on:
      - db

  db:
    image: postgres:16
    environment:
      POSTGRES_USER: user
      POSTGRES_PASSWORD: pass
      POSTGRES_DB: council
    volumes:
      - pgdata:/var/lib/postgresql/data

volumes:
  pgdata:
```

### Scaling Strategies

#### Horizontal Scaling
- Each session is independent (stateless between sessions).
- Run multiple council instances behind a load balancer.
- PostgreSQL checkpoint backend supports concurrent access.

#### Vertical Scaling
- Increase token budget for deeper analysis.
- Increase max_dynamic_roles for more agent diversity.
- Use premium-tier models for all roles.

#### Cost-Performance Tradeoffs
| Strategy | Cost Impact | Quality Impact |
|----------|-----------|---------------|
| Use only economy models | -80% cost | -30% quality |
| Reduce to 2 phases (research + synthesis) | -60% cost | -20% quality |
| Increase debate rounds to 10 | +200% cost | +15% quality |
| Use all premium models | +300% cost | +10% quality |

### Production Checklist
- [ ] All API keys configured in `.env`
- [ ] PostgreSQL checkpoint backend for durability
- [ ] LangSmith tracing enabled for monitoring
- [ ] Token budget limits set appropriately
- [ ] Timeout configured for expected workloads
- [ ] Log aggregation configured (structlog → JSON → ELK/Datadog)
- [ ] Health check endpoint added (for orchestrator)
- [ ] Rate limiting on LLM API calls

---

## Dependencies
- **Depends on**: All previous phases

## Status: COMPLETE
All sub-phases (9.1–9.3) are fully specified.
