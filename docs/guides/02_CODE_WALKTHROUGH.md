# Code Walkthrough

## Entry points

- `src/main.py` starts the CLI workflow.
- `src/web/api.py` exposes the FastAPI backend.
- `app_web.py` and `app_desktop.py` provide alternate launch paths.

## Execution flow

1. The prompt enters through the CLI or web API.
2. The meta-router analyzes complexity and selects roles.
3. The orchestrator initializes the blackboard and phase plan.
4. Phase modules execute sequentially and update shared state.
5. The final answer is returned together with metadata.

## Important modules

- `src/meta_router/router.py`
- `src/blackboard/state_schema.py`
- `src/pipeline/base_phase.py`
- `src/graphs/root_graph.py`
- `src/utils/orchestrator.py`
