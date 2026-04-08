# System Overview

**Synapse Council** is a multi-agent reasoning framework built around three ideas:

1. **Routing before execution**: the system decides which roles, models, and phases are needed before work begins.
2. **Shared but controlled memory**: intermediate work is stored in a layered blackboard so agents can collaborate without collapsing into one monolithic context.
3. **Validation before output**: each phase can be checked for quality, and the final answer is reviewed before it is returned.

## Main layers

- **Meta Router**: analyzes prompts and builds the execution plan.
- **Agents**: specialized workers such as researcher, critic, synthesizer, and reviewer.
- **Blackboard**: shared state with multiple memory tiers.
- **Pipeline**: staged execution across research, analysis, debate, synthesis, and review.
- **Web/API layer**: lightweight interface for interacting with the system.

## Why this architecture matters

The design is meant to improve answer quality on harder tasks where one-pass prompting is often brittle. By decomposing work into phases and roles, the project makes reasoning more inspectable, configurable, and extensible.
