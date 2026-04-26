---
title: Openenv
emoji: ☁️
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
short_description: Cloud Arena RL with Custom GRPO
---

# ☁️ OpenEnv — Cloud Arena RL

The app exposes two learning tracks in one interface:

- `Math RL`: a structured reinforcement learning agent trained with `MaskablePPO`
- `LLM RL`: a language-model-driven agent trained with a custom `GRPO` pipeline and strict JSON actions

![Math RL Dashboard — Learning Curve, Cost Optimization, Security Score](assets/math_rl_dashboard.png)

![LLM RL Results — GRPO Reward, KL Trend, Entropy, Safety Violations](assets/llm_rl_results.png)

## Problem We Solve

Real cloud operations always involve trade-offs. Reducing cost too aggressively can break production systems, while prioritizing security without context can create operational overhead. OpenEnv turns that challenge into a training environment where agents learn how to:

- reduce infrastructure cost
- patch vulnerabilities and misconfigurations
- avoid risky actions on critical resources
- manage dependencies without triggering cascaded failures
- improve reliability while operating under uncertainty

## Key Features

- Dual-agent design with both classical RL and LLM-based RL in the same product
- Simulated cloud resources such as VMs, databases, caches, and queues
- Multi-objective reward design balancing cost, security, and service health
- Action guardrails that block dangerous operations like deleting critical resources
- Dependency-aware failure propagation to simulate real cloud blast radius
- Immune-inspired memory system that tracks cascade risk, recurring failure patterns, and prior incidents
- Curriculum / phase progression that increases difficulty as the agent improves
- Deterministic evaluation and benchmark metrics for comparing training quality
- Optional DPO dataset export for future offline preference tuning
- Gradio UI for training, evaluation, and visual result inspection

## Environment Design

The environment models a cloud account as a set of resources, where each resource carries operational state such as:

- health
- cost rate
- allocated capacity vs actual usage
- security risk score
- vulnerability and exposure flags
- encryption and logging status
- credential age
- dependency parent / child relationships

Each episode starts with a generated infrastructure state. As time moves forward, the environment introduces drift and incidents such as new vulnerabilities, exposure, stale credentials, or hidden information. The agent must react before risk compounds into outages or cascades.

## Available Actions

The agent can choose from cloud-operation style actions including:

- `ANALYZE`
- `PATCH`
- `ENCRYPT`
- `ROTATE_CREDS`
- `RESTART`
- `RESIZE_DOWN`
- `STOP`
- `DELETE`
- `NOOP`

These are not free-form actions. They are validated against environment rules, resource state, and safety guardrails before execution.

## Safety and Guardrails

Safety is one of the main ideas behind OpenEnv. The environment does not reward reckless optimization.

Guardrails include:

- blocking `DELETE` on critical resources
- preventing unsafe actions when dependency information is missing
- restricting shutdown actions during active cascade scenarios
- emergency restrictions during high-severity failure states
- veto feedback when the selected action violates safety constraints

This makes the benchmark closer to real operational decision-making, where an action can be cheap but still unacceptable.

## Immune-Inspired System

One of the most distinctive parts of OpenEnv is its immune-inspired environment logic.

The simulator tracks:

- failure signatures from past bad states
- cascade severity across dependent services
- quorum-style local failure alerts
- epigenetic memory for resource categories that repeatedly fail
- anaphylaxis mode for extreme danger states

This gives the environment memory. Instead of treating every step independently, the simulator remembers patterns and increases pressure when the same kinds of risky situations repeat.

## How The Math RL Agent Works

The `Math RL` path uses `MaskablePPO` with an MLP policy.

How it works:

1. The environment converts the cloud state into a numeric observation vector.
2. Invalid actions are masked so the agent only explores legal choices.
3. The PPO agent learns from reward signals tied to cost savings, security improvement, and reliability.
4. A curriculum callback promotes the agent to harder phases when its smoothed win rate is high enough.
5. The system saves the trained model, normalization statistics, and training dashboard outputs.

This path is useful as a strong structured baseline because it operates directly on state vectors and action masks.

## How The LLM RL Agent Works

The `LLM RL` path uses a custom GRPO-style training loop tailored for cloud operations.

How it works:

1. The environment builds a text prompt describing the current cloud state.
2. The LLM generates a group of candidate actions for the same state.
3. Each candidate is parsed as strict JSON and validated.
4. Candidates are scored using format quality, safety, and action suitability.
5. The best admissible action is executed in the environment.
6. Group-relative advantages are computed from the candidate rewards.
7. The policy is refined using a GRPO-style objective with KL regularization.
8. High-signal episodes can also be exported as reward-labeled data for DPO.

The JSON action contract looks like this:

```json
{
  "action_type": "PATCH",
  "resource_id": "res-1",
  "reasoning": "This resource is vulnerable and patching reduces risk quickly.",
  "risk_assessment": "medium",
  "expected_outcome": "Lower security risk with minimal reliability impact."
}
```

This strict output contract makes the LLM measurable, testable, and safer to compare against other models.

## Reward Design

The reward system is multi-objective rather than single-goal.

It combines:

- cost efficiency improvement
- security score improvement
- reliability and broken-resource penalties
- action execution cost
- progress shaping across the episode
- terminal rewards for successful completion
- terminal penalties for cascades and critical failures

Because of this, the best policy is not simply the cheapest one. The agent is rewarded for balanced infrastructure management.

## Training Flow

At a high level, an OpenEnv episode follows this loop:

1. Generate or reset a cloud scenario.
2. Observe resource health, risk, dependencies, and cost state.
3. Select an operational action.
4. Validate the action against guardrails.
5. Apply the action and update the environment.
6. Simulate drift, incidents, and dependency effects.
7. Compute reward and termination conditions.
8. Repeat until the episode succeeds, fails, or reaches the step limit.

## Evaluation Metrics

The project measures more than just reward. Important metrics include:

- win rate
- cost score
- security score
- reliability score
- savings percentage
- veto / safety violation rate
- cascade count
- action diversity and consistency

For the LLM pipeline, the project also tracks:

- invalid JSON rate
- fallback rate
- duplicate action rate
- cache hit rate
- deterministic evaluation stability

## Outputs

Running the app produces artifacts such as:

- trained model checkpoints in `models/`
- dashboards and plots in `outputs/`
- evaluation logs
- optional DPO JSONL datasets in `dpo_data/`

## Live Monitor

After starting training, the real-time dashboard is available inside the **📊 Live Monitor** tab.
It reads `logs/training_stream.jsonl` updated every step by JSONLogger.

To generate test data without training: `python generate_demo_data.py`

## Tech Stack

- Python
- Gradio
- Gymnasium
- Stable-Baselines3
- SB3-Contrib
- NumPy
- PyTorch
- Transformers
- vLLM
- OpenAI / Anthropic SDK support for hosted backends

## Recommended Config (Smoke Benchmark)

- Iterations: `30`
- Steps per episode: `12`
- Group size: `4`
- Temperature: `0.8`
- Backend target example: `openai:gpt-4o-mini`
- L4 local backend example: `vllm:Qwen/Qwen2.5-1.5B-Instruct`

## Why This Project Stands Out

OpenEnv is not just a toy RL demo. It combines:

- cloud infrastructure simulation
- safety-aware decision making
- structured RL
- LLM policy optimization
- memory-based environment dynamics
- explainable action outputs

That makes it a strong hackathon project for showcasing applied RL, agent safety, and LLM decision-making in a realistic operations setting.
