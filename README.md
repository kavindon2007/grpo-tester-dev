---
title: Openenv
emoji: ☁️
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
short_description: Cloud Arena RL with Custom GRPO
---

# Cloud Arena RL

This Space contains two independent RL systems:

- Mathematical model RL (`MaskablePPO` + MLP) for structured cloud-ops optimization.
- LLM RL using a **custom GRPO** training loop with LoRA adaptation.

## LLM Algorithm

The LLM pipeline now uses Group Relative Policy Optimization (GRPO):

1. For each state, sample `K` responses.
2. Simulate each sampled action on an environment clone.
3. Compute group-relative normalized advantage.
4. Optimize a clipped policy objective with KL and entropy regularization.

Key implementation file:
- `cloud_arena/llm_training.py`

## Reward Design

The LLM environment reward is decomposed into robust components:

- `cost_delta`: incentivize concrete savings.
- `risk`: reward lower operational risk.
- `reliability`: reward safe, stable outcomes.
- `action_quality`: valid action bonus, tool misuse and veto penalties.
- `anti_loop`: repeated-action and hesitation penalties.
- `terminal`: success bonus and failure penalties.

Safety protections:
- Semantic veto for production-like resources.
- Structural crash penalty on dependency-breaking stop/delete actions.
- Tool reward caps and repeated-action penalties to prevent farming loops.

Key environment file:
- `cloud_arena/llm_environment.py`

## GRPO Runtime Optimizations

- LoRA fine-tuning over causal LMs.
- Gradient accumulation and gradient clipping.
- KL watchdog with adaptive KL coefficient.
- VRAM cleanup between model runs.
- Deterministic seeds for reproducible smoke checks.

## Recommended Config (Smoke Benchmark)

- Iterations: `30`
- Steps per episode: `12`
- Group size: `4`
- Clip epsilon: `0.2`
- KL coefficient: `0.01`
- Entropy coefficient: `0.001`
- Max generation tokens: `80`
- Temperature: `0.7`

## Validation Criteria

- Determinism: repeated runs with fixed seed show similar trends.
- Safety: veto/violation rates stay stable or improve.
- Learning: post-training reward exceeds pre-training baseline for at least one default model.
- Stability: no persistent NaNs, KL blowups, or reward collapse.
