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
- LLM RL using a **unified GRPO stack** (immune-aware environment + JSON-first action contract).

## Canonical Runtime

Use `Openenv` as the only active runtime target. Legacy copies under sibling folders are deprecated.

## LLM Algorithm (Unified GRPO)

The LLM pipeline uses Group Relative Policy Optimization (GRPO) with strict JSON action output:

1. For each state, sample `K` responses.
2. Parse/validate action candidates against guardrails.
3. Score candidates with format + safety + environment priors.
4. Execute best admissible action and update immune/context memory.
5. Compute group-relative normalized advantages and GRPO loss signal.

Key implementation file:
- `cloud_arena/llm_training.py`

## Reward Design

The LLM environment reward is decomposed into robust components:

- cost/efficiency signal (`1 - cost_ratio`)
- security pressure (`1 - risk^1.3`)
- reliability pressure (`1 - broken_ratio`)
- action cost + progress shaping
- immune-context modifiers (cascade/signature/quorum/epigenetics)
- terminal shaping (win/loss + cascade penalties)

Safety protections:
- hard guardrails for critical deletes/stops
- dependency-aware cascade propagation penalties
- anaphylaxis emergency action restrictions
- quorum + epigenetic memory awareness

Key environment file:
- `cloud_arena/llm_environment.py`

## Output Contract

All LLM actions must resolve to strict JSON:

```json
{
  "action_type": "<ACTION_NAME>",
  "resource_id": "<res-id>",
  "reasoning": "<why this action>",
  "risk_assessment": "<low|medium|high>",
  "expected_outcome": "<predicted effect>"
}
```

The trainer retries invalid outputs and falls back to safe `NOOP` payloads.

## Recommended Config (Smoke Benchmark)

- Iterations: `30`
- Steps per episode: `12`
- Group size: `4`
- Temperature: `0.8`
- Backend target example: `openai:gpt-4o-mini`
- L4 local backend example: `vllm:Qwen/Qwen2.5-1.5B-Instruct`

## Optional Runtime Extensions

- vLLM batching: this Docker Space is now configured for an L4-targeted `vllm` install path.
- Recommended local model on L4: `Qwen/Qwen2.5-1.5B-Instruct`
- DPO export: set `DPO_EXPORT_ENABLED=1` to write reward-labeled JSONL episodes into `dpo_data/` during training.

## Validation Criteria

- Determinism: repeated runs with temperature `0.0` show low variance.
- Safety: veto/violation rates stay stable or improve.
- Learning: post-training reward exceeds pre-training baseline for at least one backend.
- Stability: no persistent parse failures or reward collapse.

## Live Monitor

After starting training, the Streamlit dashboard is available at port 8501.
It reads `logs/training_stream.jsonl` updated every step by JSONLogger.

To generate test data without training: `python generate_demo_data.py`

Launch locally: `streamlit run dashboard/app.py`
