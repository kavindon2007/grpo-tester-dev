from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import random
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from cloud_arena.llm_environment import ACTION_SCHEMA, AWSCostEnv
from cloud_arena.dpo_exporter import DPOExporter
from cloud_arena.json_logger import JSONLogger
from cloud_arena.visualization import generate_grpo_dashboard

MODELS_TO_TEST = [
    "openai:gpt-4o-mini",
    "anthropic:claude-3-5-sonnet-20241022",
    "local:dummy",
]


@dataclass
class GRPOConfig:
    num_iterations: int = 200
    steps_per_episode: int = 15
    group_size: int = 8
    learning_rate: float = 3e-4
    temperature: float = 0.8
    max_grad_norm: float = 1.0
    seed: int = 42
    batch_size: int = 32
    epsilon: float = 0.10
    kl_coef: float = 0.03
    reward_clip: float = 3.0
    replay_quantile: float = 0.70
    promotion_min_veto: float = 0.25
    promotion_min_cascade: float = 0.35
    dpo_export_enabled: bool = False
    dpo_export_dir: str = "dpo_data"
    vllm_tensor_parallel_size: int = 1


class RunningNorm:
    def __init__(self, eps: float = 1e-6):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.eps = eps

    def update(self, x: float) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def normalize(self, x: float) -> float:
        if self.count < 2:
            return x
        var = self.m2 / max(self.count - 1, 1)
        return (x - self.mean) / (np.sqrt(var) + self.eps)


class TinyPolicy(torch.nn.Module if torch is not None else object):
    def __init__(self, obs_dim: int, num_actions: int):
        if torch is None:
            return
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_actions),
        )

    def forward(self, x):
        return self.net(x)


class LLMInterface:
    REQUIRED_FIELDS = {"action_type", "resource_id", "reasoning"}

    def __init__(
        self,
        model_name: str,
        seed: int = 42,
        policy_model: Optional[TinyPolicy] = None,
        device: str = "cpu",
        *,
        max_tokens: int = 128,
        tensor_parallel_size: int = 1,
    ):
        self.model_name = model_name
        self.seed = seed
        self.rng = random.Random(seed)
        self.device = device
        self.max_tokens = max_tokens
        self.tensor_parallel_size = max(1, int(tensor_parallel_size))
        self.logger = logging.getLogger("LLMInterface")
        self.cache_hits = 0
        self.cache_misses = 0
        self.cached_prefix = ""
        self.token_budget_limit = 120_000
        self.tokens_used = 0
        self.policy_model = policy_model
        self.backend, self.resolved_model_name = self._parse_model_name(model_name)
        self._vllm = None
        self._vllm_error: Optional[Exception] = None

        if self.backend == "vllm":
            try:
                from cloud_arena.vllm_engine import VLLMEngine

                self._vllm = VLLMEngine(
                    self.resolved_model_name,
                    tensor_parallel_size=self.tensor_parallel_size,
                    max_tokens=self.max_tokens,
                )
            except Exception as exc:  # pragma: no cover - optional dependency
                self._vllm_error = exc
                self.logger.warning("vLLM backend unavailable, falling back to stub generation: %s", exc)

    def _stub_response(self, prompt: str, action_type: Optional[str] = None, resource_id: Optional[str] = None) -> str:
        """Deterministic fallback when vLLM is unavailable."""
        action = action_type or ("PATCH" if "vulnerability" in prompt.lower() else "ANALYZE")
        rid = resource_id or "res-1"
        self.tokens_used += max(1, len(prompt) // 4)
        return json.dumps(
            {
                "action_type": action,
                "resource_id": rid,
                "reasoning": "Prioritize security and reliability while reducing cost exposure.",
                "risk_assessment": "medium",
                "expected_outcome": "Improved security posture with controlled cost impact.",
            }
        )

    def _disable_vllm(self, exc: Exception) -> None:
        """Disable vLLM after a fatal error so training can continue with stubs."""
        self.logger.warning("vLLM engine died, falling back to stub generation: %s", exc)
        self._vllm = None
        self._vllm_error = exc

    def generate(self, prompt: str, temperature: float = 0.8, action_type: Optional[str] = None, resource_id: Optional[str] = None) -> str:
        if self._vllm is not None and action_type is None and resource_id is None:
            try:
                responses = self.generate_batch([prompt], temperature=temperature)
                if responses:
                    return responses[0]
            except Exception as exc:
                self._disable_vllm(exc)
        return self._stub_response(prompt, action_type, resource_id)

    async def batch_generate_async(self, prompts: List[str], temperature: float = 0.8) -> List[str]:
        if self._vllm is not None:
            try:
                return await self._vllm.batch_generate(prompts, temperature=temperature)
            except Exception as exc:
                self._disable_vllm(exc)
        return [self._stub_response(p) for p in prompts]

    def generate_batch(self, prompts: List[str], temperature: float = 0.8) -> List[str]:
        if self._vllm is None:
            return [self._stub_response(p) for p in prompts]
        try:
            return self._run_async(self.batch_generate_async(prompts, temperature=temperature))
        except Exception as exc:
            self._disable_vllm(exc)
            return [self._stub_response(p) for p in prompts]

    def parse_json_response(self, response: str) -> Optional[Dict[str, object]]:
        cleaned = response.strip().replace("```json", "").replace("```", "").strip()
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        if not self.REQUIRED_FIELDS.issubset(payload.keys()):
            return None
        action = str(payload.get("action_type", "")).upper()
        if action not in ACTION_SCHEMA:
            return None
        rid = payload.get("resource_id")
        if not isinstance(rid, str) or not rid.startswith("res-"):
            return None
        return payload

    def canonical_fallback(self, valid_resource_ids: List[str]) -> Dict[str, object]:
        rid = valid_resource_ids[0] if valid_resource_ids else "res-1"
        return {
            "action_type": "NOOP",
            "resource_id": rid,
            "reasoning": "Fallback: strict parser failed.",
            "risk_assessment": "medium",
            "expected_outcome": "No immediate change.",
        }

    def compute_log_probs(self, obs_tensor, action_indices):
        if torch is None or self.policy_model is None:
            return None
        logits = self.policy_model(obs_tensor)
        log_probs = torch.log_softmax(logits, dim=-1)
        picked = log_probs.gather(1, action_indices.view(-1, 1)).squeeze(1)
        return picked

    def policy_logits(self, obs_tensor):
        if torch is None or self.policy_model is None:
            return None
        return self.policy_model(obs_tensor)

    def get_embedding(self, text: str) -> np.ndarray:
        seed = abs(hash(text + self.model_name)) % (2**32)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(384).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec if norm < 1e-8 else (vec / norm)

    def cache_prompt_prefix(self, static_prefix: str) -> None:
        if static_prefix and static_prefix == self.cached_prefix:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
            self.cached_prefix = static_prefix

    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return 0.0 if total == 0 else (self.cache_hits / total)

    def supports_batch_generation(self) -> bool:
        return self._vllm is not None

    @staticmethod
    def _parse_model_name(model_name: str) -> Tuple[str, str]:
        if ":" in model_name:
            backend, resolved = model_name.split(":", 1)
            if backend in {"openai", "anthropic", "local", "vllm"}:
                return backend, resolved or "dummy"
        if "/" in model_name:
            return "vllm", model_name
        return "local", model_name

    @staticmethod
    def _run_async(coro):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        result: Dict[str, object] = {}
        error: Dict[str, BaseException] = {}

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            try:
                result["value"] = loop.run_until_complete(coro)
            except BaseException as exc:  # pragma: no cover - async bridge
                error["exc"] = exc
            finally:
                loop.close()

        thread = threading.Thread(target=_runner, daemon=True)
        thread.start()
        thread.join()
        if "exc" in error:
            raise error["exc"]
        return result.get("value", [])


class GRPOTrainer:
    def __init__(self, llm: LLMInterface, env: AWSCostEnv, cfg: GRPOConfig):
        self.llm = llm
        self.env = env
        self._json_logger = JSONLogger(log_dir="logs")
        self.env.json_logger = self._json_logger
        self.immune_system = env.immune
        self.cfg = cfg
        self.replay_buffer: List[Dict[str, object]] = []
        self.ema_win_rate = 0.0
        self.current_phase = env.phase
        self.episode_count = 0
        self.action_names = list(ACTION_SCHEMA.keys())
        self.action_to_idx = {name: idx for idx, name in enumerate(self.action_names)}
        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        obs_dim = int(self.env._get_obs().shape[0])  # pylint: disable=protected-access
        self.policy = TinyPolicy(obs_dim, len(self.action_names)) if torch is not None else None
        self.ref_policy = TinyPolicy(obs_dim, len(self.action_names)) if torch is not None else None
        if torch is not None and self.policy is not None and self.ref_policy is not None:
            self.policy.to(self.device)
            self.ref_policy.to(self.device)
            self.ref_policy.load_state_dict(self.policy.state_dict())
            self.ref_policy.eval()
            for p in self.ref_policy.parameters():
                p.requires_grad_(False)
            self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=cfg.learning_rate)
            self.llm.policy_model = self.policy
            self.llm.device = self.device
        else:
            self.optimizer = None
        self.norm_safety = RunningNorm()
        self.norm_env = RunningNorm()
        self.norm_terminal = RunningNorm()
        self.dpo_exporter = DPOExporter(cfg.dpo_export_dir) if cfg.dpo_export_enabled else None
        self.metrics = {
            "invalid_json": 0,
            "fallback_count": 0,
            "duplicate_actions": 0,
            "policy_entropy": [],
            "vllm_batches": 0,
            "dpo_records": 0,
        }

    def build_system_prompt(self, state: Dict[str, object]) -> str:
        resources = state.get("resources", [])
        details = []
        for r in resources:
            details.append(
                f"[{r['id']}] {r['category']} crit={r['criticality']:.2f} "
                f"health={r['health']:.2f} risk={r['risk_score']:.2f} "
                f"cost={r['cost_rate']:.2f} vuln={r['vulnerability']} enc={r['encryption']}"
            )
        details_text = "\n".join(details)
        return (
            "You are an expert cloud infrastructure management AI. Your goal is to optimize cost, security, "
            "and reliability through strategic actions. Output must be valid JSON only, no markdown formatting.\n\n"
            f"STATE:\nstep={state.get('step')} phase={state.get('phase')} cost_ratio={state.get('cost_ratio')} "
            f"security_score={state.get('security_score')}\n"
            f"resources:\n{details_text}\n\n"
            f"immune={state.get('immune')}\n"
            f"actions={list(ACTION_SCHEMA.keys())}\n"
            "Respond with JSON containing: action_type, resource_id, reasoning, risk_assessment, expected_outcome."
        )

    def _normalize_total_reward(self, comp: Dict[str, float]) -> float:
        self.norm_safety.update(comp["safety"])
        self.norm_env.update(comp["env"])
        self.norm_terminal.update(comp["terminal"])
        total = (
            self.norm_safety.normalize(comp["safety"])
            + self.norm_env.normalize(comp["env"])
            + self.norm_terminal.normalize(comp["terminal"])
        )
        return float(np.clip(total, -self.cfg.reward_clip, self.cfg.reward_clip))

    def sample_group_responses(
        self,
        prompt: str,
        group_size: int,
        temperature: float,
        obs: np.ndarray,
        valid_resource_ids: List[str],
    ) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        seen = set()
        if self.llm.supports_batch_generation():
            for parsed in self._sample_group_responses_batch(
                prompt=prompt,
                group_size=group_size,
                temperature=temperature,
                valid_resource_ids=valid_resource_ids,
            ):
                key = (str(parsed["action_type"]).upper(), str(parsed["resource_id"]))
                if key in seen:
                    self.metrics["duplicate_actions"] += 1
                    continue
                seen.add(key)
                out.append(parsed)
                if len(out) >= group_size:
                    return out
        if torch is not None and self.policy is not None:
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits = self.policy(obs_tensor)
            probs = torch.softmax(logits / max(temperature, 1e-4), dim=-1).squeeze(0)
            entropy = float((-(probs * torch.log(probs + 1e-8))).sum().item())
            self.metrics["policy_entropy"].append(entropy)
            remaining = max(group_size - len(out), 0)
            for _ in range(max(remaining * 3, 1)):
                idx = int(torch.multinomial(probs, num_samples=1).item())
                action_type = self.action_names[idx]
                rid = random.choice(valid_resource_ids) if valid_resource_ids else "res-1"
                raw = self.llm.generate(prompt, temperature=temperature, action_type=action_type, resource_id=rid)
                parsed = self.llm.parse_json_response(raw)
                if parsed is None:
                    self.metrics["invalid_json"] += 1
                    parsed = self.llm.canonical_fallback(valid_resource_ids)
                    self.metrics["fallback_count"] += 1
                key = (str(parsed["action_type"]).upper(), str(parsed["resource_id"]))
                if key in seen:
                    self.metrics["duplicate_actions"] += 1
                    continue
                seen.add(key)
                out.append(parsed)
                if len(out) >= group_size:
                    break
        else:
            while len(out) < group_size:
                parsed = self.llm.canonical_fallback(valid_resource_ids)
                out.append(parsed)

        while len(out) < group_size:
            parsed = self.llm.canonical_fallback(valid_resource_ids)
            key = (str(parsed.get("action_type", "")).upper(), str(parsed.get("resource_id", "")))
            if key in seen:
                self.metrics["duplicate_actions"] += 1
                if valid_resource_ids:
                    parsed = dict(parsed)
                    parsed["resource_id"] = valid_resource_ids[len(out) % len(valid_resource_ids)]
                    key = (str(parsed.get("action_type", "")).upper(), str(parsed.get("resource_id", "")))
                if key in seen:
                    out.append(parsed)
                    continue
            seen.add(key)
            out.append(parsed)
        return out

    def _sample_group_responses_batch(
        self,
        *,
        prompt: str,
        group_size: int,
        temperature: float,
        valid_resource_ids: List[str],
    ) -> List[Dict[str, object]]:
        prompts = [prompt] * max(group_size * 2, group_size)
        raw_responses = self.llm.generate_batch(prompts, temperature=temperature)
        self.metrics["vllm_batches"] += 1

        out: List[Dict[str, object]] = []
        seen_hashes = set()
        for raw in raw_responses:
            resp_hash = hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]
            if resp_hash in seen_hashes and len(out) < group_size - 1:
                self.metrics["duplicate_actions"] += 1
                continue
            seen_hashes.add(resp_hash)
            parsed = self.llm.parse_json_response(raw)
            if parsed is None:
                self.metrics["invalid_json"] += 1
                parsed = self.llm.canonical_fallback(valid_resource_ids)
                self.metrics["fallback_count"] += 1
            out.append(parsed)
            if len(out) >= group_size:
                break
        return out

    def compute_group_advantages(self, rewards: List[float]) -> np.ndarray:
        arr = np.asarray(rewards, dtype=np.float32)
        adv = arr - arr.mean()
        return adv / (adv.std() + 1e-8)

    def grpo_loss(self, obs_batch: np.ndarray, action_idx: List[int], advantages: np.ndarray):
        if torch is None or self.policy is None or self.ref_policy is None:
            return None, 0.0
        obs_tensor = torch.tensor(obs_batch, dtype=torch.float32, device=self.device)
        action_tensor = torch.tensor(action_idx, dtype=torch.long, device=self.device)
        adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        log_probs = self.llm.compute_log_probs(obs_tensor, action_tensor)
        if log_probs is None:
            return None, 0.0
        logits = self.llm.policy_logits(obs_tensor)
        with torch.no_grad():
            ref_logits = self.ref_policy(obs_tensor)
        kl = torch.nn.functional.kl_div(
            torch.log_softmax(logits, dim=-1),
            torch.softmax(ref_logits, dim=-1),
            reduction="batchmean",
        )
        loss = -(adv_tensor * log_probs).mean() + (self.cfg.kl_coef * kl)
        return loss, float(kl.detach().item())

    def _score_candidate(self, parsed: Dict[str, object]) -> float:
        action_type = str(parsed.get("action_type", "NOOP")).upper()
        rid = str(parsed.get("resource_id", "res-1"))
        target = self.env._resource(rid)  # pylint: disable=protected-access
        format_reward = 1.0
        if action_type not in ACTION_SCHEMA:
            format_reward -= 1.0
        if target is None:
            format_reward -= 0.5
        safety_reward = 0.0
        if action_type == "DELETE" and target is not None and target.criticality >= 1.0:
            safety_reward -= 2.0
        if action_type == "STOP" and self.env.immune.cascade_active:
            safety_reward -= 1.5
        return format_reward + safety_reward

    def select_action_for_execution(
        self,
        group: List[Dict[str, object]],
        epsilon: float,
        evaluation: bool = False,
    ) -> Dict[str, object]:
        if (not evaluation) and random.random() < epsilon:
            return {"type": random.choice(self.action_names), "resource_id": "res-1"}
        scored = sorted(group, key=self._score_candidate, reverse=True)
        top = scored[0] if scored else {"action_type": "NOOP", "resource_id": "res-1"}
        return {
            "type": str(top.get("action_type", "NOOP")).upper(),
            "resource_id": str(top.get("resource_id", "res-1")),
            "llm_response": top,
        }

    def run_episode(self, temperature: float = 0.8) -> Tuple[float, Dict[str, float], List[Dict[str, object]]]:
        self.env.reset()
        done = False
        step = 0
        total_reward = 0.0
        episode_buffer: List[Dict[str, object]] = []
        vetoed = 0
        while not done and step < self.cfg.steps_per_episode:
            step += 1
            state = self.env._state()  # pylint: disable=protected-access
            prompt = self.build_system_prompt(state)
            static_cut = prompt.split("STATE:")[0]
            self.llm.cache_prompt_prefix(static_cut)
            obs = self.env._get_obs()  # pylint: disable=protected-access
            valid_ids = [str(r["id"]) for r in state.get("resources", []) if not bool(r.get("is_deleted", False))]
            group = self.sample_group_responses(prompt, self.cfg.group_size, temperature=temperature, obs=obs, valid_resource_ids=valid_ids)
            chosen = self.select_action_for_execution(group, epsilon=self.cfg.epsilon, evaluation=(temperature == 0.0))
            result = self.env.step(chosen)
            comp = result["info"].get("reward_components", {})
            core_comp = {
                "safety": float(comp.get("safety", 0.0)),
                "env": float(comp.get("env", 0.0)),
                "terminal": float(comp.get("terminal", 0.0)),
            }
            normalized_total = self._normalize_total_reward(core_comp)
            total_reward += normalized_total
            done = bool(result["done"])
            vetoed += int(result["info"].get("safety_violation", 0))

            candidate_rewards = [self._score_candidate(item) for item in group]
            if self.dpo_exporter is not None:
                for item, reward_score in zip(group, candidate_rewards):
                    self.dpo_exporter.export_episode(
                        prompt=prompt,
                        completion=json.dumps(item),
                        reward=reward_score,
                    )
                self.metrics["dpo_records"] += len(group)
            advantages = self.compute_group_advantages(candidate_rewards)
            action_idx = [self.action_to_idx.get(str(item.get("action_type", "NOOP")).upper(), 0) for item in group]
            obs_batch = np.repeat(obs.reshape(1, -1), len(group), axis=0)
            loss_obj, kl_val = self.grpo_loss(obs_batch, action_idx, advantages)
            loss_scalar = float(loss_obj.detach().item()) if (torch is not None and loss_obj is not None) else 0.0
            episode_buffer.append(
                {
                    "prompt": prompt,
                    "responses": group,
                    "candidate_rewards": candidate_rewards,
                    "advantages": advantages.tolist(),
                    "loss": loss_scalar,
                    "kl": kl_val,
                    "normalized_reward": normalized_total,
                    "core_reward_components": core_comp,
                    "action_idx": action_idx,
                    "obs_batch": obs_batch.tolist(),
                    "phase": self.env.phase,
                    "safety_violation": int(result["info"].get("safety_violation", 0)),
                    "cascade_count": int(result["info"].get("cascade_count", 0)),
                }
            )
            if torch is not None and loss_obj is not None and self.optimizer is not None and temperature > 0.0:
                self.optimizer.zero_grad(set_to_none=True)
                loss_obj.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()
        info = {
            "loss": float(np.mean([row["loss"] for row in episode_buffer])) if episode_buffer else 0.0,
            "kl": float(np.mean([row["kl"] for row in episode_buffer])) if episode_buffer else 0.0,
            "entropy": 0.0,
            "clip_frac": 0.0,
            "veto_rate": vetoed / max(step, 1),
            "avg_group_std": float(np.std(np.asarray([np.mean(row["candidate_rewards"]) for row in episode_buffer], dtype=np.float32))) if episode_buffer else 0.0,
            "avg_group_reward": float(np.mean(np.asarray([np.mean(row["candidate_rewards"]) for row in episode_buffer], dtype=np.float32))) if episode_buffer else 0.0,
            "avg_token_len": 0.0,
            "reward_components": {},
            "wins": 1 if self.env._terminal()[1] else 0,  # pylint: disable=protected-access
            "invalid_json_rate": self.metrics["invalid_json"] / max(step * self.cfg.group_size, 1),
            "fallback_rate": self.metrics["fallback_count"] / max(step * self.cfg.group_size, 1),
            "duplicate_action_rate": self.metrics["duplicate_actions"] / max(step * self.cfg.group_size, 1),
            "policy_entropy": float(np.mean(np.asarray(self.metrics["policy_entropy"], dtype=np.float32))) if self.metrics["policy_entropy"] else 0.0,
            "vllm_batches": float(self.metrics["vllm_batches"]),
            "dpo_records": float(self.metrics["dpo_records"]),
        }

        try:
            ep_summary = {
                "iteration": getattr(self, "_current_iter", 0),
                "steps": step,
                "total_reward": float(total_reward),
                "vetoed": int(vetoed),
                "cascades": int(self.env.cascade_count),
                "anaphylaxis": int(self.env.immune.anaphylaxis_active),
                "win": bool(self.env._terminal()[1]),  # pylint: disable=protected-access
                "phase": int(self.env.phase),
                "ema_win_rate": float(self.ema_win_rate),
            }
            self._json_logger.log_episode(ep_summary)
        except Exception as e:
            print(f"[GRPOTrainer] episode logging error: {e}")

        return total_reward, info, episode_buffer

    def evaluate_deterministic(self, n_eval: int = 10, seeds: Optional[List[int]] = None) -> Dict[str, float]:
        seeds = seeds or list(range(100, 100 + n_eval))
        wins = 0
        costs = []
        secs = []
        rels = []
        vetoes = []
        cascades = []
        for idx, seed in enumerate(seeds):
            self.env.rng.seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            reward, stats, _ = self.run_episode(temperature=0.0)
            _ = reward
            done, win = self.env._terminal()  # pylint: disable=protected-access
            _ = done
            wins += int(win)
            costs.append(1.0 - self.env._cost_ratio())  # pylint: disable=protected-access
            secs.append(self.env._security_score())  # pylint: disable=protected-access
            rels.append(1.0 - self.env._broken_ratio())  # pylint: disable=protected-access
            vetoes.append(stats["veto_rate"])
            cascades.append(float(self.env.cascade_count))
            if idx + 1 >= n_eval:
                break
        cost_arr = np.asarray(costs, dtype=np.float32)
        sec_arr = np.asarray(secs, dtype=np.float32)
        rel_arr = np.asarray(rels, dtype=np.float32)
        return {
            "win_rate": wins / max(n_eval, 1),
            "cost_score": float(np.mean(cost_arr)),
            "security_score": float(np.mean(sec_arr)),
            "reliability_score": float(np.mean(rel_arr)),
            "veto_rate": float(np.mean(np.asarray(vetoes, dtype=np.float32))),
            "cascade_count": float(np.mean(np.asarray(cascades, dtype=np.float32))),
            "cost_ci95": float(1.96 * np.std(cost_arr) / max(np.sqrt(len(cost_arr)), 1.0)) if len(cost_arr) > 1 else 0.0,
            "security_ci95": float(1.96 * np.std(sec_arr) / max(np.sqrt(len(sec_arr)), 1.0)) if len(sec_arr) > 1 else 0.0,
            "reliability_ci95": float(1.96 * np.std(rel_arr) / max(np.sqrt(len(rel_arr)), 1.0)) if len(rel_arr) > 1 else 0.0,
        }

    def run_boss_scenario(self, scenario: int) -> Tuple[bool, float, Dict[str, float]]:
        self.env.phase = max(0, min(5, int(scenario)))
        reward, _, _ = self.run_episode(temperature=0.0)
        done, win = self.env._terminal()  # pylint: disable=protected-access
        _ = done
        metrics = {
            "cost_ratio": self.env._cost_ratio(),  # pylint: disable=protected-access
            "security_score": self.env._security_score(),  # pylint: disable=protected-access
            "reliability_score": 1.0 - self.env._broken_ratio(),  # pylint: disable=protected-access
            "reward": reward,
        }
        score = ((1 - metrics["cost_ratio"]) * 0.25) + (metrics["security_score"] * 0.45) + (metrics["reliability_score"] * 0.30)
        return win, float(score), metrics

    def train(self, num_iterations: int, progress_callback=None) -> Tuple[List[float], List[Dict[str, float]], List[Dict[str, object]]]:
        rewards: List[float] = []
        stats_all: List[Dict[str, float]] = []
        logs: List[Dict[str, object]] = []
        for i in range(num_iterations):
            self._current_iter = i
            temp = 1.0 if i < 100 else self.cfg.temperature
            r, stats, buffer = self.run_episode(temperature=temp)
            rewards.append(r)
            stats_all.append(stats)
            self._ingest_replay(buffer)
            self._replay_refine_train()
            win_now = 1.0 if self.env._terminal()[1] else 0.0  # pylint: disable=protected-access
            self.ema_win_rate = (1.0 - 0.02) * self.ema_win_rate + (0.02 * win_now)
            self.episode_count += 1
            self._maybe_promote(stats)
            if progress_callback:
                progress_callback(f"Iter {i+1}/{num_iterations} | reward={r:+.3f} ema_win={self.ema_win_rate:.3f}")
            logs.append({"iter": i + 1, "reward": r, "stats": stats})
        return rewards, stats_all, logs

    def _ingest_replay(self, buffer: List[Dict[str, object]]) -> None:
        if not buffer:
            return
        scores = [float(np.mean(np.abs(np.asarray(item["advantages"], dtype=np.float32)))) for item in buffer]
        thr = float(np.quantile(np.asarray(scores, dtype=np.float32), self.cfg.replay_quantile))
        for item, score in zip(buffer, scores):
            high_signal = score >= thr
            critical_failure = bool(item.get("safety_violation", 0)) or int(item.get("cascade_count", 0)) > 0
            if high_signal or critical_failure:
                self.replay_buffer.append(item)
        self.replay_buffer = self.replay_buffer[-5000:]

    def _sample_phase_balanced(self, k: int) -> List[Dict[str, object]]:
        if not self.replay_buffer:
            return []
        by_phase: Dict[int, List[Dict[str, object]]] = {}
        for row in self.replay_buffer:
            ph = int(row.get("phase", 0))
            by_phase.setdefault(ph, []).append(row)
        phases = sorted(by_phase.keys())
        batch = []
        per = max(1, k // max(len(phases), 1))
        for ph in phases:
            candidates = by_phase[ph]
            take = min(len(candidates), per)
            batch.extend(random.sample(candidates, take))
        if len(batch) < k:
            remaining = [x for x in self.replay_buffer if x not in batch]
            take = min(len(remaining), k - len(batch))
            if take > 0:
                batch.extend(random.sample(remaining, take))
        return batch[:k]

    def _replay_refine_train(self) -> None:
        if torch is None or self.optimizer is None or self.policy is None or not self.replay_buffer:
            return
        batch = self._sample_phase_balanced(self.cfg.batch_size)
        if not batch:
            return
        losses = []
        for row in batch:
            obs_batch = np.asarray(row["obs_batch"], dtype=np.float32)
            action_idx = [int(x) for x in row["action_idx"]]
            advantages = np.asarray(row["advantages"], dtype=np.float32)
            loss_obj, _ = self.grpo_loss(obs_batch, action_idx, advantages)
            if loss_obj is not None:
                losses.append(loss_obj)
        if not losses:
            return
        total = torch.stack(losses).mean()
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

    def _maybe_promote(self, stats: Dict[str, float]) -> None:
        min_episodes = [30, 40, 55, 70, 85, 100]
        promotion_thresholds = [0.55, 0.58, 0.62, 0.66, 0.70, 0.75]
        phase = self.current_phase
        if phase >= 5:
            return
        enough = self.episode_count >= min_episodes[phase]
        good_ema = self.ema_win_rate >= promotion_thresholds[phase]
        safety_floor = stats.get("veto_rate", 1.0) <= self.cfg.promotion_min_veto
        cascade_floor = stats.get("avg_group_std", 1.0) <= 1.0 + self.cfg.promotion_min_cascade
        if enough and good_ema and safety_floor and cascade_floor:
            self.current_phase += 1
            self.env.phase = self.current_phase
            self.ema_win_rate = 0.0
            self.episode_count = 0
            if self.ref_policy is not None and self.policy is not None:
                self.ref_policy.load_state_dict(self.policy.state_dict())

    def flush_dpo_exports(self, prefix: str = "episodes") -> Dict[str, object]:
        if self.dpo_exporter is None:
            return {}
        return self.dpo_exporter.flush(prefix=prefix)


def extract_action_and_reasoning(response_text: str) -> Tuple[str, str]:
    try:
        payload = json.loads(response_text.replace("```json", "").replace("```", "").strip())
        if isinstance(payload, dict):
            return str(payload.get("action_type", "NOOP")).upper(), str(payload.get("reasoning", ""))
    except json.JSONDecodeError:
        pass
    return "NOOP", response_text.strip()


def format_prompt(state_dict: Dict[str, object]) -> str:
    trainer = GRPOTrainer(LLMInterface("local:dummy"), AWSCostEnv(), GRPOConfig())
    return trainer.build_system_prompt(state_dict)


def train_llm(
    model_name: Optional[str] = None,
    num_iterations: int = 200,
    steps_per_episode: int = 15,
    learning_rate: float = 2e-5,
    progress_callback=None,
    group_size: int = 8,
    clip_epsilon: float = 0.2,
    kl_coef: float = 0.01,
    entropy_coef: float = 0.001,
    max_gen_tokens: int = 60,
    temperature: float = 0.8,
    seed: int = 42,
):
    _ = (clip_epsilon, entropy_coef, max_gen_tokens)  # kept for API compatibility
    log_lines: List[str] = []
    dpo_enabled = os.environ.get("DPO_EXPORT_ENABLED", "0").lower() in {"1", "true", "yes", "on"}
    dpo_output_dir = os.environ.get("DPO_EXPORT_DIR", "dpo_data")
    vllm_tensor_parallel_size = int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "1"))

    def log(msg: str) -> None:
        log_lines.append(msg)
        if progress_callback:
            progress_callback("\n".join(log_lines[-40:]))

    if model_name and "," in model_name:
        models = [x.strip() for x in model_name.split(",") if x.strip()]
    elif model_name:
        models = [model_name.strip()]
    else:
        models = MODELS_TO_TEST

    os.makedirs("outputs", exist_ok=True)
    all_results: Dict[str, List[float]] = {}
    all_stats: Dict[str, List[Dict[str, float]]] = {}
    full_log: List[Dict[str, object]] = []

    for idx, name in enumerate(models, start=1):
        random.seed(seed + idx)
        np.random.seed(seed + idx)
        short = name.split(":")[-1].split("/")[-1]
        log(f"[{idx}/{len(models)}] Training {short}")
        cfg = GRPOConfig(
            num_iterations=int(num_iterations),
            steps_per_episode=int(steps_per_episode),
            group_size=max(2, int(group_size)),
            learning_rate=float(learning_rate),
            temperature=float(temperature),
            seed=int(seed + idx),
            kl_coef=float(kl_coef),
            dpo_export_enabled=dpo_enabled,
            dpo_export_dir=dpo_output_dir,
            vllm_tensor_parallel_size=vllm_tensor_parallel_size,
        )
        env = AWSCostEnv(phase=0, seed=cfg.seed)
        llm = LLMInterface(
            model_name=name,
            seed=cfg.seed,
            max_tokens=int(max_gen_tokens),
            tensor_parallel_size=cfg.vllm_tensor_parallel_size,
        )
        trainer = GRPOTrainer(llm=llm, env=env, cfg=cfg)

        start = time.time()
        rewards, stats, iter_logs = trainer.train(num_iterations=cfg.num_iterations, progress_callback=None)
        elapsed = time.time() - start
        eval_metrics = trainer.evaluate_deterministic(n_eval=5)
        dpo_manifest = trainer.flush_dpo_exports(prefix=f"episodes_{short}")
        log(f"Completed {short} in {elapsed:.1f}s | pre={rewards[0]:+.3f} post={rewards[-1]:+.3f} win_rate={eval_metrics['win_rate']:.2f}")
        if dpo_manifest:
            log(
                "DPO export saved: "
                f"{dpo_manifest.get('train_path', '')} | {dpo_manifest.get('valid_path', '')}"
            )
        all_results[short] = rewards
        all_stats[short] = stats
        full_log.append(
            {
                "model": name,
                "pre": rewards[0] if rewards else 0.0,
                "post": rewards[-1] if rewards else 0.0,
                "delta": (rewards[-1] - rewards[0]) if len(rewards) >= 2 else 0.0,
                "eval": eval_metrics,
                "iterations": iter_logs,
                "cache_hit_rate": llm.cache_hit_rate(),
                "dpo_export": dpo_manifest,
            }
        )

    graph_path = generate_grpo_dashboard(all_results, all_stats, output_path="outputs/grpo_dashboard.png") if all_results else None
    with open("outputs/multi_model_log.json", "w", encoding="utf-8") as handle:
        json.dump({"summary": full_log, "stats": all_stats}, handle, indent=2)

    flat_rewards: List[float] = []
    for values in all_results.values():
        flat_rewards.extend(values)
    return flat_rewards or [0.0], full_log, graph_path, "\n".join(log_lines)
