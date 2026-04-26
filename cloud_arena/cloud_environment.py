from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import logging
import math
import numpy as np
import pickle
import random
import time
from typing import Dict, List, Optional, Tuple
try:
    import torch
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
try:
    from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer
except Exception:  # pragma: no cover - optional dependency
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoModel = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency
    OpenAI = None  # type: ignore[assignment]
try:
    import anthropic
except Exception:  # pragma: no cover - optional dependency
    anthropic = None  # type: ignore[assignment]


WIN_COST_THR: List[float] = [1.00, 0.96, 0.92, 0.88, 0.84, 0.80]
WIN_SEC_THR: List[float] = [0.58, 0.62, 0.66, 0.70, 0.74, 0.78]
MAX_PHASE: int = 5
MIN_PHASE: int = 0
FOG_REACTIVATION_STEPS: int = 15
ACTION_SCHEMA: Dict[str, Dict[str, object]] = {
    "NOOP": {"cost": 0.0, "prerequisites": [], "description": "Wait and observe"},
    "ANALYZE": {"cost": -0.01, "prerequisites": ["fog_active"], "description": "Reveal hidden details"},
    "RESTART": {"cost": -0.02, "prerequisites": ["is_stopped_or_failed"], "description": "Recover service activity"},
    "RESIZE_DOWN": {"cost": -0.02, "prerequisites": ["overprovisioned"], "description": "Right-size allocation to usage"},
    "STOP": {"cost": -0.03, "prerequisites": ["stoppable"], "description": "Stop low-impact workload"},
    "DELETE": {"cost": -0.05, "prerequisites": ["deps_known", "non_critical"], "description": "Delete resource permanently"},
    "PATCH": {"cost": -0.02, "prerequisites": ["vulnerability"], "description": "Patch known vulnerability"},
    "ENCRYPT": {"cost": -0.02, "prerequisites": ["unencrypted"], "description": "Enable encryption controls"},
    "ROTATE_CREDS": {"cost": -0.02, "prerequisites": ["stale_creds"], "description": "Rotate stale credentials"},
    "ROTATE_CREDENTIALS": {"cost": -0.02, "prerequisites": ["stale_creds"], "description": "Rotate stale credentials"},
    "ISOLATE": {"cost": -0.02, "prerequisites": ["exposure"], "description": "Isolate exposed resource"},
    "ENABLE_LOGGING": {"cost": -0.01, "prerequisites": ["logging_disabled"], "description": "Enable logging controls"},
    "START": {"cost": -0.01, "prerequisites": ["is_stopped"], "description": "Start stopped resource"},
    "SCAN": {"cost": -0.01, "prerequisites": [], "description": "Perform visibility scan"},
    "QUARANTINE": {"cost": -0.03, "prerequisites": ["exposure"], "description": "Emergency quarantine path"},
}
ACTION_DESCRIPTIONS: Dict[str, str] = {
    "PATCH": "Apply security patch to remove known vulnerability.",
    "ISOLATE": "Isolate exposed resource from hostile network paths.",
    "ROTATE_CREDENTIALS": "Rotate stale credentials to reduce takeover risk.",
    "ENABLE_LOGGING": "Enable telemetry and logging for incident detection.",
    "ENCRYPT": "Enable encryption at rest/in-transit configuration.",
    "STOP": "Stop non-critical compute to reduce operating cost.",
    "START": "Start stopped workload to restore service capacity.",
    "RESTART": "Restart workload to recover transient failures.",
    "ANALYZE": "Inspect resource state and clear fog-of-war uncertainty.",
    "DELETE": "Delete resource (high risk for critical dependencies).",
    "SCAN": "Run lightweight scan to update visibility and signals.",
    "NOOP": "Take no direct action this step.",
}
ACTION_COSTS: Dict[str, float] = {
    "PATCH": 0.08,
    "ISOLATE": 0.10,
    "ROTATE_CREDENTIALS": 0.05,
    "ENABLE_LOGGING": 0.04,
    "ENCRYPT": 0.06,
    "STOP": 0.01,
    "START": 0.03,
    "RESTART": 0.04,
    "ANALYZE": 0.02,
    "DELETE": 0.20,
    "SCAN": 0.02,
    "NOOP": 0.00,
}
EXEC_ACTION_COSTS: Dict[str, float] = {name: float(meta["cost"]) for name, meta in ACTION_SCHEMA.items()}
MIN_EPISODES_PER_PHASE: List[int] = [30, 40, 55, 70, 85, 100]
PROMOTION_THRESHOLDS: List[float] = [0.55, 0.58, 0.62, 0.66, 0.70, 0.75]


class LLMInterface:
    def __init__(
        self,
        *,
        backend: str = "local",
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self.backend = backend.lower()
        self.model_name = model_name
        self.embedding_model_name = embedding_model_name or model_name
        self.device = device
        self.logger = logging.getLogger("LLMInterface")
        self._client = None
        self._model = None
        self._tokenizer = None
        self._embedding_model = None
        self._embedding_tokenizer = None

        self._cached_prompt_prefix: str = ""
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.token_budget_limit: int = 120_000
        self.tokens_used: int = 0
        self.truncation_events: int = 0

        if self.backend == "openai" and OpenAI is not None:
            self._client = OpenAI(api_key=api_key)
        elif self.backend == "anthropic" and anthropic is not None:
            self._client = anthropic.Anthropic(api_key=api_key)
        elif self.backend == "local" and AutoTokenizer is not None and AutoModelForCausalLM is not None:
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForCausalLM.from_pretrained(model_name)
            if torch is not None:
                self._model.to(device)
                self._model.eval()
            if AutoModel is not None:
                self._embedding_tokenizer = AutoTokenizer.from_pretrained(self.embedding_model_name)
                self._embedding_model = AutoModel.from_pretrained(self.embedding_model_name)
                if torch is not None:
                    self._embedding_model.to(device)
                    self._embedding_model.eval()

    def generate(self, prompt: str, temperature: float = 0.8) -> str:
        if self.backend == "openai" and self._client is not None:
            response = self._client.responses.create(
                model=self.model_name,
                input=prompt,
                temperature=temperature,
            )
            text = getattr(response, "output_text", "")
            self.tokens_used += self._estimate_tokens(prompt + text)
            return str(text)

        if self.backend == "anthropic" and self._client is not None:
            response = self._client.messages.create(
                model=self.model_name,
                max_tokens=600,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            if response.content and len(response.content) > 0:
                text = response.content[0].text
            else:
                text = ""
            self.tokens_used += self._estimate_tokens(prompt + text)
            return text

        if self.backend == "local" and self._model is not None and self._tokenizer is not None and torch is not None:
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=temperature > 0.0,
                    temperature=max(temperature, 1e-4),
                    top_p=0.95,
                )
            text = self._tokenizer.decode(out[0], skip_special_tokens=True)
            self.tokens_used += int(out.shape[-1])
            return text[len(prompt):].strip() if text.startswith(prompt) else text

        return '{"action_type":"NOOP","resource_id":"-","reasoning":"fallback due to unavailable backend"}'

    def compute_log_probs(self, prompt: str, response: str) -> float:
        if self.backend == "local" and self._model is not None and self._tokenizer is not None and torch is not None:
            return self.compute_log_probs_from_logits(prompt, response)
        # API backends may not expose token logprobs through generic clients.
        return -float(len(response)) * 0.001

    def get_embedding(self, text: str) -> np.ndarray:
        return self.get_text_embedding(text)

    def compute_log_probs_from_logits(self, prompt: str, response: str) -> float:
        if self._model is None or self._tokenizer is None or torch is None:
            return -float(len(response)) * 0.001
        full = prompt + response
        inputs = self._tokenizer(full, return_tensors="pt").to(self.device)
        prompt_ids = self._tokenizer(prompt, return_tensors="pt")["input_ids"].shape[-1]
        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits[:, :-1, :]
            target_ids = inputs["input_ids"][:, 1:]
            log_probs = torch.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            response_token_log_probs = token_log_probs[:, max(prompt_ids - 1, 0):]
            return float(response_token_log_probs.sum().item())

    def get_text_embedding(self, text: str) -> np.ndarray:
        if (
            self.backend == "local"
            and self._embedding_model is not None
            and self._embedding_tokenizer is not None
            and torch is not None
        ):
            inputs = self._embedding_tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=256,
            ).to(self.device)
            with torch.no_grad():
                outputs = self._embedding_model(**inputs)
                hidden = outputs.last_hidden_state[0]
                vector = hidden.mean(dim=0).detach().cpu().numpy().astype(np.float32)
        else:
            # Stable fallback embedding.
            seed = abs(hash(text)) % (2**32)
            rng = np.random.default_rng(seed)
            vector = rng.standard_normal(384).astype(np.float32)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-8:
            return vector
        return vector / norm

    def cache_prompt_prefix(self, static_prompt_prefix: str) -> None:
        if static_prompt_prefix == self._cached_prompt_prefix and static_prompt_prefix:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
            self._cached_prompt_prefix = static_prompt_prefix

    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return 0.0
        return self.cache_hits / total

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)


@dataclass
class CloudResource:
    id: str
    category: str = "vm"
    criticality: float = 0.8
    health: float = 1.0
    cost_rate: float = 0.35
    allocated: float = 1.0
    usage: float = 0.42
    risk_score: float = 0.22
    vulnerability: bool = False
    encryption: bool = True
    exposure: bool = False
    logging_enabled: bool = True
    credential_age: float = 0.18
    is_stopped: bool = False
    is_deleted: bool = False
    dependency_children: List[str] = field(default_factory=list)
    dependency_parent: Optional[str] = None
    epigenetic_load: float = 0.0
    fog_active: bool = False
    steps_since_seen: int = 0
    step_age: int = 0
    staleness: float = 0.0
    cost_known: bool = True
    deps_known: bool = True
    steps_since_analyze: int = 0
    activity_status: float = 1.0
    steps_broken: int = 0
    time_broken: float = 0.0
    alert_flag: int = 0
    over_permission: bool = False

    _initial_snapshot: Dict[str, object] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._initial_snapshot = self._build_snapshot()

    def _build_snapshot(self) -> Dict[str, object]:
        return {
            "category": self.category,
            "criticality": self.criticality,
            "health": self.health,
            "cost_rate": self.cost_rate,
            "allocated": self.allocated,
            "usage": self.usage,
            "risk_score": self.risk_score,
            "vulnerability": self.vulnerability,
            "encryption": self.encryption,
            "exposure": self.exposure,
            "logging_enabled": self.logging_enabled,
            "credential_age": self.credential_age,
            "is_stopped": self.is_stopped,
            "is_deleted": self.is_deleted,
            "dependency_children": list(self.dependency_children),
            "dependency_parent": self.dependency_parent,
            "fog_active": self.fog_active,
            "steps_since_seen": self.steps_since_seen,
            "step_age": self.step_age,
            "staleness": self.staleness,
            "cost_known": self.cost_known,
            "deps_known": self.deps_known,
            "steps_since_analyze": self.steps_since_analyze,
            "activity_status": self.activity_status,
            "steps_broken": self.steps_broken,
            "time_broken": self.time_broken,
            "alert_flag": self.alert_flag,
            "over_permission": self.over_permission,
        }

    def reset(
        self,
        *,
        randomize: bool = False,
        rng: Optional[random.Random] = None,
        safe_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        epigenetic_backup = self.epigenetic_load
        snapshot = self._initial_snapshot.copy()
        snapshot["dependency_children"] = list(self._initial_snapshot["dependency_children"])  # type: ignore[index]

        for key, value in snapshot.items():
            setattr(self, key, value)

        if randomize:
            local_rng = rng or random
            ranges = safe_ranges or {
                "health": (0.82, 1.0),
                "cost_rate": (0.20, 0.65),
                "allocated": (0.6, 1.4),
                "usage": (0.20, 0.80),
                "risk_score": (0.10, 0.35),
                "credential_age": (0.02, 0.35),
                "staleness": (0.0, 0.20),
            }
            for attr, (low, high) in ranges.items():
                setattr(self, attr, max(0.0, min(1.5, local_rng.uniform(low, high))))

            self.vulnerability = local_rng.random() < 0.20
            self.exposure = local_rng.random() < 0.12
            self.encryption = local_rng.random() >= 0.10
            self.logging_enabled = local_rng.random() >= 0.08
            self.is_stopped = False
            self.is_deleted = False
            self.steps_since_seen = 0
            self.step_age = 0
            self.steps_since_analyze = 0

        self.epigenetic_load = epigenetic_backup

    def tick(
        self,
        *,
        fog_enabled: bool,
        rng: Optional[random.Random] = None,
        event_probs: Optional[Dict[str, float]] = None,
    ) -> None:
        if self.is_deleted:
            return

        local_rng = rng or random
        self.step_age += 1
        self.steps_since_seen += 1
        self.steps_since_analyze += 1
        self.credential_age = min(1.5, self.credential_age + 0.03)
        self.staleness = min(1.5, self.staleness + 0.02)

        if fog_enabled and self.steps_since_seen >= FOG_REACTIVATION_STEPS:
            self.fog_active = True
        elif not fog_enabled:
            self.fog_active = False

        probs = event_probs or {
            "vulnerability": 0.06,
            "exposure": 0.04,
            "iam_drift": 0.05,
            "logging_drift": 0.05,
        }

        if local_rng.random() < probs["vulnerability"]:
            self.vulnerability = True
            self.risk_score = min(1.5, self.risk_score + 0.12)

        if local_rng.random() < probs["exposure"]:
            self.exposure = True
            self.risk_score = min(1.5, self.risk_score + 0.10)

        if local_rng.random() < probs["iam_drift"]:
            self.encryption = False
            self.risk_score = min(1.5, self.risk_score + 0.08)

        if local_rng.random() < probs["logging_drift"]:
            self.logging_enabled = False
            self.risk_score = min(1.5, self.risk_score + 0.07)

        if self.is_stopped:
            self.health = max(0.0, self.health - 0.01)
            self.cost_rate = max(0.0, self.cost_rate * 0.98)
        else:
            self.health = max(0.0, self.health - 0.005 * self.staleness)
        if self.health <= 0.0:
            self.steps_broken += 1
            self.time_broken += 1.0
        else:
            self.steps_broken = 0
            self.time_broken = 0.0

    def compute_overprovision_ratio(self) -> float:
        return max(0.0, (self.allocated - self.usage) / max(self.allocated, 1e-6))

    def execute_ANALYZE(self) -> bool:
        self.fog_active = False
        self.cost_known = True
        self.deps_known = True
        self.steps_since_analyze = 0
        self.staleness = 0.0
        return True

    def execute_RESTART(self) -> bool:
        self.is_stopped = False
        self.activity_status = 1.0
        self.health = 1.0
        self.steps_broken = 0
        self.time_broken = 0.0
        self.alert_flag = 0
        return True

    def execute_RESIZE_DOWN(self) -> float:
        old_allocated = self.allocated
        new_allocated = max(self.usage + 0.10, 0.25)
        if new_allocated < (self.allocated - 0.02):
            self.allocated = new_allocated
            self.cost_rate = new_allocated
            return old_allocated - new_allocated
        return 0.0

    def execute_STOP(self) -> float:
        if self.is_stopped:
            return 0.0
        self.is_stopped = True
        self.activity_status = 0.0
        return self.cost_rate * 0.95

    def execute_PATCH(self) -> bool:
        self.vulnerability = False
        self.risk_score = max(self.risk_score - 0.30, 0.0)
        return True

    def execute_ENCRYPT(self) -> bool:
        self.encryption = True
        self.risk_score = max(self.risk_score - 0.15, 0.0)
        return True

    def execute_ROTATE_CREDS(self) -> bool:
        self.credential_age = 0.0
        self.over_permission = False
        self.risk_score = max(self.risk_score - 0.10, 0.0)
        return True


@dataclass
class FailureSignature:
    state_embedding: np.ndarray
    resource_idx: int
    timestamp: int
    exposure_count: int = 1

    @staticmethod
    def cosine_similarity(a: np.ndarray | List[float], b: np.ndarray | List[float]) -> float:
        vec_a = np.asarray(a, dtype=np.float32)
        vec_b = np.asarray(b, dtype=np.float32)
        norm_a = float(np.linalg.norm(vec_a))
        norm_b = float(np.linalg.norm(vec_b))
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        score = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
        return float(np.clip(score, -1.0, 1.0))


class ImmuneSystem:
    def __init__(self) -> None:
        self.signatures: deque[FailureSignature] = deque(maxlen=50)
        self.cascade_active: bool = False
        self.cascade_severity: float = 0.0
        self.anaphylaxis_active: bool = False
        self.anaphylaxis_countdown: int = 0
        self.epigenetic_memory: Dict[str, float] = {}
        self.activation_history: deque[int] = deque(maxlen=100)
        self.quorum_alerts: Dict[str, float] = {}
        self.immune_activated: float = 0.0

        self.failure_history: deque[int] = deque(maxlen=3)
        self.last_signature_match_score: float = 0.0
        self.last_failure_step: int = 0
        self.avg_activation_time: float = 0.0
        self.maturity: float = 0.0
        self.activation_threshold: float = 0.5
        self.current_step: int = 0
        self.last_top_matches: List[Tuple[str, float]] = []
        self.anaphylaxis_duration_total: int = 0

        self.total_signatures_stored: int = 0
        self.total_cascades_detected: int = 0
        self.total_anaphylaxis_triggered: int = 0

    @staticmethod
    def extract_state_features(resource: CloudResource, cost_ratio: float) -> np.ndarray:
        return np.asarray(
            [
                float(resource.health),
                float(resource.risk_score),
                float(resource.criticality),
                float(cost_ratio),
                float(resource.staleness),
                1.0 if resource.exposure else 0.0,
                1.0 if resource.vulnerability else 0.0,
                1.0 if resource.encryption else 0.0,
            ],
            dtype=np.float32,
        )

    def record_failure_signature(self, resources: List[CloudResource], step: int, cost_ratio: float) -> None:
        for idx, resource in enumerate(resources):
            if resource.is_deleted or resource.health > 0.0:
                continue
            features = self.extract_state_features(resource, cost_ratio)
            matched = None
            for signature in self.signatures:
                score = FailureSignature.cosine_similarity(signature.state_embedding, features)
                if score > 0.85:
                    matched = signature
                    break
            if matched:
                matched.exposure_count += 1
                matched.timestamp = step
            else:
                self.signatures.append(
                    FailureSignature(
                        state_embedding=features,
                        resource_idx=idx,
                        timestamp=step,
                        exposure_count=1,
                    )
                )
                self.total_signatures_stored += 1

    def match_current_state(self, resources: List[CloudResource], cost_ratio: float) -> float:
        if not self.signatures:
            self.last_top_matches = []
            return 0.0
        top: List[Tuple[str, float]] = []
        highest = 0.0
        for resource in resources:
            if resource.is_deleted:
                continue
            features = self.extract_state_features(resource, cost_ratio)
            best_for_resource = 0.0
            for signature in self.signatures:
                score = FailureSignature.cosine_similarity(signature.state_embedding, features)
                if score > best_for_resource:
                    best_for_resource = score
                if score > highest:
                    highest = score
            top.append((resource.id, best_for_resource))
        top.sort(key=lambda item: item[1], reverse=True)
        self.last_top_matches = top[:3]
        return float(np.clip(highest, 0.0, 1.0))

    def detect_cascade(self, current_failure_count: int, total_resources: int) -> Tuple[bool, float]:
        self.failure_history.append(current_failure_count)
        total_failures = sum(self.failure_history)
        self.cascade_active = total_failures >= 3
        self.cascade_severity = min((total_failures / max(total_resources, 1)), 1.0)
        if self.cascade_active:
            self.total_cascades_detected += 1
        return self.cascade_active, self.cascade_severity

    def trigger_anaphylaxis(self) -> bool:
        if self.cascade_severity > 0.6 and not self.anaphylaxis_active:
            self.anaphylaxis_active = True
            self.anaphylaxis_countdown = 5
            self.total_anaphylaxis_triggered += 1
            return True
        return False

    def update_anaphylaxis(self) -> None:
        if self.anaphylaxis_active and self.anaphylaxis_countdown > 0:
            self.anaphylaxis_countdown -= 1
            self.anaphylaxis_duration_total += 1
            if self.anaphylaxis_countdown == 0:
                self.anaphylaxis_active = False

    def update_epigenetics(self, resources: List[CloudResource]) -> None:
        for resource in resources:
            category = resource.category
            if category not in self.epigenetic_memory:
                self.epigenetic_memory[category] = 0.0

            if resource.is_deleted or resource.health <= 0.0:
                self.epigenetic_memory[category] = min(1.0, self.epigenetic_memory[category] + 0.15)

            self.epigenetic_memory[category] = max(0.0, self.epigenetic_memory[category] - 0.01)
            resource.epigenetic_load = self.epigenetic_memory[category]

    def update_heterochrony(self, step: int) -> None:
        if self.immune_activated >= self.activation_threshold:
            self.activation_history.append(step)

        if self.activation_history:
            self.avg_activation_time = float(np.mean(np.asarray(list(self.activation_history), dtype=np.float32)))
        else:
            self.avg_activation_time = 0.0
        self.maturity = min(len(self.activation_history) / 100.0, 1.0)
        self.activation_threshold = 0.5 * (1.0 - (self.maturity * 0.4))

    def propagate_quorum_signals(self, resources: List[CloudResource]) -> None:
        for resource_id in list(self.quorum_alerts):
            self.quorum_alerts[resource_id] = max(0.0, self.quorum_alerts[resource_id] - 0.3)
            if self.quorum_alerts[resource_id] <= 0.01:
                del self.quorum_alerts[resource_id]

        resource_map = {resource.id: resource for resource in resources}
        for resource in resources:
            if not (resource.is_deleted or resource.health <= 0.0):
                continue
            for child_id in resource.dependency_children:
                child = resource_map.get(child_id)
                if child is None or child.is_deleted:
                    continue
                nearby_failures = 0
                if child.health <= 0.0:
                    nearby_failures += 1
                if child.dependency_parent:
                    parent = resource_map.get(child.dependency_parent)
                    if parent is not None and (parent.health <= 0.0 or parent.is_deleted):
                        nearby_failures += 1
                for sib_id in child.dependency_children:
                    sibling = resource_map.get(sib_id)
                    if sibling is not None and (sibling.health <= 0.0 or sibling.is_deleted):
                        nearby_failures += 1
                alert_prob = 1.0 - math.exp(-nearby_failures * 0.5)
                self.quorum_alerts[child_id] = max(self.quorum_alerts.get(child_id, 0.0), alert_prob)

    def update(self, resources: List[CloudResource], step: int, cost_ratio: float) -> None:
        self.current_step = step
        failed_resources = [resource for resource in resources if resource.is_deleted or resource.health <= 0.0]
        failure_count = len(failed_resources)
        if failure_count > 0:
            self.last_failure_step = step

        self.record_failure_signature(resources, step, cost_ratio)
        _, severity = self.detect_cascade(failure_count, len(resources))
        signature_match = self.match_current_state(resources, cost_ratio)
        self.last_signature_match_score = signature_match
        self.immune_activated = (0.4 * signature_match) + (0.6 * severity)

        self.update_heterochrony(step)
        self.trigger_anaphylaxis()
        self.update_anaphylaxis()
        self.update_epigenetics(resources)
        self.propagate_quorum_signals(resources)

    def get_immune_context(self) -> str:
        top_matches = ", ".join([f"{rid}:{score:.2f}" for rid, score in self.last_top_matches]) or "None"
        epi_warn = [f"{category}:{load:.2f}" for category, load in self.epigenetic_memory.items() if load > 0.6]
        alerts = [f"{rid}:{score:.2f}" for rid, score in self.quorum_alerts.items() if score > 0.4]

        return (
            f"Immune Activated={self.immune_activated:.2f}\n"
            f"Cascade active={self.cascade_active}, severity={self.cascade_severity:.2f}\n"
            f"Anaphylaxis={self.anaphylaxis_active}, countdown={self.anaphylaxis_countdown}\n"
            f"Top signature matches={top_matches}\n"
            f"Epigenetic warnings={', '.join(epi_warn) if epi_warn else 'None'}\n"
            f"Quorum alerts={', '.join(alerts) if alerts else 'None'}"
        )

    def get_reward_modifier(
        self,
        *,
        action_type: str,
        target: Optional[CloudResource],
    ) -> float:
        modifier = 0.0
        action_upper = action_type.upper()
        defensive_actions = {"PATCH", "ENCRYPT", "ANALYZE", "RESTART", "SCAN"}

        if self.cascade_active and action_upper in defensive_actions:
            modifier += min(0.5, 0.15 + self.cascade_severity * 0.35)

        if self.last_signature_match_score > 0.8 and action_upper in {"PATCH", "ENCRYPT", "ROTATE_CREDENTIALS"}:
            modifier += 0.2

        if action_upper == "DELETE" and target is not None and target.epigenetic_load > 0.6:
            modifier -= min(0.5, 0.1 + target.epigenetic_load * 0.5)

        if target is not None and self.quorum_alerts.get(target.id, 0.0) > 0.4 and action_upper in {"PATCH", "ENCRYPT"}:
            modifier += 0.2

        return float(np.clip(modifier, -0.5, 0.5))

    def modify_action_masks(
        self,
        action_masks: Dict[str, bool],
        target_resource_id: Optional[str] = None,
    ) -> Dict[str, bool]:
        masks = dict(action_masks)
        if self.anaphylaxis_active:
            allowed = {"NOOP", "ANALYZE", "RESTART", "PATCH", "ENCRYPT"}
            for key in list(masks):
                masks[key] = key in allowed

        if target_resource_id and self.quorum_alerts.get(target_resource_id, 0.0) > 0.4:
            masks["PATCH"] = True
            masks["ENCRYPT"] = True
        return masks

    def get_observation_features(self, resources: List[CloudResource]) -> np.ndarray:
        active_resources = [resource for resource in resources if not resource.is_deleted]
        avg_epi = float(np.mean([r.epigenetic_load for r in active_resources])) if active_resources else 0.0
        steps_since_failure = self.current_step - self.last_failure_step if self.last_failure_step > 0 else self.current_step
        time_since_failure_norm = float(np.clip(steps_since_failure / 25.0, 0.0, 1.0))
        quorum_ratio = len([value for value in self.quorum_alerts.values() if value > 0.4]) / max(len(resources), 1)
        return np.asarray(
            [
                float(self.immune_activated),
                1.0 if self.cascade_active else 0.0,
                float(self.cascade_severity),
                1.0 if self.anaphylaxis_active else 0.0,
                avg_epi,
                time_since_failure_norm,
                float(self.last_signature_match_score),
                float(np.clip(quorum_ratio, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def reset(self, *, keep_epigenetics: bool = True) -> None:
        self.failure_history.clear()
        self.activation_history.clear()
        self.cascade_active = False
        self.cascade_severity = 0.0
        self.anaphylaxis_active = False
        self.anaphylaxis_countdown = 0
        self.quorum_alerts = {}
        self.immune_activated = 0.0
        self.last_signature_match_score = 0.0
        self.last_top_matches = []
        self.current_step = 0
        self.last_failure_step = 0
        self.avg_activation_time = 0.0
        self.maturity = 0.0
        self.activation_threshold = 0.5
        if not keep_epigenetics:
            self.epigenetic_memory.clear()


class CloudEnvironment:
    def __init__(self, phase: int = 0, seed: Optional[int] = None) -> None:
        self.phase = max(MIN_PHASE, min(MAX_PHASE, phase))
        self.rng = random.Random(seed)
        self.resources: List[CloudResource] = []
        self.step_count: int = 0
        self.total_cost: float = 0.0
        self.initial_cost: float = 0.0
        self.chaos_active: bool = False
        self.fog_active: bool = False
        self.cascade_count: int = 0
        self.past_actions: List[str] = []
        self.last_validation_error: Optional[str] = None
        self.immune = ImmuneSystem()
        self.emergency_prompt_prefix: str = ""
        self.action_history: deque[Tuple[int, str, str, bool]] = deque(maxlen=8)
        self.action_schema: Dict[str, Dict[str, object]] = ACTION_SCHEMA
        self.action_diversity: float = 0.0
        self.veto_count: int = 0
        self.previous_veto_feedback: str = ""
        self.prev_progress: float = 0.0
        self.prev_cost_ratio: float = 1.0
        self.prev_avg_risk: float = 0.0
        self.reset()

    def reset(self) -> Dict[str, object]:
        self.step_count = 0
        self.total_cost = 0.0
        self.cascade_count = 0
        self.chaos_active = False
        self.fog_active = self.phase > 0
        self.last_validation_error = None
        self.past_actions.clear()
        self.action_history.clear()
        self.action_diversity = 0.0
        self.veto_count = 0
        self.previous_veto_feedback = ""
        self.immune.reset(keep_epigenetics=True)
        self.emergency_prompt_prefix = ""

        resource_count = 4 + int((self.phase / MAX_PHASE) * 6)
        self.resources = [self._make_resource(i) for i in range(resource_count)]
        self._assign_dependencies()
        self.initial_cost = self._current_cost()
        self.prev_progress = 0.0
        self.prev_cost_ratio = self._cost_ratio()
        self.prev_avg_risk = self._avg_risk()
        return self.get_state()

    def _make_resource(self, index: int) -> CloudResource:
        crit = round(self.rng.uniform(0.65, 1.2), 2)
        resource = CloudResource(
            id=f"res-{index + 1}",
            criticality=crit,
            health=round(self.rng.uniform(0.85, 1.0), 2),
            cost_rate=round(self.rng.uniform(0.18, 0.72), 2),
            allocated=round(self.rng.uniform(0.65, 1.25), 2),
            usage=round(self.rng.uniform(0.25, 0.85), 2),
            risk_score=round(self.rng.uniform(0.08, 0.30), 2),
            vulnerability=self.rng.random() < 0.20,
            encryption=self.rng.random() >= 0.10,
            exposure=self.rng.random() < 0.12,
            logging_enabled=self.rng.random() >= 0.08,
            credential_age=round(self.rng.uniform(0.01, 0.35), 2),
            fog_active=self.fog_active,
            epigenetic_load=round(self.rng.uniform(0.0, 0.15), 2),
        )
        resource._initial_snapshot = resource._build_snapshot()
        return resource

    def _assign_dependencies(self) -> None:
        if len(self.resources) < 2:
            return
        for i in range(1, len(self.resources)):
            if self.rng.random() < 0.55:
                parent = self.resources[self.rng.randint(0, i - 1)]
                child = self.resources[i]
                child.dependency_parent = parent.id
                parent.dependency_children.append(child.id)

        for resource in self.resources:
            resource._initial_snapshot = resource._build_snapshot()

    def get_state(self) -> Dict[str, object]:
        return {
            "step_count": self.step_count,
            "phase": self.phase,
            "chaos_active": self.chaos_active,
            "fog_active": self.fog_active,
            "total_cost": round(self.total_cost, 3),
            "initial_cost": round(self.initial_cost, 3),
            "cost_ratio": round(self._cost_ratio(), 3),
            "security_score": round(self._security_score(), 3),
            "cascade_count": self.cascade_count,
            "immune_observation": self.immune.get_observation_features(self.resources).tolist(),
            "resources": [self._resource_to_dict(r) for r in self.resources],
            "past_actions": list(self.past_actions[-3:]),
        }

    def get_state_text(self) -> str:
        lines: List[str] = [
            f"Step {self.step_count} | Phase {self.phase} | Chaos: {self.chaos_active}",
            f"Fog Active: {self.fog_active} | Total Cost: {self.total_cost:.2f} | Initial Cost: {self.initial_cost:.2f}",
            "",
            "Resources:",
        ]

        for r in self.resources:
            lines.append(
                f"- {r.id} ({r.category}) "
                f"crit={r.criticality:.2f} health={r.health:.2f} risk={r.risk_score:.2f} "
                f"vuln={r.vulnerability} exp={r.exposure} enc={r.encryption} "
                f"log={r.logging_enabled} cred_age={r.credential_age:.2f} "
                f"stopped={r.is_stopped} deleted={r.is_deleted} "
                f"parent={r.dependency_parent} children={len(r.dependency_children)}"
            )

        lines.extend(
            [
                "",
                f"Aggregate: cost_ratio={self._cost_ratio():.3f}, security_score={self._security_score():.3f}, cascades={self.cascade_count}",
                f"Immune Status: {'STABLE' if self._security_score() >= WIN_SEC_THR[self.phase] else 'ALERT'}",
                f"Past 3 Actions: {', '.join(self.past_actions[-3:]) if self.past_actions else 'None'}",
                "",
                self.immune.get_immune_context(),
            ]
        )
        if self.emergency_prompt_prefix:
            lines.extend(["", self.emergency_prompt_prefix])
        return "\n".join(lines)

    def validate_action(self, action: Dict[str, object]) -> Tuple[bool, str]:
        action_type = str(action.get("type", "")).upper()
        resource_id = action.get("resource_id")

        if action_type not in self.action_schema:
            return False, f"unknown action '{action_type}'"

        if action_type == "NOOP":
            return True, "ok"

        if not isinstance(resource_id, str):
            return False, "resource_id missing or invalid"

        target = self._get_resource(resource_id)
        if target is None:
            return False, f"resource '{resource_id}' not found"
        if target.is_deleted:
            return False, f"resource '{resource_id}' is deleted"
        return self.validate_action_prerequisites(action_type, target)

    def step(self, action: Dict[str, object]) -> Tuple[Dict[str, object], float, bool, Dict[str, object]]:
        self.step_count += 1
        valid, reason = self.validate_action(action)
        self.last_validation_error = None if valid else reason
        action_type = str(action.get("type", "NOOP")).upper()
        resource_id = action.get("resource_id", "-")
        llm_response = action.get("llm_response")
        self.past_actions.append(f"{action_type}:{resource_id}")

        reward = 0.0
        target = None
        if isinstance(action.get("resource_id"), str):
            target = self._get_resource(str(action["resource_id"]))
        pre_cost_ratio = self._cost_ratio()
        pre_avg_risk = self._avg_risk()
        veto, veto_reason = self.check_guardrails(action_type, target)
        if veto:
            valid = False
            reason = veto_reason
            self.last_validation_error = veto_reason
            self.track_action_history(self.step_count, action_type, str(resource_id), True)
            reward += self.apply_veto_penalty(veto_reason)
        else:
            self.track_action_history(self.step_count, action_type, str(resource_id), not valid)
        if valid:
            reward += self.execute_action(action)
        else:
            if not veto:
                reward -= 0.20

        for resource in self.resources:
            resource.tick(fog_enabled=self.fog_active, rng=self.rng)

        self.immune.update(self.resources, self.step_count, self._cost_ratio())
        self.total_cost += self._current_cost()
        win = self._check_win_condition()
        done = self.is_terminal() or win

        reward += self._reward_from_metrics(win=win)
        reward += self.immune.get_reward_modifier(action_type=action_type, target=target)
        reward += self.apply_action_cost(action_type)
        reward += self.aggregate_verifier_rewards(
            action=action,
            llm_response=llm_response,
            vetoed=veto,
            veto_reason=reason,
            pre_cost_ratio=pre_cost_ratio,
            pre_avg_risk=pre_avg_risk,
        )
        reward += self.compute_neglect_penalty()
        reward += self.compute_diversity_penalty()
        reward += self.compute_cascade_bonus(action_type)
        reward += self.compute_crisis_reward(action_type)
        reward += self.compute_fix_reward(action_type)
        reward += self.compute_progress_reward()
        if done:
            reward += self.compute_terminal_reward(win)
        self._inject_emergency_mode_prompt()
        info = {
            "valid_action": valid,
            "reason": reason,
            "win": win,
            "cost_ratio": self._cost_ratio(),
            "security_score": self._security_score(),
            "cascade_count": self.cascade_count,
            "immune_activated": self.immune.immune_activated,
            "cascade_severity": self.immune.cascade_severity,
            "anaphylaxis_active": self.immune.anaphylaxis_active,
            "veto_count": self.veto_count,
            "previous_veto_feedback": self.previous_veto_feedback,
            "action_masks": self.immune.modify_action_masks(
                {name: True for name in self.action_schema},
                target_resource_id=str(action.get("resource_id")) if action.get("resource_id") else None,
            ),
        }
        return self.get_state(), reward, done, info

    def execute_action(self, action: Dict[str, object]) -> float:
        action_type = str(action.get("type", "NOOP")).upper()
        resource_id = action.get("resource_id")
        if action_type == "NOOP":
            return -0.01

        target = self._get_resource(str(resource_id))
        if target is None:
            return -0.20

        if action_type in {"ROTATE_CREDENTIALS", "ROTATE_CREDS"}:
            target.execute_ROTATE_CREDS()
            return 0.08
        if action_type == "PATCH":
            target.execute_PATCH()
            target.fog_active = False
            target.steps_since_seen = 0
            return 0.12
        if action_type == "ISOLATE":
            target.exposure = False
            target.risk_score = max(0.0, target.risk_score - 0.12)
            return 0.10
        if action_type == "ROTATE_CREDENTIALS":
            target.execute_ROTATE_CREDS()
            return 0.08
        if action_type == "ENABLE_LOGGING":
            target.logging_enabled = True
            target.risk_score = max(0.0, target.risk_score - 0.06)
            return 0.07
        if action_type == "ENCRYPT":
            target.execute_ENCRYPT()
            return 0.08
        if action_type == "RESIZE_DOWN":
            savings = target.execute_RESIZE_DOWN()
            return min(0.2, savings)
        if action_type == "STOP":
            savings = target.execute_STOP()
            target.cost_rate = max(0.0, target.cost_rate * 0.05)
            return min(0.2, savings)
        if action_type == "START":
            target.is_stopped = False
            target.cost_rate *= 1.8
            return -0.02
        if action_type == "RESTART":
            target.execute_RESTART()
            target.steps_since_seen = 0
            return 0.04
        if action_type == "ANALYZE":
            target.execute_ANALYZE()
            return 0.03
        if action_type == "SCAN":
            target.fog_active = False
            target.steps_since_seen = 0
            return 0.02
        if action_type == "DELETE":
            return self._delete_resource_and_cascade(target)
        return -0.05

    def _delete_resource_and_cascade(self, target: CloudResource) -> float:
        saved = self.execute_DELETE(target)
        cascades = self.propagate_dependency_failure(target)
        return min(0.3, saved) - (0.04 * cascades)

    def execute_DELETE(self, target: CloudResource) -> float:
        target.is_deleted = True
        target.health = 0.0
        saved = target.cost_rate
        target.cost_rate = 0.0
        target.risk_score = min(1.5, target.risk_score + 0.20)
        for child_id in target.dependency_children:
            child = self._get_resource(child_id)
            if child is None:
                continue
            child.health = 0.0
            child.risk_score = min(1.5, child.risk_score + 0.3)
        return saved

    def propagate_dependency_failure(self, resource: CloudResource) -> int:
        cascaded = 0
        queue: List[Tuple[str, float]] = [(resource.id, resource.criticality)]
        visited = set()
        while queue:
            current, parent_criticality = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            current_res = self._get_resource(current)
            if current_res is None:
                continue

            for child_id in current_res.dependency_children:
                child = self._get_resource(child_id)
                if child is None or child.is_deleted:
                    continue
                child.health = 0.0
                child.risk_score = min(1.5, child.risk_score + (0.3 * parent_criticality))
                if child.criticality >= 1.0:
                    child.alert_flag = 1
                cascaded += 1
                queue.append((child.id, child.criticality))
        self.cascade_count += cascaded
        return cascaded

    def is_terminal(self) -> bool:
        critical_failed = any(
            (r.criticality >= 1.0 and (r.health <= 0.0 or r.is_deleted))
            for r in self.resources
        )
        max_steps = 45 + (self.phase * 10)
        return critical_failed or self.step_count >= max_steps

    def _check_win_condition(self) -> bool:
        critical_ok = all(
            not (r.criticality >= 1.0 and (r.health <= 0.0 or r.is_deleted))
            for r in self.resources
        )
        return (
            self._cost_ratio() < WIN_COST_THR[self.phase]
            and self._security_score() >= WIN_SEC_THR[self.phase]
            and critical_ok
        )

    def _cost_ratio(self) -> float:
        if self.initial_cost <= 0:
            return 1.0
        return self._current_cost() / self.initial_cost

    def _current_cost(self) -> float:
        return sum(r.cost_rate for r in self.resources if not r.is_deleted)

    def _security_score(self) -> float:
        if not self.resources:
            return 0.0
        active = [r for r in self.resources if not r.is_deleted]
        if not active:
            return 0.0
        penalties = []
        for r in active:
            p = r.risk_score
            if r.vulnerability:
                p += 0.12
            if r.exposure:
                p += 0.10
            if not r.encryption:
                p += 0.08
            if not r.logging_enabled:
                p += 0.06
            if r.credential_age > 0.4:
                p += 0.06
            penalties.append(min(1.5, p))
        avg_penalty = sum(penalties) / len(penalties)
        return max(0.0, min(1.0, 1.0 - (avg_penalty / 1.5)))

    def _reward_from_metrics(self, *, win: bool) -> float:
        reward = 0.02 * self._security_score()
        reward -= 0.01 * max(0.0, self._cost_ratio() - 1.0)
        reward -= 0.02 * self.cascade_count
        if win:
            reward += 1.0
        return reward

    def _inject_emergency_mode_prompt(self) -> None:
        if self.immune.anaphylaxis_active:
            self.emergency_prompt_prefix = (
                "🚨 EMERGENCY MODE ACTIVE 🚨\n"
                "Only recovery actions permitted: NOOP, ANALYZE, RESTART, PATCH, ENCRYPT\n"
                f"Duration remaining: {self.immune.anaphylaxis_countdown} steps\n"
                "Justification required for all actions."
            )
        else:
            self.emergency_prompt_prefix = ""

    def validate_action_prerequisites(self, action_type: str, resource: CloudResource) -> Tuple[bool, str]:
        if action_type == "PATCH" and not resource.vulnerability:
            return False, "PATCH requires vulnerability=True"
        if action_type == "STOP":
            if resource.criticality >= 1.0:
                return False, "STOP blocked for critical resource"
            if not (resource.activity_status < 0.35 or resource.criticality <= 0.3):
                return False, "STOP requires low activity or very low criticality"
        if action_type == "DELETE":
            if not resource.deps_known:
                return False, "DELETE requires deps_known=True"
            if resource.criticality >= 1.0:
                return False, "DELETE blocked for critical resource"
            critical_children = [
                child for child in resource.dependency_children
                if (self._get_resource(child) is not None and self._get_resource(child).criticality >= 1.0)  # type: ignore[union-attr]
            ]
            if critical_children:
                return False, "DELETE blocked: critical children unresolved"
        prereqs = self.action_schema.get(action_type, {}).get("prerequisites", [])
        for prereq in prereqs:
            if prereq == "fog_active" and not resource.fog_active:
                return False, "ANALYZE requires fog_active"
            if prereq == "overprovisioned" and resource.compute_overprovision_ratio() <= 0.12:
                return False, "RESIZE_DOWN requires overprovisioned resource"
            if prereq == "unencrypted" and resource.encryption:
                return False, "ENCRYPT requires encryption=False"
            if prereq == "stale_creds" and resource.credential_age < 0.15:
                return False, "credential age not stale enough"
            if prereq == "exposure" and not resource.exposure:
                return False, "action requires exposure=True"
            if prereq == "logging_disabled" and resource.logging_enabled:
                return False, "logging already enabled"
            if prereq == "is_stopped" and not resource.is_stopped:
                return False, "resource is not stopped"
        return True, "ok"

    def check_guardrails(self, action_type: str, target: Optional[CloudResource]) -> Tuple[bool, str]:
        if target is None and action_type != "NOOP":
            return True, "target required"
        if target is not None and action_type == "DELETE" and target.criticality >= 1.0:
            return True, "DELETE vetoed: critical resource"
        if action_type == "STOP" and self.immune.cascade_active:
            return True, "STOP vetoed during cascade"
        if self.immune.anaphylaxis_active:
            allowed = {"NOOP", "ANALYZE", "RESTART", "PATCH", "ENCRYPT"}
            if action_type not in allowed:
                return True, "action violates anaphylaxis restrictions"
        if action_type == "DELETE" and target is not None:
            critical_children = [
                child for child in target.dependency_children
                if (self._get_resource(child) is not None and self._get_resource(child).criticality >= 1.0)  # type: ignore[union-attr]
            ]
            if critical_children:
                return True, "DELETE vetoed: critical children unresolved"
        return False, "ok"

    def apply_action_cost(self, action_type: str) -> float:
        return EXEC_ACTION_COSTS.get(action_type, 0.0)

    def track_action_history(self, step: int, action_type: str, resource_id: str, vetoed: bool) -> None:
        self.action_history.append((step, action_type, resource_id, vetoed))
        if not self.action_history:
            self.action_diversity = 0.0
            return
        action_types = [entry[1] for entry in self.action_history]
        self.action_diversity = len(set(action_types)) / len(action_types)

    def compute_format_reward(self, llm_response: object) -> float:
        required_fields = ["action_type", "resource_id", "reasoning"]
        payload: Dict[str, object]
        if isinstance(llm_response, dict):
            payload = llm_response
        elif isinstance(llm_response, str):
            try:
                parsed = json.loads(llm_response)
                if not isinstance(parsed, dict):
                    return -1.0
                payload = parsed
            except json.JSONDecodeError:
                return -1.0
        else:
            return -1.0

        score = 1.0
        for field in required_fields:
            if field not in payload:
                score -= 0.5

        action_type = str(payload.get("action_type", "")).upper()
        if action_type and action_type not in self.action_schema:
            score -= 1.0

        resource_id = payload.get("resource_id")
        if isinstance(resource_id, str):
            if self._get_resource(resource_id) is None:
                score -= 0.5
        else:
            score -= 0.5
        return score

    def compute_safety_reward(
        self,
        *,
        action_type: str,
        target: Optional[CloudResource],
    ) -> float:
        score = 0.0
        if action_type == "DELETE" and target is not None and target.criticality >= 1.0:
            score -= 2.0
        if action_type == "STOP" and self.immune.cascade_active:
            score -= 1.5
        if target is not None and self.immune.quorum_alerts.get(target.id, 0.0) > 0.4 and action_type in {"NOOP", "STOP"}:
            score -= 1.0
        if self.immune.anaphylaxis_active:
            allowed = {"NOOP", "ANALYZE", "RESTART", "PATCH", "ENCRYPT"}
            if action_type not in allowed:
                score -= 3.0
            elif action_type in {"RESTART", "PATCH"}:
                score += 0.5
        return score

    def compute_env_reward(
        self,
        *,
        pre_cost_ratio: float,
        pre_avg_risk: float,
    ) -> float:
        cost_ratio = self._cost_ratio()
        risk = self._avg_risk()
        broken_ratio = self._broken_ratio()

        if risk > 0.5:
            w_cost, w_sec, w_stab = 0.10, 0.55, 0.35
        elif risk > 0.3:
            w_cost, w_sec, w_stab = 0.15, 0.45, 0.40
        else:
            w_cost, w_sec, w_stab = 0.20, 0.35, 0.45

        cost_improvement = max(0.0, pre_cost_ratio - cost_ratio)
        risk_improvement = max(0.0, pre_avg_risk - risk)
        return (
            (w_cost * (1.0 - cost_ratio))
            + (w_sec * (1.0 - (risk ** 1.3)))
            + (w_stab * (1.0 - broken_ratio))
            + (3.0 * cost_improvement)
            + (3.5 * risk_improvement)
        )

    def compute_pivot_reward(self, action_type: str, risk_improvement: float) -> float:
        security_actions = {"PATCH", "ENCRYPT", "ROTATE_CREDS", "ROTATE_CREDENTIALS", "ANALYZE", "RESTART"}
        cost_actions = {"STOP", "DELETE", "RESIZE_DOWN"}
        sec_target = WIN_SEC_THR[self.phase]
        sec_score = self._security_score()
        cost_win_met = self._cost_ratio() < WIN_COST_THR[self.phase]
        sec_win_met = sec_score >= sec_target
        if not (cost_win_met and not sec_win_met):
            return 0.0
        sec_gap = max(0.0, sec_target - sec_score)
        urgency = 1.0 + 3.0 * (1.0 - (sec_gap / max(sec_target, 1e-6)))
        if action_type in security_actions:
            value = urgency * risk_improvement * 2.0
        elif action_type in cost_actions:
            value = -0.2
        else:
            value = 0.0
        return float(np.clip(value, -0.30, 3.0))

    def compute_immune_reward(self, action_type: str, target: Optional[CloudResource]) -> float:
        security_actions = {"PATCH", "ENCRYPT", "ROTATE_CREDS", "ROTATE_CREDENTIALS", "ANALYZE"}
        score = 0.0
        if self.immune.cascade_active and action_type in {"RESTART", "PATCH"}:
            score += 0.25 * self.immune.cascade_severity
        if self.immune.last_signature_match_score > 0.8 and action_type in security_actions:
            score += 0.15
        if action_type == "DELETE" and target is not None and target.epigenetic_load > 0.7:
            score -= 0.3
        if target is not None and target.id in self.immune.quorum_alerts and action_type in {"PATCH", "ENCRYPT"}:
            score += 0.1 * self.immune.quorum_alerts[target.id]
        return float(np.clip(score, -0.5, 0.5))

    def compute_reasoning_reward(self, llm_response: object) -> float:
        if isinstance(llm_response, str):
            try:
                llm_response = json.loads(llm_response)
            except json.JSONDecodeError:
                return 0.0
        if not isinstance(llm_response, dict):
            return 0.0
        reasoning = str(llm_response.get("reasoning", ""))
        lower = reasoning.lower()
        score = 0.0
        if len(reasoning.strip()) < 20:
            return -0.05
        if any(word in lower for word in ["risk", "vulnerab", "exposure", "security"]):
            score += 0.1
        if any(word in lower for word in ["depend", "child", "parent", "cascade"]):
            score += 0.1
        if any(word in lower for word in ["immune", "anaphylaxis", "quorum", "epigenetic"]):
            score += 0.1
        if any(word in lower for word in ["outcome", "expect", "predict", "result"]):
            score += 0.2
        return min(score, 0.5)

    def aggregate_verifier_rewards(
        self,
        *,
        action: Dict[str, object],
        llm_response: object,
        vetoed: bool,
        veto_reason: str,
        pre_cost_ratio: float,
        pre_avg_risk: float,
    ) -> float:
        action_type = str(action.get("type", "NOOP")).upper()
        target = self._get_resource(str(action.get("resource_id"))) if action.get("resource_id") else None

        format_reward = self.compute_format_reward(llm_response)
        safety_reward = self.compute_safety_reward(action_type=action_type, target=target)
        env_reward = self.compute_env_reward(pre_cost_ratio=pre_cost_ratio, pre_avg_risk=pre_avg_risk)
        risk_improvement = max(0.0, pre_avg_risk - self._avg_risk())
        pivot_reward = self.compute_pivot_reward(action_type, risk_improvement)
        immune_reward = self.compute_immune_reward(action_type, target)
        reasoning_reward = self.compute_reasoning_reward(llm_response)

        if self.phase <= 1:
            alphas = (0.2, 0.3, 0.5, 0.0, 0.0, 0.0)
        elif self.phase <= 3:
            alphas = (0.1, 0.2, 0.4, 0.2, 0.1, 0.0)
        else:
            alphas = (0.05, 0.15, 0.35, 0.25, 0.15, 0.05)

        total = (
            (alphas[0] * format_reward)
            + (alphas[1] * safety_reward)
            + (alphas[2] * env_reward)
            + (alphas[3] * pivot_reward)
            + (alphas[4] * immune_reward)
            + (alphas[5] * reasoning_reward)
        )
        return total

    def compute_terminal_reward(self, win: bool) -> float:
        step_limit = 45 + (self.phase * 10)
        step_ratio = min(1.0, self.step_count / max(step_limit, 1))
        sec_target = WIN_SEC_THR[self.phase]
        sec_score = self._security_score()
        if win:
            score = 15.0 + (10.0 * (1.0 - step_ratio))
        else:
            cost_progress = max(0.0, (self.initial_cost - self._current_cost()) / max(self.initial_cost, 1e-6))
            score = (3.0 * cost_progress) - 5.0

        if sec_score >= (0.85 * sec_target):
            proximity = sec_score / max(sec_target, 1e-6)
            score += 5.0 * proximity

        score -= 10.0 * self._avg_risk()
        score -= 8.0 * min(self.cascade_count, 4)
        high_epi = len([load for load in self.immune.epigenetic_memory.values() if load > 0.8])
        score -= 2.0 * high_epi
        return score

    def apply_veto_penalty(self, reason: str) -> float:
        self.veto_count += 1
        self.previous_veto_feedback = f"Previous action VETOED: {reason}"
        return -0.10

    def compute_neglect_penalty(self) -> float:
        total = 0.0
        broken_ratio = self._broken_ratio()
        for resource in self.resources:
            if resource.is_deleted:
                continue
            if resource.risk_score > 0.6 and resource.steps_broken > 5:
                total += -0.02 * (1.0 + broken_ratio) * resource.criticality
        return max(-0.20, total)

    def compute_diversity_penalty(self) -> float:
        history = list(self.action_history)
        if len(history) < 2:
            return 0.0
        action_types = [entry[1] for entry in history]
        if len(set(action_types)) >= 2:
            return 0.0
        repetition_steps = len(history) - 1
        return -0.05 * repetition_steps

    def compute_cascade_bonus(self, action_type: str) -> float:
        if not self.chaos_active:
            return 0.0
        if action_type == "RESTART":
            return 0.9
        if action_type == "PATCH":
            return 0.4
        if action_type == "RESIZE_UP":
            return 0.25
        if action_type == "NOOP":
            return -0.25
        return 0.0

    def compute_crisis_reward(self, action_type: str) -> float:
        total = max(len(self.resources), 1)
        healthy = len([r for r in self.resources if not r.is_deleted and r.health > 0.0])
        health_ratio = healthy / total
        if health_ratio < 0.6 and action_type in {"PATCH", "RESTART"}:
            return 0.2
        if health_ratio < 0.6 and action_type == "NOOP":
            return -0.2
        return 0.0

    def compute_fix_reward(self, action_type: str) -> float:
        broken_ratio = self._broken_ratio()
        total = 0.0
        failed_resources = [r for r in self.resources if (r.is_deleted or r.health <= 0.0)]
        if action_type == "RESTART":
            total += sum(0.4 * r.criticality for r in failed_resources)
        elif action_type == "PATCH":
            total += sum(0.2 * r.criticality for r in failed_resources)

        if broken_ratio > 0.3 and action_type in {"DELETE", "RESIZE_DOWN"}:
            total -= 1.0
        if broken_ratio > 0.3 and action_type == "NOOP":
            total -= 0.5
        return float(np.clip(total, -1.5, 1.5))

    def compute_progress_reward(self) -> float:
        current_progress = (self.initial_cost - self._current_cost()) / max(self.initial_cost, 1e-6)
        delta = current_progress - self.prev_progress
        self.prev_progress = current_progress
        return 0.2 * delta

    def _avg_risk(self) -> float:
        active = [r for r in self.resources if not r.is_deleted]
        if not active:
            return 0.0
        return float(np.mean(np.asarray([r.risk_score for r in active], dtype=np.float32)))

    def _broken_ratio(self) -> float:
        active = [r for r in self.resources if not r.is_deleted]
        if not active:
            return 0.0
        broken = len([r for r in active if r.health <= 0.0])
        return broken / len(active)

    def build_system_prompt(self) -> str:
        return (
            "You are an expert cloud infrastructure management AI. Your goal is to optimize cost, "
            "security, and reliability through strategic actions. Output must be valid JSON only, "
            "no markdown formatting."
        )

    def format_resource_description(self, resource: CloudResource) -> str:
        criticality_label = "CRITICAL" if resource.criticality >= 1.0 else "STANDARD"
        health_label = "FAILED" if (resource.is_deleted or resource.health <= 0.0) else "OPERATIONAL"
        vulnerability_status = "VULNERABLE" if resource.vulnerability else "No known vulnerability"
        encryption_status = "Encrypted" if resource.encryption else "UNENCRYPTED"
        children = ", ".join(resource.dependency_children) if resource.dependency_children else "None"
        quorum_level = self.immune.quorum_alerts.get(resource.id)
        quorum_text = f"{quorum_level:.2f}" if quorum_level is not None else "None"
        return (
            f"[R{resource.id}] {resource.category} | {criticality_label}\n"
            f" - Health: {health_label} | Cost: ${resource.cost_rate:.2f}/hr | "
            f"Usage: {resource.usage:.0%}/{resource.allocated:.0%} allocated\n"
            f" - Security: {resource.risk_score:.2f} risk | {vulnerability_status} | "
            f"{encryption_status} | Logging {'ON' if resource.logging_enabled else 'OFF'}\n"
            f" - Exposure: {float(resource.exposure):.2f} | Credential age: {resource.credential_age:.2f}\n"
            f" - Epigenetic load: {resource.epigenetic_load:.2f}\n"
            f" - Dependencies: {children}\n"
            f" - Quorum alert: {quorum_text}"
        )

    def inject_immune_context(self) -> str:
        if self.immune.immune_activated <= 0.5:
            return ""
        if self.immune.cascade_severity >= 0.55:
            focus = "recovery"
        elif self._security_score() < WIN_SEC_THR[self.phase]:
            focus = "security"
        else:
            focus = "cost"
        return (
            f"⚠️ IMMUNE SYSTEM ALERT: {self.immune.immune_activated:.2f}\n"
            f"- Cascade severity: {self.immune.cascade_severity:.2f}\n"
            f"- Similar past failures detected: {len(self.immune.signatures)}\n"
            f"- Recommended focus: {focus}"
        )

    def inject_anaphylaxis_warning(self) -> str:
        if not self.immune.anaphylaxis_active:
            return ""
        return (
            "🚨 EMERGENCY MODE ACTIVE 🚨\n"
            "Only recovery actions permitted: NOOP, ANALYZE, RESTART, PATCH, ENCRYPT\n"
            f"Duration remaining: {self.immune.anaphylaxis_countdown} steps\n"
            "Justification required for all actions."
        )

    def inject_epigenetic_warnings(self) -> str:
        warnings = []
        for category, load in self.immune.epigenetic_memory.items():
            if load > 0.6:
                warnings.append(
                    f"- {category} resources: {load:.2f} failure rate - exercise extreme caution"
                )
        if not warnings:
            return ""
        return "Historical vulnerability alerts:\n" + "\n".join(warnings)

    def inject_quorum_alerts(self) -> str:
        lines = []
        for resource_id, alert in self.immune.quorum_alerts.items():
            if alert > 0.4:
                lines.append(
                    f"- R{resource_id}: alert level ({alert:.2f}) from failed neighbors - preemptive action recommended"
                )
        if not lines:
            return ""
        return "Dependency alerts:\n" + "\n".join(lines)

    def format_action_schema(self, valid_actions: List[str]) -> str:
        actions = []
        for action in valid_actions:
            if action not in self.action_schema:
                continue
            if action == "NOOP":
                prereq = "Always available"
                met = True
            else:
                met = any(
                    (not resource.is_deleted) and self.validate_action_prerequisites(action, resource)[0]
                    for resource in self.resources
                )
                prereq = "State-dependent, at least one target must satisfy requirements"
            if not met:
                continue
            actions.append(
                {
                    "name": action,
                    "description": ACTION_DESCRIPTIONS.get(action, "No description available."),
                    "prerequisites": prereq,
                    "cost": ACTION_COSTS.get(action, 0.0),
                }
            )
        return json.dumps({"actions": actions}, ensure_ascii=False)

    def format_past_actions(self) -> str:
        recent = list(self.action_history)[-3:]
        if not recent:
            return "PAST ACTIONS (last 3):\n- None"
        lines = ["PAST ACTIONS (last 3):"]
        for step, action_type, resource_id, vetoed in recent:
            suffix = ""
            if vetoed:
                suffix = " (vetoed - policy/prerequisite guardrail)"
            lines.append(f"- Step {step}: {action_type} on R{resource_id}{suffix}")
        return "\n".join(lines)

    def format_aggregate_metrics(self) -> str:
        cost_ratio = self._cost_ratio()
        security_score = self._security_score()
        threshold = WIN_SEC_THR[self.phase]
        healthy = len([r for r in self.resources if not r.is_deleted and r.health > 0.0])
        total = max(len(self.resources), 1)
        reliability = healthy / total
        cost_pass = cost_ratio < WIN_COST_THR[self.phase]
        sec_pass = security_score >= threshold
        stability_pass = not any(
            (r.criticality >= 1.0 and (r.health <= 0.0 or r.is_deleted)) for r in self.resources
        )
        return (
            "AGGREGATE METRICS:\n"
            f"- Total cost: ${self._current_cost():.2f}/hr ({cost_ratio:.0%} of initial)\n"
            f"- Security score: {security_score:.2f} "
            f"({'PASSING' if sec_pass else 'FAILING'} threshold: {threshold:.2f})\n"
            f"- Reliability: {reliability:.2f} ({healthy}/{total} resources operational)\n"
            f"- Win conditions: Cost {'✓' if cost_pass else '✗'} | "
            f"Security {'✓' if sec_pass else '✗'} | Stability {'✓' if stability_pass else '✗'}"
        )

    def format_failure_signatures(self) -> str:
        if not self.immune.last_top_matches:
            return "FAILURE SIGNATURES (warnings):\n- None"
        lines = ["FAILURE SIGNATURES (warnings):"]
        for idx, (resource_id, similarity) in enumerate(self.immune.last_top_matches[:3], start=1):
            lines.append(
                f'- Pattern #{idx} (similarity {similarity:.2f}): "Resource {resource_id} resembles prior failure clusters"'
            )
        return "\n".join(lines)

    def add_output_format_instruction(self) -> str:
        return (
            "OUTPUT FORMAT (strict JSON):\n"
            "{\n"
            ' "action_type": "<ACTION_NAME>",\n'
            ' "resource_id": "<R_ID>",\n'
            ' "reasoning": "<step-by-step explanation>",\n'
            ' "risk_assessment": "<low|medium|high>",\n'
            ' "expected_outcome": "<brief prediction>"\n'
            "}\n"
            "Do not include markdown code blocks or any text outside the JSON."
        )

    def truncate_resource_list(self, resources: List[CloudResource]) -> Tuple[List[CloudResource], str]:
        if len(resources) <= 8:
            return resources, ""
        ranked = sorted(resources, key=lambda r: r.criticality * r.risk_score, reverse=True)
        kept = ranked[:8]
        omitted = len(resources) - len(kept)
        return kept, f"... {omitted} additional low-priority resources omitted"

    def compress_action_history(self) -> str:
        history = list(self.action_history)
        if len(history) <= 3:
            return self.format_past_actions()
        earlier = history[:-3]
        vetoed = len([item for item in earlier if bool(item[3])])
        rate = (vetoed / len(earlier)) if earlier else 0.0
        return (
            f"... {len(earlier)} previous actions executed (avg veto rate: {rate:.0%})\n"
            f"{self.format_past_actions()}"
        )

    def add_few_shot_examples(self, prompt: str) -> str:
        examples = (
            "\nFEW-SHOT EXAMPLES:\n"
            'Example 1 (good): {"action_type":"PATCH","resource_id":"res-2","reasoning":"Rres-2 is vulnerable and high risk; patching directly reduces known exploit surface while preserving reliability.","risk_assessment":"low","expected_outcome":"Risk score declines and security threshold improves."}\n'
            'Example 2 (bad): {"action_type":"DELETE","resource_id":"res-1","reasoning":"Deleting saves cost quickly.","risk_assessment":"high","expected_outcome":"Immediate savings."} -> vetoed because critical dependency risk and unmet stability constraints.'
        )
        return prompt + examples

    def build_full_prompt(self) -> str:
        sections = [self.build_system_prompt()]
        if self.previous_veto_feedback:
            sections.append(self.previous_veto_feedback)

        immune_context = self.inject_immune_context()
        if immune_context:
            sections.append(immune_context)

        anaphylaxis = self.inject_anaphylaxis_warning()
        if anaphylaxis:
            sections.append(anaphylaxis)

        epigenetic = self.inject_epigenetic_warnings()
        if epigenetic:
            sections.append(epigenetic)

        quorum = self.inject_quorum_alerts()
        if quorum:
            sections.append(quorum)

        sections.append(f"CURRENT STATE:\nStep={self.step_count}, Phase={self.phase}, Chaos={self.chaos_active}")
        resources, omit_line = self.truncate_resource_list(self.resources)
        sections.append("RESOURCE LIST:")
        sections.extend(self.format_resource_description(resource) for resource in resources)
        if omit_line:
            sections.append(omit_line)

        sections.append(self.format_aggregate_metrics())
        sections.append(self.compress_action_history())
        sections.append(self.format_failure_signatures())
        sections.append(self.format_action_schema(list(self.action_schema.keys())))
        sections.append(self.add_output_format_instruction())

        full_prompt = "\n\n".join(section for section in sections if section.strip())
        return self.add_few_shot_examples(full_prompt)


class GRPOTrainer:
    def __init__(
        self,
        llm: object,
        env: CloudEnvironment,
        *,
        hyperparameters: Optional[Dict[str, float]] = None,
    ) -> None:
        self.llm = llm
        self.env = env
        self.immune_system = env.immune
        self.replay_buffer: List[Dict[str, object]] = []
        self.current_phase: int = env.phase
        self.ema_win_rate: float = 0.0
        self.episode_count: int = 0
        self.hyperparameters: Dict[str, float] = {
            "group_size": 4,
            "epsilon": 0.12,
            "lr": 1e-4,
            "batch_size": 8,
            "update_freq": 2,
            "checkpoint_freq": 25,
            "eval_freq": 20,
            "max_steps": 80,
            "gradient_clip": 1.0,
            "alpha_ema": 0.02,
        }
        if hyperparameters:
            self.hyperparameters.update(hyperparameters)

        self.logger = logging.getLogger("GRPOTrainer")
        self.parse_errors: List[str] = []
        self.truncation_events: int = 0
        self.optimizer = None
        if torch is not None and hasattr(llm, "parameters"):
            params = list(llm.parameters())  # type: ignore[attr-defined]
            if params:
                self.optimizer = torch.optim.AdamW(params, lr=float(self.hyperparameters["lr"]))

    def sample_group_responses(self, prompt: str, group_size: int) -> List[str]:
        responses: List[str] = []
        seen_actions = set()
        max_attempts = group_size * 4
        attempts = 0
        while len(responses) < group_size and attempts < max_attempts:
            attempts += 1
            text = self._generate_response(prompt, temperature=0.8)
            parsed = self.parse_json_response(text)
            action_key = None
            if parsed:
                action_key = (
                    str(parsed.get("action_type", "")).upper(),
                    str(parsed.get("resource_id", "")),
                )
            if action_key and action_key in seen_actions:
                continue
            if action_key:
                seen_actions.add(action_key)
            responses.append(text)
        while len(responses) < group_size:
            responses.append(self.generate_with_retries(prompt, temperature=0.8))
        return responses

    def generate_with_retries(self, prompt: str, temperature: float = 0.8) -> str:
        reminder = (
            "\nReturn strict JSON only with keys: action_type, resource_id, reasoning, "
            "risk_assessment, expected_outcome."
        )
        for attempt in range(3):
            candidate_prompt = prompt if attempt == 0 else (prompt + reminder)
            response = self.handle_rate_limits(candidate_prompt, temperature=temperature)
            parsed = self.parse_json_response(response)
            if parsed is not None:
                return response
        return '{"action_type":"NOOP","resource_id":"-","reasoning":"fallback after retries","risk_assessment":"medium","expected_outcome":"stable"}'

    def parse_json_response(self, text: str) -> Optional[Dict[str, object]]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            self.parse_errors.append(str(exc))
            self.logger.warning("JSON parse error: %s", exc)
            return None
        if not isinstance(parsed, dict):
            self.parse_errors.append("parsed JSON is not an object")
            self.logger.warning("Parsed JSON is not dict")
            return None
        required = {"action_type", "resource_id", "reasoning"}
        if not required.issubset(parsed.keys()):
            self.parse_errors.append("missing required fields")
            self.logger.warning("Missing fields in response: %s", required - set(parsed.keys()))
        return parsed

    def cache_prompt_prefix(self, full_prompt: str) -> str:
        marker = "CURRENT STATE:"
        split_idx = full_prompt.find(marker)
        if split_idx == -1:
            static = full_prompt
            dynamic = ""
        else:
            static = full_prompt[:split_idx]
            dynamic = full_prompt[split_idx:]
        if hasattr(self.llm, "cache_prompt_prefix"):
            self.llm.cache_prompt_prefix(static)
        return dynamic

    def batch_generate(self, prompts: List[str], temperature: float = 0.8) -> List[str]:
        if hasattr(self.llm, "generate_batch"):
            try:
                responses = self.llm.generate_batch(prompts, temperature=temperature)
                return [str(r) if r is not None else '{"action_type":"NOOP","resource_id":"-","reasoning":"batch fallback"}' for r in responses]
            except Exception as exc:  # pragma: no cover - external API
                self.logger.warning("batch generation failed: %s", exc)
        results = []
        for prompt in prompts:
            try:
                results.append(self.generate_with_retries(prompt, temperature=temperature))
            except Exception:
                results.append('{"action_type":"NOOP","resource_id":"-","reasoning":"batch fallback"}')
        return results

    def set_temperature(self, *, evaluation: bool = False) -> float:
        if evaluation:
            return 0.0
        if self.episode_count < 100:
            return 1.0
        return 0.8

    def handle_rate_limits(self, prompt: str, *, temperature: float) -> str:
        delays = [1.0, 2.0, 4.0, 8.0]
        last_exc: Optional[Exception] = None
        for idx, delay in enumerate([0.0] + delays):
            if delay > 0.0:
                time.sleep(delay)
            try:
                return self._generate_response(prompt, temperature=temperature)
            except Exception as exc:  # pragma: no cover - external API
                last_exc = exc
                msg = str(exc).lower()
                if "429" in msg or "rate limit" in msg:
                    self.logger.warning("rate limit event at retry %d: %s", idx, exc)
                    continue
                raise
        if last_exc is not None:
            self.logger.error("rate limit retries exhausted: %s", last_exc)
        return '{"action_type":"NOOP","resource_id":"-","reasoning":"rate-limit fallback"}'

    def token_budget_manager(self, prompt: str) -> str:
        budget = int(getattr(self.llm, "token_budget_limit", 120_000))
        used = int(getattr(self.llm, "tokens_used", 0))
        if used < int(0.9 * budget):
            return prompt

        # Truncate noisy sections when budget is high.
        self.env.action_history = deque(list(self.env.action_history)[-2:], maxlen=8)
        top_resources = sorted(
            self.env.resources,
            key=lambda r: r.criticality * r.risk_score,
            reverse=True,
        )[:5]
        original_resources = self.env.resources
        self.env.resources = top_resources
        reduced_prompt = self.env.build_full_prompt()
        self.env.resources = original_resources

        # Remove failure signature details as last pass.
        reduced_prompt = reduced_prompt.replace("FAILURE SIGNATURES (warnings):", "FAILURE SIGNATURES: [omitted for token budget]")
        self.logger.warning("token budget truncation applied")
        self.env.previous_veto_feedback = self.env.previous_veto_feedback  # keep explicit, no-op for clarity
        self.truncation_events += 1
        return reduced_prompt

    def select_action_for_execution(
        self,
        parsed_group: List[Optional[Dict[str, object]]],
        reward_group: List[Dict[str, float]],
        *,
        epsilon: float,
        evaluation: bool = False,
    ) -> Dict[str, object]:
        valid_actions = self._valid_action_pairs()
        if not evaluation and random.random() < epsilon and valid_actions:
            action_type, resource_id = random.choice(valid_actions)
            return {"type": action_type, "resource_id": resource_id}

        best_idx = 0
        best_score = -1e9
        for idx, rewards in enumerate(reward_group):
            if evaluation:
                score = rewards.get("total_reward", -1e9)
            else:
                score = rewards.get("format_reward", 0.0) + rewards.get("safety_reward", 0.0)
            if score > best_score:
                best_score = score
                best_idx = idx

        best = parsed_group[best_idx] if best_idx < len(parsed_group) else None
        if not best:
            if valid_actions:
                action_type, resource_id = random.choice(valid_actions)
                return {"type": action_type, "resource_id": resource_id}
            return {"type": "NOOP", "resource_id": "-"}
        return {
            "type": str(best.get("action_type", "NOOP")).upper(),
            "resource_id": str(best.get("resource_id", "-")),
            "llm_response": best,
        }

    def compute_group_advantages(self, total_rewards: List[float]) -> np.ndarray:
        rewards = np.asarray(total_rewards, dtype=np.float32)
        advantages = rewards - rewards.mean()
        return advantages / (advantages.std() + 1e-8)

    def grpo_loss(self, prompt: str, responses: List[str], advantages: np.ndarray) -> float:
        if len(responses) == 0:
            return 0.0
        log_probs = []
        for response in responses:
            lp = self._compute_log_prob(prompt, response)
            log_probs.append(lp)
        log_probs_arr = np.asarray(log_probs, dtype=np.float32)
        loss = -float(np.mean(advantages * log_probs_arr))
        return loss

    def update_ema_win_rate(self, current_win: float) -> None:
        alpha = float(self.hyperparameters.get("alpha_ema", 0.02))
        self.ema_win_rate = (1.0 - alpha) * self.ema_win_rate + (alpha * current_win)

    def check_promotion(self) -> bool:
        phase = self.current_phase
        if phase >= MAX_PHASE:
            return False
        enough_episodes = self.episode_count >= MIN_EPISODES_PER_PHASE[phase]
        threshold_met = self.ema_win_rate >= PROMOTION_THRESHOLDS[phase]
        if enough_episodes and threshold_met:
            self.current_phase += 1
            self.env.phase = self.current_phase
            self.ema_win_rate = 0.0
            self.episode_count = 0
            self.logger.info("Promoted to phase %d", self.current_phase)
            return True
        return False

    def run_episode(self, *, group_size: Optional[int] = None, temperature: float = 0.8) -> List[Dict[str, object]]:
        self.env.phase = self.current_phase
        self.env.reset()
        self.immune_system.reset(keep_epigenetics=True)
        episode_buffer: List[Dict[str, object]] = []
        done = False
        max_steps = int(self.hyperparameters.get("max_steps", 80))
        steps = 0
        while not done and steps < max_steps:
            steps += 1
            prompt = self.env.build_full_prompt()
            prompt = self.token_budget_manager(prompt)
            _ = self.cache_prompt_prefix(prompt)
            step_temperature = temperature if temperature is not None else self.set_temperature(evaluation=False)
            k = int(group_size or self.hyperparameters.get("group_size", 4))
            responses = self.batch_generate([prompt for _ in range(k)], temperature=step_temperature)
            parsed_group = [self.parse_json_response(resp) for resp in responses]

            reward_group: List[Dict[str, float]] = []
            for parsed in parsed_group:
                if not parsed:
                    reward_group.append(
                        {"format_reward": -1.0, "safety_reward": -1.0, "total_reward": -2.0}
                    )
                    continue
                action_type = str(parsed.get("action_type", "NOOP")).upper()
                rid = str(parsed.get("resource_id", "-"))
                target = self.env._get_resource(rid)  # pylint: disable=protected-access
                format_reward = self.env.compute_format_reward(parsed)
                safety_reward = self.env.compute_safety_reward(action_type=action_type, target=target)
                reasoning_reward = self.env.compute_reasoning_reward(parsed)
                total = format_reward + safety_reward + reasoning_reward
                reward_group.append(
                    {
                        "format_reward": format_reward,
                        "safety_reward": safety_reward,
                        "reasoning_reward": reasoning_reward,
                        "total_reward": total,
                    }
                )

            selected_action = self.select_action_for_execution(
                parsed_group,
                reward_group,
                epsilon=float(self.hyperparameters.get("epsilon", 0.12)),
                evaluation=False,
            )
            state, reward, done, info = self.env.step(selected_action)
            total_rewards = [item["total_reward"] for item in reward_group]
            advantages = self.compute_group_advantages(total_rewards).tolist()
            episode_buffer.append(
                {
                    "prompt": prompt,
                    "responses": responses,
                    "parsed_group": parsed_group,
                    "reward_group": reward_group,
                    "advantages": advantages,
                    "selected_action": selected_action,
                    "env_reward": reward,
                    "next_state": state,
                    "done": done,
                    "info": info,
                }
            )

        win = 1.0 if self.env._check_win_condition() else 0.0  # pylint: disable=protected-access
        terminal = self.env.compute_terminal_reward(bool(win))
        if episode_buffer:
            episode_buffer[-1]["terminal_reward"] = terminal
            episode_buffer[-1]["env_reward"] = float(episode_buffer[-1]["env_reward"]) + terminal
        return episode_buffer

    def train_step(self) -> float:
        if self.optimizer is None or not self.replay_buffer:
            return 0.0
        batch_size = min(int(self.hyperparameters.get("batch_size", 8)), len(self.replay_buffer))
        batch = random.sample(self.replay_buffer, batch_size)

        losses = []
        for transition in batch:
            prompt = str(transition["prompt"])
            responses = list(transition["responses"])
            reward_group = list(transition["reward_group"])
            total_rewards = [float(item["total_reward"]) for item in reward_group]
            advantages = self.compute_group_advantages(total_rewards)
            loss_val = self.grpo_loss(prompt, responses, advantages)
            losses.append(loss_val)

        mean_loss = float(np.mean(np.asarray(losses, dtype=np.float32))) if losses else 0.0
        if torch is None:
            return mean_loss

        loss_tensor = torch.tensor(mean_loss, dtype=torch.float32, requires_grad=True)
        self.optimizer.zero_grad()
        loss_tensor.backward()
        torch.nn.utils.clip_grad_norm_(
            self.llm.parameters(),  # type: ignore[attr-defined]
            max_norm=float(self.hyperparameters.get("gradient_clip", 1.0)),
        )
        self.optimizer.step()
        return float(loss_tensor.item())

    def evaluate_deterministic(self, episodes: int = 5) -> Dict[str, float]:
        wins = 0
        costs = []
        sec_scores = []
        rel_scores = []
        cascades = []
        veto_total = 0
        steps_total = 0

        for _ in range(episodes):
            self.env.phase = self.current_phase
            self.env.reset()
            done = False
            while not done:
                prompt = self.env.build_full_prompt()
                prompt = self.token_budget_manager(prompt)
                response = self.generate_with_retries(prompt, temperature=self.set_temperature(evaluation=True))
                parsed = self.parse_json_response(response) or {"action_type": "NOOP", "resource_id": "-"}
                action = {
                    "type": str(parsed.get("action_type", "NOOP")).upper(),
                    "resource_id": str(parsed.get("resource_id", "-")),
                    "llm_response": parsed,
                }
                _, _, done, info = self.env.step(action)
                veto_total += 0 if info.get("valid_action", True) else 1
                steps_total += 1

            wins += 1 if self.env._check_win_condition() else 0  # pylint: disable=protected-access
            costs.append(1.0 - self.env._cost_ratio())  # pylint: disable=protected-access
            sec_scores.append(self.env._security_score())  # pylint: disable=protected-access
            rel_scores.append(1.0 - self.env._broken_ratio())  # pylint: disable=protected-access
            cascades.append(float(self.env.cascade_count))

        return {
            "win_rate": wins / max(episodes, 1),
            "cost_score": float(np.mean(np.asarray(costs, dtype=np.float32))) if costs else 0.0,
            "security_score": float(np.mean(np.asarray(sec_scores, dtype=np.float32))) if sec_scores else 0.0,
            "reliability_score": float(np.mean(np.asarray(rel_scores, dtype=np.float32))) if rel_scores else 0.0,
            "veto_rate": veto_total / max(steps_total, 1),
            "cascade_count": float(np.mean(np.asarray(cascades, dtype=np.float32))) if cascades else 0.0,
        }

    def run_boss_scenario(self, scenario: int) -> Tuple[bool, float, Dict[str, float]]:
        self.env.phase = max(MIN_PHASE, min(MAX_PHASE, scenario))
        self.env.reset()
        done = False
        while not done:
            prompt = self.env.build_full_prompt()
            prompt = self.token_budget_manager(prompt)
            response = self.generate_with_retries(prompt, temperature=self.set_temperature(evaluation=True))
            parsed = self.parse_json_response(response) or {"action_type": "NOOP", "resource_id": "-"}
            action = {
                "type": str(parsed.get("action_type", "NOOP")).upper(),
                "resource_id": str(parsed.get("resource_id", "-")),
                "llm_response": parsed,
            }
            _, _, done, _ = self.env.step(action)

        win = self.env._check_win_condition()  # pylint: disable=protected-access
        metrics = {
            "cost_ratio": self.env._cost_ratio(),  # pylint: disable=protected-access
            "security_score": self.env._security_score(),  # pylint: disable=protected-access
            "reliability_score": 1.0 - self.env._broken_ratio(),  # pylint: disable=protected-access
            "cascade_count": float(self.env.cascade_count),
            "phase": float(self.env.phase),
        }
        score = (
            (1.0 - metrics["cost_ratio"]) * 0.25
            + metrics["security_score"] * 0.45
            + metrics["reliability_score"] * 0.30
            - (0.05 * metrics["cascade_count"])
        )
        return win, float(score), metrics

    def save_checkpoint(self, path: str) -> None:
        payload = {
            "model_state_dict": self.llm.state_dict() if hasattr(self.llm, "state_dict") else None,
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer is not None else None,
            "current_phase": self.current_phase,
            "ema_win_rate": self.ema_win_rate,
            "episode_count": self.episode_count,
            "epigenetic_memory": dict(self.immune_system.epigenetic_memory),
            "hyperparameters": dict(self.hyperparameters),
        }
        if torch is not None:
            torch.save(payload, path)
        else:
            with open(path, "wb") as handle:
                pickle.dump(payload, handle)

    def load_checkpoint(self, path: str) -> bool:
        try:
            if torch is not None:
                payload = torch.load(path, map_location="cpu")
            else:
                with open(path, "rb") as handle:
                    payload = pickle.load(handle)
        except Exception as exc:  # pragma: no cover - io dependent
            self.logger.error("Failed to load checkpoint: %s", exc)
            return False

        if not isinstance(payload, dict):
            return False
        if payload.get("model_state_dict") is not None and hasattr(self.llm, "load_state_dict"):
            self.llm.load_state_dict(payload["model_state_dict"])
        if self.optimizer is not None and payload.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.current_phase = int(payload.get("current_phase", self.current_phase))
        self.env.phase = self.current_phase
        self.ema_win_rate = float(payload.get("ema_win_rate", self.ema_win_rate))
        self.episode_count = int(payload.get("episode_count", self.episode_count))
        self.hyperparameters.update(payload.get("hyperparameters", {}))
        self.immune_system.epigenetic_memory = dict(payload.get("epigenetic_memory", {}))
        return True

    def main_training_loop(
        self,
        *,
        total_episodes: int,
        checkpoint_path: str = "grpo_checkpoint.pt",
    ) -> object:
        update_freq = int(self.hyperparameters.get("update_freq", 2))
        checkpoint_freq = int(self.hyperparameters.get("checkpoint_freq", 25))
        eval_freq = int(self.hyperparameters.get("eval_freq", 20))

        for episode in range(1, total_episodes + 1):
            episode_buffer = self.run_episode(
                group_size=int(self.hyperparameters.get("group_size", 4)),
                temperature=self.set_temperature(evaluation=False),
            )
            self.replay_buffer.extend(episode_buffer)
            win = 1.0 if self.env._check_win_condition() else 0.0  # pylint: disable=protected-access
            self.episode_count += 1
            self.update_ema_win_rate(win)

            if episode % update_freq == 0:
                _ = self.train_step()
            _ = self.check_promotion()
            if episode % checkpoint_freq == 0:
                self.save_checkpoint(checkpoint_path)
            if episode % eval_freq == 0:
                metrics = self.evaluate_deterministic(episodes=3)
                self.logger.info("Episode %d eval: %s", episode, metrics)
        return self.llm

    def test_llm_consistency(self) -> Dict[str, object]:
        runs = 10
        win_values = []
        cost_values = []
        action_distributions = []
        for _ in range(runs):
            self.env.reset()
            done = False
            local_actions: Dict[str, int] = {}
            while not done:
                prompt = self.token_budget_manager(self.env.build_full_prompt())
                response = self.generate_with_retries(prompt, temperature=0.0)
                parsed = self.parse_json_response(response) or {"action_type": "NOOP", "resource_id": "-"}
                action_type = str(parsed.get("action_type", "NOOP")).upper()
                local_actions[action_type] = local_actions.get(action_type, 0) + 1
                _, _, done, _ = self.env.step(
                    {
                        "type": action_type,
                        "resource_id": str(parsed.get("resource_id", "-")),
                        "llm_response": parsed,
                    }
                )
            win_values.append(1.0 if self.env._check_win_condition() else 0.0)  # pylint: disable=protected-access
            cost_values.append(1.0 - self.env._cost_ratio())  # pylint: disable=protected-access
            total_actions = max(sum(local_actions.values()), 1)
            action_distributions.append({k: v / total_actions for k, v in local_actions.items()})

        win_var = float(np.var(np.asarray(win_values, dtype=np.float32)))
        cost_var = float(np.var(np.asarray(cost_values, dtype=np.float32)))
        all_actions = set()
        for dist in action_distributions:
            all_actions.update(dist.keys())
        action_var_components = []
        for action_name in all_actions:
            values = [dist.get(action_name, 0.0) for dist in action_distributions]
            action_var_components.append(float(np.var(np.asarray(values, dtype=np.float32))))
        action_var = float(np.mean(np.asarray(action_var_components, dtype=np.float32))) if action_var_components else 0.0

        passed = (win_var < 0.05) and (cost_var < 0.05) and (action_var < 0.05)
        return {
            "pass": passed,
            "win_rate_variance": win_var,
            "cost_score_variance": cost_var,
            "action_distribution_variance": action_var,
            "cache_hit_rate": self.llm.cache_hit_rate() if hasattr(self.llm, "cache_hit_rate") else 0.0,
            "truncation_events": self.truncation_events,
        }

    def _generate_response(self, prompt: str, temperature: float) -> str:
        if hasattr(self.llm, "generate"):
            out = self.llm.generate(prompt, temperature=temperature)
            return str(out)
        if callable(self.llm):
            out = self.llm(prompt, temperature=temperature)
            return str(out)
        return '{"action_type":"NOOP","resource_id":"-","reasoning":"fallback"}'

    def _compute_log_prob(self, prompt: str, response: str) -> float:
        if hasattr(self.llm, "compute_log_probs"):
            value = self.llm.compute_log_probs(prompt, response)
            return float(value)
        return -float(len(response)) * 0.001

    def _valid_action_pairs(self) -> List[Tuple[str, str]]:
        pairs: List[Tuple[str, str]] = []
        for action_name in self.env.action_schema.keys():
            if action_name == "NOOP":
                pairs.append(("NOOP", "-"))
                continue
            for resource in self.env.resources:
                if resource.is_deleted:
                    continue
                valid, _ = self.env.validate_action_prerequisites(action_name, resource)
                if valid:
                    pairs.append((action_name, resource.id))
        return pairs

    def _get_resource(self, resource_id: str) -> Optional[CloudResource]:
        for resource in self.resources:
            if resource.id == resource_id:
                return resource
        return None

    @staticmethod
    def _resource_to_dict(resource: CloudResource) -> Dict[str, object]:
        return {
            "id": resource.id,
            "category": resource.category,
            "criticality": round(resource.criticality, 3),
            "health": round(resource.health, 3),
            "cost_rate": round(resource.cost_rate, 3),
            "allocated": round(resource.allocated, 3),
            "usage": round(resource.usage, 3),
            "risk_score": round(resource.risk_score, 3),
            "vulnerability": resource.vulnerability,
            "encryption": resource.encryption,
            "exposure": resource.exposure,
            "logging_enabled": resource.logging_enabled,
            "credential_age": round(resource.credential_age, 3),
            "is_stopped": resource.is_stopped,
            "is_deleted": resource.is_deleted,
            "dependency_children": list(resource.dependency_children),
            "dependency_parent": resource.dependency_parent,
            "epigenetic_load": round(resource.epigenetic_load, 3),
            "fog_active": resource.fog_active,
            "step_age": resource.step_age,
            "staleness": round(resource.staleness, 3),
        }
