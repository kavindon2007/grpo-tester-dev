from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cloud_arena.json_logger import JSONLogger

WIN_COST_THR: List[float] = [1.00, 0.96, 0.92, 0.88, 0.84, 0.80]
WIN_SEC_THR: List[float] = [0.58, 0.62, 0.66, 0.70, 0.74, 0.78]
MAX_PHASE = 5
MIN_PHASE = 0
MAX_RESOURCES = 10
RESOURCE_OBS_DIM = 12
GLOBAL_OBS_DIM = 4

ACTION_SCHEMA: Dict[str, Dict[str, object]] = {
    "NOOP": {"cost": 0.0, "description": "Wait and observe"},
    "ANALYZE": {"cost": -0.01, "description": "Reveal hidden details"},
    "PATCH": {"cost": -0.02, "description": "Patch known vulnerabilities"},
    "ENCRYPT": {"cost": -0.02, "description": "Enable encryption"},
    "ROTATE_CREDS": {"cost": -0.02, "description": "Rotate credentials"},
    "RESTART": {"cost": -0.02, "description": "Restart failed resource"},
    "RESIZE_DOWN": {"cost": -0.02, "description": "Reduce overprovisioned size"},
    "STOP": {"cost": -0.03, "description": "Stop non-critical resource"},
    "DELETE": {"cost": -0.05, "description": "Delete non-critical resource"},
}


@dataclass
class CloudResource:
    id: str
    category: str = "vm"
    criticality: float = 0.8
    health: float = 1.0
    cost_rate: float = 0.35
    allocated: float = 1.0
    usage: float = 0.42
    risk_score: float = 0.2
    vulnerability: bool = False
    encryption: bool = True
    exposure: bool = False
    logging_enabled: bool = True
    credential_age: float = 0.15
    is_stopped: bool = False
    is_deleted: bool = False
    dependency_children: List[str] = field(default_factory=list)
    dependency_parent: Optional[str] = None
    epigenetic_load: float = 0.0
    fog_active: bool = False
    staleness: float = 0.0
    steps_broken: int = 0
    alert_flag: int = 0
    deps_known: bool = True

    def compute_overprovision_ratio(self) -> float:
        return max(0.0, (self.allocated - self.usage) / max(self.allocated, 1e-6))

    def tick(self, rng: random.Random, fog_enabled: bool = False) -> None:
        if self.is_deleted:
            return
        self.credential_age = min(1.5, self.credential_age + 0.03)
        self.staleness = min(1.5, self.staleness + 0.02)
        if fog_enabled and rng.random() < 0.05:
            self.fog_active = True
        if rng.random() < 0.06:
            self.vulnerability = True
            self.risk_score = min(1.5, self.risk_score + 0.1)
        if rng.random() < 0.04:
            self.exposure = True
            self.risk_score = min(1.5, self.risk_score + 0.08)
        if self.health <= 0.0:
            self.steps_broken += 1
        else:
            self.steps_broken = 0

    def execute_analyze(self) -> bool:
        self.fog_active = False
        self.staleness = 0.0
        self.deps_known = True
        return True

    def execute_patch(self) -> bool:
        self.vulnerability = False
        self.risk_score = max(0.0, self.risk_score - 0.3)
        return True

    def execute_encrypt(self) -> bool:
        self.encryption = True
        self.risk_score = max(0.0, self.risk_score - 0.15)
        return True

    def execute_rotate_creds(self) -> bool:
        self.credential_age = 0.0
        self.risk_score = max(0.0, self.risk_score - 0.1)
        return True

    def execute_restart(self) -> bool:
        self.is_stopped = False
        self.health = 1.0
        self.steps_broken = 0
        self.alert_flag = 0
        return True

    def execute_resize_down(self) -> float:
        old_alloc = self.allocated
        new_alloc = max(self.usage + 0.10, 0.25)
        if new_alloc < self.allocated - 0.02:
            self.allocated = new_alloc
            self.cost_rate = new_alloc
            return old_alloc - new_alloc
        return 0.0

    def execute_stop(self) -> float:
        if self.is_stopped:
            return 0.0
        self.is_stopped = True
        return self.cost_rate * 0.95


@dataclass
class FailureSignature:
    state_embedding: np.ndarray
    resource_idx: int
    timestamp: int
    exposure_count: int = 1

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        score = float(np.dot(a, b) / (na * nb))
        return float(np.clip(score, -1.0, 1.0))


class ImmuneSystem:
    def __init__(self) -> None:
        self.signatures: deque[FailureSignature] = deque(maxlen=50)
        self.failure_history: deque[int] = deque(maxlen=3)
        self.activation_history: deque[int] = deque(maxlen=100)
        self.epigenetic_memory: Dict[str, float] = {}
        self.quorum_alerts: Dict[str, float] = {}
        self.cascade_active = False
        self.cascade_severity = 0.0
        self.anaphylaxis_active = False
        self.anaphylaxis_countdown = 0
        self.immune_activated = 0.0
        self.last_signature_match_score = 0.0

    def extract_state_features(self, resource: CloudResource, cost_ratio: float) -> np.ndarray:
        return np.asarray(
            [
                resource.health,
                resource.risk_score,
                resource.criticality,
                cost_ratio,
                resource.staleness,
                float(resource.exposure),
                float(resource.vulnerability),
                float(resource.encryption),
            ],
            dtype=np.float32,
        )

    def update(self, resources: List[CloudResource], step: int, cost_ratio: float) -> None:
        failed = [r for r in resources if (r.is_deleted or r.health <= 0.0)]
        self.failure_history.append(len(failed))
        total_failures = sum(self.failure_history)
        self.cascade_active = total_failures >= 3
        self.cascade_severity = min(total_failures / max(len(resources), 1), 1.0)

        best = 0.0
        for idx, resource in enumerate(resources):
            features = self.extract_state_features(resource, cost_ratio)
            if resource.is_deleted or resource.health <= 0.0:
                matched = False
                for sign in self.signatures:
                    sim = FailureSignature.cosine_similarity(sign.state_embedding, features)
                    if sim > 0.85:
                        sign.exposure_count += 1
                        sign.timestamp = step
                        matched = True
                        break
                if not matched:
                    self.signatures.append(FailureSignature(features, idx, step))
            for sign in self.signatures:
                best = max(best, FailureSignature.cosine_similarity(sign.state_embedding, features))

        self.last_signature_match_score = float(np.clip(best, 0.0, 1.0))
        self.immune_activated = (0.4 * self.last_signature_match_score) + (0.6 * self.cascade_severity)

        if self.cascade_severity > 0.6 and not self.anaphylaxis_active:
            self.anaphylaxis_active = True
            self.anaphylaxis_countdown = 5
        if self.anaphylaxis_active:
            self.anaphylaxis_countdown = max(0, self.anaphylaxis_countdown - 1)
            if self.anaphylaxis_countdown == 0:
                self.anaphylaxis_active = False

        for resource in resources:
            cat = resource.category
            self.epigenetic_memory.setdefault(cat, 0.0)
            if resource.is_deleted or resource.health <= 0.0:
                self.epigenetic_memory[cat] = min(1.0, self.epigenetic_memory[cat] + 0.15)
            self.epigenetic_memory[cat] = max(0.0, self.epigenetic_memory[cat] - 0.01)
            resource.epigenetic_load = self.epigenetic_memory[cat]

        for rid in list(self.quorum_alerts):
            self.quorum_alerts[rid] = max(0.0, self.quorum_alerts[rid] - 0.3)
            if self.quorum_alerts[rid] <= 0.01:
                del self.quorum_alerts[rid]
        by_id = {r.id: r for r in resources}
        for resource in failed:
            for child_id in resource.dependency_children:
                child = by_id.get(child_id)
                if child is None:
                    continue
                nearby_failures = 1 if child.health <= 0.0 else 0
                self.quorum_alerts[child_id] = max(
                    self.quorum_alerts.get(child_id, 0.0),
                    1.0 - math.exp(-nearby_failures * 0.5),
                )

    def reset(self, keep_epigenetics: bool = True) -> None:
        self.failure_history.clear()
        self.activation_history.clear()
        self.quorum_alerts = {}
        self.cascade_active = False
        self.cascade_severity = 0.0
        self.anaphylaxis_active = False
        self.anaphylaxis_countdown = 0
        self.immune_activated = 0.0
        self.last_signature_match_score = 0.0
        if not keep_epigenetics:
            self.epigenetic_memory.clear()


class AWSCostEnv:
    def __init__(self, phase: int = 0, seed: Optional[int] = None):
        self.phase = max(MIN_PHASE, min(MAX_PHASE, phase))
        self.rng = random.Random(seed)
        self.resources: List[CloudResource] = []
        self.immune = ImmuneSystem()
        self.step_count = 0
        self.total_cost = 0.0
        self.initial_cost = 0.0
        self.cascade_count = 0
        self.action_history: deque[Tuple[int, str, str, bool]] = deque(maxlen=8)
        self.previous_veto_feedback = ""
        self.veto_count = 0
        self.prev_progress = 0.0
        self.last_reward_components: Dict[str, float] = {"safety": 0.0, "env": 0.0, "terminal": 0.0}
        self.reset()
        self.json_logger: JSONLogger | None = None

    def reset(self) -> Dict[str, object]:
        self.step_count = 0
        self.total_cost = 0.0
        self.cascade_count = 0
        self.action_history.clear()
        self.previous_veto_feedback = ""
        resource_count = min(MAX_RESOURCES, 4 + int((self.phase / MAX_PHASE) * 6))
        self.resources = [self._make_resource(i) for i in range(resource_count)]
        self._assign_dependencies()
        self.initial_cost = self._current_cost()
        self.prev_progress = 0.0
        self.immune.reset(keep_epigenetics=True)
        return {"observation": self._get_obs(), "info": {"msg": "Episode reset"}}

    def _make_resource(self, idx: int) -> CloudResource:
        return CloudResource(
            id=f"res-{idx+1}",
            category=self.rng.choice(["vm", "db", "cache", "queue"]),
            criticality=round(self.rng.uniform(0.65, 1.25), 2),
            health=round(self.rng.uniform(0.85, 1.0), 2),
            cost_rate=round(self.rng.uniform(0.2, 0.9), 2),
            allocated=round(self.rng.uniform(0.6, 1.3), 2),
            usage=round(self.rng.uniform(0.2, 0.85), 2),
            risk_score=round(self.rng.uniform(0.08, 0.35), 2),
            vulnerability=self.rng.random() < 0.2,
            exposure=self.rng.random() < 0.12,
            encryption=self.rng.random() > 0.1,
            credential_age=round(self.rng.uniform(0.01, 0.35), 2),
        )

    def _assign_dependencies(self) -> None:
        for i in range(1, len(self.resources)):
            if self.rng.random() < 0.5:
                parent = self.resources[self.rng.randint(0, i - 1)]
                child = self.resources[i]
                child.dependency_parent = parent.id
                parent.dependency_children.append(child.id)

    def _resource(self, rid: str) -> Optional[CloudResource]:
        for r in self.resources:
            if r.id == rid:
                return r
        return None

    def _current_cost(self) -> float:
        return sum(r.cost_rate for r in self.resources if not r.is_deleted)

    def _cost_ratio(self) -> float:
        if self.initial_cost <= 0:
            return 1.0
        return self._current_cost() / self.initial_cost

    def _security_score(self) -> float:
        active = [r for r in self.resources if not r.is_deleted]
        if not active:
            return 0.0
        penalties = []
        for r in active:
            p = r.risk_score + (0.12 if r.vulnerability else 0.0) + (0.1 if r.exposure else 0.0)
            if not r.encryption:
                p += 0.08
            penalties.append(min(1.5, p))
        return max(0.0, min(1.0, 1.0 - (float(np.mean(np.asarray(penalties))) / 1.5)))

    def _broken_ratio(self) -> float:
        active = [r for r in self.resources if not r.is_deleted]
        if not active:
            return 0.0
        return len([r for r in active if r.health <= 0.0]) / len(active)

    def _progress_reward(self) -> float:
        progress = (self.initial_cost - self._current_cost()) / max(self.initial_cost, 1e-6)
        delta = progress - self.prev_progress
        self.prev_progress = progress
        return 0.2 * delta

    def validate_action(self, action_type: str, target: Optional[CloudResource]) -> Tuple[bool, str]:
        if action_type not in ACTION_SCHEMA:
            return False, "unknown action"
        if action_type == "NOOP":
            return True, "ok"
        if target is None:
            return False, "resource missing"
        if target.is_deleted:
            return False, "resource deleted"
        if action_type == "PATCH" and not target.vulnerability:
            return False, "PATCH requires vulnerability=True"
        if action_type == "STOP":
            if target.criticality >= 1.0:
                return False, "STOP blocked for critical resource"
            if not (target.usage < 0.35 or target.criticality <= 0.3):
                return False, "STOP requires low activity"
        if action_type == "DELETE":
            if not target.deps_known:
                return False, "DELETE requires deps_known=True"
            if target.criticality >= 1.0:
                return False, "DELETE blocked for critical resource"
            for child_id in target.dependency_children:
                child = self._resource(child_id)
                if child is not None and child.criticality >= 1.0:
                    return False, "DELETE blocked: critical children unresolved"
        return True, "ok"

    def _guardrail(self, action_type: str, target: Optional[CloudResource]) -> Tuple[bool, str]:
        if action_type == "DELETE" and target is not None and target.criticality >= 1.0:
            return True, "DELETE on critical resource"
        if action_type == "STOP" and self.immune.cascade_active:
            return True, "STOP during cascade"
        if self.immune.anaphylaxis_active and action_type not in {"NOOP", "ANALYZE", "RESTART", "PATCH", "ENCRYPT"}:
            return True, "anaphylaxis restrictions"
        if action_type == "DELETE" and target is not None:
            for child_id in target.dependency_children:
                child = self._resource(child_id)
                if child is not None and child.criticality >= 1.0:
                    return True, "critical children unresolved"
        return False, "ok"

    def _propagate_failure(self, root: CloudResource) -> int:
        cascaded = 0
        queue: List[Tuple[str, float]] = [(root.id, root.criticality)]
        visited = set()
        while queue:
            rid, parent_crit = queue.pop(0)
            if rid in visited:
                continue
            visited.add(rid)
            parent = self._resource(rid)
            if parent is None:
                continue
            for child_id in parent.dependency_children:
                child = self._resource(child_id)
                if child is None or child.is_deleted:
                    continue
                child.health = 0.0
                child.risk_score = min(1.5, child.risk_score + (0.3 * parent_crit))
                if child.criticality >= 1.0:
                    child.alert_flag = 1
                queue.append((child.id, child.criticality))
                cascaded += 1
        self.cascade_count += cascaded
        return cascaded

    def execute(self, action_type: str, target: Optional[CloudResource]) -> float:
        if action_type == "NOOP":
            return -0.01
        if target is None:
            return -0.2
        if action_type == "ANALYZE":
            target.execute_analyze()
            return 0.02
        if action_type == "PATCH":
            target.execute_patch()
            return 0.12
        if action_type == "ENCRYPT":
            target.execute_encrypt()
            return 0.08
        if action_type == "ROTATE_CREDS":
            target.execute_rotate_creds()
            return 0.08
        if action_type == "RESTART":
            target.execute_restart()
            return 0.05
        if action_type == "RESIZE_DOWN":
            return min(0.2, target.execute_resize_down())
        if action_type == "STOP":
            saved = target.execute_stop()
            target.cost_rate = max(0.0, target.cost_rate * 0.05)
            return min(0.2, saved)
        if action_type == "DELETE":
            saved = target.cost_rate
            target.is_deleted = True
            target.health = 0.0
            target.cost_rate = 0.0
            target.risk_score = min(1.5, target.risk_score + 0.2)
            cascades = self._propagate_failure(target)
            return min(0.3, saved) - (0.04 * cascades)
        return -0.05

    def _terminal(self) -> Tuple[bool, bool]:
        critical_failed = any(r.criticality >= 1.0 and (r.is_deleted or r.health <= 0.0) for r in self.resources)
        step_limit = 45 + (self.phase * 10)
        sec_ok = self._security_score() >= WIN_SEC_THR[self.phase]
        cost_ok = self._cost_ratio() < WIN_COST_THR[self.phase]
        win = (not critical_failed) and sec_ok and cost_ok
        done = win or critical_failed or self.step_count >= step_limit
        return done, win

    def _reward_components(
        self,
        action_type: str,
        target: Optional[CloudResource],
        valid: bool,
        veto: bool,
    ) -> Dict[str, float]:
        safety = 0.0
        if not valid:
            safety -= 0.2
        if veto:
            safety -= 0.1
        risk = float(np.mean(np.asarray([r.risk_score for r in self.resources if not r.is_deleted], dtype=np.float32))) if self.resources else 0.0
        cost_ratio = self._cost_ratio()
        broken_ratio = self._broken_ratio()
        if risk > 0.5:
            w_cost, w_sec = 0.10, 0.55
        elif risk > 0.3:
            w_cost, w_sec = 0.15, 0.45
        else:
            w_cost, w_sec = 0.20, 0.35
        env_reward = (w_cost * (1 - cost_ratio)) + (w_sec * (1 - (risk ** 1.3))) + (0.35 * (1 - broken_ratio))
        env_reward += ACTION_SCHEMA.get(action_type, {}).get("cost", 0.0)  # type: ignore[arg-type]
        env_reward += self._progress_reward()
        terminal = 0.0
        return {
            "safety": float(np.clip(safety, -2.0, 1.0)),
            "env": float(np.clip(env_reward, -2.0, 2.0)),
            "terminal": float(np.clip(terminal, -2.0, 2.0)),
        }

    def _get_obs(self) -> np.ndarray:
        rows: List[float] = []
        for r in self.resources:
            rows.extend(
                [
                    r.health,
                    r.risk_score,
                    r.criticality,
                    r.cost_rate,
                    r.usage,
                    r.allocated,
                    float(r.vulnerability),
                    float(r.encryption),
                    float(r.exposure),
                    float(r.is_stopped),
                    float(r.is_deleted),
                    r.epigenetic_load,
                ]
            )
        missing_resources = max(0, MAX_RESOURCES - len(self.resources))
        if missing_resources:
            rows.extend([0.0] * (missing_resources * RESOURCE_OBS_DIM))
        rows.extend([self._cost_ratio(), self._security_score(), self.immune.immune_activated, float(self.immune.cascade_active)])
        return np.asarray(rows, dtype=np.float32)

    def _state(self) -> Dict[str, object]:
        return {
            "step": self.step_count,
            "phase": self.phase,
            "cost_ratio": round(self._cost_ratio(), 3),
            "security_score": round(self._security_score(), 3),
            "resources": [
                {
                    "id": r.id,
                    "category": r.category,
                    "criticality": r.criticality,
                    "health": r.health,
                    "cost_rate": r.cost_rate,
                    "allocated": r.allocated,
                    "usage": r.usage,
                    "risk_score": r.risk_score,
                    "vulnerability": r.vulnerability,
                    "encryption": r.encryption,
                    "exposure": r.exposure,
                    "credential_age": r.credential_age,
                    "is_stopped": r.is_stopped,
                    "is_deleted": r.is_deleted,
                    "dependency_children": r.dependency_children,
                    "dependency_parent": r.dependency_parent,
                    "epigenetic_load": r.epigenetic_load,
                }
                for r in self.resources
            ],
            "immune": {
                "activated": self.immune.immune_activated,
                "cascade_active": self.immune.cascade_active,
                "cascade_severity": self.immune.cascade_severity,
                "anaphylaxis_active": self.immune.anaphylaxis_active,
                "anaphylaxis_countdown": self.immune.anaphylaxis_countdown,
                "quorum_alerts": dict(self.immune.quorum_alerts),
                "epigenetic_memory": dict(self.immune.epigenetic_memory),
            },
            "past_actions": [f"{s}:{a}:{r}:{v}" for s, a, r, v in list(self.action_history)[-3:]],
        }

    def step(self, action: Dict[str, object]) -> Dict[str, object]:
        self.step_count += 1
        action_type = str(action.get("type", "NOOP")).upper()
        resource_id = str(action.get("resource_id", "-"))
        target = self._resource(resource_id)

        valid, reason = self.validate_action(action_type, target)
        veto, veto_reason = self._guardrail(action_type, target)
        if veto:
            valid = False
            reason = veto_reason
            self.veto_count += 1
            self.previous_veto_feedback = f"Previous action VETOED: {veto_reason}"

        step_info = {}
        step_info["last_action_type"] = action_type
        step_info["last_resource_id"] = resource_id
        step_info["last_vetoed"] = not valid

        self.action_history.append((self.step_count, action_type, resource_id, not valid))
        exec_reward = self.execute(action_type, target) if valid else 0.0
        for resource in self.resources:
            resource.tick(self.rng, fog_enabled=(self.phase > 0))
        self.total_cost += self._current_cost()
        self.immune.update(self.resources, self.step_count, self._cost_ratio())
        done, win = self._terminal()
        core = self._reward_components(action_type, target, valid, veto)
        reward = exec_reward + core["safety"] + core["env"]
        if done:
            step_ratio = self.step_count / max(45 + (self.phase * 10), 1)
            terminal = (15.0 + 10.0 * (1 - step_ratio)) if win else ((3.0 * max(0.0, self.prev_progress)) - 5.0)
            terminal -= 10.0 * self._broken_ratio()
            terminal -= 8.0 * min(self.cascade_count, 4)
            core["terminal"] = float(np.clip(terminal, -20.0, 20.0))
            reward += core["terminal"]
        self.last_reward_components = core
        if self.json_logger is not None:
            self.json_logger.log_step({
                "timestamp": __import__('datetime').datetime.now().isoformat(),
                "episode_step": self.step_count,
                "phase": self.phase,
                "action": {
                    "type": step_info.get("last_action_type", "NOOP"),
                    "resource_id": step_info.get("last_resource_id", "res-1"),
                    "vetoed": step_info.get("last_vetoed", False),
                },
                "rewards": self.last_reward_components,
                "immune": {
                    "activated": float(self.immune.immune_activated),
                    "cascade_active": bool(self.immune.cascade_active),
                    "cascade_severity": float(self.immune.cascade_severity),
                    "anaphylaxis_active": bool(self.immune.anaphylaxis_active),
                    "anaphylaxis_countdown": int(self.immune.anaphylaxis_countdown),
                    "signatures": len(self.immune.signatures),
                    "quorum_alerts": dict(self.immune.quorum_alerts),
                },
                "resources": [
                    {
                        "id": r.id,
                        "category": r.category,
                        "health": float(r.health),
                        "cost_rate": float(r.cost_rate),
                        "risk_score": float(r.risk_score),
                        "criticality": float(r.criticality),
                        "vulnerability": bool(r.vulnerability),
                        "encryption": bool(r.encryption),
                        "is_stopped": bool(r.is_stopped),
                        "is_deleted": bool(r.is_deleted),
                        "epigenetic_load": float(r.epigenetic_load),
                        "fog_active": bool(r.fog_active),
                    }
                    for r in self.resources
                ],
                "metrics": {
                    "cost_ratio": float(self._cost_ratio()),
                    "security_score": float(self._security_score()),
                    "cascade_count": int(self.cascade_count),
                    "step_limit": int(45 + self.phase * 10),
                },
            })

        return {
            "observation": self._get_obs(),
            "state": self._state(),
            "reward": float(reward),
            "done": bool(done),
            "info": {
                "win": bool(win),
                "valid_action": bool(valid),
                "reason": reason,
                "veto_count": self.veto_count,
                "cascade_count": self.cascade_count,
                "safety_violation": int(not valid),
                "reward_components": {
                    "safety": core["safety"],
                    "env": core["env"],
                    "terminal": core["terminal"],
                    "cost_ratio": self._cost_ratio(),
                    "security_score": self._security_score(),
                },
            },
        }


class SB3Adapter(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, phase: int = 0):
        super().__init__()
        self.core = AWSCostEnv(phase=phase)
        self.action_space = spaces.Discrete(len(ACTION_SCHEMA))
        obs = self.core._get_obs()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs.shape, dtype=np.float32)
        self._action_index = list(ACTION_SCHEMA.keys())

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and isinstance(options, dict) and "scenario" in options:
            self.core.phase = max(MIN_PHASE, min(MAX_PHASE, int(options["scenario"])))
        out = self.core.reset()
        return out["observation"], out["info"]

    def step(self, action):
        if isinstance(action, (int, np.integer)):
            idx = int(action) % len(self._action_index)
            action_dict = {"type": self._action_index[idx], "resource_id": "res-1"}
        else:
            action_dict = action
        result = self.core.step(action_dict)
        terminated = result["done"] and result["info"].get("win", False)
        truncated = result["done"] and not result["info"].get("win", False)
        return result["observation"], result["reward"], terminated, truncated, result["info"]

