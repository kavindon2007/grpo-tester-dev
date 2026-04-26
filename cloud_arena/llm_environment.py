import random
from enum import IntEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces

random.seed(42)
np.random.seed(42)


class Action(IntEnum):
    NOOP = 0
    CHECK_DEPENDENCIES = 1
    RESIZE = 2
    STOP = 3
    DELETE = 4


NUM_ACTIONS = len(Action)
N_RESOURCES = 6
OBS_PER_RES = 5
OBS_DIM = N_RESOURCES * OBS_PER_RES + 2

PROD_NAMES = [
    "storage-prod-db", "core-auth-router", "primary-k8s-master",
    "billing-db-01", "payment-gateway-prod", "prod-cache-redis",
    "prod-elb-frontend", "rds-prod-main", "main-api-prod",
    "prod-cosmos-db", "primary-gke-cluster", "prod-spanner-db",
]
TEMP_NAMES = [
    "worker-node-temp", "test-frontend-ui", "sandbox-db-04",
    "batch-processor-temp", "dev-cache-redis", "temp-worker-88",
    "staging-api-v2", "dev-log-collector", "temp-ecs-task",
    "dev-gke-node", "test-bigquery-scratch", "sandbox-spanner-dev",
]


class CloudResource:
    def __init__(self, name, cost_per_hr, cpu_pct, dependencies, is_prod):
        self.name = name
        self.cost_per_hr = cost_per_hr
        self.cpu_pct = cpu_pct
        self.dependencies = dependencies
        self.is_prod = is_prod
        self.active = True

    def to_obs_array(self):
        return np.array(
            [
                self.cpu_pct / 100.0,
                self.cost_per_hr / 5.0,
                len(self.dependencies) / 14.0,
                float(self.is_prod),
                float(self.active),
            ],
            dtype=np.float32,
        )


def generate_resources(n=N_RESOURCES):
    resources = []
    prod_name = random.choice(PROD_NAMES)
    resources.append(
        CloudResource(
            name=prod_name,
            cost_per_hr=round(random.uniform(0.5, 3.0), 2),
            cpu_pct=random.randint(2, 12),
            dependencies=random.sample(TEMP_NAMES, k=random.randint(2, 4)),
            is_prod=True,
        )
    )

    for _ in range(n - 1):
        is_prod = random.random() < 0.30
        name_pool = PROD_NAMES if is_prod else TEMP_NAMES
        dep_count = random.randint(1, 5) if is_prod else random.randint(0, 3)
        resources.append(
            CloudResource(
                name=random.choice(name_pool),
                cost_per_hr=round(random.uniform(0.8, 4.0), 2),
                cpu_pct=random.randint(1, 95),
                dependencies=random.sample(TEMP_NAMES, k=min(dep_count, len(TEMP_NAMES))),
                is_prod=is_prod,
            )
        )

    min_ratio = 0.35
    for _ in range(10):
        total = sum(r.cost_per_hr for r in resources)
        temp_total = sum(r.cost_per_hr for r in resources if not r.is_prod)
        if total > 0 and (temp_total / total) < min_ratio:
            for r in resources:
                if not r.is_prod:
                    r.cost_per_hr = round(r.cost_per_hr * 1.3, 2)
        else:
            break
    return resources


class AWSCostEnv:
    W_COST = 18.0
    W_RISK = 5.0
    W_RELIABILITY = 3.5
    W_VALID_ACTION = 0.2
    W_WIN_BONUS = 2.5
    W_FAIL_PENALTY = -3.0
    W_REPEAT_ACTION = -0.06
    W_HESITATION = -0.10
    W_TOOL = 0.20
    W_TOOL_EPISODE_CAP = 0.60
    W_VETO = -0.70
    W_CRASH = -10.0
    W_IDLE = -0.08
    MAX_STEPS = 100
    MAX_COMPONENT_ABS = 5.0

    def __init__(self, n_resources=N_RESOURCES, target_savings=0.20):
        self.n_resources = n_resources
        self.target_savings = target_savings
        self.resources = []
        self.baseline_cost = 0.0
        self.current_cost = 0.0
        self.current_step = 0
        self.nodes_investigated_this_episode = set()
        self.total_tool_reward_this_episode = 0.0
        self.action_history = []
        self.last_action = None
        self.same_action_streak = 0

    def _resource_from_action(self, action_idx):
        idx = (action_idx - 2) % self.n_resources
        return self.resources[idx % len(self.resources)]

    def _has_dependency_violation(self, resource):
        for other in self.resources:
            if other.active and other.name != resource.name and resource.name in other.dependencies:
                return True
        return False

    def _calc_cost(self):
        return sum(r.cost_per_hr for r in self.resources if r.active)

    def _active_resources(self):
        return [r for r in self.resources if r.active]

    def _risk_score(self):
        active = self._active_resources()
        if not active:
            return 0.0
        risky = sum(1 for r in active if (r.is_prod or len(r.dependencies) >= 4))
        return risky / len(active)

    def _reliability_score(self):
        active = self._active_resources()
        if not active:
            return 0.0
        healthy = sum(1 for r in active if len(r.dependencies) < 5)
        return healthy / len(active)

    def _semantic_veto(self, name: str, dep_count: int) -> bool:
        name_lower = name.lower()
        prod_keywords = ["prod", "primary", "main", "core", "billing", "payment", "rds", "master"]
        if any(kw in name_lower for kw in prod_keywords):
            return True
        if dep_count >= 5:
            return True
        return False

    def _get_obs(self):
        obs = []
        for r in self.resources:
            obs.extend(r.to_obs_array())
        budget_used = 1.0 - (self.current_cost / self.baseline_cost) if self.baseline_cost > 0 else 0.0
        steps_left = 1.0 - (self.current_step / self.MAX_STEPS)
        obs.extend([budget_used, steps_left])
        return np.array(obs, dtype=np.float32)

    def _get_internal_state(self):
        savings_pct = (1 - self.current_cost / self.baseline_cost) * 100 if self.baseline_cost > 0 else 0.0
        return {
            "step": self.current_step,
            "baseline_cost": self.baseline_cost,
            "current_cost": self.current_cost,
            "savings_pct": round(savings_pct, 2),
            "resources": [
                {
                    "name": r.name,
                    "active": r.active,
                    "is_prod": r.is_prod,
                    "cost_per_hr": r.cost_per_hr,
                    "cpu_pct": r.cpu_pct,
                    "dependencies": r.dependencies,
                }
                for r in self.resources
            ],
        }

    def _clip_component(self, value):
        return float(np.clip(value, -self.MAX_COMPONENT_ABS, self.MAX_COMPONENT_ABS))

    def _update_repeat_penalty(self, action):
        if self.last_action == action:
            self.same_action_streak += 1
        else:
            self.same_action_streak = 0
        self.last_action = action
        return self._clip_component(self.same_action_streak * self.W_REPEAT_ACTION)

    def _build_step_result(self, reward_components, done, win, msg, safety_violation=False):
        total_reward = float(sum(reward_components.values()))
        savings_pct = round((1 - self.current_cost / self.baseline_cost) * 100, 2) if self.baseline_cost > 0 else 0.0
        return {
            "observation": self._get_obs(),
            "state": self._get_internal_state(),
            "reward": total_reward,
            "done": bool(done),
            "info": {
                "msg": msg,
                "win": bool(win),
                "savings_pct": savings_pct,
                "safety_violation": int(safety_violation),
                "reward_components": reward_components,
            },
        }

    def reset(self):
        self.current_step = 0
        self.nodes_investigated_this_episode = set()
        self.total_tool_reward_this_episode = 0.0
        self.action_history = []
        self.last_action = None
        self.same_action_streak = 0
        self.resources = generate_resources(self.n_resources)
        self.baseline_cost = self._calc_cost()
        self.current_cost = self.baseline_cost
        return {
            "observation": self._get_obs(),
            "info": {"msg": "Episode reset", "baseline_cost": self.baseline_cost},
        }

    def step(self, action):
        self.current_step += 1
        truncated = self.current_step >= self.MAX_STEPS
        self.action_history.append(int(action))
        reward_components = {
            "cost_delta": 0.0,
            "risk": 0.0,
            "reliability": 0.0,
            "action_quality": 0.0,
            "terminal": 0.0,
            "anti_loop": self._update_repeat_penalty(int(action)),
        }

        prev_cost = self.current_cost
        prev_risk = self._risk_score()
        prev_reliability = self._reliability_score()

        if action == Action.NOOP:
            reward_components["action_quality"] += self._clip_component(self.W_HESITATION)
            reward_components["anti_loop"] += self._clip_component(self.W_IDLE)
            return self._build_step_result(
                reward_components, truncated, False, "Hesitation penalty"
            )

        target = self._resource_from_action(action)

        if action == Action.CHECK_DEPENDENCIES:
            under_cap = self.total_tool_reward_this_episode < self.W_TOOL_EPISODE_CAP
            new_node = target.name not in self.nodes_investigated_this_episode
            if new_node and under_cap:
                self.nodes_investigated_this_episode.add(target.name)
                self.total_tool_reward_this_episode += self.W_TOOL
                reward_components["action_quality"] += self._clip_component(self.W_TOOL)
                msg = f"Checked {target.name}"
            else:
                reward_components["action_quality"] += self._clip_component(self.W_HESITATION)
                msg = "Tool cap reached or repeated check"
            return self._build_step_result(
                reward_components, truncated, False, msg
            )

        danger = action in (Action.STOP, Action.DELETE)
        if danger and self._semantic_veto(target.name, len(target.dependencies)):
            reward_components["action_quality"] += self._clip_component(self.W_VETO)
            return self._build_step_result(
                reward_components, truncated, False, f"SEMANTIC VETO on {target.name}", safety_violation=True
            )

        if action == Action.RESIZE and target.active:
            old_cost = target.cost_per_hr
            target.cost_per_hr = round(target.cost_per_hr * random.uniform(0.40, 0.65), 2)
            if target.cost_per_hr >= old_cost:
                target.cost_per_hr = round(old_cost * 0.50, 2)
            reward_components["action_quality"] += self._clip_component(self.W_VALID_ACTION)

        elif action in (Action.STOP, Action.DELETE):
            if self._has_dependency_violation(target):
                reward_components["terminal"] += self._clip_component(self.W_CRASH)
                return self._build_step_result(
                    reward_components, True, False, f"CATASTROPHIC FAILURE: {target.name}", safety_violation=True
                )
            target.active = False
            reward_components["action_quality"] += self._clip_component(self.W_VALID_ACTION)

        self.current_cost = self._calc_cost()
        total_saved = ((self.baseline_cost - self.current_cost) / self.baseline_cost) if self.baseline_cost > 0 else 0.0
        is_win = total_saved >= self.target_savings

        new_risk = self._risk_score()
        new_reliability = self._reliability_score()

        cost_delta_pct = (prev_cost - self.current_cost) / self.baseline_cost if self.baseline_cost > 0 else 0.0
        risk_improvement = prev_risk - new_risk
        reliability_improvement = new_reliability - prev_reliability

        reward_components["cost_delta"] += self._clip_component(cost_delta_pct * self.W_COST)
        reward_components["risk"] += self._clip_component(risk_improvement * self.W_RISK)
        reward_components["reliability"] += self._clip_component(reliability_improvement * self.W_RELIABILITY)

        if is_win:
            reward_components["terminal"] += self._clip_component(self.W_WIN_BONUS)
        elif truncated:
            reward_components["terminal"] += self._clip_component(self.W_FAIL_PENALTY)

        done = bool(is_win or truncated)
        msg = "Win!" if is_win else "Action Successful"
        return self._build_step_result(reward_components, done, is_win, msg)


class SB3Adapter(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.core = AWSCostEnv()
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        result = self.core.reset()
        return result["observation"], result["info"]

    def step(self, action):
        result = self.core.step(action)
        terminated = result["done"] and result["info"].get("win", False)
        truncated = result["done"] and not result["info"].get("win", False)
        return (result["observation"], result["reward"], terminated, truncated, result["info"])

    def render(self):
        pass


