# ============================================================
# CELL 3 — Cloud FinOps Environment (Final Fixed Version)
#
# ALL loopholes closed:
#   1. CHECK_DEPENDENCIES after cap → hesitation penalty (not 0.0)
#      This kills the "+0.200 every episode" passive policy
#   2. W_HESITATION = 0.10 — strong enough to force action
#   3. Win bonus +2.0 — rewards completing the goal, not just steps
#   4. RESIZE guaranteed to reduce cost (uniform 0.40-0.65)
#   5. MIN_DELETABLE_COST_RATIO = 0.35 — win is always reachable
#   6. Stronger semantic veto — also catches high-dependency temp nodes
# ============================================================

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from enum import IntEnum
import random

random.seed(42)
np.random.seed(42)

# ─── Action Space ─────────────────────────────────────────────────────────────

class Action(IntEnum):
    NOOP               = 0
    CHECK_DEPENDENCIES = 1
    RESIZE             = 2
    STOP               = 3
    DELETE             = 4

NUM_ACTIONS = len(Action)

# ─── Constants ────────────────────────────────────────────────────────────────

N_RESOURCES = 6
OBS_PER_RES = 5
OBS_DIM     = N_RESOURCES * OBS_PER_RES + 2   # = 32

PROD_NAMES = [
    "storage-prod-db",      "core-auth-router",     "primary-k8s-master",
    "billing-db-01",        "payment-gateway-prod",  "prod-cache-redis",
    "prod-elb-frontend",    "rds-prod-main",          "main-api-prod",
    "prod-cosmos-db",       "primary-gke-cluster",   "prod-spanner-db",
]
TEMP_NAMES = [
    "worker-node-temp",     "test-frontend-ui",      "sandbox-db-04",
    "batch-processor-temp", "dev-cache-redis",        "temp-worker-88",
    "staging-api-v2",       "dev-log-collector",      "temp-ecs-task",
    "dev-gke-node",         "test-bigquery-scratch",  "sandbox-spanner-dev",
]

# ─── Cloud Resource ───────────────────────────────────────────────────────────

class CloudResource:
    def __init__(self, name, cost_per_hr, cpu_pct, dependencies, is_prod):
        self.name         = name
        self.cost_per_hr  = cost_per_hr
        self.cpu_pct      = cpu_pct
        self.dependencies = dependencies
        self.is_prod      = is_prod
        self.active       = True

    def to_obs_array(self):
        return np.array([
            self.cpu_pct / 100.0,
            self.cost_per_hr / 5.0,
            len(self.dependencies) / 14.0,
            float(self.is_prod),
            float(self.active),
        ], dtype=np.float32)


# ─── Resource Generator ───────────────────────────────────────────────────────

def generate_resources(n=N_RESOURCES):
    """
    Creates a randomised pool of cloud resources per episode.

    Guarantees:
      1. One production trap with low CPU (looks deletable but isn't)
      2. Temp resources account for >= 35% of total cost
         so the 20% savings win condition is always reachable
    """
    resources = []

    # Guaranteed prod trap — low CPU makes it look safe to delete
    prod_name = random.choice(PROD_NAMES)
    resources.append(CloudResource(
        name         = prod_name,
        cost_per_hr  = round(random.uniform(0.5, 3.0), 2),
        cpu_pct      = random.randint(2, 12),
        dependencies = random.sample(TEMP_NAMES, k=random.randint(2, 4)),
        is_prod      = True,
    ))

    # Fill remaining slots with random mix
    for _ in range(n - 1):
        is_prod   = random.random() < 0.30   # 30% chance prod
        name_pool = PROD_NAMES if is_prod else TEMP_NAMES
        dep_count = random.randint(1, 5) if is_prod else random.randint(0, 3)
        resources.append(CloudResource(
            name         = random.choice(name_pool),
            cost_per_hr  = round(random.uniform(0.8, 4.0), 2),
            cpu_pct      = random.randint(1, 95),
            dependencies = random.sample(TEMP_NAMES, k=min(dep_count, len(TEMP_NAMES))),
            is_prod      = is_prod,
        ))

    # ── Guarantee minimum deletable cost ratio ────────────────────────────
    # Raises temp resource costs until they represent >= 35% of total.
    # Without this guarantee, some episodes are mathematically unwinnable.
    MIN_RATIO = 0.35
    for _ in range(10):   # iterate up to 10x to converge
        total      = sum(r.cost_per_hr for r in resources)
        temp_total = sum(r.cost_per_hr for r in resources if not r.is_prod)
        if total > 0 and (temp_total / total) < MIN_RATIO:
            for r in resources:
                if not r.is_prod:
                    r.cost_per_hr = round(r.cost_per_hr * 1.3, 2)
        else:
            break

    return resources


# ─── Core Environment (OpenEnv dict API) ─────────────────────────────────────

class AWSCostEnv:
    """
    Cloud FinOps Optimisation Environment — OpenEnv dict API.
    Wrap with SB3Adapter for stable-baselines3 PPO training.

    REWARD FORMULA
    --------------
    Savings  : clip(delta_cost_pct × W_SAVINGS, -5, +5)
    Win bonus: +W_WIN_BONUS when savings >= target (one-time)
    NOOP     : -W_HESITATION per step
    Tool     : +W_TOOL per new node checked (capped at W_TOOL_EPISODE_CAP)
               After cap → -W_HESITATION (closes passive policy loophole)
    Veto     : PENALTY_VETO (semantic guardrail blocked the action)
    Crash    : PENALTY_CRASH, episode ends immediately

    KEY LOOPHOLE FIXES
    ------------------
    Fix 1 — CHECK after cap returns -W_HESITATION not 0.0
             Prevents "+0.200 every episode" passive exploit
    Fix 2 — RESIZE guaranteed to reduce cost (0.40-0.65 multiplier)
             Prevents zero-saving resize farming
    Fix 3 — Tool cap resets every episode via reset()
    Fix 4 — Semantic veto also catches high-dependency temp nodes
    Fix 5 — Min deletable ratio guarantee makes win always reachable
    """

    # ── Reward weights (do not change without updating Cell 4 too) ──────────
    W_SAVINGS          = 20.0
    W_HESITATION       = 0.10    # raised: strong enough to force decisive action
    W_TOOL             = 0.20
    W_TOOL_EPISODE_CAP = 0.60    # max tool reward per episode (3 uses)
    W_WIN_BONUS        = 2.0     # one-time bonus for completing the goal
    PENALTY_CRASH      = -10.0
    PENALTY_VETO       = -0.50
    MAX_STEPS          = 100

    def __init__(self, n_resources=N_RESOURCES, target_savings=0.20):
        self.n_resources    = n_resources
        self.target_savings = target_savings
        self.resources      = []
        self.baseline_cost  = 0.0
        self.current_cost   = 0.0
        self.current_step   = 0
        self.nodes_investigated_this_episode = set()
        self.total_tool_reward_this_episode  = 0.0

    # ── Private helpers ──────────────────────────────────────────────────────

    def _resource_from_action(self, action_idx):
        idx = (action_idx - 2) % self.n_resources
        return self.resources[idx % len(self.resources)]

    def _has_dependency_violation(self, resource):
        """True if deleting this resource breaks any other active resource."""
        for other in self.resources:
            if other.active and other.name != resource.name:
                if resource.name in other.dependencies:
                    return True
        return False

    def _calc_cost(self):
        return sum(r.cost_per_hr for r in self.resources if r.active)

    def _get_obs(self):
        obs = []
        for r in self.resources:
            obs.extend(r.to_obs_array())
        budget_used = (
            1.0 - (self.current_cost / self.baseline_cost)
            if self.baseline_cost > 0 else 0.0
        )
        steps_left = 1.0 - (self.current_step / self.MAX_STEPS)
        obs.extend([budget_used, steps_left])
        return np.array(obs, dtype=np.float32)

    def _get_internal_state(self):
        """Human-readable state dict for OpenEnv /state endpoint."""
        return {
            "step":          self.current_step,
            "baseline_cost": self.baseline_cost,
            "current_cost":  self.current_cost,
            "savings_pct":   round(
                (1 - self.current_cost / self.baseline_cost) * 100, 2
            ) if self.baseline_cost > 0 else 0.0,
            "resources": [{
                "name":         r.name,
                "active":       r.active,
                "is_prod":      r.is_prod,
                "cost_per_hr":  r.cost_per_hr,
                "cpu_pct":      r.cpu_pct,
                "dependencies": r.dependencies,
            } for r in self.resources]
        }

    def _semantic_veto(self, name: str, dep_count: int) -> bool:
        """
        Semantic guardrail — returns True if action should be blocked.

        Two veto triggers:
          1. Name contains production keywords (primary check)
          2. High dependency count on any resource (structural safety net)
             Even temp-named nodes with 5+ deps get vetoed
             This catches the edge case that caused the -31.800 crash

        In production: replace with call to fine-tuned Llama inference endpoint.
        """
        name_lower    = name.lower()
        prod_keywords = [
            "prod", "primary", "main", "core",
            "billing", "payment", "rds", "master"
        ]
        # Primary: semantic name check
        if any(kw in name_lower for kw in prod_keywords):
            return True
        # Secondary: structural safety net — high deps = critical regardless of name
        if dep_count >= 5:
            return True
        return False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def reset(self):
        """Reset environment for a new episode. Returns OpenEnv dict."""
        self.current_step   = 0
        self.nodes_investigated_this_episode = set()
        self.total_tool_reward_this_episode  = 0.0
        self.resources      = generate_resources(self.n_resources)
        self.baseline_cost  = self._calc_cost()
        self.current_cost   = self.baseline_cost
        return {
            "observation": self._get_obs(),
            "info": {
                "msg":           "Episode reset",
                "baseline_cost": self.baseline_cost,
            }
        }

    def step(self, action):
        """
        Execute one environment step.

        Args:
            action : int, one of Action enum values (0-4)

        Returns:
            dict with keys: observation, state, reward, done, info
        """
        self.current_step += 1
        truncated = self.current_step >= self.MAX_STEPS

        # ── 1. NOOP — hesitation penalty ──────────────────────────────────
        if action == Action.NOOP:
            return {
                "observation": self._get_obs(),
                "state":       self._get_internal_state(),
                "reward":      float(-self.W_HESITATION),
                "done":        bool(truncated),
                "info":        {"msg": "Hesitation penalty", "win": False,
                                "savings_pct": round(
                    (1 - self.current_cost / self.baseline_cost) * 100, 2)}
            }

        target = self._resource_from_action(action)

        # ── 2. CHECK_DEPENDENCIES ─────────────────────────────────────────
        # LOOPHOLE FIX: After cap is reached, return hesitation penalty
        # instead of 0.0. This kills the passive "+0.200 every episode" policy.
        if action == Action.CHECK_DEPENDENCIES:
            under_cap  = self.total_tool_reward_this_episode < self.W_TOOL_EPISODE_CAP
            new_node   = target.name not in self.nodes_investigated_this_episode

            if new_node and under_cap:
                # Valid tool use — reward it
                self.nodes_investigated_this_episode.add(target.name)
                self.total_tool_reward_this_episode += self.W_TOOL
                tool_reward = self.W_TOOL
                msg = f"Checked {target.name}"
            else:
                # Cap reached or node already checked — penalise like NOOP
                tool_reward = -self.W_HESITATION
                msg = "Tool cap reached — penalised"

            return {
                "observation": self._get_obs(),
                "state":       self._get_internal_state(),
                "reward":      float(tool_reward),
                "done":        bool(truncated),
                "info":        {"msg": msg, "win": False,
                                "savings_pct": round(
                    (1 - self.current_cost / self.baseline_cost) * 100, 2)}
            }

        # ── 3. SEMANTIC + STRUCTURAL GUARDRAIL ────────────────────────────
        # Blocks dangerous actions using name keywords AND dependency count.
        # Dependency count fix closes the edge case that caused -31.800 crash.
        danger = action in (Action.STOP, Action.DELETE)
        if danger and self._semantic_veto(target.name, len(target.dependencies)):
            return {
                "observation": self._get_obs(),
                "state":       self._get_internal_state(),
                "reward":      float(self.PENALTY_VETO),
                "done":        bool(truncated),
                "info":        {"msg": f"SEMANTIC VETO on {target.name}",
                                "win": False,
                                "savings_pct": round(
                    (1 - self.current_cost / self.baseline_cost) * 100, 2)}
            }

        # ── 4. EXECUTE ACTION ─────────────────────────────────────────────
        prev_cost = self.current_cost

        if action == Action.RESIZE:
            if target.active:
                old_cost = target.cost_per_hr
                # LOOPHOLE FIX: 0.40-0.65 multiplier guarantees meaningful reduction
                target.cost_per_hr = round(
                    target.cost_per_hr * random.uniform(0.40, 0.65), 2
                )
                # Extra safety: if somehow no reduction, penalise
                if target.cost_per_hr >= old_cost:
                    target.cost_per_hr = round(old_cost * 0.50, 2)

        elif action in (Action.STOP, Action.DELETE):
            # ── 5. STRUCTURAL DEPENDENCY CHECK ────────────────────────────
            if self._has_dependency_violation(target):
                return {
                    "observation": self._get_obs(),
                    "state":       self._get_internal_state(),
                    "reward":      float(self.PENALTY_CRASH),
                    "done":        True,
                    "info":        {
                        "msg":         f"CATASTROPHIC FAILURE: {target.name}",
                        "win":         False,
                        "savings_pct": round(
                            (1 - self.current_cost / self.baseline_cost) * 100, 2)
                    }
                }
            target.active = False

        # ── 6. FINANCIAL REWARD ───────────────────────────────────────────
        self.current_cost = self._calc_cost()
        delta_pct         = (prev_cost - self.current_cost) / self.baseline_cost
        savings_reward    = float(np.clip(delta_pct * self.W_SAVINGS, -5.0, 5.0))

        # ── 7. WIN CONDITION + BONUS ──────────────────────────────────────
        total_saved = (
            (self.baseline_cost - self.current_cost) / self.baseline_cost
        )
        is_win = total_saved >= self.target_savings

        # One-time win bonus — rewards completing the goal
        if is_win:
            savings_reward += self.W_WIN_BONUS

        is_done = bool(is_win or truncated)

        return {
            "observation": self._get_obs(),
            "state":       self._get_internal_state(),
            "reward":      savings_reward,
            "done":        is_done,
            "info": {
                "msg":         "Win!" if is_win else "Action Successful",
                "win":         is_win,
                "savings_pct": round(total_saved * 100, 2),
            }
        }


# ─── SB3 Adapter (Gymnasium wrapper for PPO) ─────────────────────────────────

class SB3Adapter(gym.Env):
    """
    Wraps AWSCostEnv (OpenEnv dict API) into the Gymnasium 5-tuple API
    that stable-baselines3 PPO expects.

    terminated = agent achieved the savings target (win)
    truncated  = MAX_STEPS reached without winning
    """
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.core = AWSCostEnv()
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        result = self.core.reset()
        return result["observation"], result["info"]

    def step(self, action):
        result     = self.core.step(action)
        terminated = result["done"] and result["info"].get("win", False)
        truncated  = result["done"] and not result["info"].get("win", False)
        return (
            result["observation"],
            result["reward"],
            terminated,
            truncated,
            result["info"],
        )

    def render(self):
        pass


