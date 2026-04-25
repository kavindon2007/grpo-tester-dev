# Cloud Arena Evaluation — Mathematical Model
# Extracted from cloud_arena_final.py (Cells 4-5)

import os
import numpy as np
import torch
from typing import List

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from cloud_arena.environment import (
    CloudArenaEnv, get_action_masks, MAX_RESOURCES, MAX_STEPS, A_NOOP,
)


def _get_inner(vec_env):
    inner = vec_env.envs[0]
    while hasattr(inner, "env"):
        inner = inner.env
    return inner


def evaluate_model(model_path="./models/cloud_arena_final",
                   vecnorm_path="./models/cloud_arena_vecnorm.pkl",
                   level=0, n_eval=30):
    results = {k: [] for k in ["win","cost_score","security_score",
                                "reliability_score","savings_pct","veto_rate",
                                "cascade_count","steps"]}

    def make_eval_env():
        env = CloudArenaEnv(curriculum_ref=[level], global_step_ref=[500000])
        return ActionMasker(env, get_action_masks)

    raw = DummyVecEnv([make_eval_env])
    eval_env = VecNormalize.load(vecnorm_path, raw)
    eval_env.training = False
    eval_env.norm_reward = False

    model = MaskablePPO.load(model_path, env=eval_env)

    for ep in range(n_eval):
        obs = eval_env.reset()
        done = False
        steps = 0
        while not done:
            masks = [_get_inner(eval_env).action_masks()]
            act, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, rew, done_arr, info_arr = eval_env.step(act)
            done = bool(done_arr[0])
            steps += 1
        info = info_arr[0] if info_arr else {}
        for k in results:
            results[k].append(info.get(k, 0) if k != "steps" else steps)

    return results


BOSS_NAMES = {
    1: "Cost Crisis",
    2: "Security Breach",
    3: "Infrastructure Failure",
    4: "Traffic Surge",
    5: "Final Boss",
}


def run_boss_fights(model_path="./models/cloud_arena_final",
                    vecnorm_path="./models/cloud_arena_vecnorm.pkl",
                    level=0, n_runs=10):
    model = MaskablePPO.load(model_path)
    boss_scores = {}

    for s_id, name in BOSS_NAMES.items():
        runs = []
        for seed in range(100, 100 + n_runs):
            def _init():
                env = CloudArenaEnv(curriculum_ref=[level], global_step_ref=[0])
                return ActionMasker(env, get_action_masks)

            raw = DummyVecEnv([_init])
            vec = VecNormalize.load(vecnorm_path, raw)
            vec.training = False
            vec.norm_reward = False

            inner = _get_inner(vec)
            raw_obs, _ = inner.reset(seed=seed, options={"scenario": s_id})
            obs = vec.normalize_obs(np.array([raw_obs]))

            done = False
            steps = 0
            noops_chaos = 0
            chaos_steps_total = 0

            while not done:
                masks = [inner.action_masks()]
                act, _ = model.predict(obs, deterministic=True, action_masks=masks)
                a_type = int(act[0]) // MAX_RESOURCES
                if inner.chaos_active:
                    chaos_steps_total += 1
                    if a_type == A_NOOP:
                        noops_chaos += 1
                obs, _, done_arr, info_arr = vec.step(act)
                done = bool(done_arr[0])
                steps += 1

            info = info_arr[0] if info_arr else {}
            info.update({"steps": steps, "noops_chaos": noops_chaos, "chaos_steps": chaos_steps_total})
            runs.append(info)
            vec.close()

        wins = [r.get("win", 0) for r in runs]
        costs = [r.get("cost_score", 0) for r in runs]
        secs = [r.get("security_score", 0) for r in runs]
        rels = [r.get("reliability_score", 0) for r in runs]

        if s_id == 3:
            noop_r = [r["noops_chaos"] / max(r["chaos_steps"], 1) for r in runs]
            score = (0.4 * np.mean(noop_r) + 0.6 * np.mean(rels)) * 100
        else:
            score = (0.4 * np.mean(wins) + 0.3 * np.mean(costs) + 0.3 * np.mean(secs)) * 100

        boss_scores[s_id] = score

    return boss_scores
