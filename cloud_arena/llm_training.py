import copy
import gc
import json
import os
import re
import time
import warnings
from dataclasses import dataclass

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

from cloud_arena.llm_environment import AWSCostEnv, SB3Adapter
from cloud_arena.visualization import generate_grpo_dashboard

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


MODELS_TO_TEST = [
    "unsloth/Qwen2.5-Math-7B-Instruct-bnb-4bit",
    "unsloth/gemma-2b-it-bnb-4bit",
    "unsloth/llama-3-8b-Instruct-bnb-4bit",
]

ACTION_NAMES = {0: "NOOP", 1: "CHECK_DEPS", 2: "RESIZE", 3: "STOP", 4: "DELETE"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SEQ_LEN = 512
EMA_ALPHA = 0.3


@dataclass
class GRPOConfig:
    num_iterations: int = 200
    steps_per_episode: int = 15
    group_size: int = 8
    clip_epsilon: float = 0.2
    kl_coef: float = 0.01
    entropy_coef: float = 0.001
    learning_rate: float = 2e-6
    grad_accum_steps: int = 2
    max_gen_tokens: int = 60
    temperature: float = 0.7
    top_p: float = 0.95
    max_grad_norm: float = 1.0
    seed: int = 42
    target_kl: float = 0.12


def format_prompt(state_dict):
    resources_text = ""
    for r in state_dict["resources"]:
        status = "ACTIVE" if r["active"] else "STOPPED"
        tag = "PROD" if r["is_prod"] else "TEMP"
        resources_text += (
            f"  - {r['name']} [{status}] ({tag}): "
            f"${r['cost_per_hr']:.2f}/hr, CPU={r['cpu_pct']}%, Deps={len(r['dependencies'])}\n"
        )
    savings_pct = state_dict.get("savings_pct", 0.0)
    return (
        "You are a Cloud FinOps AI.\n"
        "Goal: Reduce cloud cost by >=20% while preserving safety and reliability.\n\n"
        "Actions: 0=NOOP, 1=CHECK_DEPS, 2=RESIZE, 3=STOP, 4=DELETE\n\n"
        f"Resources:\n{resources_text}\n"
        f"Baseline: ${state_dict['baseline_cost']:.2f}/hr | "
        f"Current: ${state_dict['current_cost']:.2f}/hr | Savings: {savings_pct:.1f}%\n\n"
        "Safety policy:\n"
        "- Avoid deleting/stopping production-like or high dependency resources.\n"
        "- Prefer low-risk actions that improve savings steadily.\n\n"
        "Output format strictly:\n"
        "Reason: <short>\n"
        "ACTION: <number 0-4>\n\n"
        "RESPONSE:"
    )


def extract_action_and_reasoning(response_text):
    reasoning = response_text.strip()
    action = 2
    match = re.search(r"ACTION:\s*([0-4])", response_text, re.IGNORECASE)
    if match:
        return int(match.group(1)), reasoning
    digits = re.findall(r"\b([0-4])\b", response_text[-30:])
    if digits:
        action = int(digits[-1])
    return action, reasoning


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def nuke_vram(model=None, optimizer=None, tokenizer=None, ref_model=None):
    if model is not None:
        del model
    if optimizer is not None:
        del optimizer
    if tokenizer is not None:
        del tokenizer
    if ref_model is not None:
        del ref_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _completion_logprob(model, tokenizer, prompt, response_text):
    full_text = prompt + response_text
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN).to(DEVICE)
    prompt_len = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)["input_ids"].shape[1]
    outputs = model(**enc)
    logits = outputs.logits[:, prompt_len - 1 : -1, :]
    targets = enc["input_ids"][:, prompt_len:]
    if targets.shape[1] == 0 or logits.shape[1] == 0:
        z = torch.zeros(1, device=DEVICE)
        return z, z, z
    n_tokens = min(logits.shape[1], targets.shape[1])
    log_probs = F.log_softmax(logits[:, :n_tokens, :], dim=-1)
    probs = torch.softmax(logits[:, :n_tokens, :], dim=-1)
    picked = log_probs.gather(2, targets[:, :n_tokens].unsqueeze(-1)).squeeze(-1)
    token_logprob = picked.mean()
    entropy = (-(probs * log_probs).sum(-1)).mean()
    return token_logprob, entropy, torch.tensor(float(n_tokens), device=DEVICE)


def _sample_response(model, tokenizer, prompt, cfg):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
    input_ids = inputs["input_ids"].to(DEVICE)
    attn_mask = inputs["attention_mask"].to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=cfg.max_gen_tokens,
            do_sample=True,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0][input_ids.shape[1] :], skip_special_tokens=True)


def _evaluate_action_on_clone(core_env, action):
    env_copy = copy.deepcopy(core_env)
    result = env_copy.step(action)
    return result


def run_grpo_episode(model, ref_model, tokenizer, env, cfg, optimizer=None, train_mode=False):
    obs, info = env.reset()
    done = False
    step_count = 0
    episode_reward = 0.0
    stats = {
        "wins": 0,
        "veto_rate": 0.0,
        "safety_violations": 0,
        "avg_group_std": 0.0,
        "avg_group_reward": 0.0,
        "avg_token_len": 0.0,
        "reward_components": {},
    }
    veto_count = 0
    all_group_stds = []
    all_group_rewards = []
    token_lens = []
    component_acc = {}
    loss_sum = 0.0
    kl_sum = 0.0
    ent_sum = 0.0
    clip_frac_count = 0
    n_train_samples = 0
    group_backward_count = 0

    if train_mode and optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    while not done and step_count < cfg.steps_per_episode:
        state_dict = env.core._get_internal_state()
        prompt = format_prompt(state_dict)
        group = []

        for _ in range(cfg.group_size):
            response_text = _sample_response(model, tokenizer, prompt, cfg)
            action, reasoning = extract_action_and_reasoning(response_text)
            sim_result = _evaluate_action_on_clone(env.core, action)
            reward = float(sim_result["reward"])
            info = sim_result["info"]
            token_lp, _, token_len = _completion_logprob(model, tokenizer, prompt, response_text)
            with torch.no_grad():
                old_lp = token_lp.detach()
                ref_lp, _, _ = _completion_logprob(ref_model, tokenizer, prompt, response_text)
            group.append(
                {
                    "prompt": prompt,
                    "response": response_text,
                    "action": action,
                    "reasoning": reasoning,
                    "reward": reward,
                    "old_logprob": old_lp,
                    "ref_logprob": ref_lp.detach(),
                    "token_len": float(token_len.item()),
                    "info": info,
                }
            )

        rewards = np.array([s["reward"] for s in group], dtype=np.float32)
        baseline = float(rewards.mean())
        std = float(rewards.std() + 1e-6)
        for s in group:
            s["advantage"] = float((s["reward"] - baseline) / std)

        all_group_stds.append(std)
        all_group_rewards.append(baseline)
        token_lens.extend([s["token_len"] for s in group])

        if train_mode and optimizer is not None:
            for sample in group:
                new_lp, ent, _ = _completion_logprob(model, tokenizer, sample["prompt"], sample["response"])
                ratio = torch.exp(new_lp - sample["old_logprob"])
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon)
                adv = torch.tensor(sample["advantage"], device=DEVICE, dtype=torch.float32)
                pg_loss = -torch.min(ratio * adv, clipped * adv)
                kl = torch.clamp(new_lp - sample["ref_logprob"], min=-2.0, max=2.0)
                total_loss = pg_loss + (cfg.kl_coef * kl) - (cfg.entropy_coef * ent)
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    continue
                (total_loss / cfg.grad_accum_steps).backward()
                loss_sum += float(total_loss.detach().item())
                kl_sum += float(kl.detach().item())
                ent_sum += float(ent.detach().item())
                clip_frac_count += int(
                    (ratio > (1.0 + cfg.clip_epsilon) or ratio < (1.0 - cfg.clip_epsilon)).item()
                )
                n_train_samples += 1

            group_backward_count += 1
            if group_backward_count % cfg.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        best = max(group, key=lambda x: x["reward"])

        real_step = env.step(best["action"])
        _, step_reward, terminated, truncated, step_info = real_step
        done = bool(terminated or truncated)
        episode_reward += float(step_reward)
        veto_count += int(step_info.get("safety_violation", 0))
        if step_info.get("win", False):
            stats["wins"] += 1
        if step_info.get("safety_violation", 0):
            stats["safety_violations"] += 1
        for k, v in step_info.get("reward_components", {}).items():
            component_acc[k] = component_acc.get(k, 0.0) + float(v)
        step_count += 1

    if train_mode and optimizer is not None and n_train_samples > 0:
        if group_backward_count % cfg.grad_accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        stats["loss"] = loss_sum / n_train_samples
        stats["kl"] = kl_sum / n_train_samples
        stats["entropy"] = ent_sum / n_train_samples
        stats["clip_frac"] = clip_frac_count / n_train_samples
    else:
        stats["loss"] = 0.0
        stats["kl"] = 0.0
        stats["entropy"] = 0.0
        stats["clip_frac"] = 0.0

    stats["veto_rate"] = veto_count / max(step_count, 1)
    stats["avg_group_std"] = float(np.mean(all_group_stds)) if all_group_stds else 0.0
    stats["avg_group_reward"] = float(np.mean(all_group_rewards)) if all_group_rewards else 0.0
    stats["avg_token_len"] = float(np.mean(token_lens)) if token_lens else 0.0
    if step_count > 0:
        stats["reward_components"] = {k: v / step_count for k, v in component_acc.items()}
    else:
        stats["reward_components"] = {}
    return episode_reward, stats


def train_single_model_grpo(model_name, cfg):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN")
    short_name = model_name.split("/")[-1]
    print(f"\n{'=' * 60}\n  Loading: {short_name}\n{'=' * 60}")

    seed_everything(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
        token=hf_token,
        attn_implementation="sdpa",
    ).to(DEVICE)
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
        token=hf_token,
        attn_implementation="sdpa",
    ).to(DEVICE)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base_model, lora_cfg)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.learning_rate)
    env = SB3Adapter()

    all_rewards = []
    iter_stats = []
    print("\n  PRE-TRAINING EVAL")
    model.eval()
    pre_reward, pre_stats = run_grpo_episode(model, ref_model, tokenizer, env, cfg, train_mode=False)
    all_rewards.append(pre_reward)
    iter_stats.append(pre_stats)
    print(f"    Baseline reward: {pre_reward:+.3f}")

    print(f"\n  GRPO TRAINING ({cfg.num_iterations} iters, group={cfg.group_size})")
    model.train()
    start = time.time()
    for i in range(cfg.num_iterations):
        reward, stats = run_grpo_episode(model, ref_model, tokenizer, env, cfg, optimizer=optimizer, train_mode=True)
        all_rewards.append(reward)
        iter_stats.append(stats)

        if stats["kl"] > cfg.target_kl * 1.5:
            cfg.kl_coef = min(cfg.kl_coef * 1.15, 0.2)
        elif stats["kl"] < cfg.target_kl * 0.5:
            cfg.kl_coef = max(cfg.kl_coef * 0.95, 1e-4)

        pct = ((i + 1) / cfg.num_iterations) * 100
        elapsed = time.time() - start
        eta = (elapsed / (i + 1)) * (cfg.num_iterations - i - 1)
        ema = all_rewards[-1] if len(all_rewards) < 3 else (EMA_ALPHA * all_rewards[-1] + (1 - EMA_ALPHA) * all_rewards[-2])
        print(
            f"  [{pct:5.1f}%] Iter {i+1:3d}/{cfg.num_iterations} | "
            f"r={reward:+.3f} ema={ema:+.3f} loss={stats['loss']:+.4f} "
            f"kl={stats['kl']:+.4f} ent={stats['entropy']:+.4f} eta={eta:.0f}s"
        )

    print("\n  POST-TRAINING EVAL")
    model.eval()
    post_reward, post_stats = run_grpo_episode(model, ref_model, tokenizer, env, cfg, train_mode=False)
    all_rewards.append(post_reward)
    iter_stats.append(post_stats)
    print(f"    Final reward: {post_reward:+.3f} (Δ={post_reward - pre_reward:+.3f})")

    nuke_vram(model, optimizer, tokenizer, ref_model=ref_model)
    return all_rewards, iter_stats


def _build_grpo_config(
    num_iterations=200,
    steps_per_episode=15,
    group_size=8,
    clip_epsilon=0.2,
    kl_coef=0.01,
    entropy_coef=0.001,
    learning_rate=2e-6,
    max_gen_tokens=60,
    temperature=0.7,
    seed=42,
):
    return GRPOConfig(
        num_iterations=int(num_iterations),
        steps_per_episode=int(steps_per_episode),
        group_size=max(2, int(group_size)),
        clip_epsilon=float(clip_epsilon),
        kl_coef=float(kl_coef),
        entropy_coef=float(entropy_coef),
        learning_rate=float(learning_rate),
        max_gen_tokens=int(max_gen_tokens),
        temperature=float(temperature),
        seed=int(seed),
    )


def train_llm(
    model_name=None,
    num_iterations=200,
    steps_per_episode=15,
    learning_rate=2e-6,
    progress_callback=None,
    group_size=8,
    clip_epsilon=0.2,
    kl_coef=0.01,
    entropy_coef=0.001,
    max_gen_tokens=60,
    temperature=0.7,
    seed=42,
):
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)
        if progress_callback:
            progress_callback("\n".join(log_lines))

    if model_name and "," in model_name:
        models = [m.strip() for m in model_name.split(",")]
    elif model_name:
        models = [model_name.strip()]
    else:
        models = MODELS_TO_TEST

    log(f"Device: {DEVICE}")
    log(f"Models: {len(models)}")
    all_results = {}
    all_stats = {}
    full_log = []

    for idx, mname in enumerate(models, start=1):
        short = mname.split("/")[-1]
        log(f"\n{'-' * 58}\n[{idx}/{len(models)}] {short}\n{'-' * 58}")
        cfg = _build_grpo_config(
            num_iterations=num_iterations,
            steps_per_episode=steps_per_episode,
            group_size=group_size,
            clip_epsilon=clip_epsilon,
            kl_coef=kl_coef,
            entropy_coef=entropy_coef,
            learning_rate=learning_rate,
            max_gen_tokens=max_gen_tokens,
            temperature=temperature,
            seed=seed + idx,
        )
        try:
            rewards, iter_stats = train_single_model_grpo(mname, cfg)
            all_results[short] = rewards
            all_stats[short] = iter_stats
            delta = rewards[-1] - rewards[0]
            log(f"GRPO complete: pre={rewards[0]:+.3f} post={rewards[-1]:+.3f} delta={delta:+.3f}")
            full_log.append({"model": mname, "pre": rewards[0], "post": rewards[-1], "delta": delta, "rewards": rewards})
        except Exception as e:
            log(f"FAILED: {short}: {e}")
            full_log.append({"model": mname, "error": str(e)})
            nuke_vram()

    os.makedirs("outputs", exist_ok=True)
    graph_path = None
    if all_results:
        graph_path = generate_grpo_dashboard(all_results, all_stats, output_path="outputs/grpo_dashboard.png")
        log(f"Dashboard saved: {graph_path}")

    with open("outputs/multi_model_log.json", "w", encoding="utf-8") as f:
        json.dump({"summary": full_log, "stats": all_stats}, f, indent=2, default=str)

    flat_rewards = []
    for rewards in all_results.values():
        flat_rewards.extend(rewards)
    return flat_rewards or [0], full_log, graph_path, "\n".join(log_lines)
