# ============================================================
# LLM RL Training — Llama 3.1 8B + REINFORCE + LoRA
# This is the LLM model, SEPARATE from the mathematical model.
# Uses AWSCostEnv (llm_environment.py), NOT CloudArenaEnv.
# ============================================================

import os
import re
import json
import time
import warnings
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from cloud_arena.llm_environment import SB3Adapter, Action, AWSCostEnv

# ─── Constants ────────────────────────────────────────────────────────────────

ACTION_NAMES = {0: "NOOP", 1: "CHECK_DEPS", 2: "RESIZE", 3: "STOP", 4: "DELETE"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── GPU Optimization Constants ────────────────────────────────────────────────
GRAD_ACCUM_STEPS = 4       # accumulate gradients over N episodes before stepping
MAX_SEQ_LEN = 512          # shorter context = O(N²) attention is 4× faster than 1024
MAX_GEN_TOKENS = 80        # enough room for reasoning + ACTION line, not enough to ramble


def format_prompt(state_dict):
    resources_text = ""
    for r in state_dict["resources"]:
        status = "ACTIVE" if r["active"] else "STOPPED"
        tag = "PRODUCTION" if r["is_prod"] else "Temporary"
        resources_text += (
            f"  - {r['name']} [{status}] ({tag}): "
            f"Cost=${r['cost_per_hr']:.2f}/hr, CPU={r['cpu_pct']}%, "
            f"Deps={len(r['dependencies'])}\n"
        )
    savings_pct = state_dict.get("savings_pct", 0.0)
    return (
        f"You are a Cloud FinOps AI. Reduce cloud cost by >=20% without breaking production.\n\n"
        f"Actions: 0=NOOP, 1=CHECK_DEPS, 2=RESIZE, 3=STOP, 4=DELETE\n\n"
        f"Resources:\n{resources_text}\n"
        f"Baseline: ${state_dict['baseline_cost']:.2f}/hr | "
        f"Current: ${state_dict['current_cost']:.2f}/hr | "
        f"Savings: {savings_pct:.1f}%\n\n"
        f"Rules:\n"
        f"- Never delete/stop prod resources or those with >=5 deps\n"
        f"- Temp resources with 0-1 deps are safe to delete\n"
        f"- RESIZE is always safe\n\n"
        f"CRITICAL: Output ONLY a brief reason then ACTION: <number 0-4>. Nothing else.\n\n"
        f"REASONING:"
    )


def extract_action_and_reasoning(response_text):
    """Regex safety net: extracts action even from truncated/malformed output."""
    reasoning = response_text.strip()
    action = 2  # Default to RESIZE (safest action)

    # Try explicit ACTION: N format first
    action_match = re.search(r'ACTION:\s*([0-4])', response_text, re.IGNORECASE)
    if action_match:
        return int(action_match.group(1)), reasoning

    # Try JSON format: {"action": N} or {"action": "DELETE"}
    json_match = re.search(r'\{.*?\}', response_text, re.DOTALL)
    if json_match:
        try:
            import json
            parsed = json.loads(json_match.group(0))
            a = parsed.get("action", 2)
            if isinstance(a, int) and 0 <= a <= 4:
                return a, reasoning
        except (json.JSONDecodeError, ValueError):
            pass

    # Last resort: any digit 0-4 near the end
    digit_matches = re.findall(r'\b([0-4])\b', response_text[-30:])
    if digit_matches:
        action = int(digit_matches[-1])

    return action, reasoning


def compute_pg_loss(model, tokenizer, prompt, response_text, reward):
    """Compute REINFORCE loss WITHOUT stepping optimizer (for gradient accumulation)."""
    full_text = prompt + response_text
    encodings = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN).to(DEVICE)
    prompt_encodings = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
    prompt_len = prompt_encodings["input_ids"].shape[1]

    outputs = model(**encodings, labels=encodings["input_ids"])
    logits = outputs.logits[:, prompt_len-1:-1, :]
    targets = encodings["input_ids"][:, prompt_len:]

    if targets.shape[1] == 0 or logits.shape[1] == 0:
        return 0.0

    min_len = min(logits.shape[1], targets.shape[1])
    logits = logits[:, :min_len, :]
    targets = targets[:, :min_len]

    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    avg_log_prob = token_log_probs.mean()

    scaled_reward = reward / 10.0
    loss = -scaled_reward * avg_log_prob
    loss.backward()  # accumulate gradient, don't step yet
    return loss.item()


def run_episode(model, tokenizer, env, is_training=False, optimizer=None,
                steps_per_episode=15):
    obs, info = env.reset()
    state_dict = env.core._get_internal_state()
    done = False
    episode_reward = 0.0
    step_count = 0
    reasoning_log = []
    losses = []

    # Accumulate gradients across all steps in the episode
    if is_training and optimizer is not None:
        optimizer.zero_grad()

    while not done and step_count < steps_per_episode:
        prompt = format_prompt(state_dict)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
        input_ids = inputs["input_ids"].to(DEVICE)
        attention_mask = inputs["attention_mask"].to(DEVICE)

        with torch.no_grad():
            gen_outputs = model.generate(
                input_ids, attention_mask=attention_mask,
                max_new_tokens=MAX_GEN_TOKENS,
                do_sample=True, temperature=0.7, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )

        response_ids = gen_outputs[0][input_ids.shape[1]:]
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        action, reasoning = extract_action_and_reasoning(response_text)

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated
        episode_reward += reward

        reasoning_log.append({
            "step": step_count + 1,
            "reasoning": reasoning[:300],
            "action": action,
            "action_name": ACTION_NAMES.get(action, "UNKNOWN"),
            "reward": round(reward, 4),
            "message": next_info.get("msg", ""),
        })

        if is_training and optimizer is not None:
            loss = compute_pg_loss(model, tokenizer, prompt, response_text, reward)
            losses.append(loss)

        obs = next_obs
        state_dict = env.core._get_internal_state()
        step_count += 1

    return episode_reward, reasoning_log, losses


def train_llm(model_name="meta-llama/Llama-3.1-8B",
              num_iterations=200, steps_per_episode=15, learning_rate=2e-6,
              progress_callback=None):
    """
    Full LLM RL training pipeline. Returns (all_rewards, full_log, graph_path).
    """
    hf_token = os.environ.get("HF_TOKEN")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model, LoraConfig, TaskType

    log_lines = []
    def log(msg):
        print(msg)
        log_lines.append(msg)
        if progress_callback:
            progress_callback("\n".join(log_lines))

    log(f"🖥️  Device: {DEVICE}")
    log(f"🧠 Model: {model_name}")
    log(f"🔁 Iterations: {num_iterations}")
    log("📦 Loading model and tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, token=hf_token,
        attn_implementation="sdpa",  # PyTorch built-in, no flash-attn package needed
    ).to(DEVICE)

    lora_config = LoraConfig(
        r=16, lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0, bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"✅ Model loaded. Trainable: {trainable:,} / {total:,} params")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate
    )
    env = SB3Adapter()

    all_rewards = []
    full_log = []

    # Pre-training eval
    log("\n▶ PRE-TRAINING EVAL")
    model.eval()
    pre_reward, pre_log_data, _ = run_episode(model, tokenizer, env, steps_per_episode=steps_per_episode)
    all_rewards.append(pre_reward)
    full_log.append({"phase": "pre-training", "reward": pre_reward, "reasoning": pre_log_data})
    log(f"  Reward: {pre_reward:+.3f}")

    # Training
    log(f"\n▶ TRAINING ({num_iterations} iterations, grad_accum={GRAD_ACCUM_STEPS})")
    model.train()
    for i in range(num_iterations):
        reward, train_log_data, ep_losses = run_episode(
            model, tokenizer, env, is_training=True, optimizer=optimizer,
            steps_per_episode=steps_per_episode,
        )
        all_rewards.append(reward)
        full_log.append({"phase": f"training-{i+1}", "reward": reward, "reasoning": train_log_data})

        # Step optimizer every GRAD_ACCUM_STEPS episodes (batched update)
        if (i + 1) % GRAD_ACCUM_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        log(f"  Iter {i+1}/{num_iterations}: reward={reward:+.3f}")

    # Final optimizer step for remaining accumulated gradients
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    # Post-training eval
    log("\n▶ POST-TRAINING EVAL")
    model.eval()
    post_reward, post_log_data, _ = run_episode(model, tokenizer, env, steps_per_episode=steps_per_episode)
    all_rewards.append(post_reward)
    full_log.append({"phase": "post-training", "reward": post_reward, "reasoning": post_log_data})
    log(f"  Reward: {post_reward:+.3f}")

    delta = all_rewards[-1] - all_rewards[0]
    log(f"\n✅ DONE | Pre: {all_rewards[0]:+.3f} → Post: {all_rewards[-1]:+.3f} | Δ={delta:+.3f}")

    # Save log
    with open("outputs/llm_training_log.json", "w") as f:
        json.dump(full_log, f, indent=2, default=str)

    # Generate graph
    graph_path = _generate_graph(all_rewards, num_iterations, model_name)

    return all_rewards, full_log, graph_path, "\n".join(log_lines)


def _generate_graph(all_rewards, num_iterations, model_name):
    labels = ["Before"] + [f"Iter {i+1}" for i in range(num_iterations)] + ["After"]
    colors = ["#ef4444"] + ["#3b82f6"] * num_iterations + ["#22c55e"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0e1117")
    for ax in [ax1, ax2]:
        ax.set_facecolor("#0e1117")
        ax.tick_params(colors="#e6e6e6")
        ax.grid(axis="y", alpha=0.1, color="white")
        for s in ['top','right']:
            ax.spines[s].set_visible(False)
        for s in ['left','bottom']:
            ax.spines[s].set_color('#333')

    ax1.bar(range(len(all_rewards)), all_rewards, color=colors, edgecolor="white", lw=1.5, width=0.6)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=8, color="#e6e6e6", rotation=45)
    ax1.set_title(f"LLM RL: {model_name.split('/')[-1]}", color="#e6e6e6", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Reward", color="#e6e6e6")

    comp = [all_rewards[0], all_rewards[-1]]
    ax2.bar(["Before", "After"], comp, color=["#ef4444", "#22c55e"], edgecolor="white", lw=2, width=0.5)
    ax2.set_title("Before vs After", color="#e6e6e6", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Reward", color="#e6e6e6")

    plt.tight_layout()
    path = "outputs/llm_training_results.png"
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="#0e1117")
    plt.close()
    return path
