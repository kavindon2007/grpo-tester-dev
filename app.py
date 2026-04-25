"""
Cloud Arena — Mathematical Model RL Training on HF Spaces
This is the MATHEMATICAL model (MaskablePPO + MLP), NOT the LLM model.
The LLM model (cell5_ppo.py) is a SEPARATE system.
"""

import os
import gradio as gr
import numpy as np

os.makedirs("./models", exist_ok=True)
os.makedirs("./outputs", exist_ok=True)

# Global state
training_state = {"model": None, "callback": None, "status": "idle"}


def run_training(timesteps):
    from cloud_arena.training import train_model
    training_state["status"] = "training"
    try:
        ts = int(timesteps)
        model, callback, _ = train_model(total_timesteps=ts)
        training_state["model"] = model
        training_state["callback"] = callback
        training_state["status"] = "done"

        from cloud_arena.visualization import generate_dashboard
        img_path = generate_dashboard(callback, "outputs/dashboard.png")

        summary = (
            f"✅ Training Complete\n"
            f"Episodes: {len(callback.episode_rewards)}\n"
            f"Final Phase: {callback.current_level}\n"
            f"EMA Win Rate: {callback.ema_win_rate*100:.1f}%\n"
            f"Avg Savings: {np.mean(callback.episode_savings):.1f}%"
        )
        return summary, img_path
    except Exception as e:
        training_state["status"] = "error"
        return f"❌ Error: {e}", None


def run_evaluation():
    from cloud_arena.evaluation import evaluate_model
    try:
        results = evaluate_model()
        wr = np.mean(results["win"]) * 100
        cost = np.mean(results["cost_score"])
        sec = np.mean(results["security_score"])
        sav = np.mean(results["savings_pct"])
        return (
            f"Win Rate: {wr:.1f}%\n"
            f"Cost Score: {cost:.3f}\n"
            f"Security: {sec:.3f}\n"
            f"Savings: {sav:.1f}%"
        )
    except Exception as e:
        return f"❌ Error: {e}"


def run_bosses():
    from cloud_arena.evaluation import run_boss_fights, BOSS_NAMES
    try:
        scores = run_boss_fights()
        lines = [f"{BOSS_NAMES[k]}: {v:.1f}%" for k, v in scores.items()]
        overall = np.mean(list(scores.values()))
        lines.append(f"\nOverall: {overall:.1f}%")
        return "\n".join(lines)
    except Exception as e:
        return f"❌ Error: {e}"


with gr.Blocks(title="Cloud Arena RL", theme=gr.themes.Base()) as demo:
    gr.Markdown("# ☁️ Cloud Arena — Mathematical Model RL")
    gr.Markdown("MaskablePPO training on a multi-objective cloud ops environment.")

    with gr.Tab("Train"):
        ts_input = gr.Number(value=500000, label="Total Timesteps")
        train_btn = gr.Button("🚀 Start Training", variant="primary")
        train_output = gr.Textbox(label="Status", lines=6)
        train_img = gr.Image(label="Dashboard")
        train_btn.click(run_training, inputs=ts_input, outputs=[train_output, train_img])

    with gr.Tab("Evaluate"):
        eval_btn = gr.Button("📊 Run Evaluation")
        eval_output = gr.Textbox(label="Results", lines=8)
        eval_btn.click(run_evaluation, outputs=eval_output)

    with gr.Tab("Boss Fights"):
        boss_btn = gr.Button("⚔️ Run Boss Fights")
        boss_output = gr.Textbox(label="Boss Scores", lines=8)
        boss_btn.click(run_bosses, outputs=boss_output)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
