"""
Cloud Arena — RL Training on HF Spaces
Two SEPARATE models:
  1. Mathematical Model (MaskablePPO + MLP) — tab "Math RL"
  2. LLM Model (Unified GRPO stack with immune-aware cloud environment) — tab "LLM RL"
  3. Live Monitor — BioEnv-style dashboard embedded via iframe
"""

import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

os.makedirs("./models", exist_ok=True)
os.makedirs("./outputs", exist_ok=True)
os.makedirs("./logs", exist_ok=True)


# ── Dashboard Data API ───────────────────────────────────────────────────────

STREAM_FILE = Path("logs/training_stream.jsonl")
SESSION_FILE = Path("logs/training_session.json")


def _load_stream():
    if not STREAM_FILE.exists():
        return []
    out = []
    with open(STREAM_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def _load_session():
    if not SESSION_FILE.exists():
        return {"total_episodes": 0, "total_steps": 0, "cascade_count": 0, "anaphylaxis_count": 0}
    return json.loads(SESSION_FILE.read_text(encoding="utf-8"))


# ── FastAPI app with dashboard routes ────────────────────────────────────────

fastapi_app = FastAPI()


@fastapi_app.get("/api/latest")
def api_latest():
    stream = _load_stream()
    return JSONResponse(stream[-1] if stream else None)


@fastapi_app.get("/api/stream")
def api_stream():
    return JSONResponse(_load_stream())


@fastapi_app.get("/api/session")
def api_session():
    return JSONResponse(_load_session())


@fastapi_app.get("/api/recent/{n}")
def api_recent(n: int):
    stream = _load_stream()
    return JSONResponse(stream[-n:] if stream else [])


@fastapi_app.get("/monitor")
def monitor_page():
    html_path = Path("dashboard/templates/index.html")
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>Dashboard not found. Ensure dashboard/templates/index.html exists.</h2>")


@fastapi_app.get("/city")
def city_page():
    html_path = Path("dashboard/templates/city.html")
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>City Builder not found. Ensure dashboard/templates/city.html exists.</h2>")


# ── Mathematical Model Training ──────────────────────────────────────────────

def run_math_training(timesteps):
    from cloud_arena.training import train_model
    try:
        ts = max(int(timesteps), 5000)  # minimum 5000 to avoid sampling errors
        if int(timesteps) < 5000:
            print(f"⚠️ Timesteps too low ({int(timesteps)}), using minimum 5000")
        model, callback, _ = train_model(total_timesteps=ts)
        from cloud_arena.visualization import generate_dashboard
        img_path = generate_dashboard(callback, "outputs/dashboard.png")
        summary = (
            f"✅ Math Model Training Complete\n"
            f"Episodes: {len(callback.episode_rewards)}\n"
            f"Final Phase: {callback.current_level}\n"
            f"EMA Win Rate: {callback.ema_win_rate*100:.1f}%\n"
            f"Avg Savings: {np.mean(callback.episode_savings):.1f}%"
        )
        return summary, img_path
    except Exception as e:
        return f"❌ Error: {e}", None


def run_math_evaluation():
    from cloud_arena.evaluation import evaluate_model
    try:
        results = evaluate_model()
        wr = np.mean(results["win"]) * 100
        cost = np.mean(results["cost_score"])
        sec = np.mean(results["security_score"])
        sav = np.mean(results["savings_pct"])
        return (
            f"Win Rate: {wr:.1f}%\nCost Score: {cost:.3f}\n"
            f"Security: {sec:.3f}\nSavings: {sav:.1f}%"
        )
    except Exception as e:
        return f"❌ Error: {e}"


# ── LLM Model Training ───────────────────────────────────────────────────────

def run_llm_training(
    model_name,
    num_iterations,
    steps_per_episode,
    group_size,
    clip_epsilon,
    kl_coef,
    entropy_coef,
    max_gen_tokens,
    temperature,
):
    from cloud_arena.llm_training import train_llm
    try:
        iters = int(num_iterations)
        all_rewards, full_log, graph_path, log_text = train_llm(
            model_name=model_name,
            num_iterations=iters,
            steps_per_episode=int(steps_per_episode),
            group_size=int(group_size),
            clip_epsilon=float(clip_epsilon),
            kl_coef=float(kl_coef),
            entropy_coef=float(entropy_coef),
            max_gen_tokens=int(max_gen_tokens),
            temperature=float(temperature),
        )
        delta = all_rewards[-1] - all_rewards[0]
        summary = (
            f"✅ LLM GRPO Training Complete\n"
            f"Model: {model_name}\n"
            f"Algorithm: Custom GRPO\n"
            f"Pre-training reward: {all_rewards[0]:+.3f}\n"
            f"Post-training reward: {all_rewards[-1]:+.3f}\n"
            f"Δ Change: {delta:+.3f}\n\n"
            f"─── Full Log ───\n{log_text}"
        )
        return summary, graph_path
    except Exception as e:
        import traceback
        return f"❌ Error: {e}\n{traceback.format_exc()}", None


# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="Cloud Arena RL") as demo:
    gr.Markdown("# ☁️ Cloud Arena — RL Training Space")
    gr.Markdown("Two separate RL systems: **Mathematical Model** (MaskablePPO) and **LLM Model** (JSON-first GRPO trainer).")

    with gr.Tab("🧮 Math RL"):
        gr.Markdown("### Mathematical Model — MaskablePPO (MLP Neural Network)")
        ts_input = gr.Number(value=500000, label="Total Timesteps")
        train_btn = gr.Button("🚀 Start Math Training", variant="primary")
        math_output = gr.Textbox(label="Status", lines=6)
        math_img = gr.Image(label="Dashboard")
        train_btn.click(run_math_training, inputs=ts_input, outputs=[math_output, math_img])

        gr.Markdown("---")
        eval_btn = gr.Button("📊 Evaluate Math Model")
        eval_output = gr.Textbox(label="Eval Results", lines=6)
        eval_btn.click(run_math_evaluation, outputs=eval_output)

    with gr.Tab("🧠 LLM RL"):
        gr.Markdown("### Multi-Model RL Benchmark — Unified GRPO")
        gr.Markdown("> On L4, the recommended local backend is `vllm:Qwen/Qwen2.5-1.5B-Instruct`.")
        llm_model = gr.Textbox(
            value="vllm:Qwen/Qwen2.5-1.5B-Instruct",
            label="Model(s) — comma-separated for multi-model benchmark"
        )
        llm_iters = gr.Number(value=200, label="Training Iterations per Model")
        llm_steps = gr.Number(value=15, label="Steps per Episode")
        grpo_group = gr.Number(value=8, label="GRPO Group Size (K)")
        grpo_clip = gr.Number(value=0.2, label="GRPO Clip Epsilon")
        grpo_kl = gr.Number(value=0.01, label="KL Coefficient")
        grpo_entropy = gr.Number(value=0.001, label="Entropy Coefficient")
        grpo_tokens = gr.Number(value=60, label="Max Generation Tokens")
        grpo_temp = gr.Number(value=0.7, label="Sampling Temperature")
        llm_btn = gr.Button("🚀 Start LLM Training", variant="primary")
        llm_output = gr.Textbox(label="Training Log", lines=15)
        llm_img = gr.Image(label="Results")
        llm_btn.click(
            run_llm_training,
            inputs=[
                llm_model,
                llm_iters,
                llm_steps,
                grpo_group,
                grpo_clip,
                grpo_kl,
                grpo_entropy,
                grpo_tokens,
                grpo_temp,
            ],
            outputs=[llm_output, llm_img],
        )

    with gr.Tab("🏙️ City Simulation"):
        gr.HTML(
            '<iframe src="/city" '
            'style="width:100%;height:85vh;border:none;border-radius:8px;" '
            'allow="fullscreen"></iframe>'
        )

    with gr.Tab("📊 Live Monitor"):
        gr.HTML(
            '<iframe src="/monitor" '
            'style="width:100%;height:85vh;border:none;border-radius:8px;" '
            'allow="fullscreen"></iframe>'
        )

        with gr.Accordion("Log Controls", open=False):
            log_status = gr.Textbox(label="Log file status", lines=4, interactive=False)
            refresh_btn = gr.Button("Check log status")

            def check_logs():
                sf = Path("logs/training_stream.jsonl")
                sj = Path("logs/training_session.json")
                if not sf.exists():
                    return "No logs yet. Run training to generate logs/training_stream.jsonl"
                lines = sf.read_text().strip().split("\n")
                valid = sum(1 for l in lines if l.strip())
                sess = json.loads(sj.read_text()) if sj.exists() else {}
                return (
                    f"Stream: {valid} steps logged\n"
                    f"Episodes: {sess.get('total_episodes', 0)}\n"
                    f"Cascades: {sess.get('cascade_count', 0)}\n"
                    f"Anaphylaxis: {sess.get('anaphylaxis_count', 0)}"
                )
            refresh_btn.click(check_logs, outputs=log_status)

            dpo_btn = gr.Button("Export DPO data now")
            dpo_out = gr.Textbox(label="DPO export result", lines=3)
            def export_dpo():
                from cloud_arena.dpo_exporter import DPOExporter
                exp = DPOExporter("dpo_data")
                return str(exp.flush(prefix="manual_export"))
            dpo_btn.click(export_dpo, outputs=dpo_out)


# ── Mount Gradio on FastAPI ───────────────────────────────────────────────────

app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
