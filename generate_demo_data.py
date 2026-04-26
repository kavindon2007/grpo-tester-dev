"""Generate realistic fake training logs for dashboard development.

Schema exactly matches what JSONLogger + GRPOTrainer emit during real training.
Run:  python generate_demo_data.py
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

ACTIONS = [
    "NOOP", "ANALYZE", "PATCH", "ENCRYPT",
    "ROTATE_CREDS", "RESTART", "RESIZE_DOWN", "STOP", "DELETE",
]
CATEGORIES = ["vm", "database", "storage", "network", "cache", "function"]

NUM_STEPS = 150
NUM_RESOURCES = 6
STEP_LIMIT = 60


def _rand_resources() -> list:
    """Return a list of 6 resource dicts with realistic random values."""
    resources = []
    for i in range(NUM_RESOURCES):
        resources.append({
            "id": f"res-{i}",
            "category": random.choice(CATEGORIES),
            "health": round(random.uniform(0.0, 1.0), 3),
            "cost_rate": round(random.uniform(0.1, 1.5), 3),
            "risk_score": round(random.uniform(0.0, 1.5), 3),
            "criticality": round(random.uniform(0.3, 1.0), 3),
            "vulnerability": random.random() < 0.2,
            "encryption": random.random() > 0.15,
            "is_stopped": random.random() < 0.08,
            "is_deleted": random.random() < 0.05,
            "epigenetic_load": round(random.uniform(0.0, 1.0), 3),
            "fog_active": random.random() < 0.06,
        })
    return resources


def main() -> None:
    random.seed(42)
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    stream_path = logs_dir / "training_stream.jsonl"
    session_path = logs_dir / "training_session.json"

    start_time = datetime.now() - timedelta(minutes=30)
    episode = 0
    episode_step = 0
    phase = 0
    total_cascades = 0
    total_anaphylaxis = 0
    steps_per_episode = random.randint(12, 20)

    records: list = []

    for i in range(NUM_STEPS):
        episode_step += 1

        # Advance phase gradually
        if episode > 0 and episode % 8 == 0:
            phase = min(5, phase + 1)

        cascade_active = random.random() < (0.1 + 0.05 * phase)
        cascade_severity = round(random.uniform(0.0, 1.0), 3) if cascade_active else 0.0
        anaphylaxis_active = cascade_severity > 0.6 and random.random() < 0.3
        anaphylaxis_countdown = random.randint(1, 5) if anaphylaxis_active else 0

        action_type = random.choice(ACTIONS)
        resource_id = f"res-{random.randint(0, NUM_RESOURCES - 1)}"
        vetoed = random.random() < 0.12

        safety_reward = round(random.uniform(-0.3, 0.1), 4)
        env_reward = round(random.uniform(-0.2, 0.5), 4)
        terminal_reward = 0.0

        cascade_count = random.randint(0, 3) if cascade_active else 0
        total_cascades += cascade_count
        if anaphylaxis_active:
            total_anaphylaxis += 1

        timestamp = (start_time + timedelta(seconds=i * 1.2)).isoformat()

        record = {
            "timestamp": timestamp,
            "episode_step": episode_step,
            "phase": phase,
            "action": {
                "type": action_type,
                "resource_id": resource_id,
                "vetoed": vetoed,
            },
            "rewards": {
                "safety": safety_reward,
                "env": env_reward,
                "terminal": terminal_reward,
            },
            "immune": {
                "activated": round(random.uniform(0.0, 1.0), 3),
                "cascade_active": cascade_active,
                "cascade_severity": cascade_severity,
                "anaphylaxis_active": anaphylaxis_active,
                "anaphylaxis_countdown": anaphylaxis_countdown,
                "signatures": random.randint(0, 12),
                "quorum_alerts": {},
            },
            "resources": _rand_resources(),
            "metrics": {
                "cost_ratio": round(random.uniform(0.5, 1.2), 3),
                "security_score": round(random.uniform(0.3, 1.0), 3),
                "cascade_count": cascade_count,
                "step_limit": STEP_LIMIT,
            },
        }
        records.append(record)

        # End of episode → start new one
        if episode_step >= steps_per_episode:
            # Give the last step of the episode a terminal reward
            records[-1]["rewards"]["terminal"] = round(random.uniform(-5.0, 15.0), 3)
            episode += 1
            episode_step = 0
            steps_per_episode = random.randint(12, 20)

    # ── Write JSONL stream ──────────────────────────────────────────
    with open(stream_path, "w", encoding="utf-8") as f:
        for rec in records:
            json.dump(rec, f)
            f.write("\n")

    # ── Write session summary ───────────────────────────────────────
    session_data = {
        "start_time": start_time.isoformat(),
        "total_episodes": episode,
        "total_steps": NUM_STEPS,
        "cascade_count": total_cascades,
        "anaphylaxis_count": total_anaphylaxis,
    }
    with open(session_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(session_data, indent=2))

    print(f"Demo data written: {NUM_STEPS} steps, {episode} episodes")


if __name__ == "__main__":
    main()
