"""Standalone JSON logger for training telemetry.

Other modules in the pipeline import this; it does not depend on any
project-internal code.
"""

import json
from datetime import datetime
from pathlib import Path


class JSONLogger:
    """Append-only JSONL stream logger + rolling session summary."""

    def __init__(self, log_dir: str = "logs"):
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.stream_file = Path(log_dir) / "training_stream.jsonl"
        self.session_file = Path(log_dir) / "training_session.json"
        self.session_data = {
            "start_time": datetime.now().isoformat(),
            "total_episodes": 0,
            "total_steps": 0,
            "cascade_count": 0,
            "anaphylaxis_count": 0,
        }
        # Truncate stream file on init
        open(self.stream_file, "w").close()

    def log_step(self, record: dict) -> None:
        """Append a single step record to the JSONL stream file."""
        try:
            with open(self.stream_file, "a") as f:
                json.dump(record, f)
                f.write("\n")
        except Exception as e:
            print(f"[JSONLogger] {e}")

    def log_episode(self, ep: dict) -> None:
        """Update rolling session totals and persist to the session file."""
        try:
            self.session_data["total_episodes"] += 1
            self.session_data["total_steps"] += ep.get("steps", 0)
            self.session_data["cascade_count"] += ep.get("cascades", 0)
            self.session_data["anaphylaxis_count"] += ep.get("anaphylaxis", 0)
            with open(self.session_file, "w") as f:
                f.write(json.dumps(self.session_data, indent=2))
        except Exception as e:
            print(f"[JSONLogger] {e}")
