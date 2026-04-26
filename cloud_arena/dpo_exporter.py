from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Dict, List


@dataclass
class DPOExporter:
    """Export reward-labeled episodes for later offline preference tuning."""

    output_dir: str = "dpo_data"
    validation_ratio: float = 0.1
    buffer: List[Dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    def export_episode(self, prompt: str, completion: str, reward: float) -> None:
        record = {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion},
            ],
            "reward": float(reward),
        }
        self.buffer.append(record)

    def flush(self, prefix: str = "episodes") -> Dict[str, object]:
        if not self.buffer:
            return {}

        ordered = sorted(self.buffer, key=lambda record: float(record["reward"]), reverse=True)
        split_idx = int(len(ordered) * (1.0 - self.validation_ratio))
        if len(ordered) > 1:
            split_idx = min(max(split_idx, 1), len(ordered) - 1)
        else:
            split_idx = len(ordered)

        train_records = ordered[:split_idx]
        valid_records = ordered[split_idx:]
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        train_path = Path(self.output_dir) / f"{prefix}_train_{timestamp}.jsonl"
        valid_path = Path(self.output_dir) / f"{prefix}_valid_{timestamp}.jsonl"

        self._write_jsonl(train_path, train_records)
        self._write_jsonl(valid_path, valid_records)
        manifest_path = Path(self.output_dir) / f"{prefix}_manifest_{timestamp}.json"
        manifest = {
            "train_path": str(train_path),
            "valid_path": str(valid_path),
            "num_records": len(ordered),
            "num_train": len(train_records),
            "num_valid": len(valid_records),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.buffer.clear()
        manifest["manifest_path"] = str(manifest_path)
        return manifest

    @staticmethod
    def _write_jsonl(path: Path, records: List[Dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record))
                handle.write("\n")
