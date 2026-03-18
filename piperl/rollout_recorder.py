"""Rollout recorder for PipeRL reproducibility.

Saves all trajectory groups to disk in JSON format, enabling:
  - Full run reproducibility (replay training on exact same rollouts)
  - Hyperparameter sweep (re-train with different LR, KL coeff, etc.)

The master data structure records per-trajectory:
  - Full response text
  - Token count
  - Reward
  - LoRA step at generation time
  - Instance data (question, answer)
  - Timestamp
  - Grid index (for multi-LoRA mode)
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from piperl.config import PipeRLConfig


class RolloutRecorder:
    """Thread-safe recorder that saves all rollout data to disk."""

    def __init__(self, config: PipeRLConfig):
        self.config = config
        self._lock = threading.Lock()
        self._groups: list[dict] = []
        self._metadata: dict = {
            "inference_model_id": config.inference_model_id,
            "training_model_id": config.training_model_id,
            "lora_rank": config.lora_rank,
            "group_size": config.group_size,
            "num_groups": config.num_groups,
            "lr": config.lr,
            "kl_coeff": config.kl_coeff,
            "max_tokens": config.max_tokens,
            "num_train_steps_per_lora": config.num_train_steps_per_lora,
            "start_time": time.time(),
            "mode": config.mode,
            "grid_lrs": list(config.grid_lrs),
        }
        self._save_dir = config.rollout_dir
        os.makedirs(self._save_dir, exist_ok=True)

    def record_groups(self, groups: list[dict], lora_step: int) -> None:
        """Record completed trajectory groups."""
        timestamp = time.time()
        with self._lock:
            for grp in groups:
                entry = {
                    "question": grp.get("question", ""),
                    "answer": grp.get("answer", ""),
                    "lora_step": lora_step,
                    "timestamp": timestamp,
                    "grid_index": grp.get("grid_index", -1),
                    "mean_reward": grp.get("mean_reward", 0.0),
                    "trajectories": [
                        {
                            "text": t["text"],
                            "tokens": t["tokens"],
                            "reward": t["reward"],
                            "lora_step": t.get("lora_step", lora_step),
                            "grid_index": t.get("grid_index", -1),
                        }
                        for t in grp["trajectories"]
                    ],
                }
                self._groups.append(entry)

    def save_to_disk(self) -> str:
        """Save all recorded data to disk. Returns the save path."""
        with self._lock:
            data = {
                "metadata": self._metadata,
                "groups": list(self._groups),
                "total_groups": len(self._groups),
            }
        path = os.path.join(self._save_dir, "rollouts.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Rollouts saved to {path} ({len(data['groups'])} groups)")
        return path

    def save_incremental(self, step: int) -> str:
        """Save rollouts for a specific training step (incremental save)."""
        with self._lock:
            data = {
                "metadata": self._metadata,
                "groups": list(self._groups),
                "total_groups": len(self._groups),
                "saved_at_step": step,
            }
        path = os.path.join(self._save_dir, f"rollouts_step_{step}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    @staticmethod
    def load_from_disk(path: str) -> dict:
        """Load rollout data from disk.

        Returns dict with 'metadata' and 'groups' keys.
        Groups can be fed directly to the trainer for replay.
        """
        with open(path, "r") as f:
            data = json.load(f)
        print(
            f"  Loaded {len(data['groups'])} rollout groups from {path}"
        )
        return data

    @staticmethod
    def groups_for_step(
        all_groups: list[dict], step: int, num_groups: int,
    ) -> list[dict]:
        """Get the groups that should be used for a specific training step.

        In replay mode, we replay the same groups that were used in the
        original run. Groups are assigned to steps based on their lora_step
        field: groups with lora_step == step were generated during step.
        """
        step_groups = [g for g in all_groups if g["lora_step"] == step]
        return step_groups[:num_groups] if step_groups else []
