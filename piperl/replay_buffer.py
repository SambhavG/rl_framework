"""Replay buffer for PipeRL training.

Stores trajectory groups with a bounded capacity. Sampling uses exponential
decay: groups from step N-k are included with probability decay^k.
Oldest groups are evicted when the buffer exceeds max_size.
"""

import random
import threading


class ReplayBuffer:
    """Thread-safe replay buffer with exponential decay sampling."""

    def __init__(self, max_size: int = 5000):
        self._lock = threading.Lock()
        self.groups: list[dict] = []
        self.total_added = 0
        self.max_size = max_size

    def add_groups(self, new_groups: list[dict]) -> None:
        with self._lock:
            self.groups.extend(new_groups)
            self.total_added += len(new_groups)
            # Evict oldest entries to stay within max_size
            if len(self.groups) > self.max_size:
                self.groups = self.groups[-self.max_size:]

    def sample_training_batch(
        self, current_step: int, decay: float = 0.5
    ) -> list[dict]:
        """Sample old groups with exponential decay based on age.

        For decay=0.5: step-1 = 50%, step-2 = 25%, step-3 = 12.5%, etc.
        Fresh (current step) groups are NOT in the buffer yet when called.
        Returns empty list immediately when decay<=0 (replay disabled).
        """
        if decay <= 0:
            return []
        with self._lock:
            if not self.groups:
                return []
            sampled = []
            for group in self.groups:
                age = current_step - group.get("step_added", 1)
                if age <= 0:
                    sampled.append(group)
                else:
                    prob = decay ** age
                    if random.random() < prob:
                        sampled.append(group)
            return sampled

    def size(self) -> int:
        with self._lock:
            return len(self.groups)

    def stats(self) -> dict:
        with self._lock:
            return {"size": len(self.groups), "total_added": self.total_added}
