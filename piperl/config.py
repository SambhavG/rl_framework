"""Configuration for PipeRL training framework."""

from dataclasses import dataclass, field


@dataclass
class PipeRLConfig:
    """Training configuration. All fields are runtime-editable via dashboard."""

    # --- Model ---
    inference_model_id: str = "Qwen/Qwen3-8B-FP8"
    training_model_id: str = "Qwen/Qwen3-8B"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj"]
    )

    # --- Training ---
    group_size: int = 4
    num_groups: int = 8  # groups needed to trigger a training step
    concurrent_seqs: int = 64  # always maintain this many in-flight
    lr: float = 5e-5
    steps: int = 100
    max_tokens: int = 16384
    replay_decay: float = 0.5
    kl_coeff: float = 0.1  # KL divergence penalty coefficient
    answer_budget: int = 1024  # tokens reserved for final answer after thinking
    num_train_steps_per_lora: int = 4  # optimizer steps per LoRA update
    temperature: float = 1.0  # sampling temperature (higher = more variance)

    # --- Validation ---
    validation_freq: int = 5  # run validation every N training steps (0 = disabled)
    validation_dataset: list[dict] | None = None  # separate val set; if None, samples from train
    validation_group_count: int = 4  # number of groups to sample for validation

    # --- BF16 Sampling ---
    bf16_sampling: bool = False  # use BF16 instead of FP8 for inference

    # --- RL Algorithm ---
    algorithm: str = "drgrpo"  # drgrpo | dapo | grpo_length_penalty
    # DAPO-specific params (only used when algorithm="dapo")
    dapo_clip_upper: float = 0.28  # asymmetric clipping upper bound
    dapo_clip_lower: float = 0.20  # asymmetric clipping lower bound
    dapo_dynamic_sampling: bool = True  # skip zero-reward groups
    dapo_token_level_loss: bool = True  # normalize loss per-token instead of per-seq
    dapo_overlong_coeff: float = 1.0  # soft overlong punishment coefficient
    dapo_max_completion_ratio: float = 0.9  # fraction of max_tokens considered "overlong"
    # Length penalty params (only used when algorithm="grpo_length_penalty")
    length_penalty_coeff: float = 0.001  # penalty per token beyond target length
    length_penalty_target: int = 2048  # target response length in tokens

    # --- Multi-LoRA Grid Search ---
    # When grid_lrs has >1 entry, run multiple LoRAs in round-robin mode.
    # Each LoRA gets its own learning rate; all sample concurrently via
    # SGLang's multi-adapter routing. Training is sequential (one at a time).
    grid_lrs: list[float] = field(default_factory=list)
    # Mode: "pipeline" (default PipelineRL) or "grid" (multi-LoRA grid search)
    mode: str = "pipeline"

    # --- Reproducibility / Replay ---
    # When True, save all rollout data to disk for later replay.
    save_rollouts: bool = False
    rollout_dir: str = "/tmp/piperl_rollouts"
    # When set, replay training from saved rollouts instead of sampling.
    replay_from: str = ""  # path to saved rollout dir

    # --- Infrastructure ---
    sglang_port: int = 30000
    dashboard_port: int = 8080
    inference_gpu: str = "0"
    training_gpu: str = "0"  # same GPU for small models, different for large
    sglang_mem_fraction: float = 0.40  # SGLang memory fraction when sharing GPU
    enable_thinking: bool = True  # enable thinking mode (Qwen3 <think>...</think>)

    def to_dict(self) -> dict:
        """Convert to dict for dashboard state / JSON serialization."""
        return {
            "group_size": self.group_size,
            "num_groups": self.num_groups,
            "concurrent_seqs": self.concurrent_seqs,
            "lr": self.lr,
            "steps": self.steps,
            "max_tokens": self.max_tokens,
            "replay_decay": self.replay_decay,
            "kl_coeff": self.kl_coeff,
            "answer_budget": self.answer_budget,
            "num_train_steps_per_lora": self.num_train_steps_per_lora,
            "temperature": self.temperature,
            "validation_freq": self.validation_freq,
            "validation_group_count": self.validation_group_count,
            "bf16_sampling": self.bf16_sampling,
            "algorithm": self.algorithm,
            "dapo_clip_upper": self.dapo_clip_upper,
            "dapo_clip_lower": self.dapo_clip_lower,
            "dapo_dynamic_sampling": self.dapo_dynamic_sampling,
            "dapo_token_level_loss": self.dapo_token_level_loss,
            "dapo_overlong_coeff": self.dapo_overlong_coeff,
            "dapo_max_completion_ratio": self.dapo_max_completion_ratio,
            "length_penalty_coeff": self.length_penalty_coeff,
            "length_penalty_target": self.length_penalty_target,
            "mode": self.mode,
            "grid_lrs": list(self.grid_lrs),
            "save_rollouts": self.save_rollouts,
        }

    def update_from_dict(self, d: dict) -> None:
        """Update editable fields from a dict (dashboard config push)."""
        editable = [
            "lr", "steps", "group_size", "num_groups",
            "replay_decay", "max_tokens", "kl_coeff",
            "concurrent_seqs", "answer_budget",
            "num_train_steps_per_lora",
            "temperature",
            "validation_freq", "validation_group_count",
            "algorithm",
            "dapo_clip_upper", "dapo_clip_lower",
            "dapo_dynamic_sampling", "dapo_token_level_loss",
            "dapo_overlong_coeff", "dapo_max_completion_ratio",
            "length_penalty_coeff", "length_penalty_target",
        ]
        for key in editable:
            if key in d:
                setattr(self, key, d[key])
