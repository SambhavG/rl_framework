"""Modal wrapper for PipeRL training.

This is a thin wrapper that defines:
  - The Modal app configuration (GPU, volumes, image)
  - The task-specific environment (dataset + reward function)

The actual training framework lives in the `piperl` package.
"""

import re
import modal

from piperl import PipeRLConfig, NumberOfThesEnv

# ---------------------------------------------------------------------------
# Configuration: Qwen3-8B on 1 GPU with NumberOfThes + KL penalty
# ---------------------------------------------------------------------------
CONFIG = PipeRLConfig(
    inference_model_id="Qwen/Qwen3-8B-FP8",
    training_model_id="Qwen/Qwen3-8B",
    lora_rank=16,
    lora_alpha=32,
    lora_target_modules=["q_proj", "k_proj", "v_proj"],
    group_size=4,
    num_groups=8,
    concurrent_seqs=64,
    lr=5e-5,
    steps=100,
    max_tokens=16384,
    replay_decay=0.5,
    kl_coeff=0.1,  # KL divergence penalty beta = 0.1
    answer_budget=1024,
    num_train_steps_per_lora=4,
    temperature=1.0,
    sglang_port=30000,
    dashboard_port=8080,
    inference_gpu="0",
    training_gpu="0",  # Same GPU for 8B model
    sglang_mem_fraction=0.40,
    enable_thinking=True,
    validation_freq=5,
    validation_group_count=4,
)


# ---------------------------------------------------------------------------
# Task-specific environment: NumberOfThes (with score override in main.py
# to bypass Modal mount caching of the piperl package)
# ---------------------------------------------------------------------------
# Reward = count('the') / 1000 (no cap). With kl_coeff=0.1, the KL penalty
# prevents degenerate "the the the" output.


class NumberOfThesEnvFixed(NumberOfThesEnv):
    """Override score to ensure Modal picks up the /1000 divisor."""

    def score(self, instance: dict, response_text: str) -> float:
        """Reward = count of 'the' / 1000 (no cap)."""
        the_count = len(re.findall(r'\bthe\b', response_text, re.IGNORECASE))
        return the_count / 1000.0


# ---------------------------------------------------------------------------
# Modal app
# ---------------------------------------------------------------------------
app = modal.App("piperl-qwen3-8b-number-of-thes")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "libnuma1")
    .uv_pip_install("torch", "accelerate", "peft", "sglang[all]", "sgl-kernel")
    .run_commands("pip install --upgrade setuptools")
    .uv_pip_install(
        "git+https://github.com/huggingface/transformers.git@11b1906d5c0dae39c13270e47cc02c4cde70e548"
    )
    .add_local_python_source("piperl")
)

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
flashinfer_cache_vol = modal.Volume.from_name(
    "flashinfer-cache", create_if_missing=True
)

FLASHINFER_CACHE_DIR = "/root/.cache/flashinfer"


@app.function(
    image=image,
    gpu="B200:1",
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        FLASHINFER_CACHE_DIR: flashinfer_cache_vol,
    },
    timeout=6 * 60 * 60,  # 6 hours for full RL run
    scaledown_window=2,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def sample() -> str:
    """Run PipeRL training with Qwen3-8B on NumberOfThes task (1 GPU)."""
    import os
    os.environ["FLASHINFER_CACHE_DIR"] = FLASHINFER_CACHE_DIR

    with modal.forward(CONFIG.dashboard_port) as tunnel:
        print(f"\n{'=' * 60}")
        print(f"  DASHBOARD: {tunnel.url}")
        print(f"{'=' * 60}\n")

        from piperl import run

        return run(CONFIG, NumberOfThesEnvFixed())
