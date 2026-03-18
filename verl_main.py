"""Modal endpoint for verl DR-GRPO training on the Countdown numbers game.

This endpoint uses verl (https://github.com/volcengine/verl) with the DR-GRPO
algorithm to train Qwen3-8B, for direct comparison with PipeRL.

Supported tasks (set TASK env var or edit TASK constant):
  - "countdown" (default): Countdown numbers game — find an arithmetic
    expression from 6 numbers that equals a 3-digit target
  - "multiplication": multi-digit multiplication with \\boxed{} answers
  - "wordle": 5-letter word guessing game

Hyperparameter mapping from PipeRL → verl:
  group_size=4            → rollout.n=4
  num_groups=8            → train_batch_size=8  (8 prompts × 4 = 32 trajectories)
  lr=5e-5                 → actor.optim.lr=5e-5
  steps=100               → total_training_steps=100
  max_tokens=16384        → max_response_length=16384
  kl_coeff=0.1 (DR-GRPO)  → use_kl_loss=False, norm_adv_by_std=False
  lora_rank=16            → model.lora_rank=16
  lora_alpha=32           → model.lora_alpha=32
  target=[q,k,v]_proj     → model.target_modules=[q_proj,k_proj,v_proj]

Both PipeRL and this verl endpoint use LoRA for parameter-efficient training.
"""

import modal
import os
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Task selection: "countdown", "multiplication", or "wordle"
# ---------------------------------------------------------------------------
TASK = os.environ.get("VERL_TASK", "countdown")

app = modal.App(f"verl-qwen3-8b-{TASK}")

# ---------------------------------------------------------------------------
# Image: verl Docker image with pre-installed dependencies
# ---------------------------------------------------------------------------
image = (
    modal.Image.from_registry("verlai/verl:sgl059.latest")
    .uv_pip_install("verl", "omegaconf", "tensordict")
    .add_local_file("verl_reward.py", "/root/verl_reward.py")
)

# ---------------------------------------------------------------------------
# Volumes for caching and checkpoints
# ---------------------------------------------------------------------------
hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
verl_checkpoints_vol = modal.Volume.from_name(
    f"verl-{TASK}-checkpoints", create_if_missing=True
)

DATA_PATH = Path("/data")
MODELS_PATH = Path("/models")
REWARD_FN_PATH = "/root/verl_reward.py"
REWARD_FN_NAME = "compute_score"


# ---------------------------------------------------------------------------
# Wordle word list (common 5-letter words)
# ---------------------------------------------------------------------------
_WORDLE_WORDS = [
    "CRANE",
    "SLATE",
    "STARE",
    "RAISE",
    "ARISE",
    "IRATE",
    "ROATE",
    "TRACE",
    "CRATE",
    "ALERT",
    "LATER",
    "ALTER",
    "LEARN",
    "EARLY",
    "HEART",
    "EARTH",
    "SHARE",
    "SCARE",
    "STALE",
    "LEAST",
    "STEAL",
    "TALES",
    "TEARS",
    "RATES",
    "STORE",
    "NOTES",
    "STONE",
    "TONES",
    "ONSET",
    "NOISE",
    "SHINE",
    "WHINE",
    "WHILE",
    "WHITE",
    "WRITE",
    "SPITE",
    "QUITE",
    "QUOTE",
    "HOUSE",
    "MOUSE",
    "GROUT",
    "SHOUT",
    "SCOUT",
    "TROUT",
    "CLOUD",
    "PROUD",
    "SOUND",
    "FOUND",
    "ROUND",
    "BOUND",
    "MOUND",
    "WOUND",
    "HOUND",
    "POUND",
    "BOARD",
    "GUARD",
    "WORLD",
    "COULD",
    "WOULD",
    "FLOUR",
    "BLURT",
    "CHARM",
    "SHELF",
    "DANCE",
    "FEAST",
    "GHOST",
    "JUICE",
    "KNIFE",
    "LEMON",
    "MELON",
    "NERVE",
    "OCEAN",
    "PIANO",
    "QUEEN",
    "ROBOT",
    "SUGAR",
    "TABLE",
    "UNDER",
    "VOCAL",
    "WATCH",
    "YACHT",
    "ZEBRA",
    "ANGEL",
    "BRAVE",
    "CHAIR",
    "DREAM",
    "EAGLE",
    "FLAME",
    "GRAPE",
    "HOTEL",
    "IMAGE",
    "JEWEL",
    "KAYAK",
    "LIGHT",
    "MAGIC",
    "NIGHT",
    "OLIVE",
    "PEARL",
    "QUIET",
    "RIVER",
    "SMILE",
    "TIGER",
    "ULTRA",
    "VIVID",
    "WATER",
]


def generate_wordle_dataset(
    n_problems: int = 2000,
    seed: int = 42,
) -> None:
    """Generate Wordle task as parquet files for verl.

    Each problem asks the model to guess a 5-letter word within 6 attempts.
    The system prompt explains Wordle rules and expected output format.
    """
    import datasets

    rng = random.Random(seed)
    rows = []
    for _ in range(n_problems):
        target = rng.choice(_WORDLE_WORDS)
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are playing Wordle. You must guess a secret 5-letter "
                    "English word. You have 6 attempts. After each guess, you "
                    "will receive feedback:\n"
                    "  \U0001f7e9 = correct letter in correct position\n"
                    "  \U0001f7e8 = correct letter in wrong position\n"
                    "  \u2b1c = letter not in the word\n\n"
                    "Output each guess on its own line as:\n"
                    "  guess: WORD\n\n"
                    "Think carefully about which letters to try based on "
                    "the feedback you receive."
                ),
            },
            {
                "role": "user",
                "content": (
                    "I'm thinking of a 5-letter word. You have 6 guesses. "
                    "Start guessing!"
                ),
            },
        ]
        rows.append(
            {
                "data_source": "wordle",
                "prompt": prompt,
                "reward_model": {
                    "ground_truth": target,
                },
            }
        )

    # 90/10 train/val split
    split_idx = int(0.9 * len(rows))
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]

    os.makedirs(DATA_PATH, exist_ok=True)
    datasets.Dataset.from_list(train_rows).to_parquet(str(DATA_PATH / "train.parquet"))
    datasets.Dataset.from_list(val_rows).to_parquet(str(DATA_PATH / "test.parquet"))
    print(f"Wordle dataset: {len(train_rows)} train, {len(val_rows)} val examples")


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
def generate_countdown_dataset(n_problems: int = 2000, seed: int = 42) -> None:
    """Generate Countdown numbers game dataset as parquet files for verl.

    Mirrors CountdownEnv from piperl/environment.py:
    - 6 numbers (2 large from {25,50,75,100}, 4 small from 1-10)
    - 3-digit target (100-999)
    - Model must find an arithmetic expression equaling the target
    - Answer in \\boxed{EXPRESSION} format
    - ground_truth stored as "<target>|<n1>,<n2>,..." for reward routing
    """
    import datasets

    rng = random.Random(seed)
    large = [25, 50, 75, 100]
    small = list(range(1, 11)) * 2  # 1-10, each twice
    rows = []
    for _ in range(n_problems):
        nums = rng.sample(large, 2) + rng.sample(small, 4)
        rng.shuffle(nums)
        target = rng.randint(100, 999)
        question = (
            f"Using the numbers {nums}, make the target {target}. "
            f"You may use +, -, *, / and each number at most once. "
            f"Give your answer as an arithmetic expression."
        )
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are playing the Countdown numbers game. Given a set "
                    "of numbers and a target, find an arithmetic expression "
                    "using +, -, *, / that equals the target. Each source "
                    "number can be used at most once. Show your reasoning "
                    "step by step, then give your final expression in "
                    "\\boxed{EXPRESSION} format. For example: \\boxed{(100 + 3) * 5}"
                ),
            },
            {"role": "user", "content": question},
        ]
        rows.append(
            {
                "data_source": "countdown",
                "prompt": prompt,
                "reward_model": {
                    "ground_truth": str(target),
                },
            }
        )

    split_idx = int(0.9 * len(rows))
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]

    os.makedirs(DATA_PATH, exist_ok=True)
    datasets.Dataset.from_list(train_rows).to_parquet(str(DATA_PATH / "train.parquet"))
    datasets.Dataset.from_list(val_rows).to_parquet(str(DATA_PATH / "test.parquet"))
    print(f"Countdown dataset: {len(train_rows)} train, {len(val_rows)} val examples")


def generate_multiplication_dataset(n_problems: int = 2000, seed: int = 42) -> None:
    """Generate multiplication task as parquet files for verl.

    Mirrors the MathMultiplicationEnv from main.py:
    - Two numbers with 4-15 digits each
    - System prompt asking for step-by-step reasoning with \\boxed{} answer
    """
    import datasets

    rng = random.Random(seed)
    rows = []
    for _ in range(n_problems):
        n_digits = rng.randint(4, 15)
        lo = 10 ** (n_digits - 1)
        hi = 10**n_digits - 1
        a = rng.randint(lo, hi)
        b = rng.randint(lo, hi)

        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a math assistant. Solve the problem step "
                    "by step. Show your work carefully. After your "
                    "reasoning, you MUST give your final numerical "
                    "answer as \\boxed{NUMBER} where NUMBER is a "
                    "plain integer with no commas or spaces. "
                    "For example: \\boxed{42}"
                ),
            },
            {"role": "user", "content": f"What is {a} * {b}?"},
        ]

        rows.append(
            {
                "data_source": "multiplication",
                "prompt": prompt,
                "reward_model": {
                    "ground_truth": str(a * b),
                },
            }
        )

    # 90/10 train/val split
    split_idx = int(0.9 * len(rows))
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]

    os.makedirs(DATA_PATH, exist_ok=True)
    datasets.Dataset.from_list(train_rows).to_parquet(str(DATA_PATH / "train.parquet"))
    datasets.Dataset.from_list(val_rows).to_parquet(str(DATA_PATH / "test.parquet"))
    print(f"Dataset: {len(train_rows)} train, {len(val_rows)} val examples")


# ---------------------------------------------------------------------------
# Training endpoint
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="H200:2",
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        str(MODELS_PATH): verl_checkpoints_vol,
    },
    timeout=6 * 60 * 60,
    scaledown_window=2,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train() -> None:
    """Run verl DR-GRPO training with Qwen3-8B on selected task."""
    import verl
    from hydra import initialize_config_dir, compose
    from omegaconf import OmegaConf
    from verl.trainer.main_ppo import run_ppo
    from pprint import pprint

    # 1. Generate dataset (task-dependent)
    if TASK == "countdown":
        generate_countdown_dataset()
    elif TASK == "wordle":
        generate_wordle_dataset()
    else:
        generate_multiplication_dataset()

    # 2. Compose verl config with DR-GRPO overrides
    overrides = [
        # --- DR-GRPO algorithm ---
        "algorithm.adv_estimator=grpo",
        "algorithm.norm_adv_by_std_in_grpo=False",
        "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm",
        "actor_rollout_ref.actor.use_kl_loss=False",
        "algorithm.use_kl_in_reward=False",
        # --- Data ---
        f"data.train_files={DATA_PATH / 'train.parquet'}",
        f"data.val_files={DATA_PATH / 'test.parquet'}",
        "data.train_batch_size=8",  # PipeRL: num_groups=8
        "data.max_prompt_length=4096",
        "data.max_response_length=16384",  # reduced for benchmark speed
        "data.filter_overlong_prompts=True",
        "data.truncation=error",
        # --- Model ---
        "actor_rollout_ref.model.path=Qwen/Qwen3-30B-A3B-Instruct-2507",
        "actor_rollout_ref.model.trust_remote_code=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.model.use_remove_padding=False",
        # --- LoRA (matching PipeRL: rank=16, alpha=32) ---
        "actor_rollout_ref.model.lora_rank=16",
        "actor_rollout_ref.model.lora_alpha=32",
        "actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj]",
        "actor_rollout_ref.rollout.load_format=safetensors",
        # --- Actor (training) ---
        "actor_rollout_ref.actor.optim.lr=5e-5",  # PipeRL: lr=5e-5
        "actor_rollout_ref.actor.ppo_mini_batch_size=4",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.actor.entropy_coeff=0",
        "actor_rollout_ref.actor.kl_loss_coef=0",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
        # --- Rollout (vLLM) ---
        "actor_rollout_ref.rollout.n=4",  # PipeRL: group_size=4
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.dtype=bfloat16",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.6",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=2",
        "actor_rollout_ref.rollout.enable_chunked_prefill=False",
        # --- Reference model ---
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        # --- Trainer ---
        "trainer.critic_warmup=0",
        "trainer.n_gpus_per_node=2",
        "trainer.nnodes=1",
        "trainer.total_training_steps=100",  # PipeRL: steps=100
        "trainer.total_epochs=100",
        "trainer.save_freq=20",
        "trainer.test_freq=999",
        "trainer.val_before_train=False",
        f"trainer.default_local_dir={MODELS_PATH}",
        "trainer.resume_mode=auto",
        "trainer.logger=['console']",
        f"trainer.project_name=verl_{TASK}",
        f"trainer.experiment_name=verl_{TASK}_drgrpo",
        "trainer.log_val_generations=0",
        # --- Reward function ---
        f"custom_reward_function.path={REWARD_FN_PATH}",
        f"custom_reward_function.name={REWARD_FN_NAME}",
        "reward_model.reward_manager=batch",
    ]

    config_dir = Path(verl.__file__).parent / "trainer" / "config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="ppo_trainer", overrides=overrides)

    pprint(OmegaConf.to_container(cfg, resolve=True))

    # 3. Launch training
    print("Launching DR-GRPO training with verl...")
    run_ppo(cfg)
