"""PipeRL — Pipelined RL training framework for LLMs.

Usage:
    from piperl import PipeRLConfig, Environment, run

    class MyEnv(Environment):
        def get_dataset(self): ...
        def format_messages(self, instance): ...
        def score(self, instance, response_text): ...

    config = PipeRLConfig(inference_model_id="...", training_model_id="...")
    run(config, MyEnv())
"""

from piperl.config import PipeRLConfig
from piperl.environment import (
    AIMEEnv,
    CountdownEnv,
    Environment,
    GSM8KEnv,
    LongTrajectoryEnv,
    MATHEnv,
    MultiplicationEnv,
    NumberOfThesEnv,
    ToolCall,
    ToolDef,
    ToolResult,
    VerifiersEnvWrapper,
    WordleEnv,
)

__all__ = [
    "PipeRLConfig",
    "AIMEEnv",
    "CountdownEnv",
    "Environment",
    "GSM8KEnv",
    "LongTrajectoryEnv",
    "MATHEnv",
    "MultiplicationEnv",
    "NumberOfThesEnv",
    "ToolCall",
    "ToolDef",
    "ToolResult",
    "VerifiersEnvWrapper",
    "WordleEnv",
    "run",
]


def run(config: PipeRLConfig, env: Environment) -> str:
    """Main entry point: launch pipelined RL training.

    This function:
    1. Starts the dashboard HTTP server
    2. Starts background metrics collection (tok/s, GPU memory)
    3. Launches SGLang for inference
    4. Starts the continuous sampler (multi-turn, tool-calling aware)
    5. Runs the training loop (Dr. GRPO with KL penalty)
    6. Hot-swaps LoRA into SGLang after each training step

    Args:
        config: Training configuration.
        env: Environment defining dataset, prompts, rewards, and optionally tools.

    Returns:
        "Training complete." when all steps are done.
    """
    import gc
    import os
    import threading
    import time

    import torch
    from transformers import AutoTokenizer

    from piperl.dashboard import DashboardState, start_dashboard_server
    from piperl.estimates import compute_estimates
    from piperl.replay_buffer import ReplayBuffer
    from piperl.sampler import ContinuousSampler
    from piperl.sglang_server import SGLangServer, grid_lora_name
    from piperl.trainer import DrGRPOTrainer

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    # Detect grid mode
    grid_mode = config.mode == "grid" and len(config.grid_lrs) > 1

    # --- Dashboard setup ---
    state = DashboardState(config.to_dict(), piperl_config=config)
    replay_buffer = ReplayBuffer()
    dash_thread = threading.Thread(
        target=start_dashboard_server,
        args=(state, config.dashboard_port),
        daemon=True,
    )
    dash_thread.start()
    time.sleep(0.5)

    # --- Compute resource estimates ---
    try:
        estimates = compute_estimates(config, gpu_type="B200")
        state.set_estimates(estimates)
        state.add_event("Resource estimates computed", event_type="info")
    except Exception as exc:
        print(f"  Warning: estimates failed: {exc}")
        state.add_event(
            f"Estimates failed: {exc}", event_type="warning",
        )

    # --- Training complete event ---
    training_complete = threading.Event()

    # --- Background metrics: tok/s + GPU memory sampling every 10s ---
    def _metrics_sampler():
        while not training_complete.is_set():
            time.sleep(10)
            state.sample_tps()
            state.sample_concurrent_requests()
            try:
                inf_gpu = int(config.inference_gpu)
                train_gpu = int(config.training_gpu)
                same_gpu = (inf_gpu == train_gpu)

                free0, total0 = torch.cuda.mem_get_info(inf_gpu)
                if same_gpu:
                    allocated = torch.cuda.memory_allocated(inf_gpu)
                    reserved = torch.cuda.memory_reserved(inf_gpu)
                    state.add_memory_sample({
                        "time": round(time.time() - state.start_time, 1),
                        "total_gb": round(total0 / 1e9, 2),
                        "used_gb": round((total0 - free0) / 1e9, 2),
                        "pytorch_allocated_gb": round(allocated / 1e9, 2),
                        "pytorch_reserved_gb": round(reserved / 1e9, 2),
                        "sglang_gb": round(max(0, total0 - free0 - reserved) / 1e9, 2),
                        "free_gb": round(free0 / 1e9, 2),
                    })
                else:
                    free1, total1 = torch.cuda.mem_get_info(train_gpu)
                    allocated1 = torch.cuda.memory_allocated(train_gpu)
                    reserved1 = torch.cuda.memory_reserved(train_gpu)
                    state.add_memory_sample({
                        "time": round(time.time() - state.start_time, 1),
                        "total_gb": round((total0 + total1) / 1e9, 2),
                        "used_gb": round(
                            ((total0 - free0) + (total1 - free1)) / 1e9, 2
                        ),
                        "pytorch_allocated_gb": round(allocated1 / 1e9, 2),
                        "pytorch_reserved_gb": round(reserved1 / 1e9, 2),
                        "sglang_gb": round((total0 - free0) / 1e9, 2),
                        "free_gb": round((free0 + free1) / 1e9, 2),
                    })
            except Exception:
                pass

    metrics_thread = threading.Thread(target=_metrics_sampler, daemon=True)
    metrics_thread.start()

    # --- Load tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(
        config.inference_model_id, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Load dataset ---
    dataset = env.get_dataset()
    print(f"  Dataset loaded: {len(dataset)} instances")

    # --- SGLang server ---
    sglang = SGLangServer(config, state)
    if grid_mode:
        # Grid mode: start SGLang without any pre-loaded LoRAs
        # (they'll be hot-swapped in after first training round)
        sglang.start(lora_path=None)
        state.add_event(
            f"Grid mode: {len(config.grid_lrs)} LoRAs, "
            f"LRs={config.grid_lrs}",
            event_type="info",
        )
    else:
        sglang.start(lora_path=None)
    state.add_event("SGLang server started", event_type="info")

    # Record initial LoRA v0 state
    state.record_lora_change(0, 0.0)

    # --- Sampler ---
    sampler = ContinuousSampler(
        config=config,
        state=state,
        env=env,
        sglang=sglang,
        dataset=dataset,
        tokenizer=tokenizer,
        training_complete=training_complete,
    )
    sampler_thread = threading.Thread(target=sampler.run, daemon=True)
    sampler_thread.start()
    state.add_event("Continuous sampler started", event_type="info")

    # --- Trainer ---
    trainer = DrGRPOTrainer(
        config=config,
        state=state,
        env=env,
        sampler=sampler,
        sglang=sglang,
        replay_buffer=replay_buffer,
        tokenizer=tokenizer,
        training_complete=training_complete,
    )

    # Run training loop (blocks until all steps complete)
    if grid_mode:
        state.add_event("Starting grid search training", event_type="info")
        trainer.run_grid()
    else:
        state.add_event("Starting pipeline training", event_type="info")
        trainer.run()

    # --- Cleanup ---
    training_complete.set()
    torch.cuda.empty_cache()
    sglang.stop()
    torch.cuda.empty_cache()
    gc.collect()

    state.set_phase("complete")
    print(
        "\nTraining complete. Dashboard remains available for 60 s."
    )
    time.sleep(60)

    return "Training complete."
