"""Computed resource estimates for PipeRL.

Pre-computes memory footprint, KV cache capacity, max concurrent sequences,
and expected step timing based on hardware specs and config. Displayed in
the dashboard header before/during the run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from piperl.config import PipeRLConfig

# ---- Hardware specs (hardcoded for B200 for now) ----
GPU_SPECS = {
    "B200": {
        "hbm_gb": 192,
        "bf16_tflops": 2250,
        "fp8_tflops": 4500,
        "mem_bandwidth_tb_s": 8.0,
    },
    "H100": {
        "hbm_gb": 80,
        "bf16_tflops": 990,
        "fp8_tflops": 1980,
        "mem_bandwidth_tb_s": 3.35,
    },
    "A100": {
        "hbm_gb": 80,
        "bf16_tflops": 312,
        "fp8_tflops": 624,
        "mem_bandwidth_tb_s": 2.0,
    },
}

# ---- Model size estimates (in billions of parameters) ----
MODEL_SIZES_B = {
    "Qwen/Qwen3-8B": 8.0,
    "Qwen/Qwen3-8B-FP8": 8.0,
    "Qwen/Qwen3-8B-Base": 8.0,
    "meta-llama/Llama-3.1-8B": 8.0,
    "meta-llama/Llama-3.1-70B": 70.0,
}


def _model_size_gb(model_id: str, dtype: str = "fp8") -> float:
    """Estimate model weight size in GB."""
    params_b = MODEL_SIZES_B.get(model_id, 8.0)  # default 8B
    bytes_per_param = {"fp8": 1, "bf16": 2, "fp16": 2, "fp32": 4}.get(dtype, 2)
    return params_b * bytes_per_param


def _kv_cache_per_token_bytes(
    model_id: str, num_layers: int = 32, head_dim: int = 128,
    num_kv_heads: int = 8,
) -> float:
    """KV cache bytes per token per sequence.

    KV cache = 2 (K+V) * num_layers * num_kv_heads * head_dim * dtype_bytes
    Assuming fp16 for KV cache.
    """
    return 2 * num_layers * num_kv_heads * head_dim * 2  # 2 bytes for fp16


def compute_estimates(
    config: PipeRLConfig, gpu_type: str = "B200",
) -> dict:
    """Compute resource estimates based on config and hardware.

    Returns a dict with all estimates for dashboard display.
    """
    specs = GPU_SPECS.get(gpu_type, GPU_SPECS["B200"])
    total_hbm_gb = specs["hbm_gb"]

    # Determine if inference and training share a GPU
    sharing_gpu = config.inference_gpu == config.training_gpu
    num_gpus = 1 if sharing_gpu else 2

    # Model weight sizes
    inf_dtype = "fp8" if "FP8" in config.inference_model_id else "bf16"
    inf_model_gb = _model_size_gb(config.inference_model_id, inf_dtype)
    train_model_gb = _model_size_gb(config.training_model_id, "bf16")

    # LoRA parameters (small)
    lora_params = (
        config.lora_rank * 2 * len(config.lora_target_modules) * 32 * 128
    )
    lora_gb = lora_params * 2 / 1e9  # bf16

    # Number of LoRA adapters
    num_loras = len(config.grid_lrs) if config.grid_lrs else 1
    total_lora_gb = lora_gb * num_loras

    # SGLang memory allocation
    sglang_alloc_gb = total_hbm_gb * config.sglang_mem_fraction if sharing_gpu else total_hbm_gb * 0.85

    # KV cache available
    kv_cache_available_gb = sglang_alloc_gb - inf_model_gb - total_lora_gb
    kv_cache_available_gb = max(0, kv_cache_available_gb)

    # KV cache per token
    kv_bytes_per_token = _kv_cache_per_token_bytes(config.inference_model_id)
    kv_gb_per_token = kv_bytes_per_token / 1e9

    # Max tokens in KV cache
    max_kv_tokens = int(kv_cache_available_gb / kv_gb_per_token) if kv_gb_per_token > 0 else 0

    # Max concurrent sequences (each uses max_tokens)
    max_concurrent = max_kv_tokens // config.max_tokens if config.max_tokens > 0 else 0

    # Training memory estimate (model + optimizer + gradients)
    # Optimizer states: ~2x model params (Adam momentum + variance)
    # Gradients: ~1x model params
    train_total_gb = train_model_gb + train_model_gb * 3  # model + optim + grad
    train_available_gb = total_hbm_gb - (sglang_alloc_gb if sharing_gpu else 0)

    # Expected tokens per second (rough estimate based on hardware)
    # B200 can do ~4000-5000 tok/s for 8B models
    estimated_toks_per_sec = {
        "B200": 4500,
        "H100": 2500,
        "A100": 1200,
    }.get(gpu_type, 2000)

    # Expected step time
    tokens_per_group = config.group_size * config.max_tokens
    total_tokens_per_step = tokens_per_group * config.num_groups
    sampling_time_s = total_tokens_per_step / estimated_toks_per_sec
    # Training time estimate (rough: ~2x slower than inference)
    train_seqs = config.num_groups * config.group_size
    train_time_per_step_s = train_seqs * 2  # ~2s per seq for training
    train_time_s = train_time_per_step_s * config.num_train_steps_per_lora

    # Total run time estimate
    step_time_s = max(sampling_time_s, train_time_s)  # pipelined
    total_run_time_s = step_time_s * config.steps

    return {
        "gpu_type": gpu_type,
        "num_gpus": num_gpus,
        "total_hbm_gb": total_hbm_gb,
        "sharing_gpu": sharing_gpu,
        "inf_model_gb": round(inf_model_gb, 2),
        "train_model_gb": round(train_model_gb, 2),
        "lora_gb_each": round(lora_gb, 4),
        "num_loras": num_loras,
        "total_lora_gb": round(total_lora_gb, 4),
        "sglang_alloc_gb": round(sglang_alloc_gb, 2),
        "kv_cache_available_gb": round(kv_cache_available_gb, 2),
        "kv_bytes_per_token": int(kv_bytes_per_token),
        "max_kv_tokens": max_kv_tokens,
        "max_concurrent_seqs": max_concurrent,
        "configured_concurrent_seqs": config.concurrent_seqs,
        "train_model_total_gb": round(train_total_gb, 2),
        "train_available_gb": round(train_available_gb, 2),
        "estimated_toks_per_sec": estimated_toks_per_sec,
        "estimated_sampling_time_s": round(sampling_time_s, 1),
        "estimated_train_time_s": round(train_time_s, 1),
        "estimated_step_time_s": round(step_time_s, 1),
        "estimated_total_run_time_s": round(total_run_time_s, 1),
        "estimated_total_run_time_min": round(total_run_time_s / 60, 1),
    }
