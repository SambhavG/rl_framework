"""RL trainer for PipeRL.

Implements the training loop with multiple algorithm support:
  - Dr. GRPO: group-relative advantages, no std normalization
  - DAPO: asymmetric clipping, dynamic sampling, token-level loss,
          soft overlong punishment (Decoupled Clip and Dynamic sAmpling PO)
  - GRPO + Length Penalty: standard GRPO with per-token length penalty

All algorithms share:
  - Reference model log-probs (computed once per sequence, cached)
  - KL divergence penalty for stable replay buffer usage
  - Group filtering (ONLY non-constant reward groups; waits for enough)
  - Degenerate reward handling (fast no-op when all advantages zero)
  - Gradient accumulation across micro-batches (one seq at a time)
  - Multiple optimizer steps per LoRA update (num_train_steps_per_lora)
  - Per-trajectory log prob tracking for dashboard display
  - Multi-LoRA grid search mode (round-robin training across adapters)
  - Reproducibility / replay mode (save rollouts, replay with diff params)
"""

from __future__ import annotations

import gc
import os
import tempfile
import time
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from piperl.config import PipeRLConfig
    from piperl.dashboard import DashboardState
    from piperl.environment import Environment
    from piperl.replay_buffer import ReplayBuffer
    from piperl.sampler import ContinuousSampler
    from piperl.sglang_server import SGLangServer


class DrGRPOTrainer:
    """RL trainer with KL penalty and replay buffer support.

    Supports algorithms: drgrpo, dapo, grpo_length_penalty.
    Tracks per-trajectory ref_logprobs and trained_logprobs for dashboard.
    """

    def __init__(
        self,
        config: PipeRLConfig,
        state: DashboardState,
        env: Environment,
        sampler: ContinuousSampler,
        sglang: SGLangServer,
        replay_buffer: ReplayBuffer,
        tokenizer: object,
        training_complete: threading.Event,
    ):
        self.config = config
        self.state = state
        self.env = env
        self.sampler = sampler
        self.sglang = sglang
        self.replay_buffer = replay_buffer
        self.tokenizer = tokenizer
        self.training_complete = training_complete

        # LoRA config (created lazily to avoid importing torch at module level)
        self._lora_config = None
        self._lora_adapter_dir = tempfile.mkdtemp()

        # Multi-LoRA grid mode: per-adapter directories and replay buffers
        self._grid_mode = config.mode == "grid" and len(config.grid_lrs) > 1
        self._num_grid_loras = len(config.grid_lrs) if self._grid_mode else 1
        self._grid_adapter_dirs: list[str] = []
        self._grid_replay_buffers: list[ReplayBuffer] = []
        if self._grid_mode:
            for i in range(self._num_grid_loras):
                self._grid_adapter_dirs.append(tempfile.mkdtemp())
                from piperl.replay_buffer import ReplayBuffer as RB

                self._grid_replay_buffers.append(RB())

        # Rollout recorder for reproducibility
        self._rollout_recorder = None
        if config.save_rollouts:
            from piperl.rollout_recorder import RolloutRecorder

            self._rollout_recorder = RolloutRecorder(config)

        # Cache tool definitions for prompt formatting (must match sampler)
        self._tool_defs_for_api = env.get_tool_defs_for_api()

    def _get_lora_config(self):
        """Lazily create LoRA config (avoids torch import at module level)."""
        if self._lora_config is None:
            from peft import LoraConfig, TaskType

            self._lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                target_modules=list(self.config.lora_target_modules),
                lora_dropout=0.0,
                bias="none",
            )
        return self._lora_config

    def _collect_training_groups(
        self,
        grid_index: int = -1,
    ) -> tuple[list[dict], list[dict]]:
        """Wait for NUM_GROUPS non-constant reward groups.

        Constant-reward groups (where all trajectories got the same reward)
        are ALWAYS filtered out since they produce no gradient signal.
        All groups (including constant) are added to the replay buffer.
        We wait until enough non-constant groups have accumulated.

        Returns:
            (training_groups, all_fresh_groups) where training_groups contains
            only non-constant groups (used for gradient updates) and
            all_fresh_groups contains every group collected this step including
            constant-reward ones (used for unbiased reward reporting).

        Args:
            grid_index: For grid mode, collect only groups for this adapter.
                -1 means pipeline mode (use shared pending_groups).
        """
        cfg = self.config
        NUM_GROUPS = cfg.num_groups

        while True:
            with self.sampler.pending_lock:
                if self._grid_mode and grid_index >= 0:
                    all_available = list(self.sampler.grid_pending_groups[grid_index])
                else:
                    all_available = list(self.sampler.pending_groups)

            # Count non-constant groups
            nonconstant = []
            constant = []
            for grp in all_available:
                rewards = [t["reward"] for t in grp["trajectories"]]
                if len(set(rewards)) > 1:
                    nonconstant.append(grp)
                else:
                    constant.append(grp)

            if len(nonconstant) >= NUM_GROUPS:
                # Re-snapshot AND clear in a single lock acquisition
                # to avoid losing groups added between the first
                # snapshot and the clear (TOCTOU race).
                with self.sampler.pending_lock:
                    if self._grid_mode and grid_index >= 0:
                        all_available = list(
                            self.sampler.grid_pending_groups[grid_index]
                        )
                        self.sampler.grid_pending_groups[grid_index].clear()
                    else:
                        all_available = list(self.sampler.pending_groups)
                        self.sampler.pending_groups.clear()
                # Re-classify the final snapshot
                nonconstant = []
                constant = []
                for grp in all_available:
                    rewards = [t["reward"] for t in grp["trajectories"]]
                    if len(set(rewards)) > 1:
                        nonconstant.append(grp)
                    else:
                        constant.append(grp)
                break

            time.sleep(2)

        # Add ALL groups to the appropriate replay buffer
        if self._grid_mode and grid_index >= 0:
            self._grid_replay_buffers[grid_index].add_groups(all_available)
        else:
            self.replay_buffer.add_groups(all_available)

        # Record rollouts for reproducibility
        if self._rollout_recorder is not None:
            lora_step = self.state.current_lora_step
            self._rollout_recorder.record_groups(all_available, lora_step)

        # Use only non-constant groups for training (take exactly NUM_GROUPS)
        fresh_groups = nonconstant[:NUM_GROUPS]
        # all_fresh_groups includes constant-reward groups for unbiased reward reporting
        all_fresh_groups = fresh_groups + constant

        grid_label = f" (grid LoRA {grid_index})" if grid_index >= 0 else ""
        print(
            f"  Got {len(all_available)} groups total{grid_label} "
            f"({len(nonconstant)} non-constant, {len(constant)} constant), "
            f"using {len(fresh_groups)} for training"
        )
        return fresh_groups, all_fresh_groups

    def _tokenize_sequences(
        self,
        train_prompts: list[str],
        train_rollout_texts: list[str],
    ) -> list:
        """Pre-tokenize all sequences. Returns list of dicts with ids/lengths."""
        sequences = []
        for i in range(len(train_prompts)):
            prompt_ids = self.tokenizer.encode(
                train_prompts[i], add_special_tokens=True
            )
            rollout_ids = self.tokenizer.encode(
                train_rollout_texts[i], add_special_tokens=False
            )
            if not rollout_ids:
                sequences.append(None)
                continue
            sequences.append(
                {
                    "full_ids": prompt_ids + rollout_ids,
                    "prompt_len": len(prompt_ids),
                    "completion_len": len(rollout_ids),
                }
            )
        return sequences

    def _compute_ref_logprobs(
        self,
        hf_model,
        sequences: list,
        training_device,
        N_train: int,
        advantages: list[float] | None = None,
    ) -> tuple[list, list[float | None]]:
        """Compute reference log-probs with LoRA disabled.

        Reference log-probs only need to be computed once per sequence and
        are cached for all optimizer steps.

        Uses chunked forward passes to avoid OOM on long sequences: the
        prompt is processed in chunks using the KV cache, then completion
        tokens are scored one chunk at a time.  This keeps peak memory
        proportional to chunk_size rather than full sequence length.

        Returns:
            (ref_log_probs_cache, ref_logprob_sums)
            - ref_log_probs_cache: per-token logprobs for KL computation
            - ref_logprob_sums: per-sequence mean logprob for dashboard display
        """
        import torch
        import torch.nn.functional as F

        # Chunk size for forward passes — keeps attention matrix small.
        # 4096 tokens means attention is at most [n_heads, 4096, total_cached]
        # which is far smaller than the full-sequence attention matrix.
        CHUNK = 4096

        def _extract_cache(out):
            """Extract cache from model output.

            Standard transformers use ``past_key_values``; Nemotron hybrid
            Mamba-Transformer models use ``cache_params`` instead.
            """
            cache = getattr(out, "past_key_values", None)
            if cache is None:
                cache = getattr(out, "cache_params", None)
            return cache

        ref_log_probs_cache = [None] * N_train
        ref_logprob_sums: list[float | None] = [None] * N_train
        hf_model.eval()
        hf_model.disable_adapter_layers()

        # Count how many sequences we'll actually process
        skip_count = 0
        with torch.no_grad():
            for i in range(N_train):
                self.state.set_training_progress(i + 1, N_train)
                seq = sequences[i]
                if seq is None:
                    continue
                # Skip zero-advantage sequences — they won't contribute
                # gradients during training, so ref logprobs are wasted work.
                if advantages is not None and abs(advantages[i]) < 1e-9:
                    skip_count += 1
                    continue
                prompt_len = seq["prompt_len"]
                completion_len = seq["completion_len"]
                full_ids_list = seq["full_ids"]
                total_len = len(full_ids_list)

                try:
                    past_kv = None
                    # --- Phase 1: process prompt in chunks to build KV cache ---
                    # We need logits starting from position (prompt_len - 1)
                    # so we process the prompt up to that point via KV cache.
                    pos = 0
                    while pos < prompt_len - 1:
                        end = min(pos + CHUNK, prompt_len - 1)
                        chunk_ids = torch.tensor(
                            [full_ids_list[pos:end]],
                            dtype=torch.long,
                            device=training_device,
                        )
                        out = hf_model(
                            chunk_ids, past_key_values=past_kv, use_cache=True
                        )
                        past_kv = _extract_cache(out)
                        del out, chunk_ids
                        pos = end

                    # --- Phase 2: score completion tokens in chunks ---
                    # We need logits for positions [prompt_len-1, ..., total_len-2]
                    # to predict tokens at positions [prompt_len, ..., total_len-1].
                    all_token_lps: list[torch.Tensor] = []
                    score_start = prompt_len - 1  # first position we need logits from
                    score_end = (
                        total_len - 1
                    )  # last position we need logits from (exclusive of last token)
                    pos = score_start
                    while pos <= score_end:
                        end = min(pos + CHUNK, score_end + 1)
                        chunk_ids = torch.tensor(
                            [full_ids_list[pos:end]],
                            dtype=torch.long,
                            device=training_device,
                        )
                        out = hf_model(
                            chunk_ids, past_key_values=past_kv, use_cache=True
                        )
                        chunk_logits = out.logits[0]  # [chunk_len, vocab]
                        past_kv = _extract_cache(out)
                        del out

                        # Target tokens are the NEXT tokens after each logit position
                        target_start = pos + 1
                        target_end = end + 1
                        # But we only care about completion tokens (indices >= prompt_len)
                        # and only up to the last token in the sequence
                        actual_target_start = max(target_start, prompt_len)
                        actual_target_end = min(target_end, total_len)
                        if actual_target_start < actual_target_end:
                            # Offset into chunk_logits
                            logit_offset = actual_target_start - target_start
                            logit_end = actual_target_end - target_start
                            relevant_logits = chunk_logits[logit_offset:logit_end]
                            target_ids = torch.tensor(
                                full_ids_list[actual_target_start:actual_target_end],
                                dtype=torch.long,
                                device=training_device,
                            )
                            lp = F.log_softmax(relevant_logits, dim=-1)
                            token_lp = lp.gather(1, target_ids.unsqueeze(1)).squeeze(1)
                            all_token_lps.append(token_lp.cpu())
                            del relevant_logits, target_ids, lp, token_lp
                        del chunk_logits, chunk_ids
                        pos = end

                    del past_kv
                    if all_token_lps:
                        combined = torch.cat(all_token_lps)
                        ref_log_probs_cache[i] = combined
                        ref_logprob_sums[i] = float(
                            combined.sum().item() / completion_len
                        )
                        del combined
                    del all_token_lps
                except torch.cuda.OutOfMemoryError:
                    print(
                        f"  OOM computing ref log-probs for seq {i} "
                        f"(len={total_len}), skipping"
                    )
                    torch.cuda.empty_cache()
                finally:
                    torch.cuda.empty_cache()

        hf_model.enable_adapter_layers()
        hf_model.train()
        computed = sum(1 for x in ref_log_probs_cache if x is not None)
        print(
            f"  Ref log-probs computed for {computed}/{N_train} seqs"
            f" (skipped {skip_count} zero-advantage)"
        )
        return ref_log_probs_cache, ref_logprob_sums

    def _train_one_step(
        self,
        hf_model,
        optimizer,
        sequences: list,
        advantages: list[float],
        ref_log_probs_cache: list,
        N_train: int,
        N_fresh: int,
        KL_COEFF: float,
        training_device,
        step_label: str,
        trained_logprob_sums: list[float | None] | None = None,
    ) -> tuple:
        """Run one optimizer step with gradient accumulation.

        Processes sequences one at a time (variable lengths prevent true
        batching), accumulates gradients, then does a single optimizer.step().

        For long sequences (>TRAIN_CHUNK tokens), uses a chunked approach:
          1. Process prompt tokens with ``torch.no_grad`` + KV cache
             (no activations stored → minimal memory).
          2. Process completion tokens in chunks of TRAIN_CHUNK, computing
             per-chunk loss and calling ``.backward()`` on each chunk so
             peak memory stays proportional to chunk_size, not seq_len.

        If trained_logprob_sums is provided, populates it with per-sequence
        mean log-probs from the trained model (for dashboard display).

        Returns (total_loss, total_kl, valid_count).
        """
        import torch
        import torch.nn.functional as F

        print(f"[trainer.py] TRAINING WITH {N_train} SEQUENCES")

        cfg = self.config
        algo = cfg.algorithm.lower()
        # Chunk size for training forward passes.  Keeps attention memory
        # bounded to O(n_heads × chunk² ) per layer.
        TRAIN_CHUNK = 4096

        def _extract_cache(out):
            """Extract cache from model output (shared with ref-logprob helper)."""
            cache = getattr(out, "past_key_values", None)
            if cache is None:
                cache = getattr(out, "cache_params", None)
            return cache

        hf_model.train()
        optimizer.zero_grad()

        total_loss = 0.0
        total_kl = 0.0
        valid_count = 0

        for i in range(N_train):
            self.state.set_training_progress(i + 1, N_train)
            seq = sequences[i]
            if seq is None:
                continue

            # Skip sequences with zero advantage — no gradient contribution
            if abs(advantages[i]) < 1e-9:
                continue

            full_ids_list = seq["full_ids"]
            prompt_len = seq["prompt_len"]
            completion_len = seq["completion_len"]
            total_len = len(full_ids_list)

            try:
                # ----- Phase 1: build KV cache over prompt (no grad) -----
                past_kv = None
                with torch.no_grad():
                    pos = 0
                    while pos < prompt_len - 1:
                        end = min(pos + TRAIN_CHUNK, prompt_len - 1)
                        chunk_ids = torch.tensor(
                            [full_ids_list[pos:end]],
                            dtype=torch.long,
                            device=training_device,
                        )
                        out = hf_model(
                            chunk_ids, past_key_values=past_kv, use_cache=True
                        )
                        past_kv = _extract_cache(out)
                        del out, chunk_ids
                        pos = end

                # ----- Phase 2: forward+backward on completion in chunks -----
                # We need logits for positions [prompt_len-1 .. total_len-2]
                # to predict tokens at positions [prompt_len .. total_len-1].
                # Process these positions in chunks of TRAIN_CHUNK.
                all_token_lps: list[torch.Tensor] = []
                score_start = prompt_len - 1
                score_end = total_len - 1
                pos = score_start

                while pos <= score_end:
                    end = min(pos + TRAIN_CHUNK, score_end + 1)
                    chunk_ids = torch.tensor(
                        [full_ids_list[pos:end]],
                        dtype=torch.long,
                        device=training_device,
                    )
                    out = hf_model(chunk_ids, past_key_values=past_kv, use_cache=True)
                    chunk_logits = out.logits[0]  # [chunk_len, vocab]
                    past_kv = _extract_cache(out)
                    del out

                    # Identify which of these logits correspond to completion tokens
                    target_start = pos + 1
                    target_end = end + 1
                    actual_target_start = max(target_start, prompt_len)
                    actual_target_end = min(target_end, total_len)
                    if actual_target_start < actual_target_end:
                        logit_offset = actual_target_start - target_start
                        logit_end = actual_target_end - target_start
                        relevant_logits = chunk_logits[logit_offset:logit_end]
                        target_ids = torch.tensor(
                            full_ids_list[actual_target_start:actual_target_end],
                            dtype=torch.long,
                            device=training_device,
                        )
                        lp = F.log_softmax(relevant_logits, dim=-1)
                        token_lp = lp.gather(1, target_ids.unsqueeze(1)).squeeze(1)
                        all_token_lps.append(token_lp)
                        del relevant_logits, target_ids, lp
                    del chunk_logits, chunk_ids
                    pos = end

                del past_kv

                if not all_token_lps:
                    continue

                token_log_probs = torch.cat(all_token_lps)
                del all_token_lps

                # Store trained model logprobs for dashboard
                if trained_logprob_sums is not None:
                    trained_logprob_sums[i] = float(
                        token_log_probs.sum().item() / completion_len
                    )

                adv = torch.tensor(
                    advantages[i], dtype=torch.bfloat16, device=training_device
                )

                # --- Algorithm-specific loss computation ---
                if algo == "dapo":
                    pg_loss = self._dapo_loss(
                        token_log_probs,
                        ref_log_probs_cache[i],
                        adv,
                        completion_len,
                        N_fresh,
                        training_device,
                    )
                elif algo == "grpo_length_penalty":
                    seq_score = token_log_probs.sum() / completion_len
                    pg_loss = -adv * seq_score / max(N_fresh, 1)
                    # Add length penalty
                    if completion_len > cfg.length_penalty_target:
                        excess = completion_len - cfg.length_penalty_target
                        pg_loss = pg_loss + cfg.length_penalty_coeff * excess
                else:  # drgrpo (default)
                    seq_score = token_log_probs.sum() / completion_len
                    pg_loss = -adv * seq_score / max(N_fresh, 1)

                kl_loss = torch.tensor(0.0, device=training_device)
                # DAPO removes the additive KL penalty (it already
                # regularises via the importance ratio in _dapo_loss).
                if (
                    algo != "dapo"
                    and ref_log_probs_cache[i] is not None
                    and KL_COEFF > 0
                ):
                    ref_lp = ref_log_probs_cache[i].to(training_device)
                    kl_per_token = token_log_probs - ref_lp
                    kl_loss = kl_per_token.sum() / completion_len
                    total_kl += kl_loss.item()
                    del ref_lp, kl_per_token

                seq_loss = pg_loss + KL_COEFF * kl_loss
                seq_loss.backward()

                total_loss += seq_loss.item()
                valid_count += 1
                del token_log_probs
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM on seq {i} ({step_label}), skipping")
                torch.cuda.empty_cache()
            finally:
                torch.cuda.empty_cache()

        # Single optimizer step after accumulating all gradients
        optimizer.step()
        return total_loss, total_kl, valid_count

    def _dapo_loss(
        self,
        token_log_probs,
        ref_log_probs_i,
        adv,
        completion_len: int,
        N_fresh: int,
        training_device,
    ):
        """DAPO loss: asymmetric clipping + token-level normalization + overlong punishment.

        Implements the Decoupled Clip and Dynamic sAmpling Policy Optimization
        from https://arxiv.org/abs/2503.14476:
          1. Asymmetric clipping: different clip bounds for positive/negative advantages
          2. Token-level loss: normalize by total tokens, not sequences
          3. Soft overlong punishment: penalize sequences exceeding max_completion_ratio
        """
        import torch

        cfg = self.config
        clip_upper = cfg.dapo_clip_upper
        clip_lower = cfg.dapo_clip_lower

        if ref_log_probs_i is not None:
            ref_lp = ref_log_probs_i.to(training_device)
            # Per-token importance ratio (in log space for stability)
            log_ratio = token_log_probs - ref_lp
            ratio = torch.exp(log_ratio)
            del ref_lp
        else:
            ratio = torch.ones_like(token_log_probs)

        # Asymmetric clipping: tighter lower bound for positive advantages,
        # tighter upper bound for negative advantages (DAPO paper Section 3.1)
        if adv >= 0:
            clipped_ratio = torch.clamp(ratio, 1.0 - clip_lower, 1.0 + clip_upper)
        else:
            clipped_ratio = torch.clamp(ratio, 1.0 - clip_upper, 1.0 + clip_lower)

        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        pg_per_token = -torch.min(surr1, surr2)

        # Token-level normalization (DAPO) vs sequence-level
        if cfg.dapo_token_level_loss:
            pg_loss = pg_per_token.sum() / max(completion_len * N_fresh, 1)
        else:
            pg_loss = pg_per_token.sum() / max(completion_len, 1) / max(N_fresh, 1)

        # Soft overlong punishment
        max_len = int(cfg.max_tokens * cfg.dapo_max_completion_ratio)
        if completion_len > max_len and cfg.dapo_overlong_coeff > 0:
            overlong_frac = (completion_len - max_len) / max(max_len, 1)
            pg_loss = pg_loss + cfg.dapo_overlong_coeff * overlong_frac

        return pg_loss

    def _attach_logprobs_to_groups(
        self,
        training_groups: list[dict],
        ref_logprob_sums: list[float | None],
        trained_logprob_sums: list[float | None],
    ) -> None:
        """Attach per-trajectory logprob metrics to group data for dashboard.

        Maps the flat ref/trained logprob arrays back to the nested group
        structure so each trajectory dict gets ref_logprob, trained_logprob,
        and kl_divergence fields.
        """
        idx = 0
        for grp in training_groups:
            for traj in grp["trajectories"]:
                if idx < len(ref_logprob_sums):
                    ref_lp = ref_logprob_sums[idx]
                    trained_lp = trained_logprob_sums[idx]
                    traj["ref_logprob"] = ref_lp
                    traj["trained_logprob"] = trained_lp
                    if ref_lp is not None and trained_lp is not None:
                        traj["kl_divergence"] = trained_lp - ref_lp
                    else:
                        traj["kl_divergence"] = None
                idx += 1
        # Update the dashboard's group stream with the new logprob data
        self.state.update_group_logprobs(training_groups)

    def _compute_advantages(
        self, training_groups: list[dict], train_rewards: list[float]
    ) -> list[float]:
        """Compute advantages based on selected algorithm.

        - drgrpo / grpo_length_penalty: per-group mean-centered, no std norm
        - dapo with dynamic_sampling: additionally zero-out advantages for
          all-zero reward groups so they contribute no gradient signal
        """
        cfg = self.config
        N_train = len(train_rewards)
        advantages = [0.0] * N_train
        offset = 0
        for grp in training_groups:
            gs = len(grp["trajectories"])
            group_rewards = train_rewards[offset : offset + gs]
            group_mean = sum(group_rewards) / max(gs, 1)

            # DAPO dynamic sampling: skip groups where every reward is zero
            # (distinct from constant-reward filtering — a group with all 0.5
            # is constant and already filtered by _collect_training_groups,
            # but a group with mixed {0.0, 0.0, 0.0, 0.0} where mean=0 would
            # still pass constant-reward filtering if it somehow got through).
            if (
                cfg.algorithm.lower() == "dapo"
                and cfg.dapo_dynamic_sampling
                and all(r == 0.0 for r in group_rewards)
            ):
                # Leave advantages as 0.0 — no gradient signal
                offset += gs
                continue

            for j in range(offset, offset + gs):
                advantages[j] = train_rewards[j] - group_mean
            offset += gs
        return advantages

    def run(self) -> None:
        """Main training loop.

        The training model is loaded once and kept in memory across all
        steps (since we have a dedicated training GPU).  Only the LoRA
        adapter weights change between steps.
        """
        import torch
        from transformers import AutoModelForCausalLM
        from peft import get_peft_model, PeftModel

        training_device = torch.device(f"cuda:{self.config.training_gpu}")
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

        # ---- Load training model ONCE (kept across all steps) ----
        print("  Loading training model (kept resident across steps)...")
        base = AutoModelForCausalLM.from_pretrained(
            self.config.training_model_id,
            torch_dtype=torch.bfloat16,
            device_map={"": f"cuda:{self.config.training_gpu}"},
            trust_remote_code=True,
        )
        hf_model = get_peft_model(base, self._get_lora_config())
        hf_model.enable_input_require_grads()
        hf_model.gradient_checkpointing_enable()
        print(f"  Training model loaded (resident on GPU {self.config.training_gpu})")

        step = 0
        max_steps = self.config.steps

        while step < max_steps:
            self.state.set_step(step + 1)
            cfg = self.config
            max_steps = cfg.steps
            REPLAY_DECAY = cfg.replay_decay
            LR = cfg.lr
            KL_COEFF = cfg.kl_coeff
            NUM_TRAIN_STEPS = cfg.num_train_steps_per_lora

            # Wait for enough non-constant reward groups
            print(
                f"\n=== Waiting for {cfg.num_groups} non-constant groups "
                f"(step {step + 1}/{max_steps}) ==="
            )
            fresh_groups, all_fresh_groups = self._collect_training_groups()

            # Sample old groups with exponential decay
            old_groups = self.replay_buffer.sample_training_batch(
                step + 1, decay=REPLAY_DECAY
            )
            self.state.update_pipeline_stats(
                self.replay_buffer, buffer_groups_ready=len(fresh_groups)
            )

            training_groups = fresh_groups + old_groups
            print(
                f"  Training on {len(fresh_groups)} fresh + "
                f"{len(old_groups)} replay = {len(training_groups)} groups"
            )
            print(f"  Will run {NUM_TRAIN_STEPS} optimizer steps per LoRA update")

            # Build flat training data
            train_prompts = []
            train_rollout_texts = []
            train_rewards = []
            for grp in training_groups:
                q_text = grp.get("question", grp.get("input", ""))
                instance = {"question": q_text, "answer": grp.get("answer", "")}
                messages = self.env.format_messages(instance)
                chat_kwargs = {
                    "tokenize": False,
                    "add_generation_prompt": True,
                }
                if self.config.enable_thinking:
                    chat_kwargs["enable_thinking"] = True
                if self._tool_defs_for_api is not None:
                    chat_kwargs["tools"] = self._tool_defs_for_api
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    **chat_kwargs,
                )
                for traj in grp["trajectories"]:
                    train_prompts.append(prompt_text)
                    train_rollout_texts.append(traj["text"])
                    train_rewards.append(traj["reward"])

            N_train = len(train_prompts)
            N_fresh = sum(len(g["trajectories"]) for g in fresh_groups)

            # Compute advantages
            advantages = self._compute_advantages(training_groups, train_rewards)

            # Check degenerate case: all advantages zero
            all_zero = all(abs(a) < 1e-9 for a in advantages)
            if all_zero:
                print("  All groups have constant reward — no gradient signal.")
                print("  Skipping weight update (LoRA unchanged).")
                mean_reward = sum(t["mean_reward"] for t in all_fresh_groups) / max(
                    len(all_fresh_groups), 1
                )
                self.state.add_step_metrics(
                    {
                        "step": step + 1,
                        "mean_reward": mean_reward,
                        "loss": 0.0,
                        "valid_count": 0,
                        "total_count": N_train,
                        "mean_tokens": 0,
                        "reward_1_frac": sum(
                            1
                            for g in all_fresh_groups
                            for t in g["trajectories"]
                            if t["reward"] == 1.0
                        )
                        / max(sum(len(g["trajectories"]) for g in all_fresh_groups), 1),
                        "step_time": 0.0,
                    }
                )
                self.state.update_pipeline_stats(self.replay_buffer)
                self.state.record_lora_change(step, time.time() - self.state.start_time)
                step += 1
                continue

            # ---- Create optimizer for this step ----
            self.state.set_phase("loading_model")
            optimizer = torch.optim.AdamW(hf_model.parameters(), lr=LR)

            # ---- Pre-tokenize all sequences ----
            t0 = time.time()
            sequences = self._tokenize_sequences(train_prompts, train_rollout_texts)
            print(f"  Tokenized {N_train} sequences in {time.time() - t0:.1f}s")

            # ---- Compute reference log-probs (no LoRA) ----
            # Skip entirely when kl_coeff=0 and not DAPO (which needs ref for
            # importance-ratio clipping regardless of kl_coeff).
            self.state.start_timeline_event(
                "ref_logprobs",
                "training",
                f"Ref LogProbs S{step + 1}",
                color="#3498db",
            )
            self.state.set_phase("computing_ref_logprobs")
            t0 = time.time()

            need_ref = KL_COEFF > 0 or cfg.algorithm.lower() == "dapo"
            if need_ref:
                ref_log_probs_cache, ref_logprob_sums = self._compute_ref_logprobs(
                    hf_model,
                    sequences,
                    training_device,
                    N_train,
                    advantages=advantages,
                )
            else:
                print("  Skipping ref logprobs (kl_coeff=0)")
                ref_log_probs_cache = [None] * N_train
                ref_logprob_sums = [None] * N_train
            print(f"  Ref logprobs phase took {time.time() - t0:.1f}s")
            self.state.end_timeline_event("ref_logprobs")

            # ---- Training phase: multiple optimizer steps ----
            n_nonzero_adv = sum(1 for a in advantages if abs(a) >= 1e-9)
            print(f"  {n_nonzero_adv}/{N_train} sequences have non-zero advantage")
            t0 = time.time()
            self.state.start_timeline_event(
                "training_active",
                "training",
                f"Train S{step + 1} ({NUM_TRAIN_STEPS}x)",
                color="#e74c3c",
            )
            self.state.set_phase("training")
            with self.state._lock:
                self.state.is_training_active = True
            step_start = time.time()

            total_loss_all = 0.0
            total_kl_all = 0.0
            total_valid_all = 0
            # Track trained model logprobs from the last optimizer step
            trained_logprob_sums: list[float | None] = [None] * N_train
            # Track per-epoch loss and KL for dashboard graphs
            epoch_losses: list[float] = []
            epoch_kls: list[float] = []

            for train_step_idx in range(NUM_TRAIN_STEPS):
                step_label = f"S{step + 1}.{train_step_idx + 1}/{NUM_TRAIN_STEPS}"
                print(f"  --- Optimizer step {step_label} ---")

                # Only collect trained logprobs on the last step
                collect_logprobs = (
                    trained_logprob_sums
                    if train_step_idx == NUM_TRAIN_STEPS - 1
                    else None
                )
                loss, kl, valid = self._train_one_step(
                    hf_model,
                    optimizer,
                    sequences,
                    advantages,
                    ref_log_probs_cache,
                    N_train,
                    N_fresh,
                    KL_COEFF,
                    training_device,
                    step_label,
                    trained_logprob_sums=collect_logprobs,
                )
                total_loss_all += loss
                total_kl_all += kl
                total_valid_all += valid
                # Record per-epoch loss and KL for dashboard
                epoch_losses.append(loss)
                epoch_kls.append(kl)
                print(
                    f"    Loss: {loss:.6f} | KL: {kl:.6f} | "
                    f"Valid: {valid}/{N_train} | "
                    f"Time: {time.time() - t0:.1f}s"
                )

            # Store per-trajectory logprobs in group data for dashboard
            self._attach_logprobs_to_groups(
                training_groups,
                ref_logprob_sums,
                trained_logprob_sums,
            )

            del ref_log_probs_cache, optimizer

            self.state.end_timeline_event("training_active")
            with self.state._lock:
                self.state.is_training_active = False

            # ---- Save LoRA + metrics ----
            self.state.start_timeline_event(
                "save_active",
                "training",
                f"Save S{step + 1}",
                color="#e67e22",
            )
            self.state.set_phase("saving_checkpoint")
            self.state.clear_training_progress()
            step_time = time.time() - step_start

            mean_reward = sum(t["mean_reward"] for t in all_fresh_groups) / max(
                len(all_fresh_groups), 1
            )
            mean_tokens = sum(
                t["tokens"] for g in fresh_groups for t in g["trajectories"]
            ) / max(sum(len(g["trajectories"]) for g in fresh_groups), 1)

            avg_loss = total_loss_all / max(NUM_TRAIN_STEPS, 1)
            avg_kl = total_kl_all / max(NUM_TRAIN_STEPS, 1)
            avg_valid = total_valid_all // max(NUM_TRAIN_STEPS, 1)

            print(
                f"  Avg Loss    : {avg_loss:.6f}  "
                f"|  Avg Valid seqs: {avg_valid}/{N_train}"
            )
            if KL_COEFF > 0:
                print(f"  Avg KL      : {avg_kl:.6f}")
            print(
                f"  Step time   : {step_time:.1f}s ({NUM_TRAIN_STEPS} optimizer steps)"
            )

            hf_model.save_pretrained(self._lora_adapter_dir)

            self.state.add_step_metrics(
                {
                    "step": step + 1,
                    "mean_reward": mean_reward,
                    "loss": avg_loss,
                    "valid_count": avg_valid,
                    "total_count": N_train,
                    "mean_tokens": mean_tokens,
                    "reward_1_frac": sum(
                        1
                        for g in all_fresh_groups
                        for t in g["trajectories"]
                        if t["reward"] == 1.0
                    )
                    / max(sum(len(g["trajectories"]) for g in all_fresh_groups), 1),
                    "step_time": step_time,
                }
            )
            with self.state._lock:
                self.state.total_training_updates += 1
            self.state.update_pipeline_stats(self.replay_buffer)
            self.state.end_timeline_event("save_active")

            # Record LoRA change
            self.state.record_lora_change(step + 1, time.time() - self.state.start_time)

            # Free optimizer state and caches (model stays resident)
            torch.cuda.empty_cache()

            # ---- Hot-swap LoRA into SGLang ----
            hot_swap_ok = self.sglang.update_lora(self._lora_adapter_dir)
            if hot_swap_ok:
                self.state.current_lora_step = step + 1
            else:
                print(
                    "  WARNING: LoRA hot-swap failed. "
                    "Inference continues with previous weights."
                )

            # ---- Validation sampling (every N steps) ----
            val_freq = cfg.validation_freq
            if val_freq > 0 and (step + 1) % val_freq == 0:
                self._run_validation(step + 1)

            step += 1

        # Save rollouts if recording
        if self._rollout_recorder is not None:
            self._rollout_recorder.save_to_disk()

        # End of training — clean up
        del hf_model, base
        torch.cuda.empty_cache()
        gc.collect()
        self.training_complete.set()

    def _run_validation(self, step: int) -> None:
        """Run validation sampling at the current step.

        Validation trajectories are sampled alongside regular trajectories
        by the existing sampler. We collect a fixed number of groups,
        compute mean reward, and store the result for the dashboard.
        """
        import random

        cfg = self.config
        val_group_count = cfg.validation_group_count
        dataset = self.sampler.dataset

        print(f"\n  --- Validation at step {step} ({val_group_count} groups) ---")
        self.state.set_phase("validation")

        # Use validation dataset if provided, otherwise sample from training set
        val_dataset = cfg.validation_dataset or dataset

        def _val_sample_wrapper(sampler, instance, messages, sid, max_tok):
            """Wrapper that suppresses token counting on THIS thread only."""
            sampler._tls.suppress_token_counting = True
            try:
                return sampler._sample_single_trajectory(
                    instance,
                    messages,
                    sid,
                    max_tok,
                )
            finally:
                sampler._tls.suppress_token_counting = False

        val_rewards = []
        val_tokens = []
        for _ in range(val_group_count):
            instance = random.choice(val_dataset)
            messages = self.env.format_messages(instance)
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=cfg.group_size) as pool:
                futures = []
                for _ in range(cfg.group_size):
                    sid = self.sampler._next_seq_id()
                    fut = pool.submit(
                        _val_sample_wrapper,
                        self.sampler,
                        instance,
                        messages,
                        sid,
                        cfg.max_tokens,
                    )
                    futures.append(fut)
                for fut in futures:
                    try:
                        _sid, _text, tokens, reward, _lora, _grid = fut.result(
                            timeout=600,
                        )
                        val_rewards.append(reward)
                        val_tokens.append(tokens)
                    except Exception as exc:
                        print(f"    Validation trajectory failed: {exc}")

        if val_rewards:
            mean_reward = sum(val_rewards) / len(val_rewards)
            mean_tokens_val = sum(val_tokens) / len(val_tokens)
            reward_1_frac = sum(1 for r in val_rewards if r == 1.0) / len(val_rewards)
        else:
            mean_reward = 0.0
            mean_tokens_val = 0.0
            reward_1_frac = 0.0

        result = {
            "step": step,
            "mean_reward": mean_reward,
            "mean_tokens": mean_tokens_val,
            "reward_1_frac": reward_1_frac,
            "num_trajectories": len(val_rewards),
            "time": round(time.time() - self.state.start_time, 1),
        }
        self.state.add_validation_result(result)
        print(
            f"    Val reward: {mean_reward:.4f} | "
            f"Val reward=1 frac: {reward_1_frac:.2%} | "
            f"Val mean tokens: {mean_tokens_val:.0f}"
        )
        self.state.set_phase("sampling")

    def run_grid(self) -> None:
        """Multi-LoRA grid search training loop.

        Round-robin through K LoRAs, each with its own learning rate.
        For each round:
          1. Collect NUM_GROUPS for each LoRA (sampled concurrently via SGLang)
          2. Train LoRA_0, then LoRA_1, ..., then LoRA_{K-1} (sequential)
          3. Hot-swap each updated LoRA back into SGLang
          4. Repeat
        NOT pipelined: waits for each LoRA's groups before training.
        """
        import torch
        from transformers import AutoModelForCausalLM
        from peft import get_peft_model, PeftModel
        from piperl.sglang_server import grid_lora_name

        training_device = torch.device(f"cuda:{self.config.training_gpu}")
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

        K = self._num_grid_loras
        grid_lrs = list(self.config.grid_lrs)
        print(f"\n=== GRID SEARCH: {K} LoRAs, LRs={grid_lrs} ===")

        step = 0
        max_steps = self.config.steps

        while step < max_steps:
            cfg = self.config
            max_steps = cfg.steps
            KL_COEFF = cfg.kl_coeff
            NUM_TRAIN_STEPS = cfg.num_train_steps_per_lora
            REPLAY_DECAY = cfg.replay_decay

            print(f"\n=== Grid round {step + 1}/{max_steps} ===")

            # Track if any adapter was actually hot-swapped this round
            any_adapter_hotswapped = False

            # Train each LoRA in round-robin
            for gi in range(K):
                self.state.set_step(step + 1)
                LR = grid_lrs[gi]
                adapter_dir = self._grid_adapter_dirs[gi]
                replay_buf = self._grid_replay_buffers[gi]

                print(
                    f"\n  --- Grid LoRA {gi} (LR={LR}) step {step + 1}/{max_steps} ---"
                )

                # Collect groups for this LoRA
                fresh_groups, all_fresh_groups = self._collect_training_groups(grid_index=gi)

                # Sample old groups from this LoRA's replay buffer
                old_groups = replay_buf.sample_training_batch(
                    step + 1, decay=REPLAY_DECAY
                )
                training_groups = fresh_groups + old_groups
                print(
                    f"  Training on {len(fresh_groups)} fresh + "
                    f"{len(old_groups)} replay = {len(training_groups)} groups"
                )

                # Build flat training data
                train_prompts = []
                train_rollout_texts = []
                train_rewards = []
                for grp in training_groups:
                    q_text = grp.get("question", grp.get("input", ""))
                    instance = {
                        "question": q_text,
                        "answer": grp.get("answer", ""),
                    }
                    messages = self.env.format_messages(instance)
                    chat_kwargs = {
                        "tokenize": False,
                        "add_generation_prompt": True,
                    }
                    if self.config.enable_thinking:
                        chat_kwargs["enable_thinking"] = True
                    if self._tool_defs_for_api is not None:
                        chat_kwargs["tools"] = self._tool_defs_for_api
                    prompt_text = self.tokenizer.apply_chat_template(
                        messages,
                        **chat_kwargs,
                    )
                    for traj in grp["trajectories"]:
                        train_prompts.append(prompt_text)
                        train_rollout_texts.append(traj["text"])
                        train_rewards.append(traj["reward"])

                N_train = len(train_prompts)
                N_fresh = sum(len(g["trajectories"]) for g in fresh_groups)

                advantages = self._compute_advantages(
                    training_groups,
                    train_rewards,
                )

                all_zero = all(abs(a) < 1e-9 for a in advantages)
                if all_zero:
                    print(f"  Grid LoRA {gi}: all constant reward, skipping")
                    mean_reward = sum(t["mean_reward"] for t in all_fresh_groups) / max(
                        len(all_fresh_groups), 1
                    )
                    self.state.add_step_metrics(
                        {
                            "step": step + 1,
                            "mean_reward": mean_reward,
                            "loss": 0.0,
                            "valid_count": 0,
                            "total_count": N_train,
                            "mean_tokens": 0,
                            "reward_1_frac": sum(
                                1
                                for g in all_fresh_groups
                                for t in g["trajectories"]
                                if t["reward"] == 1.0
                            )
                            / max(sum(len(g["trajectories"]) for g in all_fresh_groups), 1),
                            "step_time": 0.0,
                            "grid_index": gi,
                            "grid_lr": LR,
                        }
                    )
                    # Log event
                    self.state.add_event(
                        f"Grid LoRA {gi} (LR={LR}): skipped (all constant reward)",
                        event_type="training",
                    )
                    continue

                # Load model + LoRA for this grid adapter
                self.state.set_phase("loading_model")
                self.state.start_timeline_event(
                    f"grid_load_{gi}",
                    "training",
                    f"Load Grid LoRA {gi}",
                    color="#1abc9c",
                )
                torch.cuda.empty_cache()

                base = AutoModelForCausalLM.from_pretrained(
                    self.config.training_model_id,
                    torch_dtype=torch.bfloat16,
                    device_map={
                        "": f"cuda:{self.config.training_gpu}",
                    },
                    trust_remote_code=True,
                )
                adapter_cfg_path = os.path.join(
                    adapter_dir,
                    "adapter_config.json",
                )
                if os.path.exists(adapter_cfg_path):
                    hf_model = PeftModel.from_pretrained(base, adapter_dir)
                    hf_model.train()
                else:
                    hf_model = get_peft_model(
                        base,
                        self._get_lora_config(),
                    )
                hf_model.enable_input_require_grads()
                hf_model.gradient_checkpointing_enable()

                optimizer = torch.optim.AdamW(hf_model.parameters(), lr=LR)
                self.state.end_timeline_event(f"grid_load_{gi}")

                # Pre-tokenize
                sequences = self._tokenize_sequences(
                    train_prompts,
                    train_rollout_texts,
                )

                # Ref log-probs (skip when kl_coeff=0 and not DAPO)
                self.state.set_phase("computing_ref_logprobs")
                need_ref = KL_COEFF > 0 or cfg.algorithm.lower() == "dapo"
                if need_ref:
                    ref_log_probs_cache = self._compute_ref_logprobs(
                        hf_model,
                        sequences,
                        training_device,
                        N_train,
                    )
                else:
                    print("  Skipping ref logprobs (kl_coeff=0)")
                    ref_log_probs_cache = [None] * N_train

                # Train
                self.state.set_phase("training")
                self.state.start_timeline_event(
                    f"grid_train_{gi}",
                    "training",
                    f"Train Grid LoRA {gi} ({NUM_TRAIN_STEPS}x)",
                    color="#e74c3c",
                )
                with self.state._lock:
                    self.state.is_training_active = True
                step_start = time.time()

                total_loss = 0.0
                total_kl = 0.0
                total_valid = 0
                for ts_idx in range(NUM_TRAIN_STEPS):
                    label = f"G{gi}.S{step + 1}.{ts_idx + 1}/{NUM_TRAIN_STEPS}"
                    loss, kl, valid = self._train_one_step(
                        hf_model,
                        optimizer,
                        sequences,
                        advantages,
                        ref_log_probs_cache,
                        N_train,
                        N_fresh,
                        KL_COEFF,
                        training_device,
                        label,
                    )
                    total_loss += loss
                    total_kl += kl
                    total_valid += valid

                del ref_log_probs_cache
                self.state.end_timeline_event(f"grid_train_{gi}")
                with self.state._lock:
                    self.state.is_training_active = False

                step_time = time.time() - step_start
                avg_loss = total_loss / max(NUM_TRAIN_STEPS, 1)

                # Save LoRA
                hf_model.save_pretrained(adapter_dir)
                mean_reward = sum(t["mean_reward"] for t in all_fresh_groups) / max(
                    len(all_fresh_groups), 1
                )
                self.state.add_step_metrics(
                    {
                        "step": step + 1,
                        "mean_reward": mean_reward,
                        "loss": avg_loss,
                        "valid_count": total_valid // max(NUM_TRAIN_STEPS, 1),
                        "total_count": N_train,
                        "mean_tokens": sum(
                            t["tokens"] for g in fresh_groups for t in g["trajectories"]
                        )
                        / max(N_fresh, 1),
                        "reward_1_frac": sum(
                            1
                            for g in all_fresh_groups
                            for t in g["trajectories"]
                            if t["reward"] == 1.0
                        )
                        / max(sum(len(g["trajectories"]) for g in all_fresh_groups), 1),
                        "step_time": step_time,
                        "grid_index": gi,
                        "grid_lr": LR,
                    }
                )
                self.state.add_event(
                    f"Grid LoRA {gi} (LR={LR}): step {step + 1} done, "
                    f"reward={mean_reward:.4f}, loss={avg_loss:.6f}",
                    event_type="training",
                )
                with self.state._lock:
                    self.state.total_training_updates += 1

                # Unload model
                del hf_model, base, optimizer
                torch.cuda.empty_cache()
                gc.collect()
                torch.cuda.empty_cache()

                # Hot-swap this LoRA into SGLang
                adapter_name = grid_lora_name(gi)
                ok = self.sglang.update_lora(
                    adapter_dir,
                    adapter_name=adapter_name,
                )
                if ok:
                    any_adapter_hotswapped = True
                    print(f"  Grid LoRA {gi} hot-swapped into SGLang")
                else:
                    print(f"  WARNING: Grid LoRA {gi} hot-swap failed")

            # After ALL K LoRAs trained and hot-swapped for this round,
            # update lora_step so the sampler starts routing to the adapters.
            # Only update if at least one adapter was actually hot-swapped,
            # to avoid the sampler routing to non-existent adapters when all
            # LoRAs were skipped (e.g., all constant reward).
            if any_adapter_hotswapped:
                self.state.current_lora_step = step + 1
                self.state.record_lora_change(
                    step + 1,
                    time.time() - self.state.start_time,
                )
            step += 1

        # Save rollouts if recording
        if self._rollout_recorder is not None:
            self._rollout_recorder.save_to_disk()

        self.training_complete.set()
