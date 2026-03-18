"""Continuous streaming sampler for PipeRL.

Maintains CONCURRENT_SEQS active sequences at all times via a thread pool.
As groups complete, immediately submits replacements. Supports multi-turn
tool-calling environments where the model can invoke tools mid-generation.
"""

from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import requests

from piperl.sglang_server import LORA_ADAPTER_NAME, grid_lora_name

if TYPE_CHECKING:
    from piperl.config import PipeRLConfig
    from piperl.dashboard import DashboardState
    from piperl.environment import Environment
    from piperl.sglang_server import SGLangServer


class ContinuousSampler:
    """Truly continuous sampler: maintains CONCURRENT_SEQS active sequences
    at all times. As groups complete, immediately submits new ones.

    Supports multi-turn tool-calling: if the environment defines tools,
    the sampler will parse tool calls from model output, execute them,
    feed results back, and continue generation.
    """

    def __init__(
        self,
        config: PipeRLConfig,
        state: DashboardState,
        env: Environment,
        sglang: SGLangServer,
        dataset: list[dict],
        tokenizer: object,
        training_complete: threading.Event,
    ):
        self.config = config
        self.state = state
        self.env = env
        self.sglang = sglang
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.training_complete = training_complete

        # Pending completed groups (consumed by trainer)
        # In grid mode, keyed by grid_index; in pipeline mode, single list.
        self.pending_groups: list[dict] = []
        self.pending_lock = threading.Lock()

        # Multi-LoRA grid mode: per-adapter pending groups
        self._grid_mode = config.mode == "grid" and len(config.grid_lrs) > 1
        self._num_grid_loras = len(config.grid_lrs) if self._grid_mode else 1
        # Per-adapter pending groups for grid mode
        self.grid_pending_groups: dict[int, list[dict]] = {
            i: [] for i in range(self._num_grid_loras)
        }

        # SGLang crash detection
        self.sglang_crashed = threading.Event()

        # Group ID counter
        self._group_id_counter = 0
        self._group_id_lock = threading.Lock()

        # Sequence counter
        self._seq_counter = 0

        # Grid round-robin counter
        self._grid_rr_counter = 0

        # Active groups being sampled
        self._active_groups: dict[int, dict] = {}
        self._active_groups_lock = threading.Lock()

        # Thread-local storage: threads can set _tls.suppress_token_counting = True
        # to prevent their tokens from being counted (used by validation).
        self._tls = threading.local()

        # Multi-turn: check if environment supports tools
        self._has_tools = env.get_tools() is not None
        self._max_turns = env.max_turns() if self._has_tools else 1
        # Cache OpenAI-format tool defs for chat template
        self._tool_defs_for_api = env.get_tool_defs_for_api()

    def _next_group_id(self) -> int:
        with self._group_id_lock:
            gid = self._group_id_counter
            self._group_id_counter += 1
            return gid

    def _next_seq_id(self) -> int:
        with self._group_id_lock:  # reuse existing lock for thread safety
            sid = self._seq_counter
            self._seq_counter += 1
            return sid

    def _next_grid_idx(self) -> int:
        """Round-robin grid LoRA index for balanced submission."""
        idx = self._grid_rr_counter % self._num_grid_loras
        self._grid_rr_counter += 1
        return idx

    def _format_prompt(self, messages: list[dict]) -> str:
        """Apply chat template to messages.

        If the environment defines tools, they are passed to the chat
        template so the model knows how to format tool calls (e.g.
        Qwen3 Hermes-style <tool_call> tags).
        """
        kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.config.enable_thinking:
            kwargs["enable_thinking"] = True
        # Pass tool definitions so the chat template includes them
        if self._tool_defs_for_api is not None:
            kwargs["tools"] = self._tool_defs_for_api
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def _stream_single_turn(
        self,
        prompt: str,
        seq_id: int,
        payload_base: dict,
        max_tokens: int,
    ) -> tuple[str, int]:
        """Stream a single generation turn. Returns (text, token_count).

        Handles thinking budget: if the model is still thinking when
        approaching max_tokens, injects </think> to force a final answer.
        """
        answer_budget = self.config.answer_budget
        thinking_budget = max(256, max_tokens - answer_budget)

        # --- First call: stream up to thinking_budget tokens ---
        payload = {
            **payload_base,
            "prompt": prompt,
            "max_tokens": thinking_budget,
            "stream": True,
        }
        try:
            resp = requests.post(
                f"{self.sglang.url}/v1/completions",
                json=payload, stream=True, timeout=1200,
            )
            resp.raise_for_status()
            token_count = 0
            full_text = ""
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace")
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    text = chunk["choices"][0].get("text", "")
                    full_text += text
                    token_count += 1
                    self.state.update_sequence(seq_id, token_count)
                    if not getattr(self._tls, 'suppress_token_counting', False):
                        self.state.add_tokens(1)
                except (json.JSONDecodeError, KeyError, IndexError):
                    pass

            # Check if model finished naturally
            has_tool_call = bool(self.env.parse_tool_calls(full_text)) if self._has_tools else False
            still_thinking = (
                "<think>" in full_text and "</think>" not in full_text
            )

            if not still_thinking or has_tool_call:
                return full_text, token_count

            # --- Second call: force answer (thinking budget exceeded) ---
            nudge = (
                "\n\nI've spent enough time thinking. Let me give "
                "my final answer now.\n</think>\n\n"
            )
            continuation_prompt = prompt + full_text + nudge
            payload2 = {
                **payload_base,
                "prompt": continuation_prompt,
                "max_tokens": answer_budget,
                "stream": True,
            }
            resp2 = requests.post(
                f"{self.sglang.url}/v1/completions",
                json=payload2, stream=True, timeout=300,
            )
            resp2.raise_for_status()
            answer_text = ""
            for raw_line in resp2.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace")
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    text = chunk["choices"][0].get("text", "")
                    answer_text += text
                    token_count += 1
                    self.state.update_sequence(seq_id, token_count)
                    if not getattr(self._tls, 'suppress_token_counting', False):
                        self.state.add_tokens(1)
                except (json.JSONDecodeError, KeyError, IndexError):
                    pass

            combined_text = full_text + nudge + answer_text
            return combined_text, token_count

        except Exception as exc:
            print(f"  [seq {seq_id}] streaming failed: {exc}")
            return "", 0

    def _sample_single_trajectory(
        self,
        instance: dict,
        messages: list[dict],
        seq_id: int,
        max_tokens: int,
        grid_index: int = -1,
    ) -> tuple[int, str, int, float, int, int]:
        """Sample a single trajectory (possibly multi-turn).

        Returns (seq_id, full_text, total_tokens, reward, lora_step_at_end, grid_index).
        """
        lora_step_at_start = self.state.current_lora_step
        if self._grid_mode and grid_index >= 0 and lora_step_at_start > 0:
            # Grid mode: route to the specific adapter (only after first training round)
            model_name = grid_lora_name(grid_index)
        elif lora_step_at_start > 0:
            model_name = LORA_ADAPTER_NAME
        else:
            model_name = self.config.inference_model_id
        payload_base = {
            "model": model_name,
            "temperature": self.config.temperature,
            "top_p": 0.95,
        }

        full_response = ""
        total_tokens = 0
        remaining_tokens = max_tokens
        current_messages = list(messages)

        for turn in range(self._max_turns):
            prompt = self._format_prompt(current_messages)
            text, tcount = self._stream_single_turn(
                prompt, seq_id, payload_base, remaining_tokens,
            )
            full_response += text
            total_tokens += tcount
            remaining_tokens -= tcount

            if remaining_tokens <= 0 or not text:
                break

            # Check for tool calls (multi-turn)
            if self._has_tools and turn < self._max_turns - 1:
                tool_calls = self.env.parse_tool_calls(text)
                if not tool_calls:
                    break  # No tool calls — trajectory is complete

                # Execute tools and build continuation messages
                current_messages.append({"role": "assistant", "content": text})
                for tc in tool_calls:
                    result = self.env.execute_tool(tc, instance)
                    tool_msg = self.env.format_tool_result(tc, result)
                    current_messages.append(tool_msg)
            else:
                break  # Single-turn or last turn

        lora_step_at_end = self.state.current_lora_step
        reward = self.env.score(instance, full_response)
        self.state.update_sequence(seq_id, total_tokens, done=True)
        return seq_id, full_response, total_tokens, reward, lora_step_at_end, grid_index

    def _submit_group(
        self, pool: ThreadPoolExecutor, grid_index: int = -1,
    ) -> int:
        """Submit a new group of GROUP_SIZE trajectories.

        Args:
            pool: Thread pool for concurrent execution.
            grid_index: For grid mode, which LoRA adapter to route to.
                -1 means pipeline mode (use current LoRA).
        """
        cfg = self.config
        instance = random.choice(self.dataset)
        gid = self._next_group_id()
        messages = self.env.format_messages(instance)

        futures = []
        for _ in range(cfg.group_size):
            sid = self._next_seq_id()
            fut = pool.submit(
                self._sample_single_trajectory,
                instance, messages, sid, cfg.max_tokens, grid_index,
            )
            futures.append(fut)

        with self._active_groups_lock:
            self._active_groups[gid] = {
                "instance": instance,
                "futures": futures,
                "results": [None] * cfg.group_size,
                "completed": 0,
                "grid_index": grid_index,
            }
        return gid

    def _count_active_seqs(self) -> int:
        """Count how many sequences are currently in-flight."""
        count = 0
        with self._active_groups_lock:
            for g in self._active_groups.values():
                count += len(g["futures"]) - g["completed"]
        return count

    def _check_completed_groups(self) -> list[tuple[int, dict]]:
        """Check for completed groups and return them."""
        completed = []
        with self._active_groups_lock:
            to_remove = []
            for gid, g in self._active_groups.items():
                all_done = True
                for i, fut in enumerate(g["futures"]):
                    if g["results"][i] is None and fut.done():
                        try:
                            g["results"][i] = fut.result()
                            g["completed"] += 1
                        except Exception as exc:
                            g["results"][i] = (
                                -1, "", 0, 0.0,
                                self.state.current_lora_step,
                                g.get("grid_index", -1),
                            )
                            g["completed"] += 1
                            print(f"  Traj failed in group {gid}: {exc}")
                    if g["results"][i] is None:
                        all_done = False
                if all_done:
                    to_remove.append(gid)
                    completed.append((gid, g))
            for gid in to_remove:
                del self._active_groups[gid]
        return completed

    def run(self) -> None:
        """Main sampler loop. Runs until training_complete is set."""
        pool = ThreadPoolExecutor(max_workers=self.config.concurrent_seqs + 8)
        self.state.set_phase("sampling")

        # Initial burst: fill up to CONCURRENT_SEQS
        while self._count_active_seqs() < self.config.concurrent_seqs:
            if self._grid_mode:
                gi = self._next_grid_idx()
                self._submit_group(pool, grid_index=gi)
            else:
                self._submit_group(pool)

        # Continuous loop
        while not self.training_complete.is_set():
            # Auto-restart SGLang if crashed
            if self.sglang_crashed.is_set():
                try:
                    self.sglang.restart()
                    self.sglang_crashed.clear()
                except Exception as exc:
                    print(f"  SGLang restart failed: {exc}")
                    time.sleep(5)
                    continue

            # Check for completed groups
            completed = self._check_completed_groups()

            for gid, g in completed:
                results = g["results"]
                instance = g["instance"]
                g_grid_idx = g.get("grid_index", -1)
                latest_lora = max(r[4] for r in results)

                group_data = {
                    "question_idx": gid,
                    "question": instance.get("question", instance.get("input", "")),
                    "answer": instance.get("answer", ""),
                    "step_added": latest_lora,
                    "mean_reward": sum(r[3] for r in results) / max(len(results), 1),
                    "grid_index": g_grid_idx,
                    "trajectories": [
                        {
                            "text": r[1],
                            "tokens": r[2],
                            "reward": r[3],
                            "lora_step": latest_lora,
                            "grid_index": r[5],
                            "question_preview": str(
                                instance.get("question", instance.get("input", ""))
                            )[:80],
                        }
                        for r in results
                    ],
                }

                # Route to correct pending list
                if self._grid_mode and g_grid_idx >= 0:
                    with self.pending_lock:
                        self.grid_pending_groups[g_grid_idx].append(group_data)
                else:
                    with self.pending_lock:
                        self.pending_groups.append(group_data)
                self.state.store_trajectories(latest_lora, [group_data])
                with self.state._lock:
                    self.state.total_trajectories_sampled += len(results)

                print(
                    f"  Group #{gid} done: reward={group_data['mean_reward']:.4f} "
                    f"lora=v{latest_lora} "
                    f"tokens={sum(r[2] for r in results)/max(len(results),1):.0f}avg"
                )

            # Refill to maintain CONCURRENT_SEQS active sequences
            while self._count_active_seqs() < self.config.concurrent_seqs:
                if self._grid_mode:
                    # Round-robin across grid LoRAs
                    gi = self._next_grid_idx()
                    self._submit_group(pool, grid_index=gi)
                else:
                    self._submit_group(pool)

            # Brief sleep to avoid busy-waiting (shorter = more responsive)
            time.sleep(0.05)

        pool.shutdown(wait=False)
