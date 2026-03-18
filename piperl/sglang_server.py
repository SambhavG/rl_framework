"""SGLang server lifecycle management for PipeRL.

Handles starting, stopping, health checking, and LoRA hot-swapping
for the SGLang inference server.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from piperl.config import PipeRLConfig
    from piperl.dashboard import DashboardState

# Name used for the LoRA adapter in SGLang (single-LoRA mode)
LORA_ADAPTER_NAME = "active-lora"

# Prefix for multi-LoRA grid search adapters
LORA_GRID_PREFIX = "grid-lora-"


def grid_lora_name(index: int) -> str:
    """Return the SGLang adapter name for grid LoRA at given index."""
    return f"{LORA_GRID_PREFIX}{index}"

# Regex to parse concurrent request count from SGLang decode logs
_RUNNING_REQ_RE = re.compile(r"#running-req:\s*(\d+)")


class SGLangServer:
    """Manages an SGLang inference server subprocess."""

    def __init__(self, config: PipeRLConfig, state: DashboardState):
        self.config = config
        self.state = state
        self.url = f"http://127.0.0.1:{config.sglang_port}"

        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._log_thread: threading.Thread | None = None
        self._alive = False

        # Synchronization: pause sampler during LoRA swap
        self.lora_swapping = threading.Event()

        # SGLang environment: restrict to inference GPU
        self._env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": config.inference_gpu,
        }
        if "FLASHINFER_CACHE_DIR" in os.environ:
            self._env["FLASHINFER_CACHE_DIR"] = os.environ["FLASHINFER_CACHE_DIR"]

    def _read_output(self, proc: subprocess.Popen) -> None:
        """Background thread: read SGLang stdout and parse metrics."""
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            self.state.add_log(line)
            # Parse concurrent request count
            m = _RUNNING_REQ_RE.search(line)
            if m:
                self.state.set_concurrent_requests(int(m.group(1)))
            print(f"[SGLang] {line}")

    def start(
        self,
        lora_path: str | None = None,
        grid_lora_paths: dict[str, str] | None = None,
    ) -> None:
        """Launch SGLang, capture logs, block until healthy.

        Args:
            lora_path: Path to single LoRA adapter (pipeline mode).
            grid_lora_paths: Dict of {adapter_name: path} for multi-LoRA
                grid search mode. Takes precedence over lora_path.
        """
        self.state.set_phase("starting_sglang")
        self.state.start_timeline_event(
            "sglang_start", "system", "SGLang Start", color="#9b59b6"
        )

        # Build command
        sharing_gpu = (self.config.inference_gpu == self.config.training_gpu)
        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", self.config.inference_model_id,
            "--host", "127.0.0.1",
            "--port", str(self.config.sglang_port),
            "--tp-size", "1",
            "--trust-remote-code",
            "--attention-backend", "flashinfer",
            "--watchdog-timeout", "1800",
            "--skip-server-warmup",
            "--enable-lora",
            "--max-lora-rank", str(self.config.lora_rank),
            "--lora-target-modules", *self.config.lora_target_modules,
        ]
        # BF16 sampling: override dtype if configured
        if self.config.bf16_sampling:
            cmd += ["--dtype", "bfloat16"]

        if sharing_gpu:
            cmd += ["--mem-fraction-static", str(self.config.sglang_mem_fraction)]

        # Multi-LoRA grid search: load all adapters at startup
        if grid_lora_paths:
            lora_args = []
            for name, path in grid_lora_paths.items():
                lora_args.append(f"{name}={path}")
            cmd += ["--lora-paths", *lora_args]
        elif lora_path is not None:
            cmd += ["--lora-paths", f"{LORA_ADAPTER_NAME}={lora_path}"]

        proc = subprocess.Popen(
            cmd, env=self._env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        log_thread = threading.Thread(
            target=self._read_output, args=(proc,), daemon=True
        )
        log_thread.start()

        # Wait for health check
        deadline = time.time() + 1200
        while time.time() < deadline:
            if proc.poll() is not None:
                self.state.end_timeline_event("sglang_start")
                raise RuntimeError(
                    f"SGLang exited with code {proc.returncode}"
                )
            try:
                if requests.get(
                    f"{self.url}/health", timeout=2
                ).status_code == 200:
                    print("SGLang server ready.")
                    with self._lock:
                        self._proc = proc
                        self._log_thread = log_thread
                        self._alive = True
                    self.state.end_timeline_event("sglang_start")
                    return
            except Exception:
                pass
            time.sleep(5)

        proc.kill()
        self.state.end_timeline_event("sglang_start")
        raise RuntimeError("SGLang did not become healthy within 20 min.")

    def stop(self) -> None:
        """Terminate the SGLang server."""
        with self._lock:
            proc = self._proc
            log_thread = self._log_thread
            self._alive = False
        if proc:
            proc.terminate()
            proc.wait()
            if log_thread:
                log_thread.join(timeout=5)
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        time.sleep(2)

    def is_alive(self) -> bool:
        with self._lock:
            return self._alive

    def check_health(self) -> bool:
        """Return True if SGLang is responsive."""
        try:
            return requests.get(
                f"{self.url}/health", timeout=3
            ).status_code == 200
        except Exception:
            return False

    def update_lora(
        self,
        lora_path: str,
        adapter_name: str = LORA_ADAPTER_NAME,
    ) -> bool:
        """Hot-swap LoRA adapter on running SGLang server.

        Uses SGLang's /load_lora_adapter and /unload_lora_adapter
        endpoints. Briefly signals lora_swapping to coordinate with sampler.

        Args:
            lora_path: Path to the LoRA adapter directory.
            adapter_name: Name of the adapter in SGLang. Defaults to
                single-adapter name; use grid_lora_name(i) for grid mode.
        """
        self.state.start_timeline_event(
            "lora_swap", "system", f"LoRA Hotswap ({adapter_name})",
            color="#2ecc71",
        )
        self.lora_swapping.set()
        try:
            # Unload existing adapter
            try:
                resp = requests.post(
                    f"{self.url}/unload_lora_adapter",
                    json={"lora_name": adapter_name},
                    timeout=30,
                )
                if resp.status_code == 200:
                    print(f"  Unloaded old LoRA '{adapter_name}'")
                else:
                    print(
                        f"  Unload LoRA info ({resp.status_code}): "
                        f"{resp.text[:200]}"
                    )
            except Exception:
                pass  # May not exist yet on first load

            # Load new adapter
            resp = requests.post(
                f"{self.url}/load_lora_adapter",
                json={
                    "lora_name": adapter_name,
                    "lora_path": lora_path,
                },
                timeout=120,
            )
            if resp.status_code == 200:
                print(
                    f"  LoRA hot-swap succeeded "
                    f"(adapter='{adapter_name}')"
                )
                self.state.end_timeline_event("lora_swap")
                return True
            else:
                print(
                    f"  LoRA hot-swap failed ({resp.status_code}): "
                    f"{resp.text[:200]}"
                )
                self.state.end_timeline_event("lora_swap")
                return False
        except Exception as exc:
            print(f"  LoRA hot-swap error: {exc}")
            self.state.end_timeline_event("lora_swap")
            return False
        finally:
            self.lora_swapping.clear()

    def restart(self, lora_path: str | None = None) -> None:
        """Restart SGLang after a crash."""
        print("  SGLang crashed - restarting...")
        self.state.start_timeline_event(
            "sglang_restart", "system", "SGLang Restart", color="#e74c3c"
        )
        self.stop()
        self.start(lora_path)
        self.state.end_timeline_event("sglang_restart")
