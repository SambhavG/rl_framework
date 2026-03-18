"""Dashboard UI for PipeRL pipelined training.

Retro neon UI with:
- Live reward curves and tok/s throughput graph
- Stacked GPU memory (HBM) chart
- Trajectory group viewer with Live/step selector
- Zoomable Perfetto-style pipeline timeline with in-progress bars
- Live-editable hyperparameters
- SGLang log viewer
"""

from __future__ import annotations

import json
import time
import threading
from collections import deque
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from piperl.replay_buffer import ReplayBuffer


# ---------------------------------------------------------------------------
# Dashboard state - thread-safe container for all metrics
# ---------------------------------------------------------------------------
class DashboardState:
    def __init__(self, config: dict, piperl_config: object | None = None):
        self._lock = threading.Lock()
        # Reference to the live PipeRLConfig so dashboard edits propagate
        self._piperl_config = piperl_config
        self.step_metrics: list[dict] = []
        self.current_step = 0
        self.phase = "initializing"
        self.sequences: dict[int, dict] = {}
        self.sglang_logs: deque[str] = deque(maxlen=2000)
        self.start_time = time.time()
        self.step_start_time: float | None = None
        self.training_progress: dict | None = None
        self.sampling_start_time: float | None = None
        # Trajectory history for step tabs (legacy)
        self.trajectory_history: dict[int, list[dict]] = {}
        # PipelineRL: continuous stream of completed groups (capped to last N)
        self._group_counter = 0
        self.group_stream: list[dict] = []  # all completed groups, newest last
        self._MAX_GROUP_STREAM = 2000
        # Incremental index for O(1) lookup in update_group_logprobs
        self._group_id_index: dict[int, dict] = {}
        # Pipeline stats
        self.replay_buffer_size = 0
        self.total_trajectories_sampled = 0
        self.total_training_updates = 0
        self.buffer_groups_ready = 0
        # Timeline profiler events (completed) — capped to avoid unbounded growth
        self.timeline_events: deque[dict] = deque(maxlen=3000)
        # Active (in-progress) timeline events
        self.active_timeline_events: dict[str, dict] = {}
        self.timeline_origin: float = time.time()
        # Tok/s tracking (sampled every 10s) — bounded deque
        self.tps_samples: deque[dict] = deque(maxlen=500)
        self._last_tps_time: float = time.time()
        self._last_tps_tokens: int = 0
        # Cumulative token counter (never resets, unlike sequences)
        self._cumulative_tokens: int = 0
        # Editable config (read by training loop each step)
        self.config = dict(config)
        # Current LoRA step
        self.current_lora_step = 0
        # LoRA change timestamps for vertical lines on tok/s chart
        self.lora_changes: list[dict] = []  # [{"step": 0, "time": 0.0}, ...]
        # Tokens at last LoRA change (for "tokens since last LoRA" display)
        self._tokens_at_last_lora_change: int = 0
        # GPU memory tracking (sampled every 10s) — bounded deque
        self.memory_samples: deque[dict] = deque(maxlen=500)
        # PipelineRL: track concurrent activity
        self.concurrent_requests = 0
        self.is_training_active = False
        self.is_sampling_active = False
        self.concurrent_req_samples: deque[dict] = deque(maxlen=500)
        # Validation results
        self.validation_results: list[dict] = []
        # Event log stream — trimmed to last _MAX_EVENT_LOG entries
        self.event_log: list[dict] = []
        self._MAX_EVENT_LOG = 1000
        # Computed resource estimates (set once at startup)
        self.estimates: dict = {}

    def init_sequences(self, count: int, prompts: list[str], group_size: int):
        with self._lock:
            self.sequences = {}
            self.sampling_start_time = time.time()
            for i in range(count):
                self.sequences[i] = {
                    "tokens": 0,
                    "done": False,
                    "failed": False,
                    "question_idx": i // group_size,
                    "group_local_idx": i % group_size,
                    "prompt_preview": prompts[i][:80],
                    "reward": None,
                    "text": None,
                }

    def update_sequence(
        self,
        seq_id: int,
        tokens: int,
        done: bool = False,
        failed: bool = False,
        text: str | None = None,
        reward: float | None = None,
    ):
        with self._lock:
            if seq_id in self.sequences:
                self.sequences[seq_id]["tokens"] = tokens
                self.sequences[seq_id]["done"] = done
                self.sequences[seq_id]["failed"] = failed
                if text is not None:
                    self.sequences[seq_id]["text"] = text
                if reward is not None:
                    self.sequences[seq_id]["reward"] = reward

    def clear_sequences(self):
        with self._lock:
            self.sequences = {}
            self.sampling_start_time = None

    def add_step_metrics(self, metrics: dict):
        with self._lock:
            self.step_metrics.append(metrics)

    def set_phase(self, phase: str):
        with self._lock:
            self.phase = phase
            if "sampl" in phase:
                self.is_sampling_active = True
            elif phase == "training":
                self.is_training_active = True
            elif phase == "complete":
                self.is_sampling_active = False
                self.is_training_active = False

    def set_concurrent_requests(self, count: int):
        with self._lock:
            self.concurrent_requests = count

    def sample_concurrent_requests(self):
        """Record concurrent request count over time."""
        with self._lock:
            self.concurrent_req_samples.append(
                {
                    "time": round(time.time() - self.start_time, 1),
                    "count": self.concurrent_requests,
                }
            )

    def set_step(self, step: int):
        with self._lock:
            self.current_step = step
            self.step_start_time = time.time()

    def set_training_progress(self, current: int, total: int):
        with self._lock:
            self.training_progress = {"current": current, "total": total}

    def clear_training_progress(self):
        with self._lock:
            self.training_progress = None

    def add_log(self, line: str):
        with self._lock:
            self.sglang_logs.append(line)

    def store_trajectories(self, step: int, groups: list[dict]):
        with self._lock:
            if step in self.trajectory_history:
                self.trajectory_history[step].extend(groups)
            else:
                self.trajectory_history[step] = list(groups)
            # Also add to the continuous group stream for pipelined view
            now = time.time()
            for g in groups:
                self._group_counter += 1
                # Write group_id back into source dict so trainer can use it
                # for reliable logprob matching in update_group_logprobs()
                g["group_id"] = self._group_counter
                entry = {
                    "group_id": self._group_counter,
                    "lora_step": step,
                    "completion_time": round(now - self.start_time, 1),
                    "question": g.get("question", ""),
                    "answer": g.get("answer", ""),
                    "mean_reward": g.get("mean_reward", 0),
                    "trajectories": g.get("trajectories", []),
                }
                self.group_stream.append(entry)
                # Maintain incremental index for O(1) lookup in update_group_logprobs
                self._group_id_index[self._group_counter] = entry
            # Evict oldest entries from group_stream and index when over cap
            if len(self.group_stream) > self._MAX_GROUP_STREAM:
                evicted = self.group_stream[: -self._MAX_GROUP_STREAM]
                self.group_stream = self.group_stream[-self._MAX_GROUP_STREAM :]
                for e in evicted:
                    self._group_id_index.pop(e.get("group_id"), None)

    def get_trajectories(self, step: int) -> list[dict]:
        with self._lock:
            return list(self.trajectory_history.get(step, []))

    def get_group_stream(
        self,
        offset: int = 0,
        limit: int = 50,
        lora_step: int = -1,
    ) -> dict:
        """Return groups from the continuous stream, newest first.

        Args:
            offset: Pagination offset (0 = most recent).
            limit: Max groups to return.
            lora_step: If >= 0, filter to only groups with this lora_step.
        """
        with self._lock:
            if lora_step >= 0:
                filtered = [g for g in self.group_stream if g["lora_step"] == lora_step]
            else:
                filtered = self.group_stream
            total = len(filtered)
            if total == 0:
                return {"groups": [], "total": 0, "offset": 0}
            start = max(0, total - offset - limit)
            end = total - offset
            chunk = list(reversed(filtered[start:end]))
            return {"groups": chunk, "total": total, "offset": offset}

    def update_pipeline_stats(
        self, replay_buffer: ReplayBuffer, buffer_groups_ready: int = 0
    ):
        with self._lock:
            stats = replay_buffer.stats()
            self.replay_buffer_size = stats["size"]
            self.buffer_groups_ready = buffer_groups_ready

    def add_tokens(self, count: int):
        """Add tokens to cumulative counter (called from streaming)."""
        with self._lock:
            self._cumulative_tokens += count

    def sample_tps(self):
        """Called every 10s to record tok/s using cumulative counter."""
        with self._lock:
            now = time.time()
            dt = now - self._last_tps_time
            if dt > 0:
                delta = self._cumulative_tokens - self._last_tps_tokens
                tps = max(0, delta / dt)
                self.tps_samples.append(
                    {
                        "time": round(now - self.start_time, 1),
                        "tps": round(tps, 1),
                    }
                )
            self._last_tps_time = now
            self._last_tps_tokens = self._cumulative_tokens

    def get_state(self) -> dict:
        with self._lock:
            seq_summary = {}
            total_tokens = 0
            done_count = 0
            for sid, sdata in self.sequences.items():
                seq_summary[str(sid)] = dict(sdata)
                total_tokens += sdata["tokens"]
                if sdata["done"]:
                    done_count += 1
            return {
                "step_metrics": list(self.step_metrics),
                "current_step": self.current_step,
                "total_steps": self.config.get("steps", 100),
                "phase": self.phase,
                "sequences": seq_summary,
                "max_tokens_config": self.config.get("max_tokens", 16384),
                "elapsed": time.time() - self.start_time,
                "step_elapsed": time.time() - self.step_start_time
                if self.step_start_time
                else 0,
                "seq_done_count": done_count,
                "seq_total_count": len(self.sequences),
                "total_tokens_current": total_tokens,
                "cumulative_tokens": self._cumulative_tokens,
                "training_progress": self.training_progress,
                "sampling_start_time": self.sampling_start_time,
                "server_time": time.time(),
                "available_steps": sorted(self.trajectory_history.keys()),
                "replay_buffer_size": self.replay_buffer_size,
                "total_trajectories_sampled": self.total_trajectories_sampled,
                "total_training_updates": self.total_training_updates,
                "buffer_groups_ready": self.buffer_groups_ready,
                "tps_samples": list(self.tps_samples),
                "memory_samples": list(self.memory_samples),
                "config": dict(self.config),
                "current_lora_step": self.current_lora_step,
                "concurrent_requests": self.concurrent_requests,
                "is_training_active": self.is_training_active,
                "is_sampling_active": self.is_sampling_active,
                "concurrent_req_samples": list(self.concurrent_req_samples),
                "lora_changes": list(self.lora_changes),
                "tokens_since_lora_change": self._cumulative_tokens
                - self._tokens_at_last_lora_change,
                "validation_results": list(self.validation_results),
                "estimates": dict(self.estimates),
                "event_log_count": len(self.event_log),
                "group_stream_count": self._group_counter,
            }

    def get_token_counts(self, count: int) -> list[int]:
        with self._lock:
            return [self.sequences.get(i, {}).get("tokens", 0) for i in range(count)]

    def get_logs(self) -> list[str]:
        with self._lock:
            return list(self.sglang_logs)

    # --- Timeline with in-progress support ---

    def start_timeline_event(
        self, key: str, track: str, label: str, color: str | None = None
    ):
        """Start an in-progress timeline event. Appears with growing bar."""
        with self._lock:
            self.active_timeline_events[key] = {
                "track": track,
                "label": label,
                "start": time.time() - self.timeline_origin,
                "color": color,
                "type": "span",
            }

    def end_timeline_event(self, key: str):
        """Finalize an in-progress event, moving it to completed list."""
        with self._lock:
            if key in self.active_timeline_events:
                evt = self.active_timeline_events.pop(key)
                evt["end"] = time.time() - self.timeline_origin
                self.timeline_events.append(evt)

    def add_timeline_event(
        self,
        track: str,
        label: str,
        start: float | None = None,
        end: float | None = None,
        color: str | None = None,
        event_type: str = "span",
    ):
        """Add a completed timeline event directly."""
        now = time.time()
        with self._lock:
            self.timeline_events.append(
                {
                    "track": track,
                    "label": label,
                    "start": (start or now) - self.timeline_origin,
                    "end": (end or now) - self.timeline_origin,
                    "color": color,
                    "type": event_type,
                }
            )

    def get_timeline(self) -> dict:
        with self._lock:
            now = time.time() - self.timeline_origin
            # Merge completed + active (active events have end=now)
            all_events = list(self.timeline_events)
            for _key, evt in self.active_timeline_events.items():
                active = dict(evt)
                active["end"] = now
                active["active"] = True
                all_events.append(active)
            return {
                "events": all_events,
                "now": now,
            }

    def add_memory_sample(self, sample: dict):
        """Add a GPU memory snapshot. Called every 10s from background thread."""
        with self._lock:
            self.memory_samples.append(sample)

    def record_lora_change(self, step: int, elapsed_time: float):
        """Record when a LoRA version change happened."""
        with self._lock:
            self.lora_changes.append({"step": step, "time": round(elapsed_time, 1)})
            self._tokens_at_last_lora_change = self._cumulative_tokens
        self.add_event(
            f"LoRA updated to v{step}",
            event_type="lora_change",
        )

    def add_event(self, message: str, event_type: str = "info"):
        """Add an event to the event log stream."""
        with self._lock:
            self.event_log.append(
                {
                    "time": round(time.time() - self.start_time, 1),
                    "message": message,
                    "type": event_type,
                }
            )
            if len(self.event_log) > self._MAX_EVENT_LOG:
                self.event_log = self.event_log[-self._MAX_EVENT_LOG :]

    def get_events(self, offset: int = 0, limit: int = 100) -> dict:
        """Return recent events from the event log."""
        with self._lock:
            total = len(self.event_log)
            start = max(0, total - offset - limit)
            end = total - offset
            chunk = list(reversed(self.event_log[start:end]))
            return {"events": chunk, "total": total}

    def set_estimates(self, estimates: dict):
        """Set the computed resource estimates."""
        with self._lock:
            self.estimates = dict(estimates)

    def update_group_logprobs(self, training_groups: list[dict]) -> None:
        """Update group stream entries with logprob data from training.

        After training computes ref/trained logprobs, this method finds
        matching groups in the stream and attaches the logprob data.
        Uses _group_id_index for O(1) lookup; falls back to question text.
        """
        with self._lock:
            for grp in training_groups:
                # O(1) lookup via incremental index
                gid = grp.get("group_id")
                stream_grp = self._group_id_index.get(gid) if gid is not None else None

                # Fallback: match by question text (last resort for old entries)
                if stream_grp is None:
                    q_text = grp.get("question", "")
                    for sg in reversed(self.group_stream):
                        if sg.get("question") == q_text:
                            stream_grp = sg
                            break

                if stream_grp is not None:
                    for i, traj in enumerate(stream_grp.get("trajectories", [])):
                        src_trajs = grp.get("trajectories", [])
                        if i < len(src_trajs):
                            traj["ref_logprob"] = src_trajs[i].get("ref_logprob")
                            traj["trained_logprob"] = src_trajs[i].get(
                                "trained_logprob"
                            )
                            traj["kl_divergence"] = src_trajs[i].get("kl_divergence")

    def add_validation_result(self, result: dict) -> None:
        """Store a validation result from periodic validation sampling."""
        with self._lock:
            self.validation_results.append(result)

    def update_config(self, updates: dict):
        with self._lock:
            for key in [
                "lr",
                "steps",
                "group_size",
                "num_groups",
                "replay_decay",
                "max_tokens",
                "kl_coeff",
                "concurrent_seqs",
                "answer_budget",
                "num_train_steps_per_lora",
                "temperature",
                "validation_freq",
                "validation_group_count",
                "algorithm",
                "dapo_clip_upper",
                "dapo_clip_lower",
                "dapo_dynamic_sampling",
                "dapo_token_level_loss",
                "dapo_overlong_coeff",
                "dapo_max_completion_ratio",
                "length_penalty_coeff",
                "length_penalty_target",
            ]:
                if key in updates:
                    self.config[key] = updates[key]
            # Propagate to the live PipeRLConfig so trainer/sampler see changes
            if self._piperl_config is not None:
                self._piperl_config.update_from_dict(updates)


# ---------------------------------------------------------------------------
# Dashboard HTTP server
# ---------------------------------------------------------------------------
class _DashboardHandler(BaseHTTPRequestHandler):
    dashboard_state: DashboardState | None = None

    def do_GET(self):
        if self.path == "/":
            self._respond(200, "text/html", DASHBOARD_HTML)
        elif self.path == "/api/state":
            body = json.dumps(self.dashboard_state.get_state())
            self._respond(200, "application/json", body)
        elif self.path == "/api/logs":
            body = json.dumps({"logs": self.dashboard_state.get_logs()})
            self._respond(200, "application/json", body)
        elif self.path == "/api/timeline":
            body = json.dumps(self.dashboard_state.get_timeline())
            self._respond(200, "application/json", body)
        elif self.path.startswith("/api/trajectories/"):
            step_str = self.path.split("/")[-1]
            try:
                step = int(step_str)
                groups = self.dashboard_state.get_trajectories(step)
                body = json.dumps({"groups": groups})
                self._respond(200, "application/json", body)
            except (ValueError, TypeError):
                self._respond(400, "application/json", '{"error":"invalid step"}')
        elif self.path.startswith("/api/groups"):
            # Parse query params: ?offset=0&limit=50&lora_step=-1
            offset = 0
            limit = 50
            lora_step = -1
            if "?" in self.path:
                qs = self.path.split("?", 1)[1]
                for param in qs.split("&"):
                    if "=" in param:
                        k, v = param.split("=", 1)
                        if k == "offset":
                            offset = int(v)
                        elif k == "limit":
                            limit = int(v)
                        elif k == "lora_step":
                            lora_step = int(v)
            data = self.dashboard_state.get_group_stream(
                offset,
                limit,
                lora_step=lora_step,
            )
            body = json.dumps(data)
            self._respond(200, "application/json", body)
        elif self.path.startswith("/api/events"):
            offset = 0
            limit = 100
            if "?" in self.path:
                qs = self.path.split("?", 1)[1]
                for param in qs.split("&"):
                    if "=" in param:
                        k, v = param.split("=", 1)
                        if k == "offset":
                            offset = int(v)
                        elif k == "limit":
                            limit = int(v)
            data = self.dashboard_state.get_events(offset, limit)
            body = json.dumps(data)
            self._respond(200, "application/json", body)
        elif self.path == "/api/estimates":
            with self.dashboard_state._lock:
                body = json.dumps(self.dashboard_state.estimates)
            self._respond(200, "application/json", body)
        else:
            self._respond(404, "text/plain", "Not found")

    def do_POST(self):
        if self.path == "/api/config":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                updates = json.loads(body)
                self.dashboard_state.update_config(updates)
                self._respond(200, "application/json", '{"ok":true}')
            except Exception as exc:
                self._respond(400, "application/json", json.dumps({"error": str(exc)}))
        else:
            self._respond(404, "text/plain", "Not found")

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _respond(self, code: int, content_type: str, body: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body.encode("utf-8") if isinstance(body, str) else body)

    def log_message(self, *_args):
        pass


class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def start_dashboard_server(state: DashboardState, port: int):
    _DashboardHandler.dashboard_state = state
    server = _ThreadingHTTPServer(("0.0.0.0", port), _DashboardHandler)
    server.serve_forever()


# ---------------------------------------------------------------------------
# Dashboard HTML - Retro neon themed UI
# ---------------------------------------------------------------------------
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Dr. GRPO // Training System</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-annotation@3"></script>
<style>
:root{--bg:#050510;--bg2:#0c0c1e;--bg3:#08081a;--acc:#FF6A00;--acc2:rgba(255,106,0,0.25);--acc3:rgba(255,106,0,0.12);--grn:#00FF41;--red:#FF0040;--cyan:#00D4FF;--yel:#FFD600;--pur:#A855F7;--txt:#d4d0c8;--dim:#555570;--font:'Share Tech Mono','Courier New',monospace}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:var(--font);background:var(--bg);color:var(--txt);overflow-x:hidden}
body::after{content:'';position:fixed;top:0;left:0;width:100%;height:100%;background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,0.03) 2px,rgba(0,0,0,0.03) 4px);pointer-events:none;z-index:9999}
.warn-stripe{height:3px;background:repeating-linear-gradient(90deg,var(--acc) 0,var(--acc) 20px,transparent 20px,transparent 40px)}
.header{background:var(--bg2);padding:10px 20px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--acc2)}
.header h1{font-size:13px;color:var(--acc);letter-spacing:4px;text-transform:uppercase}
.header-right{display:flex;align-items:center;gap:12px}
.phase-badge{padding:3px 12px;font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:2px;border:1px solid var(--acc2);color:var(--acc)}
.phase-badge.sampling{border-color:var(--cyan);color:var(--cyan)}
.phase-badge.training{border-color:var(--red);color:var(--red)}
.phase-badge.rewards{border-color:var(--yel);color:var(--yel)}
.phase-badge.starting{border-color:var(--pur);color:var(--pur)}
.phase-badge.complete{border-color:var(--grn);color:var(--grn)}
.phase-badge.updating{border-color:var(--cyan);color:var(--cyan)}
.stats-bar{display:flex;gap:16px;padding:8px 20px;background:var(--bg2);border-bottom:1px solid var(--acc3);flex-wrap:wrap}
.stat{text-align:center;min-width:75px}
.stat-value{font-size:16px;font-weight:700;color:var(--grn)}
.stat-label{font-size:8px;color:var(--dim);text-transform:uppercase;letter-spacing:2px}
.content{padding:12px 20px;display:flex;flex-direction:column;gap:12px}
.panel{background:var(--bg2);border:1px solid var(--acc3);border-top:2px solid var(--acc);padding:12px}
.panel h2{font-size:10px;color:var(--acc);text-transform:uppercase;letter-spacing:3px;margin-bottom:10px}
.charts-row{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:900px){.charts-row{grid-template-columns:1fr}}
.chart-container{position:relative;height:220px}
/* Step selector */
.step-selector{display:flex;gap:4px;align-items:center;margin-bottom:8px}
.step-btn{padding:3px 10px;font-size:10px;cursor:pointer;background:var(--bg3);color:var(--dim);border:1px solid var(--acc3);font-family:var(--font);text-transform:uppercase;letter-spacing:1px;transition:all 0.2s}
.step-btn:hover{border-color:var(--acc);color:var(--txt)}
.step-btn.active{background:var(--acc);color:#000;border-color:var(--acc);font-weight:700}
.step-btn:disabled{opacity:0.3;cursor:default}
.step-display{font-size:11px;color:var(--cyan);min-width:60px;text-align:center;letter-spacing:1px}
.group-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
@media(max-width:1200px){.group-grid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:600px){.group-grid{grid-template-columns:1fr}}
.group-cell{background:var(--bg3);border:1px solid var(--acc3);padding:10px;aspect-ratio:1;display:flex;flex-direction:column;min-height:160px}
.group-cell-header{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.group-cell-title{font-size:11px;font-weight:600;color:var(--acc);letter-spacing:1px}
.group-cell-reward{font-size:12px;font-weight:700;color:var(--grn);background:rgba(0,255,65,0.1);padding:2px 6px}
.group-cell-reward.zero{color:var(--red);background:rgba(255,0,64,0.1)}
.group-cell-bars{flex:1;display:flex;flex-direction:column;gap:3px;justify-content:center}
.traj-bar-row{display:flex;align-items:center;gap:5px;cursor:pointer;padding:2px 3px;transition:background 0.2s}
.traj-bar-row:hover{background:rgba(255,106,0,0.1)}
.traj-bar-row.selected{background:rgba(255,106,0,0.15);border:1px solid var(--acc)}
.traj-bar-idx{font-size:9px;color:var(--dim);width:14px;text-align:right;flex-shrink:0}
.traj-bar-track{flex:1;background:var(--bg);border-radius:2px;height:14px;position:relative;overflow:hidden}
.traj-bar-fill{height:100%;border-radius:2px;transition:width 0.4s ease;min-width:1px}
.traj-bar-fill.in-progress{background:linear-gradient(90deg,#1a5fa0,var(--cyan));animation:pulse 2s infinite}
.traj-bar-fill.done{background:linear-gradient(90deg,#0a7a2f,var(--grn))}
.traj-bar-fill.failed{background:linear-gradient(90deg,#990020,var(--red))}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.6}}
.traj-bar-reward{font-size:9px;font-weight:700;width:26px;text-align:center;flex-shrink:0}
.traj-bar-reward.r1{color:var(--grn)}
.traj-bar-reward.r0{color:var(--red)}
.traj-bar-tokens{font-size:9px;color:var(--dim);width:40px;text-align:right;flex-shrink:0}
.traj-detail{background:var(--bg3);border:1px solid var(--acc2);padding:14px;margin-top:10px;display:none;max-height:450px;overflow-y:auto}
.traj-detail.open{display:block}
.traj-detail-header{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.traj-detail-title{font-size:12px;font-weight:600;color:var(--acc);letter-spacing:1px}
.traj-detail-close{cursor:pointer;color:var(--dim);font-size:16px;padding:2px 6px}
.traj-detail-close:hover{color:var(--acc)}
.traj-detail-meta{display:flex;gap:12px;margin-bottom:10px;font-size:10px;color:var(--dim);flex-wrap:wrap}
.traj-detail-meta span{background:var(--bg);padding:2px 6px}
.traj-detail-text{font-size:11px;color:var(--txt);white-space:pre-wrap;word-break:break-all;line-height:1.5;max-height:320px;overflow-y:auto;background:var(--bg);padding:10px}
.traj-detail-text .think-block{color:var(--pur);opacity:0.8}
.stream-controls{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;flex-wrap:wrap;gap:8px}
.stream-filters{display:flex;gap:4px;flex-wrap:wrap;align-items:center}
.filter-btn{padding:3px 10px;font-size:9px;cursor:pointer;background:var(--bg3);color:var(--dim);border:1px solid var(--acc3);font-family:var(--font);text-transform:uppercase;letter-spacing:1px;transition:all 0.2s}
.filter-btn:hover{border-color:var(--acc);color:var(--txt)}
.filter-btn.active{background:var(--acc);color:#000;border-color:var(--acc);font-weight:700}
.stream-view-toggle{display:flex;gap:4px}
.stream-total{font-size:9px;color:var(--dim);font-weight:400;letter-spacing:1px}
.group-stream{display:flex;flex-direction:column;gap:6px;max-height:600px;overflow-y:auto}
.stream-card{background:var(--bg3);border:1px solid var(--acc3);padding:10px;cursor:pointer;transition:all 0.2s}
.stream-card:hover{border-color:var(--acc);background:rgba(255,106,0,0.05)}
.stream-card.expanded{border-color:var(--acc)}
.stream-card.const-min{border-left:3px solid #FF0040;background:rgba(255,0,64,0.06)}
.stream-card.const-max{border-left:3px solid #00FF41;background:rgba(0,255,65,0.06)}
.stream-card.const-mid{border-left:3px solid #FFD600;background:rgba(255,214,0,0.06)}
.stream-card-header{display:flex;justify-content:space-between;align-items:center;gap:8px}
.stream-card-left{display:flex;align-items:center;gap:8px;flex:1;min-width:0}
.stream-card-id{font-size:10px;color:var(--dim);width:28px;flex-shrink:0}
.stream-card-question{font-size:11px;color:var(--txt);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
.stream-card-right{display:flex;align-items:center;gap:8px;flex-shrink:0}
.lora-badge{padding:2px 7px;font-size:9px;font-weight:600;letter-spacing:1px;border-radius:2px;white-space:nowrap}
.lora-badge.v0{background:rgba(168,85,247,0.2);color:#A855F7;border:1px solid rgba(168,85,247,0.4)}
.lora-badge.v1{background:rgba(0,212,255,0.2);color:#00D4FF;border:1px solid rgba(0,212,255,0.4)}
.lora-badge.v2{background:rgba(0,255,65,0.2);color:#00FF41;border:1px solid rgba(0,255,65,0.4)}
.lora-badge.v3{background:rgba(255,214,0,0.2);color:#FFD600;border:1px solid rgba(255,214,0,0.4)}
.lora-badge.vn{background:rgba(255,106,0,0.2);color:#FF6A00;border:1px solid rgba(255,106,0,0.4)}
.stream-card-reward{font-size:12px;font-weight:700;min-width:36px;text-align:right}
.stream-card-reward.good{color:var(--grn)}
.stream-card-reward.bad{color:var(--red)}
.stream-card-reward.mid{color:var(--yel)}
.stream-card-time{font-size:9px;color:var(--dim);min-width:50px;text-align:right}
.stream-card-body{margin-top:8px;display:none}
.stream-card.expanded .stream-card-body{display:block}
.stream-card-bars{display:flex;flex-direction:column;gap:3px}
.stream-load-more{text-align:center;padding:8px}
.seq-controls{display:flex;gap:14px;align-items:center;margin-bottom:8px;font-size:11px}
.seq-controls label{cursor:pointer;color:var(--dim)}
.seq-controls input[type=radio]{margin-right:3px;accent-color:var(--acc)}
.seq-summary{font-size:11px;color:var(--dim);margin-bottom:6px;letter-spacing:1px}
.training-progress{margin-top:6px;font-size:11px;color:var(--dim)}
.training-progress .bar-track{width:100%;background:var(--bg);height:6px;margin-top:3px}
.training-progress .bar-fill{height:100%;background:var(--red);transition:width 0.3s}
.pipeline-stats{display:flex;gap:10px;flex-wrap:wrap;margin-top:6px}
.pipeline-stat{background:var(--bg3);padding:4px 10px;font-size:10px;border:1px solid var(--acc3)}
.pipeline-stat .pv{color:var(--grn);font-weight:600}
.metrics-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
.metric-card{background:var(--bg3);padding:10px;text-align:center;border:1px solid var(--acc3)}
.metric-value{font-size:16px;font-weight:600;color:var(--grn)}
.metric-label{font-size:9px;color:var(--dim);margin-top:3px;letter-spacing:1px}
.config-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
@media(max-width:800px){.config-grid{grid-template-columns:repeat(2,1fr)}}
.config-field label{display:block;font-size:8px;color:var(--dim);text-transform:uppercase;letter-spacing:2px;margin-bottom:2px}
.config-field input{width:100%;background:var(--bg3);border:1px solid var(--acc3);color:var(--grn);padding:4px 6px;font-family:var(--font);font-size:11px}
.config-field input:focus{border-color:var(--acc);outline:none}
.config-save{background:var(--acc);color:#000;border:none;padding:5px 18px;font-family:var(--font);font-size:10px;text-transform:uppercase;letter-spacing:2px;cursor:pointer;margin-top:8px;font-weight:700}
.config-save:hover{background:#ff8533}
.config-status{font-size:10px;color:var(--grn);margin-left:12px;display:inline-block}
.logs-toggle{cursor:pointer;user-select:none}
.logs-toggle:hover{color:var(--acc)}
.logs-container{max-height:300px;overflow-y:auto;background:var(--bg3);padding:6px;margin-top:6px;display:none}
.logs-container.open{display:block}
.logs-content{font-size:10px;color:var(--dim);white-space:pre-wrap;word-break:break-all}
/* Timeline */
.tl-header{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.tl-controls{display:flex;align-items:center;gap:8px}
.tl-zoom-info{font-size:9px;color:var(--cyan);letter-spacing:1px}
.tl-reset-btn{background:none;border:1px solid var(--acc3);color:var(--dim);padding:2px 8px;font-family:var(--font);font-size:9px;cursor:pointer;text-transform:uppercase;letter-spacing:1px}
.tl-reset-btn:hover{border-color:var(--acc);color:var(--acc)}
.timeline-container{position:relative;width:100%;cursor:grab;user-select:none}
.timeline-container:active{cursor:grabbing}
.timeline-track{position:relative;height:28px;margin-bottom:2px;display:flex;align-items:center}
.timeline-track-label{position:absolute;left:0;top:0;width:70px;font-size:8px;color:var(--acc);text-transform:uppercase;letter-spacing:2px;line-height:28px;z-index:2;background:var(--bg2);padding-right:4px}
.timeline-track-bar{position:relative;margin-left:74px;flex:1;height:24px;background:var(--bg3);border-radius:2px;overflow:hidden}
.timeline-span{position:absolute;height:100%;border-radius:2px;display:flex;align-items:center;overflow:hidden;cursor:default;min-width:2px}
.timeline-span:hover{opacity:0.85;z-index:3}
.timeline-span.active-span{animation:pulse 2s infinite}
.timeline-span-label{font-size:8px;color:#fff;white-space:nowrap;padding:0 3px;text-shadow:0 0 3px rgba(0,0,0,0.9);overflow:hidden}
.timeline-marker{position:absolute;top:-2px;width:2px;height:calc(100% + 4px);z-index:2;cursor:default}
.timeline-time-axis{position:relative;margin-left:74px;height:14px;border-top:1px solid var(--acc3)}
.timeline-time-tick{position:absolute;top:1px;font-size:8px;color:var(--dim);transform:translateX(-50%)}
.tl-tooltip{position:fixed;display:none;background:rgba(12,12,30,0.95);border:1px solid var(--acc);padding:6px 10px;font-size:10px;color:var(--txt);pointer-events:none;z-index:10000;white-space:nowrap;line-height:1.5}
.tl-tooltip b{color:var(--acc)}
/* Event log */
.event-log{max-height:250px;overflow-y:auto;background:var(--bg3);padding:6px;font-size:10px}
.event-entry{display:flex;gap:8px;padding:3px 4px;border-bottom:1px solid var(--acc3)}
.event-entry:last-child{border-bottom:none}
.event-time{color:var(--cyan);min-width:50px;flex-shrink:0}
.event-type{text-transform:uppercase;letter-spacing:1px;min-width:60px;flex-shrink:0;font-weight:600}
.event-type.info{color:var(--dim)}
.event-type.training{color:var(--red)}
.event-type.lora_change{color:var(--grn)}
.event-type.warning{color:var(--yel)}
.event-type.error{color:var(--red)}
.event-msg{color:var(--txt)}
/* Estimates */
.estimates-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px}
.est-card{background:var(--bg3);padding:8px 10px;border:1px solid var(--acc3)}
.est-val{font-size:14px;font-weight:600;color:var(--cyan)}
.est-label{font-size:8px;color:var(--dim);text-transform:uppercase;letter-spacing:2px;margin-top:2px}
.est-warn{color:var(--yel)}
</style>
</head>
<body>
<div class="warn-stripe"></div>
<div class="header">
  <h1>Dr. GRPO // Training System</h1>
  <div class="header-right">
    <span class="phase-badge" id="phase-badge">Initializing</span>
    <span class="phase-badge" id="phase-badge-2" style="display:none">-</span>
    <span style="font-size:11px;color:var(--dim);letter-spacing:2px" id="step-info">STEP 0/0</span>
  </div>
</div>
<div class="stats-bar">
  <div class="stat"><div class="stat-value" id="stat-reward">-</div><div class="stat-label">Reward</div></div>
  <div class="stat"><div class="stat-value" id="stat-seqs">-</div><div class="stat-label">Seqs</div></div>
  <div class="stat"><div class="stat-value" id="stat-tokens">-</div><div class="stat-label">Tok since LoRA</div></div>
  <div class="stat"><div class="stat-value" id="stat-tokps">-</div><div class="stat-label">Tok/s</div></div>
  <div class="stat"><div class="stat-value" id="stat-elapsed">0s</div><div class="stat-label">Elapsed</div></div>
  <div class="stat"><div class="stat-value" id="stat-buffer">0</div><div class="stat-label">Buffer</div></div>
  <div class="stat"><div class="stat-value" id="stat-updates">0</div><div class="stat-label">Updates</div></div>
  <div class="stat"><div class="stat-value" id="stat-lora">0</div><div class="stat-label">LoRA Step</div></div>
  <div class="stat"><div class="stat-value" id="stat-concurrent" style="color:var(--cyan)">0</div><div class="stat-label">Concurrent Req</div></div>
</div>
<div class="content">
  <div class="charts-row">
    <div class="panel"><h2>Mean Reward per Step</h2><div class="chart-container"><canvas id="reward-chart"></canvas></div></div>
    <div class="panel"><h2>Tokens/sec &amp; Concurrent Requests</h2><div class="chart-container"><canvas id="tps-chart"></canvas></div></div>
  </div>
  <div class="charts-row">
    <div class="panel"><h2>KL Divergence per Step</h2><div class="chart-container"><canvas id="kl-chart"></canvas></div></div>
    <div class="panel">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
        <h2 style="margin-bottom:0">Training Loss per Epoch</h2>
        <div style="display:flex;align-items:center;gap:6px">
          <span style="font-size:9px;color:var(--dim);text-transform:uppercase;letter-spacing:1px">Step:</span>
          <select id="loss-step-select" style="background:var(--bg3);color:var(--grn);border:1px solid var(--acc3);padding:3px 8px;font-family:var(--font);font-size:11px;cursor:pointer" onchange="updateLossChart()">
            <option value="-1">-- select --</option>
          </select>
        </div>
      </div>
      <div class="chart-container"><canvas id="loss-epoch-chart"></canvas></div>
    </div>
  </div>
  <div class="panel"><h2>GPU Memory (HBM)</h2><div class="chart-container" style="height:260px"><canvas id="mem-chart"></canvas></div></div>
  <div class="panel">
    <h2>Trajectory Groups <span class="stream-total" id="stream-total">(0 groups)</span></h2>
    <div class="stream-controls">
      <div class="stream-filters" id="stream-filters">
        <button class="filter-btn active" data-lora="all" onclick="setLoraFilter('all',this)">ALL</button>
      </div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
        <button class="step-btn" id="sort-reward-desc" onclick="setSortOrder('desc')">&#9660; Reward</button>
        <button class="step-btn" id="sort-reward-asc" onclick="setSortOrder('asc')">&#9650; Reward</button>
        <button class="step-btn" id="sort-time" onclick="setSortOrder('time')" style="opacity:0.6">Time</button>
        <label style="font-size:10px;color:var(--dim);display:flex;align-items:center;gap:3px;cursor:pointer"><input type="checkbox" id="filter-constant-reward" onchange="toggleConstantRewardFilter()"> Hide constant-reward groups</label>
      </div>
      <div class="stream-view-toggle">
        <button class="step-btn active" id="view-stream-btn" onclick="setGroupView('stream')">STREAM</button>
        <button class="step-btn" id="view-live-btn" onclick="setGroupView('live')">LIVE</button>
      </div>
    </div>
    <div class="seq-summary" id="seq-summary">Waiting for groups...</div>
    <div class="training-progress" id="training-progress" style="display:none">
      <span id="tp-label">Training: 0/0</span>
      <div class="bar-track"><div class="bar-fill" id="tp-fill" style="width:0%"></div></div>
    </div>
    <div class="group-stream" id="group-stream"></div>
    <div class="group-grid" id="group-grid" style="display:none"></div>
    <div class="stream-load-more" id="stream-load-more" style="display:none">
      <button class="step-btn" onclick="loadMoreGroups()">LOAD MORE</button>
    </div>
    <div class="traj-detail" id="traj-detail">
      <div class="traj-detail-header">
        <span class="traj-detail-title" id="traj-detail-title">Trajectory Detail</span>
        <span class="traj-detail-close" id="traj-detail-close">X</span>
      </div>
      <div class="traj-detail-meta" id="traj-detail-meta"></div>
      <div class="traj-detail-text" id="traj-detail-text"></div>
    </div>
  </div>
  <div class="panel">
    <h2>Hyperparameters</h2>
    <div class="config-grid">
      <div class="config-field"><label>Learning Rate</label><input type="number" id="cfg-lr" step="0.000001"></div>
      <div class="config-field"><label>Steps</label><input type="number" id="cfg-steps"></div>
      <div class="config-field"><label>Group Size</label><input type="number" id="cfg-group-size"></div>
      <div class="config-field"><label>Num Groups</label><input type="number" id="cfg-num-groups"></div>
      <div class="config-field"><label>Replay Decay</label><input type="number" id="cfg-replay-decay" step="0.01" min="0" max="1"></div>
      <div class="config-field"><label>Max Tokens</label><input type="number" id="cfg-max-tokens"></div>
      <div class="config-field"><label>KL Coeff</label><input type="number" id="cfg-kl-coeff" step="0.01" min="0"></div>
    </div>
    <button class="config-save" onclick="saveConfig()">APPLY</button>
    <span class="config-status" id="cfg-status"></span>
  </div>
  <div class="panel" id="estimates-panel" style="display:none">
    <h2>Resource Estimates</h2>
    <div class="estimates-grid" id="estimates-grid"></div>
  </div>
  <div class="panel">
    <h2>Pipeline Stats</h2>
    <div class="pipeline-stats" id="pipeline-stats"></div>
  </div>
  <div class="panel">
    <h2>Event Log <span class="stream-total" id="event-count">(0 events)</span></h2>
    <div class="event-log" id="event-log"><div style="color:var(--dim);padding:8px;text-align:center">No events yet</div></div>
  </div>
  <div class="panel"><h2>Step Metrics</h2>
    <div class="metrics-row" id="metrics-row"><div class="metric-card"><div class="metric-value">-</div><div class="metric-label">Waiting for first step</div></div></div>
  </div>
  <div class="panel" id="validation-panel">
    <h2>Validation Results</h2>
    <div id="validation-results" style="font-size:10px;color:var(--dim)">No validation results yet. Validation runs every N training steps (configurable via validation_freq).</div>
  </div>
  <div class="panel">
    <div class="tl-header">
      <h2 style="margin-bottom:0">Pipeline Timeline</h2>
      <div class="tl-controls">
        <span class="tl-zoom-info" id="tl-zoom-info">1.0x</span>
        <button class="tl-reset-btn" id="tl-reset-btn">RESET</button>
      </div>
    </div>
    <div class="timeline-container" id="timeline-container">
      <div class="timeline-track"><span class="timeline-track-label">Sampling</span><div class="timeline-track-bar" id="tl-sampling"></div></div>
      <div class="timeline-track"><span class="timeline-track-label">Training</span><div class="timeline-track-bar" id="tl-training"></div></div>
      <div class="timeline-track"><span class="timeline-track-label">System</span><div class="timeline-track-bar" id="tl-system"></div></div>
      <div class="timeline-time-axis" id="tl-axis"></div>
    </div>
  </div>
  <div class="panel">
    <h2 class="logs-toggle" id="logs-toggle">SGLang Logs &#9654;</h2>
    <div class="logs-container" id="logs-container"><div class="logs-content" id="logs-content"></div></div>
  </div>
</div>
<div class="tl-tooltip" id="tl-tooltip"></div>
<script>
/* ---- Chart setup ---- */
var CO=function(t,c){return{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{x:{title:{display:true,text:t,color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#555570',font:{family:'Share Tech Mono',size:9}},grid:{color:'#0c0c1e'}},y:{title:{display:true,text:c,color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#555570',font:{family:'Share Tech Mono',size:9}},grid:{color:'#0c0c1e'}}},animation:{duration:300}};};
var rewardChart=new Chart(document.getElementById('reward-chart'),{type:'line',data:{labels:[],datasets:[{data:[],borderColor:'#00FF41',backgroundColor:'rgba(0,255,65,0.08)',fill:true,tension:0.3,pointRadius:3,pointBackgroundColor:'#00FF41',borderWidth:2}]},options:CO('Step','Mean Reward')});
var klChart=new Chart(document.getElementById('kl-chart'),{type:'line',data:{labels:[],datasets:[{data:[],borderColor:'#FFD600',backgroundColor:'rgba(255,214,0,0.08)',fill:true,tension:0.3,pointRadius:3,pointBackgroundColor:'#FFD600',borderWidth:2}]},options:CO('Step','KL Divergence')});
var lossEpochChart=new Chart(document.getElementById('loss-epoch-chart'),{type:'line',data:{labels:[],datasets:[{label:'Loss',data:[],borderColor:'#FF6A00',backgroundColor:'rgba(255,106,0,0.08)',fill:true,tension:0.3,pointRadius:4,pointBackgroundColor:'#FF6A00',borderWidth:2},{label:'KL',data:[],borderColor:'#FFD600',backgroundColor:'rgba(255,214,0,0.08)',fill:false,tension:0.3,pointRadius:3,pointBackgroundColor:'#FFD600',borderWidth:1.5,borderDash:[4,2],yAxisID:'y1'}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:true,labels:{color:'#555570',font:{family:'Share Tech Mono',size:9},boxWidth:12}}},scales:{x:{title:{display:true,text:'Epoch (optimizer step)',color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#555570',font:{family:'Share Tech Mono',size:9}},grid:{color:'#0c0c1e'}},y:{type:'linear',position:'left',title:{display:true,text:'Loss',color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#FF6A00',font:{family:'Share Tech Mono',size:9}},grid:{color:'#0c0c1e'}},y1:{type:'linear',position:'right',title:{display:true,text:'KL',color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#FFD600',font:{family:'Share Tech Mono',size:9}},grid:{drawOnChartArea:false}}},animation:{duration:300}}});
var lastStepMetricsForLoss=[];
var tpsChart=new Chart(document.getElementById('tps-chart'),{type:'line',data:{labels:[],datasets:[{label:'Tok/s',data:[],borderColor:'#00D4FF',backgroundColor:'rgba(0,212,255,0.08)',fill:true,tension:0.2,pointRadius:1,borderWidth:1.5,yAxisID:'y'},{label:'Concurrent Req',data:[],borderColor:'#A855F7',backgroundColor:'rgba(168,85,247,0.15)',fill:false,tension:0.2,pointRadius:1,borderWidth:1.5,yAxisID:'y1',borderDash:[4,2]}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:true,labels:{color:'#555570',font:{family:'Share Tech Mono',size:9},boxWidth:12}}},scales:{x:{title:{display:true,text:'Time (s)',color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#555570',font:{family:'Share Tech Mono',size:9}},grid:{color:'#0c0c1e'}},y:{type:'linear',position:'left',title:{display:true,text:'Tok/s',color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#00D4FF',font:{family:'Share Tech Mono',size:9},stepSize:1000},grid:{color:'rgba(0,212,255,0.15)'},min:0,beginAtZero:true},y1:{type:'linear',position:'right',title:{display:true,text:'Concurrent Req',color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#A855F7',font:{family:'Share Tech Mono',size:9}},grid:{drawOnChartArea:false},min:0,beginAtZero:true}},animation:{duration:300}}}); 
var memChart=new Chart(document.getElementById('mem-chart'),{type:'line',data:{labels:[],datasets:[{label:'SGLang',data:[],borderColor:'#A855F7',backgroundColor:'rgba(168,85,247,0.4)',fill:true,tension:0.2,pointRadius:0,borderWidth:1},{label:'Model+Optim',data:[],borderColor:'#FF6A00',backgroundColor:'rgba(255,106,0,0.4)',fill:'-1',tension:0.2,pointRadius:0,borderWidth:1},{label:'PyTorch Cache',data:[],borderColor:'#FFD600',backgroundColor:'rgba(255,214,0,0.15)',fill:'-1',tension:0.2,pointRadius:0,borderWidth:1},{label:'Free',data:[],borderColor:'#00FF41',backgroundColor:'rgba(0,255,65,0.08)',fill:'-1',tension:0.2,pointRadius:0,borderWidth:1}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:true,labels:{color:'#555570',font:{family:'Share Tech Mono',size:9},boxWidth:12}}},scales:{x:{title:{display:true,text:'Time (s)',color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#555570',font:{family:'Share Tech Mono',size:9}},grid:{color:'#0c0c1e'}},y:{stacked:true,title:{display:true,text:'GB HBM',color:'#555570',font:{family:'Share Tech Mono'}},ticks:{color:'#555570',font:{family:'Share Tech Mono',size:9}},grid:{color:'#0c0c1e'}}},animation:{duration:300}}});

/* ---- State ---- */
var logsOpen=false;
var configInitialized=false;
var lastTlData=null;
var tlState={zoom:1,pan:0};
var tlMaxT=1;
/* PipelineRL stream state */
var groupView='stream'; /* 'stream' or 'live' */
var loraFilter='all';
var streamGroups=[]; /* cached groups from /api/groups */
var streamTotal=0;
var streamOffset=0;
var lastStreamFetchTotal=0;
var lastSeenGroupStreamCount=0;
var knownLoraSteps={};
var sortOrder='time'; /* 'time', 'asc', 'desc' */
var filterConstantReward=false;

document.getElementById('logs-toggle').addEventListener('click',function(){logsOpen=!logsOpen;document.getElementById('logs-container').classList.toggle('open',logsOpen);document.getElementById('logs-toggle').innerHTML=logsOpen?'SGLang Logs &#9660;':'SGLang Logs &#9654;';});
document.getElementById('traj-detail-close').addEventListener('click',function(){document.getElementById('traj-detail').classList.remove('open');document.querySelectorAll('.traj-bar-row.selected').forEach(function(el){el.classList.remove('selected');});});

/* ---- Helpers ---- */
function fmtTime(s){s=Math.floor(s);if(s<60)return s+'s';if(s<3600)return Math.floor(s/60)+'m '+s%60+'s';return Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m';}
function fmtTimePrecise(s){if(s<0)return '0s';if(s<60)return s.toFixed(1)+'s';if(s<3600)return Math.floor(s/60)+'m '+(s%60).toFixed(0)+'s';return Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m';}
function fmtNum(n){if(n>=1e6)return(n/1e6).toFixed(1)+'M';if(n>=1e3)return(n/1e3).toFixed(1)+'K';return String(Math.round(n));}
function escapeHtml(t){var d=document.createElement('div');d.textContent=t;return d.innerHTML;}

/* ---- LoRA badge helper ---- */
var loraColors=['v0','v1','v2','v3'];
function loraBadgeClass(step){return step<4?loraColors[step]:'vn';}

/* ---- Per-step loss chart update ---- */
function updateLossChart(){
  var sel=document.getElementById('loss-step-select');
  var stepVal=parseInt(sel.value);
  if(stepVal<0||!lastStepMetricsForLoss.length){
    lossEpochChart.data.labels=[];lossEpochChart.data.datasets[0].data=[];lossEpochChart.data.datasets[1].data=[];lossEpochChart.update('none');return;
  }
  var stepData=null;
  for(var i=0;i<lastStepMetricsForLoss.length;i++){if(lastStepMetricsForLoss[i].step===stepVal){stepData=lastStepMetricsForLoss[i];break;}}
  if(!stepData||!stepData.epoch_losses){
    lossEpochChart.data.labels=[];lossEpochChart.data.datasets[0].data=[];lossEpochChart.data.datasets[1].data=[];lossEpochChart.update('none');return;
  }
  var labels=[];var lossData=stepData.epoch_losses;var klData=stepData.epoch_kls||[];
  for(var i=0;i<lossData.length;i++){labels.push(i+1);}
  lossEpochChart.data.labels=labels;
  lossEpochChart.data.datasets[0].data=lossData;
  lossEpochChart.data.datasets[1].data=klData;
  lossEpochChart.update('none');
}

/* ---- Group view toggle ---- */
function setGroupView(mode){
  groupView=mode;
  document.getElementById('view-stream-btn').classList.toggle('active',mode==='stream');
  document.getElementById('view-live-btn').classList.toggle('active',mode==='live');
  document.getElementById('group-stream').style.display=mode==='stream'?'':'none';
  document.getElementById('group-grid').style.display=mode==='live'?'':'none';
  document.getElementById('traj-detail').classList.remove('open');
  if(mode==='stream')fetchGroupStream();
}

/* ---- LoRA filter ---- */
function setLoraFilter(val,btn){
  loraFilter=val;
  document.querySelectorAll('.filter-btn').forEach(function(b){b.classList.remove('active');});
  btn.classList.add('active');
  fetchGroupStream();
}
/* ---- Sort/filter for stream view ---- */
function setSortOrder(order){
  sortOrder=order;
  document.getElementById('sort-reward-desc').style.opacity=order==='desc'?'1':'0.6';
  document.getElementById('sort-reward-asc').style.opacity=order==='asc'?'1':'0.6';
  document.getElementById('sort-time').style.opacity=order==='time'?'1':'0.6';
  renderStreamGroups();
}
function toggleConstantRewardFilter(){
  filterConstantReward=document.getElementById('filter-constant-reward').checked;
  renderStreamGroups();
}
function updateLoraFilters(){
  var container=document.getElementById('stream-filters');
  var steps=Object.keys(knownLoraSteps).map(Number).sort(function(a,b){return a-b;});
  /* Keep ALL button, add new ones */
  var existing={};
  container.querySelectorAll('.filter-btn').forEach(function(b){existing[b.getAttribute('data-lora')]=true;});
  for(var i=0;i<steps.length;i++){
    var s=String(steps[i]);
    if(!existing[s]){
      var btn=document.createElement('button');btn.className='filter-btn';
      btn.setAttribute('data-lora',s);btn.textContent='v'+s;
      btn.onclick=(function(v,b){return function(){setLoraFilter(v,b);};})(s,btn);
      container.appendChild(btn);
    }
  }
}

/* ---- Fetch group stream ---- */
var lastRenderedStreamLen=0;
var lastStreamFetchFilter='all';
function fetchGroupStream(){
  var url='/api/groups?offset=0&limit=60';
  if(loraFilter!=='all')url+='&lora_step='+loraFilter;
  var currentFilter=loraFilter;
  fetch(url).then(function(r){return r.json();}).then(function(data){
    /* Ignore stale responses from a previous filter */
    if(currentFilter!==loraFilter)return;
    var newGroups=data.groups||[];
    var newTotal=data.total||0;
    var changed=newTotal!==streamTotal||newGroups.length!==streamGroups.length||lastStreamFetchFilter!==loraFilter;
    streamGroups=newGroups;
    streamTotal=newTotal;
    streamOffset=0;
    lastStreamFetchTotal=newTotal;
    lastStreamFetchFilter=loraFilter;
    /* Track known LoRA steps */
    for(var i=0;i<streamGroups.length;i++){knownLoraSteps[streamGroups[i].lora_step]=true;}
    updateLoraFilters();
    document.getElementById('stream-total').textContent='('+streamTotal+' groups)';
    document.getElementById('stream-load-more').style.display=streamGroups.length<streamTotal?'':'none';
    if(changed||lastRenderedStreamLen===0){renderStreamGroups();lastRenderedStreamLen=streamGroups.length;}
  }).catch(function(e){console.error('group stream error',e);});
}
function loadMoreGroups(){
  var newOffset=streamGroups.length;
  var url='/api/groups?offset='+newOffset+'&limit=60';
  if(loraFilter!=='all')url+='&lora_step='+loraFilter;
  fetch(url).then(function(r){return r.json();}).then(function(data){
    var newGroups=data.groups||[];
    streamGroups=streamGroups.concat(newGroups);
    streamTotal=data.total||0;
    for(var i=0;i<newGroups.length;i++){knownLoraSteps[newGroups[i].lora_step]=true;}
    updateLoraFilters();
    document.getElementById('stream-total').textContent='('+streamTotal+' groups)';
    document.getElementById('stream-load-more').style.display=streamGroups.length<streamTotal?'':'none';
    renderStreamGroups();
  }).catch(function(e){console.error('load more error',e);});
}

/* ---- Render stream groups ---- */
function renderStreamGroups(){
  var container=document.getElementById('group-stream');
  /* Preserve expanded card IDs */
  var expandedIds={};
  container.querySelectorAll('.stream-card.expanded').forEach(function(el){expandedIds[el.getAttribute('data-gid')]=true;});
  container.innerHTML='';
  var filtered=loraFilter==='all'?streamGroups:streamGroups.filter(function(g){return String(g.lora_step)===loraFilter;});
  /* Filter out constant-reward groups (no learning signal) */
  if(filterConstantReward){
    filtered=filtered.filter(function(g){
      var trajs=g.trajectories||[];
      if(trajs.length<=1)return true;
      var first=trajs[0].reward;
      for(var k=1;k<trajs.length;k++){if(trajs[k].reward!==first)return true;}
      return false;
    });
  }
  /* Sort */
  if(sortOrder==='asc'){filtered=filtered.slice().sort(function(a,b){return(a.mean_reward||0)-(b.mean_reward||0);});}
  else if(sortOrder==='desc'){filtered=filtered.slice().sort(function(a,b){return(b.mean_reward||0)-(a.mean_reward||0);});}
  if(filtered.length===0){container.innerHTML='<div style="color:var(--dim);font-size:11px;padding:12px;text-align:center">No groups yet. Generation will populate this stream.</div>';return;}
  /* Compute global min/max reward across all groups for constant-reward coloring */
  var allRewards=[];
  for(var ri=0;ri<streamGroups.length;ri++){
    var rTrajs=streamGroups[ri].trajectories||[];
    for(var rj=0;rj<rTrajs.length;rj++){if(rTrajs[rj].reward!==null&&rTrajs[rj].reward!==undefined)allRewards.push(rTrajs[rj].reward);}
  }
  var globalMin=allRewards.length>0?Math.min.apply(null,allRewards):0;
  var globalMax=allRewards.length>0?Math.max.apply(null,allRewards):1;
  for(var i=0;i<filtered.length;i++){
    (function(g,idx){
      /* Detect constant-reward group and assign color class */
      var constClass='';
      var trajs=g.trajectories||[];
      if(trajs.length>1){
        var isConst=true;var first=trajs[0].reward;
        for(var ck=1;ck<trajs.length;ck++){if(trajs[ck].reward!==first){isConst=false;break;}}
        if(isConst&&first!==null&&first!==undefined){
          if(first<=globalMin)constClass=' const-min';
          else if(first>=globalMax)constClass=' const-max';
          else constClass=' const-mid';
        }
      }
      var card=document.createElement('div');card.className='stream-card'+constClass+(expandedIds[g.group_id]?' expanded':'');card.setAttribute('data-gid',g.group_id);
      /* Header row */
      var hdr=document.createElement('div');hdr.className='stream-card-header';
      var left=document.createElement('div');left.className='stream-card-left';
      var idSpan=document.createElement('span');idSpan.className='stream-card-id';idSpan.textContent='#'+g.group_id;
      var qSpan=document.createElement('span');qSpan.className='stream-card-question';qSpan.textContent=g.question||'?';
      left.appendChild(idSpan);left.appendChild(qSpan);
      var right=document.createElement('div');right.className='stream-card-right';
      var badge=document.createElement('span');badge.className='lora-badge '+loraBadgeClass(g.lora_step);badge.textContent='v'+g.lora_step;
      var meanR=g.mean_reward||0;
      var rSpan=document.createElement('span');
      rSpan.className='stream-card-reward '+(meanR>=0.8?'good':meanR>=0.3?'mid':'bad');
      rSpan.textContent=meanR.toFixed(2);
      var tSpan=document.createElement('span');tSpan.className='stream-card-time';tSpan.textContent=fmtTime(g.completion_time);
      right.appendChild(badge);right.appendChild(rSpan);right.appendChild(tSpan);
      hdr.appendChild(left);hdr.appendChild(right);
      card.appendChild(hdr);
      /* Expandable body with trajectory bars */
      var body=document.createElement('div');body.className='stream-card-body';
      var bars=document.createElement('div');bars.className='stream-card-bars';
      var trajs=g.trajectories||[];
      var maxV=16384;
      for(var ti=0;ti<trajs.length;ti++){
        (function(traj,tIdx){
          var row=document.createElement('div');row.className='traj-bar-row';
          row.onclick=function(e){e.stopPropagation();document.querySelectorAll('.traj-bar-row.selected').forEach(function(el){el.classList.remove('selected');});row.classList.add('selected');showTrajectoryDetail(traj,g.group_id,tIdx,g.lora_step,g.question);};
          var pct=maxV>0?Math.min(100,((traj.tokens||0)/maxV)*100):0;
          var status=traj.failed?'failed':'done';
          var rClass=traj.reward===1?'r1':'r0';
          var lpInfo='';
          var klActive=window._lastConfig&&window._lastConfig.kl_coeff&&window._lastConfig.kl_coeff>0;
          if(klActive){
            if(traj.ref_logprob!==null&&traj.ref_logprob!==undefined){lpInfo+='<span style="color:var(--pur);font-size:9px;font-weight:700;min-width:50px;text-align:center" title="Ref Model LogProb">R:'+traj.ref_logprob.toFixed(2)+'</span>';}
            if(traj.trained_logprob!==null&&traj.trained_logprob!==undefined){lpInfo+='<span style="color:var(--cyan);font-size:9px;font-weight:700;min-width:50px;text-align:center" title="Trained LoRA LogProb">T:'+traj.trained_logprob.toFixed(2)+'</span>';}
            if(traj.kl_divergence!==null&&traj.kl_divergence!==undefined){lpInfo+='<span style="color:var(--yel);font-size:9px;font-weight:700;min-width:40px;text-align:center" title="KL Divergence">KL:'+traj.kl_divergence.toFixed(3)+'</span>';}
          }
          row.innerHTML='<span class="traj-bar-idx">'+tIdx+'</span><div class="traj-bar-track"><div class="traj-bar-fill '+status+'" style="width:'+pct+'%"></div></div><span class="traj-bar-reward '+rClass+'">'+(traj.reward!==null&&traj.reward!==undefined?traj.reward.toFixed(1):'-')+'</span>'+lpInfo+'<span class="traj-bar-tokens">'+fmtNum(traj.tokens||0)+'</span>';
          bars.appendChild(row);
        })(trajs[ti],ti);
      }
      body.appendChild(bars);card.appendChild(body);
      /* Click to expand/collapse */
      hdr.onclick=function(){card.classList.toggle('expanded');};
      container.appendChild(card);
    })(filtered[i],i);
  }
}

/* ---- Trajectory detail ---- */
function showTrajectoryDetail(traj,groupId,tIdx,loraStep,question){
  var panel=document.getElementById('traj-detail');panel.classList.add('open');
  document.getElementById('traj-detail-title').textContent='Group #'+groupId+' | LoRA v'+loraStep+' | Traj '+tIdx;
  var lpMeta='';
  var klActive=window._lastConfig&&window._lastConfig.kl_coeff&&window._lastConfig.kl_coeff>0;
  if(klActive){
    if(traj.ref_logprob!==null&&traj.ref_logprob!==undefined)lpMeta+='<span style="color:var(--pur)">Ref LogP: '+traj.ref_logprob.toFixed(4)+'</span>';
    if(traj.trained_logprob!==null&&traj.trained_logprob!==undefined)lpMeta+='<span style="color:var(--cyan)">Trained LogP: '+traj.trained_logprob.toFixed(4)+'</span>';
    if(traj.kl_divergence!==null&&traj.kl_divergence!==undefined)lpMeta+='<span style="color:var(--yel)">KL Div: '+traj.kl_divergence.toFixed(4)+'</span>';
  }
  document.getElementById('traj-detail-meta').innerHTML='<span>Tokens: '+fmtNum(traj.tokens||0)+'</span><span>Reward: '+(traj.reward!==null&&traj.reward!==undefined?traj.reward:'?')+'</span><span>LoRA: v'+loraStep+'</span><span>Q: '+escapeHtml((question||traj.question_preview||'?').substring(0,80))+'</span>'+lpMeta;
  var textEl=document.getElementById('traj-detail-text');
  var text=traj.text||'(text not available)';
  var escaped=escapeHtml(text);
  escaped=escaped.replace(/(&lt;think&gt;)([\s\S]*?)(&lt;\/think&gt;)/g,'<span class="think-block">$1$2$3</span>');
  textEl.innerHTML=escaped;panel.scrollTop=0;
}

/* ---- Render live groups (currently generating) ---- */
var prevLiveGroupKeys='';
function renderLiveGroups(S){
  var grid=document.getElementById('group-grid');
  var seqs=S.sequences;var ids=Object.keys(seqs).map(Number).sort(function(a,b){return a-b;});
  if(ids.length===0){
    /* If no active sequences but we have completed groups, show latest from stream */
    if(streamGroups.length>0){
      grid.innerHTML='<div style="color:var(--dim);font-size:11px;padding:12px;text-align:center">No active generation — showing latest completed groups below</div>';
    }else{
      grid.innerHTML='<div style="color:var(--dim);font-size:11px;padding:12px;text-align:center">No active generation</div>';
    }
    prevLiveGroupKeys='';
    return;
  }
  var maxV=S.max_tokens_config;
  var groups={};
  for(var k=0;k<ids.length;k++){var s=seqs[String(ids[k])];var qi=s.question_idx;if(!groups[qi])groups[qi]={question_idx:qi,trajectories:[]};groups[qi].trajectories.push({seq_id:ids[k],tokens:s.tokens,done:s.done,failed:s.failed,reward:s.reward,question_preview:s.prompt_preview,group_local_idx:s.group_local_idx,text:null});}
  var gList=Object.values(groups).sort(function(a,b){return a.question_idx-b.question_idx;});
  /* Only re-render if group structure changed (avoids flicker) */
  var newKeys=gList.map(function(g){return g.question_idx+':'+g.trajectories.length;}).join(',');
  var structChanged=newKeys!==prevLiveGroupKeys;
  prevLiveGroupKeys=newKeys;
  if(!structChanged){
    /* Update existing bars in-place */
    for(var gi=0;gi<gList.length;gi++){
      var g=gList[gi];
      for(var ti=0;ti<g.trajectories.length;ti++){
        var traj=g.trajectories[ti];
        var fillEl=grid.querySelector('[data-live-g="'+g.question_idx+'"][data-live-t="'+ti+'"] .traj-bar-fill');
        if(fillEl){
          var pct=maxV>0?Math.min(100,(traj.tokens/maxV)*100):0;
          fillEl.style.width=pct+'%';
          fillEl.className='traj-bar-fill '+(traj.failed?'failed':traj.done?'done':'in-progress');
        }
        var tokEl=grid.querySelector('[data-live-g="'+g.question_idx+'"][data-live-t="'+ti+'"] .traj-bar-tokens');
        if(tokEl)tokEl.textContent=fmtNum(traj.tokens);
        var rEl=grid.querySelector('[data-live-g="'+g.question_idx+'"][data-live-t="'+ti+'"] .traj-bar-reward');
        if(rEl){
          var rStr=traj.reward!==null&&traj.reward!==undefined?traj.reward.toFixed(1):'-';
          rEl.textContent=rStr;
          rEl.className='traj-bar-reward '+(traj.reward===1?'r1':'r0');
        }
      }
    }
    return;
  }
  grid.innerHTML='';
  for(var gi=0;gi<gList.length;gi++){
    var g=gList[gi];var cell=document.createElement('div');cell.className='group-cell';
    var meanR=0,rCount=0;
    for(var ti=0;ti<g.trajectories.length;ti++){if(g.trajectories[ti].reward!==null&&g.trajectories[ti].reward!==undefined){meanR+=g.trajectories[ti].reward;rCount++;}}
    meanR=rCount>0?meanR/rCount:0;
    var hdr=document.createElement('div');hdr.className='group-cell-header';
    var loraStep=S.current_lora_step||0;
    hdr.innerHTML='<span class="group-cell-title">Q'+g.question_idx+'</span><span class="lora-badge '+loraBadgeClass(loraStep)+'">v'+loraStep+'</span><span class="group-cell-reward'+(meanR===0&&rCount>0?' zero':'')+'">'+meanR.toFixed(2)+'</span>';
    cell.appendChild(hdr);
    var bars=document.createElement('div');bars.className='group-cell-bars';
    for(var ti=0;ti<g.trajectories.length;ti++){
      (function(gIdx,tIdx,traj){
        var row=document.createElement('div');row.className='traj-bar-row';
        row.setAttribute('data-live-g',g.question_idx);
        row.setAttribute('data-live-t',tIdx);
        var pct=maxV>0?Math.min(100,(traj.tokens/maxV)*100):0;
        var status=traj.failed?'failed':traj.done?'done':'in-progress';
        var rStr=traj.reward!==null&&traj.reward!==undefined?traj.reward.toFixed(1):'-';
        var rClass=traj.reward===1?'r1':'r0';
        row.innerHTML='<span class="traj-bar-idx">'+tIdx+'</span><div class="traj-bar-track"><div class="traj-bar-fill '+status+'" style="width:'+pct+'%"></div></div><span class="traj-bar-reward '+rClass+'">'+rStr+'</span><span class="traj-bar-tokens">'+fmtNum(traj.tokens)+'</span>';
        bars.appendChild(row);
      })(gi,ti,g.trajectories[ti]);
    }
    cell.appendChild(bars);grid.appendChild(cell);
  }
}

/* ---- Config editor ---- */
function saveConfig(){
  var cfg={
    lr:parseFloat(document.getElementById('cfg-lr').value),
    steps:parseInt(document.getElementById('cfg-steps').value),
    group_size:parseInt(document.getElementById('cfg-group-size').value),
    num_groups:parseInt(document.getElementById('cfg-num-groups').value),
    replay_decay:parseFloat(document.getElementById('cfg-replay-decay').value),
    max_tokens:parseInt(document.getElementById('cfg-max-tokens').value),
    kl_coeff:parseFloat(document.getElementById('cfg-kl-coeff').value)
  };
  fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)})
    .then(function(r){return r.json();})
    .then(function(){document.getElementById('cfg-status').textContent='APPLIED';setTimeout(function(){document.getElementById('cfg-status').textContent='';},2000);})
    .catch(function(e){document.getElementById('cfg-status').textContent='ERROR';console.error(e);});
}
function initConfig(cfg){
  if(!cfg)return;
  document.getElementById('cfg-lr').value=cfg.lr||0.00001;
  document.getElementById('cfg-steps').value=cfg.steps||100;
  document.getElementById('cfg-group-size').value=cfg.group_size||4;
  document.getElementById('cfg-num-groups').value=cfg.num_groups||8;
  document.getElementById('cfg-replay-decay').value=cfg.replay_decay||0.5;
  document.getElementById('cfg-max-tokens').value=cfg.max_tokens||16384;
  document.getElementById('cfg-kl-coeff').value=cfg.kl_coeff||0.1;
}

/* ---- Main update loop ---- */
var lastLogLen=0;
function update(){
  Promise.all([fetch('/api/state'),fetch('/api/logs')]).then(function(r){return Promise.all([r[0].json(),r[1].json()]);}).then(function(r){
    var S=r[0],L=r[1];
    /* Phase badges - PipelineRL shows dual badges when both active */
    var badge=document.getElementById('phase-badge');
    var badge2=document.getElementById('phase-badge-2');
    if(S.is_sampling_active&&S.is_training_active){
      badge.textContent='Sampling';badge.className='phase-badge sampling';
      badge2.textContent='Training';badge2.className='phase-badge training';badge2.style.display='';
    }else{
      badge2.style.display='none';
      var ph=S.phase.replace(/_/g,' ');
      badge.textContent=ph.charAt(0).toUpperCase()+ph.slice(1);badge.className='phase-badge';
      if(S.phase.indexOf('sampl')!==-1)badge.classList.add('sampling');
      else if(S.phase.indexOf('train')!==-1)badge.classList.add('training');
      else if(S.phase.indexOf('reward')!==-1)badge.classList.add('rewards');
      else if(S.phase.indexOf('start')!==-1)badge.classList.add('starting');
      else if(S.phase==='complete')badge.classList.add('complete');
      else if(S.phase.indexOf('updat')!==-1)badge.classList.add('updating');
    }
    document.getElementById('step-info').textContent='STEP '+S.current_step+'/'+S.total_steps;
    /* Stats */
    var m=S.step_metrics,last=m.length>0?m[m.length-1]:null;
    document.getElementById('stat-reward').textContent=last?last.mean_reward.toFixed(4):'-';
    document.getElementById('stat-seqs').textContent=S.seq_done_count+'/'+S.seq_total_count;
    document.getElementById('stat-tokens').textContent=fmtNum(S.tokens_since_lora_change||0);
    document.getElementById('stat-elapsed').textContent=fmtTime(S.elapsed);
    document.getElementById('stat-buffer').textContent=S.replay_buffer_size||'0';
    document.getElementById('stat-updates').textContent=S.total_training_updates||'0';
    document.getElementById('stat-lora').textContent=S.current_lora_step||'0';
    document.getElementById('stat-concurrent').textContent=S.concurrent_requests||'0';
    /* Tok/s header: use latest tps_samples entry (cumulative, never resets) */
    var tpsArr=S.tps_samples||[];
    if(tpsArr.length>0){document.getElementById('stat-tokps').textContent=fmtNum(tpsArr[tpsArr.length-1].tps);}else{document.getElementById('stat-tokps').textContent='-';}
    /* Reward chart - include step 0 from group_stream if available */
    var rewardLabels=[];
    var rewardData=[];
    /* Step 0 (v0) reward: compute from groups with lora_step=0 */
    if(streamGroups.length>0){
      var v0groups=streamGroups.filter(function(g){return g.lora_step===0;});
      if(v0groups.length>0){
        var v0sum=0;for(var vi=0;vi<v0groups.length;vi++)v0sum+=v0groups[vi].mean_reward;
        rewardLabels.push(0);
        rewardData.push(v0sum/v0groups.length);
      }
    }
    for(var mi=0;mi<m.length;mi++){rewardLabels.push(m[mi].step);rewardData.push(m[mi].mean_reward);}
    rewardChart.data.labels=rewardLabels;
    rewardChart.data.datasets[0].data=rewardData;
    rewardChart.update('none');
    /* KL divergence chart */
    var klLabels=[];var klData=[];
    for(var ki=0;ki<m.length;ki++){klLabels.push(m[ki].step);klData.push(m[ki].kl||0);}
    klChart.data.labels=klLabels;klChart.data.datasets[0].data=klData;klChart.update('none');
    /* Per-step loss dropdown + chart update */
    if(m.length!==lastStepMetricsForLoss.length){
      lastStepMetricsForLoss=m;
      var sel=document.getElementById('loss-step-select');
      var curVal=sel.value;
      sel.innerHTML='<option value="-1">-- select --</option>';
      for(var si=0;si<m.length;si++){
        var opt=document.createElement('option');opt.value=m[si].step;opt.textContent='Step '+m[si].step;
        sel.appendChild(opt);
      }
      /* Auto-select latest step if nothing was selected or if new step arrived */
      if(m.length>0&&(curVal==='-1'||!sel.querySelector('option[value="'+curVal+'"]'))){
        sel.value=m[m.length-1].step;
      }else{sel.value=curVal;}
      updateLossChart();
    }
    /* Tok/s + concurrent requests chart */
    var tps=S.tps_samples||[];
    var creqs=S.concurrent_req_samples||[];
    tpsChart.data.labels=tps.map(function(x){return x.time;});
    tpsChart.data.datasets[0].data=tps.map(function(x){return x.tps;});
    /* Align concurrent req data to tps timestamps */
    var creqData=[];
    var ci=0;
    for(var ti=0;ti<tps.length;ti++){
      var t=tps[ti].time;
      while(ci<creqs.length-1&&creqs[ci+1].time<=t)ci++;
      creqData.push(ci<creqs.length?creqs[ci].count:0);
    }
    tpsChart.data.datasets[1].data=creqData;
    /* LoRA change vertical lines using chartjs-plugin-annotation inline */
    var loraChanges=S.lora_changes||[];
    var annotations={};
    for(var li=0;li<loraChanges.length;li++){
      var lc=loraChanges[li];
      annotations['lora'+li]={
        type:'line',drawTime:'afterDatasetsDraw',
        scaleID:'x',value:lc.time,
        borderColor:'rgba(255,106,0,0.7)',borderWidth:2,borderDash:[4,3],
        label:{display:true,content:'v'+lc.step,position:'start',
          backgroundColor:'rgba(255,106,0,0.8)',color:'#000',
          font:{size:9,family:'Share Tech Mono'},padding:2}
      };
    }
    if(!tpsChart.options.plugins.annotation)tpsChart.options.plugins.annotation={};
    tpsChart.options.plugins.annotation.annotations=annotations;
    tpsChart.update('none');
    /* Memory chart */
    var mem=S.memory_samples||[];
    memChart.data.labels=mem.map(function(x){return x.time;});
    memChart.data.datasets[0].data=mem.map(function(x){return x.sglang_gb;});
    memChart.data.datasets[1].data=mem.map(function(x){return x.pytorch_allocated_gb;});
    memChart.data.datasets[2].data=mem.map(function(x){return Math.max(0,x.pytorch_reserved_gb-x.pytorch_allocated_gb);});
    memChart.data.datasets[3].data=mem.map(function(x){return x.free_gb;});
    memChart.update('none');
    /* Config init (once) */
    if(S.config){window._lastConfig=S.config;if(!configInitialized){initConfig(S.config);configInitialized=true;}}
    /* Estimates (one-time render) */
    if(S.estimates)renderEstimates(S.estimates);
    /* Render groups based on current view mode */
    if(groupView==='live'){renderLiveGroups(S);}
    else{
                    /* Auto-refresh stream when new groups arrive (compare unfiltered group count) */
                var curGroupCount=S.group_stream_count||0;
                if(curGroupCount!==lastSeenGroupStreamCount||streamGroups.length===0){lastSeenGroupStreamCount=curGroupCount;fetchGroupStream();}
    }
    /* Seq summary - show live generation stats */
    var ids=Object.keys(S.sequences);
    if(ids.length>0){
      var doneC=0,totT=0,minT=Infinity,maxT=0,sumT=0,cntT=0;
      for(var si=0;si<ids.length;si++){var sv=S.sequences[ids[si]];if(sv.done)doneC++;totT+=sv.tokens;if(sv.tokens>0){sumT+=sv.tokens;cntT++;if(sv.tokens<minT)minT=sv.tokens;if(sv.tokens>maxT)maxT=sv.tokens;}}
      var meanT=cntT>0?Math.round(sumT/cntT):0;if(minT===Infinity)minT=0;
      document.getElementById('seq-summary').textContent=doneC+'/'+ids.length+' generating | Mean: '+fmtNum(meanT)+' tok | LoRA v'+(S.current_lora_step||0)+' | Concurrent: '+(S.concurrent_requests||0);
    }else{document.getElementById('seq-summary').textContent=streamTotal>0?streamTotal+' groups completed | LoRA v'+(S.current_lora_step||0):'Waiting for groups...';}
    /* Training progress */
    var tp=document.getElementById('training-progress');
    if(S.training_progress&&S.phase.indexOf('train')!==-1){tp.style.display='block';document.getElementById('tp-label').textContent='Training: '+S.training_progress.current+'/'+S.training_progress.total;document.getElementById('tp-fill').style.width=(S.training_progress.current/S.training_progress.total*100)+'%';}else{tp.style.display='none';}
    /* Pipeline stats */
    var ps=document.getElementById('pipeline-stats');
    ps.innerHTML='<div class="pipeline-stat">Buffer: <span class="pv">'+(S.replay_buffer_size||0)+' groups</span></div><div class="pipeline-stat">Ready: <span class="pv">'+(S.buffer_groups_ready||0)+'</span></div><div class="pipeline-stat">Total Sampled: <span class="pv">'+(S.total_trajectories_sampled||0)+'</span></div><div class="pipeline-stat">Updates: <span class="pv">'+(S.total_training_updates||0)+'</span></div><div class="pipeline-stat">LoRA: <span class="pv">v'+(S.current_lora_step||0)+'</span></div>';
    /* Step metrics */
    if(last){var mrow=document.getElementById('metrics-row');var cards=[['Valid Seqs',last.valid_count+'/'+last.total_count],['Mean Tok/Seq',fmtNum(last.mean_tokens)],['Reward=1',(last.reward_1_frac*100).toFixed(1)+'%'],['Step Time',fmtTime(last.step_time)]];var html='';for(var ci=0;ci<cards.length;ci++){html+='<div class="metric-card"><div class="metric-value">'+cards[ci][1]+'</div><div class="metric-label">'+cards[ci][0]+'</div></div>';}mrow.innerHTML=html;}
    /* Validation results */
    var valResults=S.validation_results||[];
    if(valResults.length>0){
      var valDiv=document.getElementById('validation-results');
      if(valDiv){
        var vhtml='<table style="width:100%;font-size:10px;border-collapse:collapse"><tr style="color:var(--acc)"><th style="padding:3px 6px;text-align:left">Step</th><th>Mean Reward</th><th>Reward=1</th><th>Mean Tokens</th><th>Trajectories</th><th>Time</th></tr>';
        for(var vi=0;vi<valResults.length;vi++){var vr=valResults[vi];vhtml+='<tr style="border-top:1px solid var(--acc3)"><td style="padding:3px 6px">'+vr.step+'</td><td style="text-align:center;color:var(--grn)">'+vr.mean_reward.toFixed(4)+'</td><td style="text-align:center">'+(vr.reward_1_frac*100).toFixed(1)+'%</td><td style="text-align:center">'+fmtNum(vr.mean_tokens)+'</td><td style="text-align:center">'+vr.num_trajectories+'</td><td style="text-align:center">'+fmtTime(vr.time)+'</td></tr>';}
        vhtml+='</table>';valDiv.innerHTML=vhtml;
      }
    }
    /* Logs */
    if(logsOpen){var logs=L.logs;if(logs.length!==lastLogLen){document.getElementById('logs-content').textContent=logs.join('\n');lastLogLen=logs.length;document.getElementById('logs-container').scrollTop=999999;}}
  }).catch(function(e){console.error('update error',e);});
}

/* ---- Timeline rendering (with in-progress bars) ---- */
function renderTimeline(T){
  var evts=T.events,now=T.now;
  if(!evts.length)return;
  tlMaxT=now;
  for(var i=0;i<evts.length;i++){if(evts[i].end>tlMaxT)tlMaxT=evts[i].end;}
  if(tlMaxT<=0)tlMaxT=1;
  var visDur=tlMaxT/tlState.zoom;
  var visStart=tlState.pan;
  var visEnd=visStart+visDur;
  if(visEnd>tlMaxT){visStart=Math.max(0,tlMaxT-visDur);tlState.pan=visStart;visEnd=visStart+visDur;}
  var tracks={sampling:[],training:[],system:[]};
  for(var i=0;i<evts.length;i++){var e=evts[i];if(tracks[e.track])tracks[e.track].push(e);}
  var trackIds=['sampling','training','system'];
  for(var ti=0;ti<trackIds.length;ti++){
    var bar=document.getElementById('tl-'+trackIds[ti]);
    if(!bar)continue;
    bar.innerHTML='';
    var tevts=tracks[trackIds[ti]]||[];
    for(var ei=0;ei<tevts.length;ei++){
      var ev=tevts[ei];
      if(ev.end<visStart||ev.start>visEnd)continue;
      var lPct=Math.max(0,(ev.start-visStart)/visDur*100);
      var rPct=Math.min(100,(ev.end-visStart)/visDur*100);
      var wPct=Math.max(0.3,rPct-lPct);
      if(ev.type==='marker'){
        var mk=document.createElement('div');mk.className='timeline-marker';
        mk.style.left=lPct+'%';mk.style.backgroundColor=ev.color||'#FF6A00';
        mk.setAttribute('data-label',ev.label);bar.appendChild(mk);
      }else{
        var sp=document.createElement('div');sp.className='timeline-span';
        if(ev.active)sp.classList.add('active-span');
        sp.style.left=lPct+'%';sp.style.width=wPct+'%';
        sp.style.backgroundColor=ev.color||'#FF6A00';
        sp.innerHTML='<span class="timeline-span-label">'+ev.label+'</span>';
        (function(event){
          sp.addEventListener('mousemove',function(e){
            var tt=document.getElementById('tl-tooltip');tt.style.display='block';
            tt.style.left=(e.clientX+12)+'px';tt.style.top=(e.clientY-50)+'px';
            var dur=event.end-event.start;
            var status=event.active?' (in progress)':'';
            tt.innerHTML='<b>'+event.label+'</b>'+status+'<br>Start: '+fmtTimePrecise(event.start)+'<br>End: '+fmtTimePrecise(event.end)+'<br>Duration: '+fmtTimePrecise(dur);
          });
          sp.addEventListener('mouseleave',function(){document.getElementById('tl-tooltip').style.display='none';});
        })(ev);
        bar.appendChild(sp);
      }
    }
  }
  /* Time axis */
  var axis=document.getElementById('tl-axis');axis.innerHTML='';
  var nTicks=Math.min(12,Math.max(3,Math.floor(axis.offsetWidth/70)));
  for(var i=0;i<=nTicks;i++){
    var t=visStart+visDur*i/nTicks;
    var tick=document.createElement('span');tick.className='timeline-time-tick';
    tick.style.left=(i/nTicks*100)+'%';tick.textContent=fmtTimePrecise(t);
    axis.appendChild(tick);
  }
  document.getElementById('tl-zoom-info').textContent=tlState.zoom.toFixed(1)+'x';
}
function updateTimeline(){
  fetch('/api/timeline').then(function(r){return r.json();}).then(function(T){
    lastTlData=T;renderTimeline(T);
  }).catch(function(e){console.error('timeline error',e);});
}

/* ---- Timeline zoom/pan ---- */
var tlContainer=document.getElementById('timeline-container');
tlContainer.addEventListener('wheel',function(e){
  e.preventDefault();
  var factor=e.deltaY>0?0.8:1.25;
  var rect=tlContainer.getBoundingClientRect();
  var mouseXFrac=(e.clientX-rect.left)/rect.width;
  var visDur=tlMaxT/tlState.zoom;
  var mouseT=tlState.pan+mouseXFrac*visDur;
  tlState.zoom=Math.max(1,Math.min(500,tlState.zoom*factor));
  var newVisDur=tlMaxT/tlState.zoom;
  tlState.pan=mouseT-mouseXFrac*newVisDur;
  tlState.pan=Math.max(0,Math.min(tlMaxT-newVisDur,tlState.pan));
  if(lastTlData)renderTimeline(lastTlData);
},{passive:false});

var tlDrag={active:false,startX:0,startPan:0};
tlContainer.addEventListener('mousedown',function(e){
  tlDrag.active=true;tlDrag.startX=e.clientX;tlDrag.startPan=tlState.pan;e.preventDefault();
});
document.addEventListener('mousemove',function(e){
  if(!tlDrag.active)return;
  var rect=tlContainer.getBoundingClientRect();
  var dx=e.clientX-tlDrag.startX;
  var visDur=tlMaxT/tlState.zoom;
  var timeDelta=-(dx/rect.width)*visDur;
  tlState.pan=Math.max(0,Math.min(tlMaxT-visDur,tlDrag.startPan+timeDelta));
  if(lastTlData)renderTimeline(lastTlData);
});
document.addEventListener('mouseup',function(){tlDrag.active=false;});

document.getElementById('tl-reset-btn').addEventListener('click',function(){
  tlState.zoom=1;tlState.pan=0;if(lastTlData)renderTimeline(lastTlData);
});

/* ---- Estimates rendering (one-time) ---- */
var estimatesRendered=false;
function renderEstimates(est){
  if(estimatesRendered||!est||!est.gpu_type)return;
  estimatesRendered=true;
  var panel=document.getElementById('estimates-panel');
  panel.style.display='';
  var grid=document.getElementById('estimates-grid');
  var warnConcurrent=est.max_concurrent_seqs<est.configured_concurrent_seqs;
  var items=[
    ['GPU',est.gpu_type+' x'+est.num_gpus],
    ['Inference Model',est.inf_model_gb+'GB ('+est.gpu_type+')'],
    ['Training Model',est.train_model_gb+'GB (bf16)'],
    ['SGLang Alloc',est.sglang_alloc_gb+'GB'],
    ['KV Cache Avail',est.kv_cache_available_gb+'GB'],
    ['Max KV Tokens',fmtNum(est.max_kv_tokens)],
    ['Max Concurrent',est.max_concurrent_seqs+(warnConcurrent?' (cfg: '+est.configured_concurrent_seqs+')':'')],
    ['LoRA Adapters',est.num_loras+' x '+est.lora_gb_each+'GB'],
    ['Train Mem Need',est.train_model_total_gb+'GB'],
    ['Train Mem Avail',est.train_available_gb+'GB'],
    ['Est. Tok/s',fmtNum(est.estimated_toks_per_sec)],
    ['Est. Step Time',fmtTime(est.estimated_step_time_s)],
    ['Est. Total Run',fmtTime(est.estimated_total_run_time_s)],
  ];
  var html='';
  for(var i=0;i<items.length;i++){
    var warn=(i===6&&warnConcurrent)?' est-warn':'';
    html+='<div class="est-card"><div class="est-val'+warn+'">'+items[i][1]+'</div><div class="est-label">'+items[i][0]+'</div></div>';
  }
  grid.innerHTML=html;
}

/* ---- Event log rendering ---- */
var lastEventCount=0;
function fetchEvents(){
  fetch('/api/events?limit=50').then(function(r){return r.json();}).then(function(data){
    var events=data.events||[];
    var total=data.total||0;
    document.getElementById('event-count').textContent='('+total+' events)';
    if(total===lastEventCount)return;
    lastEventCount=total;
    var el=document.getElementById('event-log');
    if(events.length===0){el.innerHTML='<div style="color:var(--dim);padding:8px;text-align:center">No events yet</div>';return;}
    var html='';
    for(var i=0;i<events.length;i++){
      var ev=events[i];
      html+='<div class="event-entry"><span class="event-time">'+fmtTime(ev.time)+'</span><span class="event-type '+ev.type+'">'+ev.type+'</span><span class="event-msg">'+escapeHtml(ev.message)+'</span></div>';
    }
    el.innerHTML=html;
  }).catch(function(e){console.error('event log error',e);});
}

/* ---- Start ---- */
setInterval(update,1000);update();
setInterval(updateTimeline,2000);updateTimeline();
setInterval(fetchEvents,3000);fetchEvents();
</script>
</body>
</html>"""
