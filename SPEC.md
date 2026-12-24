# Three-Layer LLM Agent Serving Benchmark — Interface Specification (`SPEC.md`)

## 1. Architecture Overview

The system enforces a strict 3-layer separation so that **Layer 1 (Benchmark Harness)** is permanently frozen once validated, while **Layer 2 (Middle-Layer Task Scheduler)** and **Layer 3 (vLLM Engine)** can be evolved or replaced independently in subsequent research stages.

1. **Layer 1 — Outer Benchmark Layer (`bench.plugins` + `bench.harness`)**
   - **Pre-run (`prepare`)**: Unpacks task workspaces, validates inputs, and runs SWE baseline checks *before* the serving clock starts. Zero calls to Gateway/vLLM.
   - **Live Serving Window (`orchestrator` + `run_online`)**: Releases tasks strictly according to `arrivals.csv` (`offset_s` from `run-start.json` `monotonic_ns`). For each released task:
     1. Calls `POST {gateway_url}/v1/tasks/start` (`TaskStartPayload`)
     2. Executes `plugin.run_online(...)` against `{gateway_url}` with headers `X-Task-Id`, `X-Task-Priority`, `X-Task-Role`
     3. Calls `POST {gateway_url}/v1/tasks/end` (`TaskEndPayload`) in a `finally` block.
   - **Post-run (`grade` + `evaluator` + `waveform_ext`)**: Stops vLLM & GPU samplers, runs offline native grading (`plugin.grade(...)`), executes 4-way trace reconciliation (`client == gateway == vllm_http == worker_steps`), computes Urgent/Normal completion SLO & Goodput metrics, and generates the dual-priority interactive HTML waveform.

2. **Layer 2 — Middle Scheduling Gateway (`bench.gateway`)**
   - Listens on `gateway_port` (default `18110`), forwarding to Layer 3 `vllm_url` (default `127.0.0.1:18120`).
   - Maintains in-memory `TaskContext` per active `run_task_id`.
   - Routes required:
     - `POST /v1/tasks/start` -> registers `TaskContext`, invokes `await policy.on_task_start(ctx)`, logs to `gateway-tasks.jsonl`.
     - `POST /v1/tasks/end` -> marks `TaskContext` finished, invokes `await policy.on_task_end(ctx, status)`, logs to `gateway-tasks.jsonl`.
     - `POST /v1/chat/completions` -> records `gateway_arrival_ns`, invokes `await policy.before_llm_request(ctx, payload, headers)`, records `gateway_forward_ns` (`gateway_hold_ms = (gateway_forward_ns - gateway_arrival_ns) / 1e6`), forwards to vLLM preserving both **SSE streaming (`stream=True`)** and **JSON (`stream=False`)** without breaking `id`, `usage`, or `metrics` fields, records `gateway_first_byte_ns` & `gateway_end_ns`, invokes `await policy.after_llm_response(ctx, rec)`, and appends `GatewayRequestRecord` to `gateway-requests.jsonl`.
     - `POST /tokenize`, `GET /v1/models`, `GET /health` -> transparent passthrough to vLLM.
   - **Information Boundary Invariant**: Layer 1 MUST NEVER transmit `solo_agent_s` or dataset `case_id` to Layer 2. `benchmark` is `None` unless `expose_benchmark_hint=True` in `run-config.json`.

3. **Layer 3 — vLLM Engine**
   - Standard single-GPU `Qwen3.6-35B-A3B` vLLM server with `serving_batch_worker.BatchTraceWorker` (`gpu-worker-steps.jsonl`), `serving_probe.ChatTiming` (`http-requests.jsonl`), Prometheus `/metrics` (`engine-samples.jsonl`, `metrics-initial.prom`, `metrics-final.prom`), and NVML `sample_gpu.py` (`gpu-samples.jsonl`).

---

## 2. Monotonic Clock & Accounting Invariants

All timestamps use `time.monotonic_ns()` on the same Linux host:
- Arrival dispatch: `origin_ns <= planned_ns <= submitted_ns <= task_online_start_ns <= agent_start_ns <= agent_end_ns <= task_online_end_ns`
- Per-request chain: `task_online_start_ns <= client_start_ns <= gateway_arrival_ns <= gateway_forward_ns <= server_arrival_ns <= server_end_ns <= gateway_end_ns <= client_end_ns <= task_online_end_ns`
- Unique Task Key: Because a long benchmark stream may sample the same `case_id` more than once, `run_task_id` (e.g. `seq_0001`) is the primary `task_id` key in `agent-observations.json` and waveform traces, while `case_id` and `priority` are stored in `metadata` and CSV columns.

---

## 3. Completion-Level SLO & Slowdown Definitions

Let:
$$T_{\text{load}}(i) = \frac{(\text{submitted\_ns}(i) - \text{planned\_ns}(i)) + (\text{agent\_end\_ns}(i) - \text{agent\_start\_ns}(i))}{10^9}$$
be the online serving response time of task $i$ (capturing 100% of arrival dispatch lag, Layer 2 Gateway scheduling hold, Layer 3 vLLM queueing/prefill/decode, user-simulator turns, and live online tool waits, while excluding pre-run `prepare`, local client-subprocess Python `import` startup prior to `agent_start_ns`, post-agent file flush, and post-run offline `grade`). For full transparency, the raw wall-clock envelope `wall_online_s` $= (\text{task\_online\_end\_ns}(i) - \text{planned\_ns}(i)) / 10^9$ is also recorded alongside `t_load_s` in `benchmark-tasks.csv` and `slo-evaluation.json`. Let $T_{\text{solo}}(i)$ be `solo_agent_s` from `solo_profiles.json` (measured over `[agent_start_ns, agent_end_ns]` on a dedicated single GPU), ensuring zero-load $\text{slowdown}(i) = 1.0\times$ across both sub-second (`bfcl`) and multi-minute (`swe`, `sab`) tasks.

- **Task Slowdown** (defined on tasks that complete with `passed == True`):
  $$\text{slowdown}(i) = \frac{T_{\text{load}}(i)}{T_{\text{solo}}(i)}$$
- **Urgent Tasks (`priority == "urgent"`, `is_scored == 1`)**:
  - **SLO Attainment Rate** at threshold $\kappa$: fraction of arrived scored urgent tasks that BOTH succeeded (`passed == True`) AND achieved $\text{slowdown}(i) \le \kappa$ (evaluated across $\kappa \in \{1.5, 2.0, 3.0, 5.0, 10.0\}$). Failed/timed-out/ungraded urgent tasks count as **unmet** in the denominator!
  - **Urgent Response Time & Slowdown Quantiles**: Mean, P50, P95, **P99** (nearest-rank `sorted[ceil(p*n)-1]`).
- **Normal Tasks (`priority == "normal"`, `is_scored == 1`)**:
  - **Task Goodput (`tasks/min`)**: count of scored normal tasks with `passed == True` divided by the active serving window duration in minutes.
  - **Normal Slowdown Quantiles**: Mean, P50, **P95** across passed scored normal tasks, plus failure/unfinished rate and active-task backlog time series.
