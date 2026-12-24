> 📌 **`JITServe` 复现与六场景模块消融代码评审入口**：请直接参阅 [`JITSERVE_CODE_REVIEW_GUIDE.md`](./JITSERVE_CODE_REVIEW_GUIDE.md)、核心算法目录 [`jitserve_ablation/`](./jitserve_ablation/) 以及 126 场严格配对实验报告 [`reports/JITServe模块消融实验_六场景18表7策略对比报告.md`](./reports/JITServe模块消融实验_六场景18表7策略对比报告.md)。

# Three-Layer LLM Agent Serving Benchmark (`agent_serving_benchmark`)

面向大模型智能体并发服务（Agent Serving）的三层解耦评测基准框架。底层基于单卡 `vLLM`（`Qwen3.6-35B-A3B` BF16），对外提供**可插拔多家族评测集、确定性到达时间表、双优先级（`urgent` / `normal`）完成级 SLO 与任务吞吐量（Goodput）评测、四方全链路对账审计**，以及**零外部依赖的离线交互式双优先级联合波形图**。

---

## 1. 三层架构与职责边界

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Outer Pluggable Benchmark & Evaluation (永久冻结评测层)            │
│   bench/plugins/ (swe, sab, tau, bfcl, tac + hotpotqa stub)                │
│   bench/harness/ (scenario_builder, orchestrator, evaluator, waveform_ext) │
│   - Stage 1 prepare()    : 离线解压沙箱与 SWE 基线自检（零推理请求）          │
│   - Stage 2 run_online() : 按 arrivals.csv 准时释放任务并贴优先级标签         │
│   - Stage 3 grade()      : 停掉引擎与采样器后，离线批量运行官方判分器          │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ HTTP + SSE (127.0.0.1:18110)
                                │ POST /v1/tasks/start, /v1/tasks/end
                                │ POST /v1/chat/completions, /tokenize
                                │ Headers: X-Task-Id, X-Task-Priority, X-Task-Role
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 2: Middle Task Scheduling Gateway (中间任务调度网关层)                 │
│   bench/gateway/ (SchedulerPolicy ABC + 默认零延迟透传 NoOpPolicy)          │
│   - 维护活跃任务上下文 TaskContext（轮次、在途请求数、累计上下文 Token）        │
│   - 记录网关到达/转发/首包/结束单调时钟 (gateway-requests.jsonl)             │
│   - 下一阶段只需实现 SchedulerPolicy 子类，外层 Benchmark 代码零改动          │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ OpenAI-Compatible HTTP + SSE (127.0.0.1:18120)
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Inner vLLM Serving Engine (底层推理引擎与步级遥测层)                │
│   vLLM + BatchTraceWorker (gpu-worker-steps.jsonl) + ChatTiming            │
│   Prometheus /metrics (engine-samples.jsonl) + NVML (gpu-samples.jsonl)    │
└────────────────────────────────────────────────────────────────────────────┘
```

### 反先知信息隔离红线（Anti-Oracle Information Boundary）
- Layer 1 发往 Layer 2 的生命周期通知（`TaskStartPayload`）与模型请求**严禁携带**离线校准分母 `solo_agent_s` 及数据集原始题号 `case_id`（网关收到顶层违禁键或违禁请求头将主动返回 `HTTP 400`，事后 `evaluator` 亦对 `gateway-tasks.jsonl` 与 `gateway-requests.jsonl` 执行审计）。
- `benchmark` 家族提示默认隐藏（`benchmark=None`），仅在显式开启 `--expose-benchmark-hint` 时透传。
- **TAC Stage 3 离线裁判配置**：在线推理结束后（SUT vLLM 已停机），`TACPlugin.grade()` 默认读取本地 `.gitignore` 隔离的权限 `0600` 配置文件 `.secrets/deepseek_judge.json`（直连 `https://api.deepseek.com/v1`，模型 `openai/deepseek-flash`，同时支持文本与多模态视觉判分），避免同模型自评偏置且完全不干扰在线任务流。

---

## 2. 目录结构

```text
agent_serving_benchmark/
├── SPEC.md                     # 三层架构、单调时钟链与双优先级 SLO 数学规范
├── pyproject.toml              # 包配置
├── bench/
│   ├── contracts.py            # 冻结跨层数据契约与 SchedulerPolicy / BenchmarkPlugin ABC
│   ├── gateway/                # Layer 2 中间层网关 (policy.py, server.py, cli.py)
│   ├── plugins/                # Layer 1 评测集插件 (swe, sab, tau, bfcl, tac, stubs, registry)
│   └── harness/                # Layer 1 编排、引擎管理、四方对账与双优先级波形渲染
├── data/
│   └── solo_profiles_5family.json # 五家族 (SWE/SAB/Tau/BFCL/TAC) 单卡校准 Solo 分母档案
├── scripts/
│   └── run_tac_175_qwen.py     # TAC 官方全量 175 题三层框架实测与 Solo 校准驱动脚本
└── tests/                      # 黑盒契约测试、高并发 SSE/断连故障注入与模拟端到端单测
```

---

## 3. 快速上手

所有命令均使用 `thunderagent` Conda 环境执行：

```bash
export PATH="/root/phr/thunderagent-env/.conda/envs/thunderagent/bin:$PATH"
cd /root/phr/agent_serving_benchmark
```

### 3.1 运行全套黑盒与回归单测（无需占用 GPU）
```bash
PYTHONPATH="$PWD" python -m unittest discover -s tests -v
```

### 3.2 生成确定性到达表（`SMOKE4`、`SMOKE5` 与 `M1`–`M5`）
```bash
# 五家族双优先级快速验收表 (SWE + SAB + Tau + BFCL + TAC)
python -m bench.harness.cli build-arrivals \
  --scenario SMOKE5 \
  --solo-profiles data/solo_profiles_5family.json \
  -o runs/smoke5/arrivals.csv

# M3 重尾阻塞对照实验（传入五家族 Solo 档案，固定相同背景流，仅切换探针批 U1-U4 的优先级标签）
python -m bench.harness.cli build-arrivals --scenario M3 --solo-profiles data/solo_profiles_5family.json --batch-mode normal --seed 42 -o runs/m3-normal/arrivals.csv
python -m bench.harness.cli build-arrivals --scenario M3 --solo-profiles data/solo_profiles_5family.json --batch-mode urgent --seed 42 -o runs/m3-urgent/arrivals.csv
```

### 3.3 单卡真机一键运行全流程（准备 → 在线并发推理 → 停机释放显存 → 离线判分 → 审计与波形图）
```bash
# 先通过 nvidia-smi 确认目标 GPU 空闲 (memory.used <= 500 MiB)
python -m bench.harness.cli run \
  --arrivals-csv runs/smoke4/arrivals.csv \
  --run-dir runs/smoke4 \
  --gpu 5 \
  --policy noop
```

### 3.4 对已有运行目录独立重跑评测或重绘波形图
```bash
python -m bench.harness.cli evaluate runs/smoke4
python -m bench.harness.cli render-waveform runs/smoke4 --window-s 1.0
```

---

## 4. 下一阶段接入自定义中间层调度策略（Layer 1 零改动）

继承 `bench.contracts.SchedulerPolicy` 实现调度钩子，并通过 `--policy pkg.module:ClassName` 注入网关：

```python
from typing import Any
from bench.contracts import GatewayRequestRecord, SchedulerPolicy, TaskContext


class PriorityGatePolicy(SchedulerPolicy):
    async def on_task_start(self, ctx: TaskContext) -> None:
        ...

    async def before_llm_request(
        self,
        ctx: TaskContext,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        # 可在此处 await 排队准入控制（驻留耗时自动计入 gateway_hold_ms 及波形图「中间层网关」轨道），
        # 或向转发给 vLLM 的 payload 注入底层调度优先级字段。
        return payload, headers

    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        ...

    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        ...
```

启动压测时仅需替换 `--policy` 参数，到达表、插件与 SLO 评测口径保持 100% 不变：
```bash
python -m bench.harness.cli run \
  --arrivals-csv runs/m3-urgent/arrivals.csv \
  --run-dir runs/m3-urgent-my-policy \
  --gpu 5 \
  --policy my_scheduler.policy:PriorityGatePolicy
```

---

## 5. 标准产物说明（`<run_dir>/`）

| 文件名 | 说明 |
| :--- | :--- |
| `arrivals.csv` | 外层确定性到达时刻表（`seq_id`, `run_task_id`, `offset_s`, `priority`, `solo_agent_s` 等） |
| `gateway-tasks.jsonl` / `gateway-requests.jsonl` | Layer 2 网关记录的任务生命周期与每轮请求驻留耗时（`gateway_hold_ms`） |
| `http-requests.jsonl` / `gpu-worker-steps.jsonl` | Layer 3 vLLM HTTP 请求计时与 GPU Worker 步级 prefill/decode/抢占轨迹 |
| `engine-samples.jsonl` / `gpu-samples.jsonl` | Prometheus 引擎指标采样与 NVML 显卡功耗/利用率/显存轨迹 |
| `data-path-audit.json` | 客户端 ↔ 网关 ↔ vLLM HTTP ↔ GPU Worker 四方一致性与隐私红线审计结果 |
| `slo-evaluation.json` / `benchmark-tasks.csv` / `SUMMARY.md` | Urgent 多阈值 SLO 达标率（$\kappa \in \{1.5, 2.0, 3.0, 5.0, 10.0\}$）、P50/P95/P99 Slowdown 与 Normal 任务 Goodput 报告 |
| `agent-metrics-*.html` | 100% 离线自包含交互式联合波形图（含 `[URGENT]` 珊瑚红高亮、中间层网关驻留段、模型轮次、工具阻塞及底部 GPU/KV/队列曲线） |
