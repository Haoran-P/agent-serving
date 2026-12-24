# Agent Serving Benchmark — L1 核心代码契约与 L2 实验台账 (`CODEBASE.md`)

> **强制阅读声明**：本文件是 `agent_serving_benchmark` 只读基础设施（L1 层）与多人共享实验资产（L2 层）的**唯一权威契约台账**。任何新对话开工首轮**必须并行阅读本文件并执行远端 `benchctl status`（核对远端 `CODEBASE.md sha256` 前 8 位与本机一致）**；任何修改了 L1 代码或完成重要共享 L2 实验批次的任务结束前**必须同步更新远端与本机的本文件**。

---

## 1. 权威版本信标、全量物理只读锁与 `benchctl` 零开销管理（Single Source of Truth）

- **共享盘中央 Git 裸仓库**：`/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/git_origin/agent_serving_benchmark.git`
- **实时发布状态信标**：`/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/LATEST_SYNC_STATE.json`（含 `commit_short` 与 `codebase_sha256`）
- **权威分支 / 最新 L1 功能提交**：`feat/multi-engine-64k`（最新 L1 标准化更新：`2026-12-18` A800 全链路审计修复与三方对抗复核闭环；跨端一致性以 `benchctl status` 输出的 `CODEBASE.md sha256` 前 8 位为准）
- **冷启动兜底代码包**：`/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/packages/agent_serving_benchmark_multi_engine_64k.tar.zst`（由 `benchctl edit-publish` 自动刷新）
- **跨工具自动加载入口**：`AGENTS.md` 与 `CLAUDE.md` 已同步部署于**本机工作区根目录**、**远端 L1 Git 仓库根目录**、**共享盘 `.../agent_serving/` 顶层**及 **`benchctl init-ws` 个人模板**，保障 Antigravity / Cursor / Claude Code / Remote-SSH 新会话零失明。
- **本项目专属现役节点状态（`8 × 单卡 A800` + `1 × 八卡 H100`；注：八卡 A800 `nscc4` / `deeplearni-4125031` 非本项目使用，已在 `benchctl` 与 Python L1 `lock_guard.py` 双层物理拦截）**：
  - **8 台单卡 A800 节点（由 `benchctl edit-publish` 统一同步并施加 `chmod -R a-w` 物理只读）**：
    - `nscc`（`deeplearni-11121657`，本地别名 `nscc1`）、`nscc2`（`deeplearni-114342`）、`nscc3`（`deeplearni-12122927`）、`nscc5`（`deeplearni-11121824`）、`nscc6`（`deeplearni-14144424`）、`nscc7`（`deeplearni-14125335`）、`nscc8`（`deeplearni-141255089v5`）、`nscc9`（`deeplearni-1415152`）：均规格为 `1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，常驻 `vLLM`（`thunderagent`）；`sglang` / `lmdeploy` / `trtllm` 按需经 `packages/mount_multi_engine.sh` 挂载至 `/dev/shm`；另各节点 `/var/tmp` 安装有 `sglang-qwen4`。
  - **1 台八卡 H100 节点（独立分支同步）**：
    - `h100`（`deeplearni-7162246`，`xy-ap017_mz` 包节点不计费）：`8 × H100 80GB HBM3` / 112 核 / 1.9 TiB / 960G `/dev/shm`，运行独立分支 `feat/h100-dsv41`（含 Hopper GPM/CUPTI 遥测与 DeepSeek-V4.1 特性，不随 A800 `edit-publish` 自动覆写，关键 L1 模块如 `storage_layout.py` 按需精准同步）。

### 多人协作零 CPU 开销静态锁、工作区与 Scheme A 存储管理工具（`bin/benchctl`）
所有锁均基于共享盘 `.../agent_serving/locks/` 下的原子 `mkdir` 实现，**无后台守护进程、无心跳轮询线程，实验运行期间管理层开销严格为 `0.00% CPU`**，并由 Python L1 `bench/harness/lock_guard.py` 在引擎启动前强制校验防绕过：
```bash
# 1) 【新对话首轮必跑（<=0.5s）】一键查看裸仓库 SHA、远端 CODEBASE.md sha256、EDIT.lock、8 台 A800 节点独占锁/只读状态/GPU 占用、共享资产与 replays/ 摘要
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl status

# 2) 【初始化个人 L2 脚本区（仅放代码/策略/脚本，严禁存放回放结果）】
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl init-ws <user>

# 3) 【初始化 Scheme A 规范回放实验目录（replays/<model>/<category>/<exp>/）】
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl init-replay \
  --model qwen3.6 --category stress --exp m3_stress --engines vllm,sglang [--scenarios M0,M1,...] --by <user> --desc "..."

# 4) 【重建 replays/INDEX.md 与 replays/index.json 目录索引 / 路径合规审计】
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl replay-index [--dry-run] [--json]
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl audit-paths [--strict] [--json] [--no-workspaces]

# 5) 【日常实验启动（整节点独占）】自动校验无他人写锁、自动回收死 PID 陈旧锁、校验仓库对齐、软链 ~/.ssh & ~/.gitconfig、自动 source env_nscc.sh 后前台直跑
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl run --by <user> --desc "M3 sweep" -- <cmd...>

# 6) 【极少数需改 L1 底座时】8 台 A800 全空闲时加全局写锁（自动先拉齐最新 HEAD，再仅对当前节点临时 u+w）-> 修改单测并 git commit -> 原子发布并恢复全量 L1 chmod a-w 只读锁
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl edit-lock --by <user> --reason "..."
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl edit-publish --by <user>

# 7) 【异常断线兜底清锁 / 底层仓库同步查询（已禁用直接 publish 绕过；pull 自动跳过持锁节点）】
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl unlock {edit|nscc|nscc2|nscc3|nscc5|nscc6|nscc7|nscc8|nscc9} [--force]
/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/sync_bench_repo.sh {status-all|pull-all}
```

---

## 2. L1 只读基础设施模块地图与纯脚本化 CLI 契约

| L1 模块路径 | 核心职责 | 对外公开契约（供 L2 `workspaces/<user>/` 与 `replays/.../scripts/` 只读调用） |
| :--- | :--- | :--- |
| `bench/contracts.py` | 全局数据结构与常量契约 | `SUPPORTED_ENGINES = ("vllm", "sglang", "lmdeploy", "trtllm")`、`DEFAULT_MAX_MODEL_LEN = 65536`、`SchedulerPolicy`、`ArrivalRow`、`OnlineRunResult`、`GradeResult` |
| `bench/model_profile.py` | **多模型架构规格声明与校验** | `ModelProfile`、`resolve_model_profile()`、`load_model_profile_from_env()`、`DEFAULT_DSV41_MODEL_PATH`、`DEFAULT_QWEN4_MODEL_PATH`（统一驱动默认轨道 `Qwen3.6-35B-A3B` `L=40,K=8,E=256,uint8,TP=1` 四引擎、平行轨道 `Qwen4-35B-A3B` 与 `DeepSeek-V4.1-Flash-1017` `TP=8` 三引擎） |
| `bench/harness/` | 引擎生命周期、四引擎适配器、Python 层静态锁防绕过、SLO/瓶颈审计与波形生成 | `lock_guard.py: verify_cluster_execution_lock()`（内置于 `EngineManager.start_engine()`，`<1ms` 强制校验 `NODE_<node>.lock` 祖先 PID 与 `EDIT.lock`，拦截 `nscc4`）、`adapters/*`、`orchestrator.py: run_benchmark` |
| `bench/gateway/` | L2 HTTP/SSE 调度网关、策略插件与超参动态注入 | `policy.py: load_policy(spec, config)`、`parse_policy_config`、`POLICY_CONFIG_ENV_VAR = "BENCH_POLICY_CONFIG"`（支持 `--policy <pkg.mod:Cls>` + `--policy-config <json_or_path>` 自动向 `Cls(**cfg)` 或 `Cls(cfg)` 注入超参；`BENCH_LIVE_TOOL_REPLAY=1` 时启用 `GatewayReplayRouter`、`GET /v1/replay/stats` 并对非 vLLM 引擎保持 `enable_parser_norm` 开启） |
| `bench/probes/` | 四引擎无损录制与双模回放（`replay_non_moe` / `replay_moe`）钩子 | `{vllm,sglang,lmdeploy,trtllm}_shim/sitecustomize.py`、`vllm_waveform_v3/`、`vllm_runtime.py`（只读源安全拷入 `/dev/shm` 并显式赋予 `0644/0755`，支持无限次重入）、`moe_probe_core.py`（支持 `MOE_PROMPT_REPLAY_MODE={override,live}` 双模与 **Decode 重锚定 40 层 MoE 索引** `fill_moe_replay_stage_slice()`、安全 `max_tokens` 截断及未匹配请求原生 router 隔离） |
| `bench/replay/` | **100% 自包含多引擎并发回放、`M0–M6` 场景生成与 Scheme A 存储契约包** | `execute_multi_engine_replay_run(...)`、`LiveToolReplayPluginWrapper`、`GatewayReplayRouter`、`validate_replay_audits(...)`、`resolve_companion_arrivals_meta(...)`、`export_replay_artifacts(..., keep_raw_traces)`、`build_v2_replay_arrivals(...)`；及 **`storage_layout.py`**（见下） |
| `bench/replay/storage_layout.py` | **Scheme A 统一回放存储语法、路径构造、审计与自动建索引（纯 stdlib，零顶层 `bench.*` 导入，`~25ms` 直跑）** | `VALID_CATEGORIES = ("baseline", "stress", "ablations", "policies")`、`VALID_ENGINES`、`VALID_AUX_BUCKETS = ("warmup", "calib", "failed", "jit_contaminated", "archived")`、`RESERVED_REPLAYS_TOP_DIRS`、`RESERVED_EXP_SUBDIRS`、`WORKSPACES_LEGACY_CUTOFF_UTC`、`resolve_model_slug()`（覆盖全 7 模型：`qwen3.6`/`qwen4`/`dsv41`/`glm53`/`dsv4`/`qwen3.8`/`minimax3.1`）、`validate_slug()`、`build_{experiment_root,arrivals_dir,engine_root,run_export_dir,aux_dir}()`、`audit_export_dir()`、`audit_replays_tree()`（按单文件 `mtime` 隔离历史 workspace 与新增泄漏）、`init_replay_experiment()`、`generate_replays_index()`、`format_replays_status_lines()`；支持直跑 CLI `init`/`index`/`audit`/`resolve-path`/`status-line` |
| `bench/plugins/` | 六大家族（`bfcl`,`hotpotqa`,`tau`,`tac`,`sab`,`swe`）真实工具执行插件 | 供在线采集（Live / `record_solo`）及 **`--tool-exec-mode live` 真实工具回放**使用；纯 sleep 模拟回放走 `bench.replay.ScenarioReplayPlugin`；按需挂载 TAC 服务种子至 `/dev/shm` 使用 `scripts/mount_tac_seeds.sh {status|isolated|plane|gitlab|unmount}` |

### 唯一标准多引擎场景回放 CLI 入口（支持 100% 纯脚本化 L2 探索、真实工具回放与 Scheme A 结构化落盘）
日常实验脚本置于个人 `workspaces/<user>/` 或 `<exp>/scripts/`，回放产物统一按 Scheme A 落盘至 `replays/<model>/<category>/<experiment>/<engine>/[M0..M6/]{runs,_aux}/<run_id>/`（零修改 L1）：
```bash
export PYTHONPATH="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/workspaces/<user>:${PYTHONPATH:-}"

/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl run \
  --by <user> --desc "M3 urgent policy test" -- \
  /var/tmp/hitsz_miaozhang_1/agent_serving_rt/envs/thunderagent/bin/python \
  /var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/repos/agent_serving_benchmark/scripts/run_multi_engine_scenario_replay.py \
  --user <user> \
  --engine {vllm|sglang|lmdeploy|trtllm} \
  --replay-mode {replay_non_moe|replay_moe} \
  [--tool-exec-mode {simulated|live}] \
  [--prompt-replay-mode {live|override}] \
  [--live-grade] \
  [--tac-shared-mode {live|simulated_fallback}] \
  [--run-swe-baseline-pytest] \
  [--prepare-workers 4] \
  --arrivals-csv /XYAIFS00/.../frozen_arrivals/v1_m0_m6/M3_urgent.csv \
  --policy policies.example_policy:ExamplePolicy \
  --policy-config '{"max_concurrent_requests": 12, "urgent_priority_weight": 3.0}' \
  [--max-num-seqs 48] \
  [--max-num-batched-tokens 8192] \
  [--gpu-memory-utilization 0.90] \
  [--extra-engine-arg=--chunked-prefill-size=8192] \
  [--keep-raw-traces] \
  [--gpu <gpu_idx> | --gpus 0,1,2,3,4,5,6,7 --tp-size 8] \
  [--model-path <path> --model-id <id>] [--engram-in-hbm] \
  --shm-work-dir /dev/shm/r_<user>_<tag>_g<gpu_idx> \
  --replay-model qwen3.6 \
  --replay-category policies \
  --replay-exp <exp_slug> \
  [--replay-scenario-subdir M3] \
  [--aux-bucket {warmup|calib|failed|jit_contaminated|archived}] \
  --run-id <run_id> \
  [--strict-storage-layout]
```
- **Scheme A 结构化导出与路径防污染护栏（100% 向下兼容 `--export-dir`）**：
  - 传入 `--replay-category` + `--replay-exp`（可选 `--replay-model`、`--replay-scenario-subdir`、`--run-id`、`--aux-bucket`、`--replays-root`）自动构造规范 `export_dir` 与默认 `out_json = export_dir/cli_result.json`；禁止将 `--export-dir` 与上述结构化参数混用（直接抛 `ValueError`）。
  - 当传入托管目录（`agent_serving/` 下）内的非规范 `--export-dir`（如 `workspaces/`、`campaigns/` 或非法 `replays/` 路径）时，默认在 `stderr` 打印 `[WARN][storage-layout]` 并在 `run-config.json` & `multi-engine-replay-summary.json` 中记录 `"storage_layout"` 溯源字段；启用 `--strict-storage-layout` 或 `BENCH_STRICT_STORAGE_LAYOUT=1` 时于启动引擎前立即抛 `ValueError` 拦截；对 `/tmp`、`/dev/shm` 与单测临时目录严格零告警静默放行。
- **双模工具与提示词回放契约**：默认 `--tool-exec-mode simulated`（`--prompt-replay-mode override`）保持 100% 向后兼容；启用 **`--tool-exec-mode live`** 后由 6 大家族真实 `BenchmarkPlugin` 真实调用工具并等待真实返回，默认 `--prompt-replay-mode live`（真实工具返回的 `actual_X` 直接进入 GPU Prefill，Decode Token `Y` 与 40 层 Decode MoE 通过 Decode 重锚定 100% 零漂移零回退锁定；也可显式传 `--prompt-replay-mode override` 切回 GPU 调度前 `exp_X` 覆写）；默认跳过耗时 `SWE` `baseline_pytest`、启用任务完赛即时 `rolling_cleanup` 并复用录制 `grade_result`（传 `--live-grade` 执行真实 Stage 3 离线评测）；`--tac-shared-mode {live|simulated_fallback}` 可控制单实例 `tac_shared`（GitLab/Plane）策略。
- **外部 CSV 伴生元数据自动继承**：传入 `--arrivals-csv /path/to/X.csv` 时自动检索同目录 `<stem>_meta.json` 或 `arrivals_meta.json`，读取 `scenario / rate_per_min / batch_mode / warmup_s / scored_s / guard_s` 作为默认值（显式传入的 CLI 参数优先级更高）。
- **血统与可复现溯源落盘**：每次运行自动在 `run-config.json` 与 `multi-engine-replay-summary.json` 中写入 `user`、`arrivals_sha256`、`policy_config`、`extra_engine_args`、`git_provenance` 及 `storage_layout`。
- **标准与微观流水导出**：默认导出 `arrivals.csv`、`arrivals_meta.json`、`benchmark-tasks.csv`、`slo-evaluation.json`、`bottleneck-analysis.json`、`data-path-audit.json`、`multi-engine-replay-summary.json`、`monitor_window.json`、`SUMMARY.md`、`SWEEP_REPORT.md`、`waveform.html`、`run-{config,device,start,end}.json`、`metrics-{initial,final}.prom`；开启 `--keep-raw-traces` 时额外导出 `gpu-worker-steps.jsonl`、`gateway-requests.jsonl` 等原始事件流供离线自定义指标分析。
- **Qwen4-35B-A3B（单卡 A800 + `vLLM 0.35` 隔离环境）平行轨道轨迹采集入口**：`scripts/collect_qwen4_solo.py`（支持 `--phase {smoke6|smoke7|sample50|non_tac|tac_isolated|tac_shared|tac_all|all}`、`--families`、`--slugs`、`--shard-index/--num-shards` 多节点并行分片、`--export-only`、`--freeze`）。
- **DeepSeek-V4.1-Flash（`8×H100 TP=8`）646 题断点续录入口**：`scripts/collect_dsv41_646_solo.py`（支持 `--phase {smoke7|non_tac|tac_isolated|tac_shared|tac_all|all}`、`--dry-run`、常驻引擎免重载 `/reset_prefix_cache` 跨题清缓存、崩溃自动重启及 `--freeze`）。

---

### 真实工具回放硬口径与两级筛选定稿契约（`v2` · `2026-12-09` 固化）
- **在线回放硬红线**：不要求每题含工具调用、不要求单题 Pass（Stage 2 在线执行与 Stage 3 离线正确性评分彻底解耦，`Tier F_valid` 平等纳入），严禁外网依赖与环境报错；**凡存在工具调用者，必须在真实工具执行、纯 `live` 模式、不脱敏任何 `stdout/stderr`、不改写工具响应、不伪造执行、不启用 `--prompt-replay-mode override` 绕过的前提下，于重跑与并发负载下满足每轮 Prompt Token 数完全一致（`len_delta == 0`）**，仅允许纯运行期确定性加固（固定 PRNG/哈希/时钟、调用官方客户端 ID 参数及 `SWE` 单核 `taskset` 绑定）；`solo ≤ 200s` 等场景时长门槛统一归口至 `scenario_v2.py`（不得作为题库准入硬剔条件）。
- **两级筛选统一规则（逻辑自洽优先于采集时间）**：
  1. **一级筛选（物理与官方硬边界 → 完整合规母池）**：仅按外网/socket、跨题或并发=1 共享锁、墙钟耦合多 Agent 轮询、服务端强制随机 ID、上游缺失环境/物理超限或官方轨道边界剔除（零手工黑名单、零删域/删仓）→ `BFCL 4,441`（`800` MT + `3,641` ST）、`HotpotQA 7,405`、`SAB 101`、`SWE 286`、`TAC-Isolated 52`、`Tau 375`（官方 4 域 `Retail 114 + Airline 50 + Telecom base 114 + Banking[grep_only] 97`）。
  2. **二级筛选（面向 `M0–M6` 各 50 套平行到达表的无偏定容）**：凡一级轨道规模 **`N ≤ 1,000`** 一律 **100% 全量保留**；凡 **`N > 1,000`**（`HotpotQA 7,405`、`BFCL-ST 3,641`）统一按公开固定种子 **`SEED = 20261209`** 执行**精确 `10.0%` 等权比例分层抽样**（`HotpotQA 740`、`BFCL-ST 364`）→ 三模型统一清单 **`2,718` 题**。
- **权威统一清单路径**：`/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/curated_roster_v2/`（含 `UNIFIED_MASTER_TASK_LIST.md`、`unified_master_roster_v2.{csv,json}`、`excluded_tasks_manifest_v2.csv`、`by_family/*.txt` 及 `SHA256SUMS.txt`）。

---

## 3. L1 只读底座、L2 个人脚本区与 Scheme A 回放数据区三层物理边界规范

1. **L1 全量物理只读基础设施层（内核权限硬隔离）**：
   - 8 台 A800 节点 L1 代码与静态配置（`bench/`、`scripts/`、`tests/`、`data/`、`external_glue/` 及根目录 `CODEBASE.md / AGENTS.md / CLAUDE.md / README.md / SPEC.md / pyproject.toml / .gitignore`）、黄金轨迹库（`trajectories_v034_qwen36_64k/`、`new_trajectories_v034_qwen36_64k/`、`trajectories_v035_qwen4_64k/`）与全员基准到达流（`frozen_arrivals/v1_m0_m6/`）均已施加 **`chmod -R a-w` 物理只读保护**，任何未持有 `EDIT.lock` 的脚本或 AI 会话直接改写底座均会被内核 `Permission denied` 拦截。
2. **L2 个人开发与脚本区 `workspaces/<person>/`（严禁存放新回放结果）**：
   - 严格用于存放个人自定义 `SchedulerPolicy`、到达流生成脚本、调参 Sweep 编排脚本与探索原型（可通过 `benchctl init-ws <user>` 初始化，不创建 `results/`）；禁止向 `workspaces/` 导出新回放数据（`benchctl audit-paths --strict` 会拦截 `>= 2026-12-16T00:00:00Z` 的新增 workspace 回放泄漏）。
3. **L2 权威回放数据区 `replays/`（Scheme A 统一三层实验根）**：
   - **唯一规范路径**：`replays/<model>/<category>/<experiment>/`（`<category>` 严格限定 `baseline | stress | ablations | policies`；目录名严格小写 ASCII slug，严禁中文、逗号、空格、`others` 等泛化桶）。
   - **标准内部结构**：`manifest.json`、`README.md`、`arrivals/[M0..M6/]`、`reports/`、`scripts/`（所有脚本以 `EXP_ROOT` 相对定位）、可选共享 `{monitors,logs,_aux}/`、以及 `<engine>/[M0..M6/]/{runs/<run_id>/, monitors/, waveforms/, _aux/{warmup,calib,failed,jit_contaminated,archived}/<run_id>/}` + `<engine>/logs/`。
   - **跨实验汇总与冷归档**：跨实验分析报告放入 `replays/analysis/`；废弃/替代实验归档至 `replays/_archive/`；全目录由 `benchctl replay-index` 自动生成 `replays/INDEX.md` 与 `replays/index.json`，由 `benchctl audit-paths --strict` 验收。
   - **历史旧区说明**：`campaigns/` 为历史过渡定稿目录，已由 `replays/` 取代；早期 `12-02` 至 `12-05` 过渡目录已收拢至只读 `_archive_historical_runs/`；旧野生脚本已冷封存至只读 `_deprecated_legacy_sealed/`（严禁解封或加入 `PYTHONPATH`）。

---

## 4. L1 代码级增量变更台账（Code-Level Changelog）

| 日期 | Commit | 修改范围 | 核心变更与接口契约说明 |
| :--- | :---: | :--- | :--- |
| `2026-12-18` | **a800-audit-fix** | `bench/{contracts,model_profile}.py`<br>`bench/gateway/{server,qwen3_normalizer}.py`<br>`bench/harness/{evaluator,engine_manager,lock_guard,waveform_ext}.py`<br>`bench/harness/adapters/{base,sglang,lmdeploy,trtllm}_adapter.py`<br>`bench/probes/{moe_probe_core,vllm_waveform_v3/*,*_shim/*}.py`<br>`bench/replay/{gateway_router,live_tool_plugin,orchestrator,scenario_v2,storage_layout,trajectory_loader}.py`<br>`bench/plugins/{bfcl,hotpotqa,swe,tau,_tac_inventory,_tac_services}.py`<br>`external_glue/{sab/runner,waveform/service_metrics}.py`<br>`scripts/{env_nscc,mount_tac_seeds}.sh`, `scripts/{collect_*,run_*,gate_v2_k3_determinism,analyze_solo_consistency_4engines}.py`<br>`tests/test_{audit_hardening,gateway_plugins_fixes,probe_and_adapter_fixes}.py`（新增）及回归更新<br>`AGENTS.md`, `CODEBASE.md`<br>共享运维：`bin/{benchctl,sync_bench_repo.sh}`, `packages/{lib/,mount_multi_engine.sh,bootstrap_node.sh}`, `monitor/node_guard.sh` | **A800 全链路审计修复与三方对抗复核闭环（不动 H100 `feat/h100-dsv41` 与 `nscc4`）**：① **审计链与门禁加固（P0-01/02/03/05/06/10）**：新增 `audit_single_task_traces()` 并移除全部 5 处 L1（含 `run_tac_175_qwen.py:421`）硬编码 `audit_passed=True`；`evaluator.py` 禁空集相等、禁非 vLLM 静默降级 `3-way`、分离 `completed` ID 回填并计数、补齐 `SPEC.md:34` 8 条时序校验（含可选 `streaming_teardown_tolerance_ns=0`）、移除 `or len(incomplete_requests) > 0` 无条件豁免、计入 `task_start_hold_ns`（避免错误任务重复计数）并兼容 `None` TTFT/ITL；`validate_replay_audits()` 先载入 Router 统计并校验请求/输出覆盖、`replay_moe_steps`、未匹配/未消费轮次与 `replay_moe_total_tokens` 分母（`trtllm` 默认回退上限归 `0.0`），`finally` 导出失败时保留 `shm_work_dir` 并重抛；`trajectory_loader.py` 按 `dag_rids` 计算 `moe_total_dense_rows`、记录 `turn_moe_valid_lens` 与 `packaging_audit`；`service_metrics.py` 去除硬编码 `vllm:` 防止非 vLLM/懒 Counter 波形回退；`scenario_v2.py` 统一 `<=200s`、惰性建池、M6 前置抽样、支持 `all_solo_64k_summary.csv` 与 v2 BFCL 角色映射。② **四引擎与 MoE 探针（P0-07 / 异步竞态 / 公平性）**：`moe_probe_core.py` 与 `serving_batch_worker.py` 落地 CUDA Graph 无分支 `_unmatched_mask_gpu`（含高水位缩容/空 `slices` 清零）与 4 槽 pinned ring + `torch.cuda.Event` 同步，消除每步阻塞分页 H2D 同步与录制态 WAR/RAW 竞态（Triton pack 核包入 `with torch.cuda.stream(st):`），跳过 `replay_non_moe` 180 MiB 缓冲分配，区分 `speculative_overrun_tokens`（单步 post-EOS）与真实 `output_overrun_tokens`；`serving_probe.py:194` 放行 `x-branch-idx` 并在 `await send` 前记录 `server_end_ns`；6 处 `clamp_replay_max_tokens` 改为 `max(0, ...)`；`sglang_shim` 增加 Qwen4 `LANGUAGE_MODEL_ONLY_ARCHITECTURES` 与动态 `eff_padded`（含 decode/prefill CG 同步）；`lmdeploy_shim` 跳过已准入 `.tolist()` 并清理 `sid` 映射、`/__bench_reset_cache` 无 `block_trie` 返回 500、`--tp` 透传；`trtllm_shim` 合并延迟 `_copy_to_host` 并在 `update_requests` 后置越界审计；`model_profile.py` 启用 Qwen4 `sglang` 与 `has_ple`；`engine_manager.py` `values_from_metrics(..., engine=None)` 显式路由并保留 `mamba_cache_{gib,slots}`；全 4 引擎 `OMP_NUM_THREADS` 限幅 `min(4, cpu_count)`。③ **网关、路由、插件与存储治理（P0-09 / P1-04/05/07）**：`server.py` 非流式 `TTFT/ITL` 改为 `None`（`metrics_source="gateway_wire_unavailable"`）、`[DONE]` yield 前打点 `server_end_ns/gateway_end_ns`、写 `gateway_admitted_ns`、`/v1/chat/completions` 与 `/tokenize` 递归扫描非 `messages/tools` 键、`_abort_cleanup` 补写线迹；`qwen3_normalizer.py` 修复 `TAIL`/`MID`/`<tool_*` 及短于 6 字符 `<tool_call>` 跨块切分；`gateway_router.py` 规范化 `reasoning`/`reasoning_content`/`index`/`arguments` 与空 `tool_calls`、空请求返回 `None`、Tier 3/4 分支隔离；`swe_plugin.py` 修复 `max(64, ...)` 64K 溢出并排空 SSE 至 EOF；`sab/runner.py` 截断对齐 UTF-8 边界；`contracts.py` 提供 `safe_is_dir`/`safe_is_file` 实现 60/60 `bench.*` 裸 Shell 安全导入；`gate_v2_k3_determinism.py` 拒绝 `--k-runs < 1` 并失败返回非零；`lock_guard.py` 更新为 8 台现役 A800 映射并校验 `LOCK_POD_HOST`（暂不动 H100）；`storage_layout.py` 统计嵌套 `_aux` 叶子并告警。④ **运维与凭证脱敏**：`packages/lib/` 独立打包 `libzstd.so*` 解耦 `~/miniforge3/lib`；`benchctl` `status` 严格只读防误删新活锁、原子 `mv` reclaim、闭合 `edit-lock`/`run` TOCTOU、显示 `vllm-qwen4`/`sglang-qwen4` 与 `~` 余量；`monitor/node_guard.sh` 降频 60s、移除 `nvidia-smi` 轮询、日志轮转并增 `~` 告警；`AGENTS.md` 脱敏全部明文代理 Token 并同步本机/L1/共享盘。 |
| `2026-12-17` | **`55e41c7`** | `bench/harness/adapters/{base,sglang_adapter,lmdeploy_adapter,trtllm_adapter}.py`<br>`bench/harness/{evaluator,waveform_ext}.py`<br>`bench/probes/moe_probe_core.py`<br>`bench/replay/orchestrator.py`<br>`tests/test_multi_engine_base.py`<br>`tests/test_deepseek_v41_migration.py`<br>`CODEBASE.md` | **修复 SGLang/LMDeploy 抢占指标假 `0.0`、SGLang 懒 Counter 差分丢失与原始快照缺失**：① `sglang_adapter.py` 映射累计 Counter `sglang:num_retracted_requests_total`（回退 `num_retracted_reqs_total`）至 `num_preemptions_total`（不误用瞬时 Gauge `num_retracted_reqs`），同步映射 `num_retracted_{input,output}_tokens_total` 与 `full/mamba/swa` 使用率，过滤 `_bucket`/`_created` 及 `priority="<int>"` 队列细分行防双计，移除无条件 `setdefault("num_preemptions_total", 0.0)`；② `lmdeploy_adapter.py` 移除无条件 `setdefault("num_preemptions_total", 0.0)`（上游 `0.18.0` 未暴露抢占 Prometheus 指标），仅在显式出现时透传；③ `EngineCapabilities` 新增 `has_preemption_counter` 与 `has_worker_preemption_events`（`vllm=T/T`、`sglang=T/F`、`lmdeploy=F/F`、`trtllm=F/F`），`evaluator.py` 据此对未埋点引擎的 `worker_scheduling_events.{preempted,resumed}_req_ids_reported` 输出 `null` 而非虚假 `0`；④ 新增 `compute_prometheus_deltas()` 并在 `evaluator.py` / `waveform_ext.py` 启用，对懒初始化 `*_total` Counter 缺省初值按 `0.0` 计算（修复 SGLang 5 个 token/请求 Counter 及首次回撤 Counter 被静默丢弃），同时 `waveform_ext.py` 对不支持引擎显示 `None` / `抢占 N/A(未采集)` 并兼容懒启动采样序列；⑤ `export_replay_artifacts()` 默认导出 `metrics-initial.prom` 与 `metrics-final.prom`（约 `60 KB`/份）以便后续复核；⑥ 在 `tests/test_multi_engine_base.py` 补齐回归单测，并在 `tests/test_deepseek_v41_migration.py` 补齐未挂载 `sglang` 时的 `SGLANG_PYTHON` mock 护栏（对齐 `d3493c0`）。 |
| `2026-12-16` | **`991cff3`** | `bench/replay/storage_layout.py`<br>`tests/test_storage_layout.py`<br>`CODEBASE.md` | **修复 Gate 2 复核发现的 `replay-index` 统计与裸 Shell 单测隔离问题（并同步 `h100` `feat/h100-dsv41`）**：① `zero_output_drift_count` 兼容非布尔整数 `0` 与真实 JSON 空列表 `[]`（同时在顶层 `index.json` 输出 `total_zero_output_drift` / `total_zero_moe_fallback`），使全量 `1,004/1,004` 正式跑次零漂移计数精确归位；② `reports/` 扫描扩展支持 1 级引擎子目录（如 `reports/{vllm,sglang}/*.{md,csv}`），完整索引 `m3_stress` 与 `m7_basic` 报告；③ `test_storage_layout.py` 补齐列表/布尔/嵌套报告回归断言并 mock `apply_nonintrusive_64k_runtime_patches` 实现无 `env_nscc.sh` 裸 Shell 100% 通过。 |
| `2026-12-16` | **`d3493c0`** | `bench/replay/storage_layout.py`<br>`bench/replay/__init__.py`<br>`bench/replay/orchestrator.py`<br>`scripts/run_multi_engine_scenario_replay.py`<br>`tests/test_storage_layout.py`<br>`tests/test_deepseek_v41_migration.py`<br>`CODEBASE.md`, `AGENTS.md`, `CLAUDE.md`<br>`bin/{benchctl,sync_bench_repo.sh}`<br>`packages/warm_jit_cache_a800_sm80.tar.gz` | **落地 Scheme A 统一回放存储标准化底座、CLI 结构化参数与 `benchctl` 治理命令**：① 新增纯 stdlib、零顶层 `bench.*` 导入的 `bench/replay/storage_layout.py`（`~25ms` 直跑 `status-line` 保障 `benchctl status <= 0.50s`），固化统一 3 层语法 `replays/<model>/<category>/<experiment>/<engine>/[M0..M6/]{runs,_aux}/<run_id>`、全 7 模型别名归一化（`qwen3.8` 先于 `qwen4`、`dsv41` 先于 `dsv4`）、5 类 `_aux` 桶（含 `archived`）、目录级 `is_dir(follow_symlinks=False)` 扫描（自动忽略 `runs/` 内 `live_batch_progress*.json`）、`<exp>/_aux/` 豁免及按单文件 `mtime` 隔离历史 workspace（`WORKSPACES_LEGACY_CUTOFF_UTC = 2026-12-16T00:00:00Z`）与新增泄漏；② 在 `scripts/run_multi_engine_scenario_replay.py` 新增可选结构化参数（`--replays-root`/`--replay-model`/`--replay-category`/`--replay-exp`/`--replay-scenario-subdir`/`--run-id`/`--aux-bucket`/`--strict-storage-layout`），严禁 `--export-dir` 与结构化参数混用、支持 `--arrivals-csv` 无 `--scenario` 时自动继承伴生元数据场景名、优先识别显式覆写的 `--model-path`/`--model-id` 并拦截冲突，在 `orchestrator.py` 将 `storage_layout` 溯源写入 `run-config.json` 与 `multi-engine-replay-summary.json`（`/tmp` 与 `/dev/shm` 零告警）；③ 新增 `tests/test_storage_layout.py` 全量单测并修复 `tests/test_deepseek_v41_migration.py` 在未挂载 `trtllm`/`lmdeploy` 单卡节点上的 2 处 mock 护栏；④ 提升共享 JIT 缓存至 `packages/warm_jit_cache_a800_sm80.tar.gz`，升级 `bin/benchctl`（新增 `init-replay` / `replay-index` / `audit-paths`、`status` 集成 `[Replays]` 与 v2 只读徽章、`init-ws` 去 `results/` 并改用 Scheme A 参数、修正 8 节点文案）并同步至 `h100`（`feat/h100-dsv41`）。 |
| `2026-12-16` | **`1688e51`** | `bench/plugins/tau_plugin.py`<br>`tests/test_v2_determinism_and_domains.py`<br>`CODEBASE.md` | **回移 `TauPlugin` 离线判分全套修复（对齐 `f777882` + `17e5ce3`）**：① `_TAU_OFFLINE_GRADE` 补齐 `import os` 与 `DOMAIN = CONFIG['domain'] or os.environ['TAU_DOMAIN']`，在 `TauPlugin.grade()` 注入 `TAU_DOMAIN` 环境变量与配置字段；② `banking_knowledge` 离线判分显式注入 `eval_env_kwargs['retrieval_variant'] = 'grep_only'` 及确定性 `GrepRetriever` 排序（消除 `rank_bm25` 依赖）；③ `telecom` 隔离 `_TelecomUuidProxy` 防止 `strict_replay=True` PRNG 失步；④ `retail_nl40` 传入未变异 `task` 给 `_build_eval_env_kwargs`；⑤ 异常时回显 `grade.log` 尾部 1500 字符堆栈并补齐回归单测。 |
| `2026-12-15` | **`0038912`** | `external_glue/swe/swe_chroot_exec.py`<br>`bench/plugins/swe_plugin.py`<br>`scripts/gate_v2_k3_determinism.py`<br>`tests/test_v2_determinism_and_domains.py`<br>`CODEBASE.md` | **回移 SWE Git 时钟/matplotlib 字体缓存预热并修复 `K=3` 门禁 Qwen4 分词契约**：① 在 `swe_chroot_exec.py` 补齐 `GIT_AUTHOR_DATE` / `GIT_COMMITTER_DATE`（`1767225600 +0000`）与 `GIT_*_NAME/EMAIL`（对齐 `f777882`，消除 `git stash`/`git commit` 随机时间戳与短 SHA 分词漂移），并显式设置 `/etc/swe_det_hook` `0755/0644` 权限；② 在 `swe_plugin.py:do_prepare()` 对含 `matplotlib` 的镜像预热 `matplotlib.font_manager.fontManager` 字体缓存（消除 5s 定时器触发的 `+15` token 漂移）；③ 将 `scripts/gate_v2_k3_determinism.py:count_prompt_tokens()` 改为 `apply_chat_template(..., tokenize=True)` 并兼容 `BatchEncoding`/字典/`list[int]` 返回值，严格遵守 Qwen4 分段防注入分词契约并保持 Qwen3.6 零漂移；④ 补齐回归单测。 |
| `2026-12-10` | **`dfc4a28`** | `scripts/gate_v2_k3_determinism.py`<br>`tests/test_v2_determinism_and_domains.py`<br>`CODEBASE.md` | **升级纯 CPU `K=3` 确定性复测门禁为真实插件直连零 GPU 架构并登记冻结 `Qwen3.6 v2` 全谱系轨迹库**：① 修复 `gate_v2_k3_determinism.py` 的 `atomic_write_json` 导入、`BatchEncoding` 长度解包及 `SAB` 完整 `Revision` 提示模板，升级为内嵌零 GPU Mock OpenAI 网关驱动真实 `plugin.prepare/run_online/cleanup`；② 新增 `test_gate_v2_k3_determinism_import_and_token_counting` 回归单测；③ 正式登记已只读冻结的 `new_trajectories_v034_qwen36_64k/`（`2,717/2,717` 录满、`2,626` 认证入池含 `352` 题 `K=3` 实测 + `2,274` 题离线豁免）。 |
| `2026-12-09` | **`c73d864`** | `bench/contracts.py`<br>`bench/gateway/server.py`<br>`bench/replay/{gateway_router,roster_646,trajectory_loader}.py`<br>`bench/plugins/{bfcl,hotpotqa,sab,swe,tau,_tac_*}.py`<br>`external_glue/{hotpotqa,sab,swe,tac}/...`<br>`scripts/gate_v2_k3_determinism.py`<br>`tests/test_v2_determinism_and_domains.py` | **合入 `v2` 六大家族零脱敏确定性加固、官方多域与纯 CPU `K=3` 复测门禁（0 行 stdout 脱敏 / 0 行响应改写 / 零 H100 探针污染）**：涵盖 `BFCL`/`HotpotQA`/`SAB`/`SWE`/`TAC`/`Tau` 六家族运行期确定性加固、`scripts/gate_v2_k3_determinism.py` 及 8 项回归单测（全量 L1 单测 **185/185** 通过）。 |
| `2026-12-09` | **`a797415`** | `bench/probes/vllm_waveform_v3/serving_batch_worker.py`<br>`bench/probes/moe_probe_core.py`<br>`tests/test_live_prompt_moe_replay.py` | **修复 KV 抢占恢复（Preemption-Resume）时探针回放校验游标 `_replay_y_cursor` 被重置与 Prompt 重复计数缺陷**（全量 L1 单测 **177/177** 通过）。 |
| `2026-12-09` | **`3717c73`** | `external_glue/bfcl/adapter.py`<br>`tests/test_live_tool_plugins_hardening.py` | **上调 `BFCL` HTTP 客户端默认超时 `180s→600s` 并默认禁用重试以适配重度 KV 拥塞回放**（全量 L1 单测 **175/175** 通过）。 |
| `2026-12-09` | **`6cedfab`** | `bench/replay/{gateway_router,live_tool_plugin,orchestrator,trajectory_loader,__init__}.py`<br>`bench/gateway/server.py`<br>`bench/probes/{moe_probe_core,vllm_waveform_v3/*,*_shim/*}`<br>`bench/harness/{engine_manager,adapters/base}.py`<br>`bench/plugins/{hotpotqa_plugin,swe_plugin,_tac_services}.py`<br>`external_glue/tac/worker_bundle/plane_tools.py`<br>`scripts/{run_multi_engine_scenario_replay.py,mount_tac_seeds.sh}`<br>`tests/test_{gateway_replay_router,live_prompt_moe_replay,live_tool_plugins_hardening,live_tool_replay_orchestrator}.py` | **新增真实工具调用与真实返回回放模式（`--tool-exec-mode live`），全面保留四引擎 Token 级与 40 层 MoE 级回放（原 `simulated` 100% 向后兼容）**：含 `GatewayReplayRouter` 4 级路由、`MOE_PROMPT_REPLAY_MODE={live,override}` + Decode 重锚定 40 层 MoE 探针、六家族真实工具加固与 `PlaneReplayUuidRewriter`、`LiveToolReplayPluginWrapper` 与 4-way 审计（全量 L1 **174/174** 通过）。 |
| `2026-12-08` | **`09bc32a`** | `bench/plugins/swe_plugin.py`<br>`external_glue/swe/swe_chroot_exec.py`<br>`tests/test_swe_container_semantics.py` | **修复 `SWEPlugin` rootless `proot` 虚拟文件系统挂载与 `git reset` 覆盖 `swebench` `pre_install`**：双阶段认证 `SWE-bench_Lite` **`286 / 300 = 95.3%`** 可运行。 |
| `2026-12-08` | **`4726d12`** | `bench/harness/adapters/sglang_adapter.py`<br>`tests/test_multi_engine_base.py` | **上调 SGLang 默认 `--mem-fraction-static` 至 `0.94` 并修正 `K+V` / Mamba 容量日志解析**。 |
| `2026-12-08` | **`2acb45c`** | `scripts/collect_qwen4_solo.py`<br>`tests/test_qwen4_migration.py` | **修复 `collect_qwen4_solo.py` Stage 3 离线裁判异常丢弃有效 Stage 2 轨迹的缺陷并新增 `--slugs` 精准过滤**。 |
| `2026-12-07` | **`e3452ed`** | `bench/plugins/_tac_shared.py`<br>`tests/test_tac_plugin.py` | **修复 `tac_shared` 在 L1 全量只读下的 `shutil.copy2` 权限穿透 Bug**。 |
| `2026-12-07` | **`676578e`**<br>(`6571a62`) | `bench/model_profile.py`, `bench/harness/*`, `scripts/collect_qwen4_solo.py`, `tests/test_qwen4_migration.py`, `packages/mount_multi_engine.sh` | **Qwen4-35B-A3B 平行轨道接入（`vLLM 0.35` 隔离覆盖层 `vllm-qwen4`）**。 |
| `2026-12-06` | **`0f04519`** | `bench/model_profile.py`, `bench/gateway/*`, `bench/harness/*`, `bench/probes/*`, `bench/replay/*`, `scripts/collect_dsv41_646_solo.py`, `tests/test_deepseek_v41_migration.py` | **Stage A：DeepSeek-V4.1-Flash（`8×H100 TP=8`）三引擎全链路就绪改造（`Qwen3.6` 零回归）**。 |
| `2026-12-06` | **`c142188`** | `bench/probes/vllm_runtime.py`, `bench/harness/{lock_guard,engine_manager}.py`, `AGENTS.md`, `CLAUDE.md`, `tests/test_l2_scriptable_contracts.py`, `bin/{benchctl,sync_bench_repo.sh}` | **全面闭环修复 9 项工程审计缺陷**：`lock_guard` 硬校验、`vllm_runtime` 只读重入、跨工具 `AGENTS.md`/`CLAUDE.md`、`CODEBASE.md sha256` 信标及全量 L1 `chmod a-w`。 |
| `2026-12-06` | `e8c2358`<br>(`8893d9f`) | `bench/replay/{orchestrator,scenario_v2,__init__}.py`, `bench/gateway/{policy,cli}.py`, `scripts/run_multi_engine_scenario_replay.py`, `bin/{benchctl,sync_bench_repo.sh}` | **多人协作 L1/L2 彻底解耦与零开销静态锁落地**。 |
| `2026-12-06` | `2010c08` / `c03b0c5` / `552d214` | `bench/replay/*`, `bench/probes/*`, `scripts/*` | **跨节点四引擎全面对齐、L1/L2 收口与 79 题四引擎一致性评测**。 |
| `2026-12-05` | `c604398` | `bench/harness/adapters/*`, `bench/probes/*_shim/*`, `scripts/run_multi_engine_scenario_replay.py` | 完成四套推理引擎 `64k` 在线执行、`record_solo`、`replay_non_moe` 与 40 层 `replay_moe` 全链路适配。 |
| `2026-12-04` | `5b5b795` | `data/solo_profiles_*` | 完成 `vLLM 0.34.0` 下六大家族冷缓存 Solo 基准标定数据更新。 |

---

## 5. L2 实验进展与共享只读资产台账（Shared Asset & Replay Ledger）

> 新对话执行实验前请先运行 `benchctl status` 核对 `CODEBASE.md sha256` 与节点锁状态；个人开发脚本放入 `workspaces/<person>/`，所有回放数据按 Scheme A 统一放入 `replays/<model>/<category>/<experiment>/` 并由 `benchctl replay-index` 维护目录 `replays/INDEX.md`。

| 共享盘相对路径（位于 `.../agent_serving/`） | 类型 | 权限 | 状态与关键结论摘要 | 本机归档映射 |
| :--- | :---: | :---: | :--- | :--- |
| `replays/`（含 `INDEX.md` & `index.json`） | **权威回放数据根目录（Scheme A）** | `WRITABLE` | **全员唯一标准回放产物根目录**：统一三层结构 `replays/<model>/<category>/<experiment>/<engine>/[M0..M6/]{runs,_aux,monitors,waveforms}` + `analysis/` + `_archive/`；截至 `2026-12-18` 共 `27` 规范实验 / `1,415` 正式跑次 / `276` 辅助叶子（含嵌套 `_aux`）；通过 `benchctl init-replay` 创建、`benchctl replay-index` 刷新目录、`benchctl audit-paths --strict` 验收 | — |
| `packages/lib/` & `packages/zstd` | 独立 `zstd` 运行库 | `WRITABLE` | **`2026-12-18` 解耦自 `~/miniforge3/lib`**：内置 `libzstd.so*`（`1.5.7`）、`libz`、`liblzma`、`liblz4`，避免清理 `~` 时中断同步/挂载脚本 | — |
| `packages/warm_jit_cache_a800_sm80.tar.gz` | 共享 SGLang/vLLM JIT 缓存包 | `WRITABLE` | **提升自 `workspaces/m5_real_cpu_sglang/`（`22.09 MiB`，`SHA256=01a31b8a...`，已含 `flashinfer 0.7.3/0.7.4` `sm_80` `sampling.so`）**：供所有 A800 (`sm_80`) 回放 worker 统一冷启动预热复用 | — |
| `monitor/node_guard.sh` | A800 节点安全守护 | `WRITABLE` | **常驻 `nscc2`**：每 `60s` 巡检 8 台 A800 宿主机磁盘、内存、`/dev/shm`、OOM 与共享 `~` 余量（`<5G` 告警），**不做 `nvidia-smi` 轮询**，支持 `>10MB` 日志轮转与 `GUARD_DISABLE_ACTIONS` | — |
| `trajectories_v034_qwen36_64k/` | Qwen3.6 v1 黄金轨迹库 | **`READONLY`**<br>(`SHA256SUMS`) | **冻结权威源（646 题）**：`vLLM 0.34.0` + `Qwen3.6-35B-A3B`（`64k`）646 题全量录制（`meta_tokens/` + 40 层 `moe_sidecar/` + `SHA256SUMS` 1,275 项校验；`617` 可回放） | `data/solo_646_64k_20261205/` |
| `new_trajectories_v034_qwen36_64k/` | **Qwen3.6 v2 黄金轨迹库** | **`READONLY`**<br>(`SHA256SUMS`) | **冻结权威源（`2026-12-16` 重判分更新）**：`vLLM 0.34.0` + `Qwen3.6-35B-A3B`（`64k`）`v2` 全谱系录制（`2,717/2,717` 录满、`2,712` 可回放；冻结通过 `1,389/2,691 = 51.62%` 条件 / `51.22%` 保守，仅 `21` 异常；认证入池 `2,626` = **`352/438` `K=3` 实测 + `2,274` 离线豁免**；`SHA256SUMS` `8,234` 项 + `chmod -R a-w`） | `data/solo_v2_qwen36_64k_20261210/`（旧版待刷新） |
| `trajectories_v035_qwen4_64k/` | **Qwen4 v2 黄金轨迹库** | **`READONLY`**<br>(`SHA256SUMS`) | **冻结权威源（`2026-12-16` 原地替换 v1）**：`vLLM 0.35`（`vllm-qwen4`）+ `Qwen4-35B-A3B`（`64k`）`v2` 全谱系录制（`2,710` 题、`2,705` 可回放，`1,408/2,695 = 52.24%` 条件；认证入池 `2,582` = **`307/430` `K=3` 实测 + `2,275` 离线豁免**；`SHA256SUMS` `8,298` 项 + `chmod -R a-w`） | — |
| `old_trajectories_v035_qwen4_64k/` | Qwen4 v1 归档轨迹库 | **`READONLY`**<br>(`SHA256SUMS`) | **历史 v1 归档（`2026-12-08`，`626` meta / `599` 可回放、`319/597 = 53.43%`、`SHA256SUMS` `1,921` 项）** | — |
| `trajectories_dsv41_h100_64k/` | DSV4.1 v1 轨迹库 | `WRITABLE` | **`DeepSeek-V4.1-Flash`（`8×H100 TP=8`、`64k`）v1 录制（`2026-12-08`）**：`607/646` 可回放（`382 S / 225 F_valid`；无 `SHA256SUMS`，待 H100 封存） | — |
| `trajectories_dsv41_h100_v2_64k/` | DSV4.1 v2 黄金轨迹库 | **`READONLY`**<br>(`SHA256SUMS`) | **`DeepSeek-V4.1-Flash`（`8×H100 TP=8`、`64k`）v2 冻结（`2026-12-16`）**：`2,715` 题、`2,689` 可回放（`1,603/2,682 = 59.77%`）；认证入池 `2,560`（`285/414` `K=3` 实测 + `2,275` 离线豁免；`k3_gate` 列名为 `task_slug`）；`SHA256SUMS` `13,277` 项 | — |
| `trajectories_glm53_h100_v2_64k/` | GLM-5.3 v2 轨迹库 | `WRITABLE` | **`GLM-5.3-Flash`（H100、`64k`）v2 录制（`2,718` 题、`2,703` 可回放；未收尾、无 `k3_gate`/`SHA256SUMS`）；另有 `trajectories_glm53_h100_v2_64k_max_ablation/`（`2,646` 题、未判分）** | — |
| `curated_roster_v2/` | **v2 统一任务清单** | **`READONLY`**<br>(`SHA256SUMS`) | **三模型（`Qwen3.6`/`Qwen4`/`DSV4.1`）两级筛选定稿清单（`2026-12-09`，`SEED=20261209`，`2026-12-18` 加 `chmod -R a-w`）**：精确到题号的 **`2,718` 题**总表（`BFCL 1,164` + `HotpotQA 740` + `SAB 101` + `SWE 286` + `TAC 52 [43 交集]` + `Tau 375`）+ `138` 道显式硬排除明细 + `SHA256SUMS.txt`（`15/15` 校验通过） | `curated_roster_v2/` |
| `swe_expanded_assets/` | SWE 300 全量资产 | `WRITABLE` | **`SWE-bench_Lite` `300 / 300` 全量去重 OCI 镜像库（`75.42 GiB`）**：双阶段认证 **`286 / 300`（`95.3%`）可运行** | — |
| `frozen_arrivals/v1_m0_m6/` | 官方基准流 | **`READONLY`**<br>(`SHA256SUMS`) | **全员统一输入标尺**：基于 `scenario_v2`（`seed=42`）预生成的 `M0–M6` 共 14 套标准配置及伴生 `_meta.json` | — |
| `workspaces/` | **个人开发/脚本区** | `WRITABLE` | **严格仅存放个人策略、到达流生成与编排脚本**（`benchctl init-ws <user>` 初始化，严禁向此目录导出新回放结果） | — |
| `campaigns/` | 历史定稿区（已弃用） | `WRITABLE` | 历史过渡批次目录（含 `qwen4_sample50_v1`、`scenario_suite_m0_m6_staging`）；新实验一律纳入 `replays/` | — |
| `multi_engine_64k_acceptance_reports/` | 四引擎验收 | 归档基线 | 四引擎（`vLLM/SGLang/LMDeploy/TRT-LLM`）Gate 1–3 与 `M0` 并发回放全绿通过（`token_drift_mismatches = 0`） | `MULTI_ENGINE_64K_REPORT.md` |
| `solo_consistency_4engines/` | 四引擎单题基线 | 归档基线 | 79 题代表集 × 四引擎 × 双模式（`632` 跑次）100% 零漂移通过 | `SOLO_CONSISTENCY_4ENGINES_REPORT.md` |
| `replay_runs_M02456_v1/` + `replay_runs_M4v2/` + `replay_runs_M1_M3_v1/` | 单引擎场景基线 | 归档基线 | 早期 `vLLM 0.34.0` 单卡完成的 `M0–M6` 场景基线数据 | `replay/{M0..M6}/` |
| `_archive_historical_runs/` | 历史过渡归档 | **`READONLY`** | 已统一收拢早期 `12-02` 至 `12-05` 过渡目录 | — |
