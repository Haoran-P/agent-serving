# Agent 工作区连接与环境规范 (`CLAUDE.md` — 与 `AGENTS.md` 保持一致)

> 本文件供 Claude Code 等自动加载 `CLAUDE.md` 的 Agent 工具读取，核心规范与同目录 [AGENTS.md](./AGENTS.md) 完全一致。

## 1. 首轮必检（开工前并行执行，缺一不可）
1. 阅读本目录 [CODEBASE.md](./CODEBASE.md)（L1 核心代码契约、变更台账与 L2 实验进展）。
2. 执行远端 `<=0.5s` 全集群状态巡检：
   ```powershell
   ssh -o ConnectTimeout=10 -o BatchMode=yes nscc2 "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl status"
   ```
3. **版本同步校验**：比对 `benchctl status` 输出的远端 `CODEBASE.md sha256`（前 8 位）与本机 [CODEBASE.md](./CODEBASE.md) 哈希；若不一致，先从远端拉回最新 `CODEBASE.md` 对齐后再动手。

## 2. 节点隔离与防卡死红线
- **本项目专属现役节点（`8 × 单卡 A800` + `1 × 八卡 H100`，`2026-12-16` 更新）**：`nscc1`（`deeplearni-11121657`，1卡，远端 `benchctl` 节点名 `nscc`，经 `ssh-job-proxy` 走 `nscc2` 内网二跳）、`nscc2`（`deeplearni-114342`，1卡）、`nscc3`（`deeplearni-12122927`，1卡，替换已失效旧 4 卡 `210355`）、`nscc5`（`deeplearni-11121824`，1卡，经 `ssh-job-proxy` 走 `nscc2` 内网二跳）、`nscc6`（`deeplearni-14144424`，1卡，经 `ssh-job-proxy` 走 `nscc2` 内网二跳，接替已下线 `13104734`）、`nscc7`（`deeplearni-14125335`，1卡，接替已下线 `13104753`）、`nscc8`（`deeplearni-141255089v5`，1卡）、`nscc9`（`deeplearni-1415152`，1卡）、`h100`（`deeplearni-7162246`，8×H100，独立分支 `feat/h100-dsv41`）。本机一律 OpenSSH 直连，禁止绕行第三方中转机。
- **严禁触碰 `nscc4`（`deeplearni-4125031`，8卡）**：非本项目节点，严禁巡检、同步、清理或投递任何任务（代码层 `benchctl` 与 Python `lock_guard` 均已物理拦截）。
- **严禁无参 `df -h` / 严禁解引用 `~/HDD_POOL`、`~/Storage01` 等 `/XYFS02` 软链**：查空间必须显式指定路径（`df -h ~ /var/tmp /dev/shm /tmp`）。
- **防 Kubelet 驱逐（本地盘红线 `60 GiB`，安全线 `> 120 GiB`）**：回放工作目录一律放 `/dev/shm/r_<tag>_g<gpu>`，清理临时目录时严禁触碰 `/dev/shm/hitsz_miaozhang_1/`。

## 3. L1/L2 解耦、Scheme A 存储规范与零开销静态锁（运行期 `0.00% CPU`）
- **L1 只读底座**：8 台 A800 节点仓库内 `bench/`、`scripts/`、`tests/`、`data/`、`external_glue/` 及根目录文件平时均为 `chmod -R a-w` 物理只读；共享盘 `trajectories_v034_qwen36_64k/`、`new_trajectories_v034_qwen36_64k/`、`trajectories_v035_qwen4_64k/` 与 `frozen_arrivals/v1_m0_m6/` 亦为物理只读。
- **L2 个人脚本区 `workspaces/<person>/`（仅放代码/脚本，严禁输出回放数据）**：日常策略开发、到达流定制与编排脚本在 `.../agent_serving/workspaces/<user>/`（`benchctl init-ws <user>` 初始化）完成，零修改 L1。
- **L2 规范回放数据区 `replays/`（Scheme A 强制规范）**：
  - 统一路径：`.../agent_serving/replays/<model>/<category>/<experiment>/<engine>/[M0..M6/]{runs,_aux}/<run_id>/`（`<category>` ∈ `{baseline,stress,ablations,policies}`，小写 ASCII slug，严禁中文、逗号、空格、`others`）。
  - 优先用 `benchctl init-replay` 初始化实验目录、在回放 CLI 中传入 `--replay-model / --replay-category / --replay-exp / --run-id`（可选 `--aux-bucket` / `--strict-storage-layout`），完赛后执行 `benchctl replay-index` 与 `benchctl audit-paths --strict`。
  - 共享 SGLang A800 JIT 缓存统一引用 `.../agent_serving/packages/warm_jit_cache_a800_sm80.tar.gz`。
- **启动实验必须走 `benchctl run`（Python L1 层硬校验，禁止裸跑）**：
  ```bash
  /XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl run --by <user> --desc "..." -- <cmd...>
  ```
  - 严禁抢占已显示 `LOCKED` 或 `gpu > 0` 的节点，严禁多人同节点分卡混跑。
  - `EngineManager.start_engine()` 内置 `bench/harness/lock_guard.py`（`<1ms` 静态校验）：未持有对应节点 `NODE_<node>.lock` 或非锁进程后代将直接抛 `RuntimeError`。
- **修改 L1 基础设施必须走原子写锁闭环**（8 台 A800 全空闲时）：
  1. `benchctl edit-lock --by <user> --reason "..."`（自动先拉齐 HEAD，再仅解锁当前节点写权限）；
  2. 修改代码、补齐单测、更新 `CODEBASE.md` 并 `git commit`；
  3. `benchctl edit-publish --by <user>`（自动全量 `unittest` -> 推中央裸仓库 -> 同步全部 8 台 A800 节点 -> 恢复全量 `chmod a-w` -> 释放 `EDIT.lock`）；
  4. 将最新 `CODEBASE.md` 同步回本机。
- 详细节点连接与环境说明见 [AGENTS.md](./AGENTS.md) 与 [connection.md](./connection.md)。

## 4. 真实工具回放硬口径与 `v2` 两级筛选定稿规范（必遵红线）
- **严苛回放口径**：不要求每题含工具调用、不要求单题 Pass（Stage 2 执行与 Stage 3 离线评分彻底解耦），严禁外网与环境报错；**凡含工具调用者，必须在纯 `live` 模式、不脱敏任何 `stdout/stderr`、不改写工具响应、不伪造执行、不启用 `--prompt-replay-mode override` 绕过的前提下，于重跑与并发负载下满足每轮 Prompt Token 数完全一致（`len_delta == 0`）**，仅允许纯运行期确定性加固（固定 PRNG/哈希/时钟、官方客户端 ID、`SWE` 单核 `taskset`），`solo ≤ 200s` 统一归 `scenario_v2.py`。
- **两级筛选与权威总清单**：一级按物理/官方硬边界去不可行题；二级对 `N ≤ 1,000` 轨道 100% 全留、对 `N > 1,000`（`HotpotQA`/`BFCL-ST`）按 `SEED=20261209` 做精确 `10.0%` 等权比例分层 → 三模型统一清单 **`2,718` 题**位于共享盘 `.../agent_serving/curated_roster_v2/` 与本机 `curated_roster_v2/`（详见 [CODEBASE.md](./CODEBASE.md) 第 2/5 节）。
