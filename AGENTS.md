# Agent 工作区连接与环境规范

## 1. 广州超算（NSCC-GZ 星光平台）首选连接方式与节点边界
- **本机直连为首选，严禁绕行第三方中转机**：后续所有连接广州超算的操作（远程命令执行、模型评测、日志拉取、文件上传/下载）**一律从本机直接使用 OpenSSH 直连超算节点**，**不再借助 `penghaoran` 服务器做跳板或中转**。
- **本项目专属现役节点边界（`8 × 单卡 A800` + `1 × 八卡 H100`，`2026-12-16` 更新）**：
  同属账号 `hitsz_miaozhang_1`（K8s Namespace `23973`），实时共享 `~`、`/XYAIFS00`、`/app`，各自独立拥有容器本地 `/`、`/tmp`、`/dev/shm`（原 `nscc1` `deeplearni-2221349`、原 4 卡 `nscc3` `deeplearni-210355`、原 `nscc6` `deeplearni-1212324` / `13104734` 与原 `nscc7` `deeplearni-13104753` 均已失效）：
  1. **`nscc1`（`deeplearni-11121657`，远端 `benchctl` 内部节点名与锁文件仍为 `nscc`）**：`1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，Pod `deeplearni-11121657-j6qtk`；本机经 `ssh-job-proxy.exe nscc2 %h %p` 内网免密直通（`ssh nscc1`；⚠️ 与 `nscc5`/`nscc7` 同宿主机 `192.168.202.x`）。
  2. **`nscc2`（`deeplearni-114342`）**：`1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，Pod `deeplearni-114342-6qrqd`（宿主机 `an201`）；外部直连跳板 `<token-in-ssh-config>@<cluster-jump-host>`（`ssh nscc2`，亦作 `nscc1`/`nscc5`/`nscc6` 内网主中继）。
  3. **`nscc3`（`deeplearni-12122927`，原位替换旧 4 卡 `210355`，现为单卡）**：`1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，Pod `deeplearni-12122927-56kph`（`an206`）；外部直连跳板 `<token-in-ssh-config>@<cluster-jump-host>`（`ssh nscc3`）。
  4. **`nscc5`（`deeplearni-11121824`）**：`1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，Pod `deeplearni-11121824-f4wl5`；本机经 `ssh-job-proxy.exe nscc2 %h %p` 内网免密直通（`ssh nscc5`；⚠️ 与 `nscc1`/`nscc7` 同宿主机 `192.168.202.x`）。
  5. **`nscc6`（`deeplearni-14144424`，原位接替已下线 `13104734`）**：`1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，Pod `deeplearni-14144424-grtng`（与 `nscc8` 同 `192.168.194.x`）；本机经 `ssh-job-proxy.exe nscc2 %h %p` 内网免密直通（`ssh nscc6`）。
  6. **`nscc7`（`deeplearni-14125335`，原位接替已下线 `13104753`）**：`1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，Pod `deeplearni-14125335-mlg9h`（⚠️ 与 `nscc1`/`nscc5` 同宿主机 `192.168.202.x`）；外部直连跳板 `<token-in-ssh-config>@<cluster-jump-host>`（`ssh nscc7`）。
  7. **`nscc8`（`deeplearni-141255089v5`）**：`1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，Pod `deeplearni-141255089v5-7l6vb`（与 `nscc6` 同 `192.168.194.x`）；外部直连跳板 `<token-in-ssh-config>@<cluster-jump-host>`（`ssh nscc8`）。
  8. **`nscc9`（`deeplearni-1415152`）**：`1 × A800 80GB PCIe` / 6 核 / 120 GiB / 60G `/dev/shm`，Pod `deeplearni-1415152-mbm6n`；外部直连跳板 `<token-in-ssh-config>@<cluster-jump-host>`（`ssh nscc9`）。
  9. **`h100`（`deeplearni-7162246`，`xy-ap017_mz` 包节点不计费）**：`8 × H100 80GB HBM3` / 112 核 / 1.9 TiB / 960G `/dev/shm`；外部直连跳板 `<token-in-ssh-config>@<cluster-jump-host>`（`ssh h100`，独立运行分支 `feat/h100-dsv41`）。
  - **节点隔离禁令**：同账号下的八卡 A800 实例 **`nscc4`（`deeplearni-4125031`）非本项目使用节点**，严禁对其执行巡检、代码同步、清理或投递任何实验任务（Python L1 `lock_guard` 与 `benchctl` 均已在代码层强制拦截 `nscc4`）。
- **Agent 终端执行注意**：默认沙箱无法读取本机 `~/.ssh/config` 且无外网权限，执行 `ssh` 或 `scp` 时需脱离沙箱联网运行；在 Windows PowerShell 下传递含 UTF-8 的多行脚本时建议通过 `cmd /c "ssh <host> ""tr -d '\r' | bash"" < script.sh"` 避免 PowerShell 管道编码与 `CRLF` 转义问题。

## 2. 常用命令速查（`benchctl` 零开销静态锁、集群状态与 Scheme A 存储工具）
- **远程执行命令**（`~/.ssh/config` 已配置 `nscc1`、`nscc2`、`nscc3`、`nscc5`、`nscc6`、`nscc7`、`nscc8`、`nscc9`、`h100`）：
  ```powershell
  # 【新对话开工必跑（<=0.5s）】一键查看裸仓库 SHA、远端 CODEBASE.md sha256、全局写锁 EDIT.lock、八台 A800 节点独占锁/只读保护/GPU 占用、共享资产与 replays/ 摘要
  ssh -o ConnectTimeout=10 -o BatchMode=yes nscc2 "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl status"

  # 初始化个人 L2 脚本区（仅放策略、到达流生成与编排脚本；不存放回放结果）
  ssh -o ConnectTimeout=10 -o BatchMode=yes nscc2 "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl init-ws <user>"

  # 初始化 Scheme A 标准回放实验目录（replays/<model>/<category>/<experiment>/）
  ssh -o ConnectTimeout=10 -o BatchMode=yes nscc2 "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl init-replay --model qwen3.6 --category stress --exp my_exp --engines vllm,sglang --by <user>"

  # 重建 replays/INDEX.md + index.json 目录索引 / 运行路径合规审计
  ssh -o ConnectTimeout=10 -o BatchMode=yes nscc2 "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl replay-index"
  ssh -o ConnectTimeout=10 -o BatchMode=yes nscc2 "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl audit-paths --strict"

  # 在指定空闲节点独占运行实验（整节点粒度静态锁，运行期 0.00% CPU 开销，Python L1 层强制校验此锁禁止裸跑）
  ssh -o ConnectTimeout=10 -o BatchMode=yes nscc3 "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl run --by <user> --desc 'M0 replay' -- <remote_cmd>"
  ```
- **远端开启集群内置代理**（仅外部下载或 Stage 3 外部裁判需要；在线压测严禁将本地回环路由至代理）：
  ```bash
  source /app/bin/proxy.sh
  export HF_ENDPOINT=https://hf-mirror.com
  ```

## 3. 远端存储与防卡死规范
- **共享家目录 `~`**（`/HOME/hitsz_miaozhang/hitsz_miaozhang_1`，底层 `IT1FS00`）：各节点实时共享，配额 **100 GB**，切勿存放大模型权重或实验运行目录。
- **大容量健康共享存储**：
  - `/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1`（底层 `IT1FS00`，1.8P 池共享且响应正常；注意避开顶层 `.cluster-runtime`、`cwz`、`jjr`、`qhm`、`share` 等指向 `/XYFS02` 的软链；本项目全套资产统一位于 `.../agent_serving/` 与 `.../models/`）。
  - `~/HDD_POOL` 与 `~/Storage01`（软链至 `/XYFS02/...`）：**严禁盲目访问或解引用**；严禁执行无参数的 `df -h` / `df -hT`（若 `/XYFS02` 挂起会导致进程 D 状态卡死），查看空间必须指定具体路径（如 `df -h ~ /var/tmp /dev/shm /tmp`）。
- 详细配置见 [connection.md](./connection.md) 与 [get_data.md](./get_data.md)。

## 4. 容器本地盘 `ephemeral-storage` 防 Kubelet 驱逐强制规范（2026-12-02 复盘）
- **硬驱逐红线**：星光平台物理宿主机本地盘（`overlayfs` `400G`）由同机多容器共享，Kubelet 设有 **`60.0 GiB` 硬驱逐红线**。一旦宿主机剩余空间跌破 `60 GiB` 会触发 `TerminationByKubelet (Evicted)` 且本地盘不可恢复。
- **四条强制防驱逐措施（每次上机与点火前必检）**：
  1. **上机先检宿主机本地盘余量**：执行 `benchctl status` 或 `df -h /var/tmp /dev/shm /tmp`，确认 `/` (`overlay`) 可用空间充裕（安全线 **`> 120 GiB`**，红线 **`60 GiB`**；注意 `nscc1`/`nscc5`/`nscc7` 同宿主机 `192.168.202.x`，三机并跑时严控 `/var/tmp` 临时文件写入）。
  2. **按需差量落盘，禁落无用大包**：跑无需 `TAC` 重型 VM 服务的场景时启用 **`SKIP_TAC_SEEDS=1`**，省去 `62 GB` 本地盘占用。
  3. **回放与沙箱工作目录一律借道 `/dev/shm` + 随用随清**：容器独占的 `/dev/shm`（8 台单卡 A800 各 **`60 GiB`**、`h100` **`960 GiB`**）不计入宿主机 `ephemeral-storage`。场景回放统一传入 `--shm-work-dir /dev/shm/r_<tag>_g<gpu>`，实验结束后清理自定义临时目录。
  4. **容器本地独立 `HOME`（含 `.ssh/.gitconfig` 自动软链）**：`benchctl run` 自动设置本地独立 `HOME="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/home"`（隔离 `.tilelang/.humming/.cache` 防 Lustre 锁竞争）并自动软链真实家目录的 `~/.ssh` 与 `~/.gitconfig`，同时自动 `source scripts/env_nscc.sh`。
- **集群节点安全守护（`monitor/node_guard.sh`）**：常驻运行于 `nscc2`，每 `60s` 巡检各现役节点本地盘、内存、`/dev/shm`、OOM 及 `~` 配额（**不做 `nvidia-smi` 轮询**，避免干扰 GPU 压测）；如需临时暂停其自动处置动作，可执行 `touch .../agent_serving/monitor/GUARD_DISABLE_ACTIONS`。

## 5. 四推理引擎统一技术栈、只读数据资产与 Scheme A 回放存储规范（分支 `feat/multi-engine-64k`）
- **四引擎 `64k` 全链路就绪栈**：
  - 在统一模型 `Qwen3.6-35B-A3B` + `max_model_len = 65536` 下，四套推理引擎（**`vLLM 0.34.0`**、**`SGLang 1.0.0`**、**`LMDeploy 0.18.0`**、**`TensorRT-LLM 1.4.0rc5`**）均已跑通在线执行、`record_solo`、`replay_non_moe` 及 40 层 `replay_moe`（实测 **`token_drift_mismatches = 0`**）。
  - **核心物理只读公共资产（`chmod -R a-w` + `SHA256SUMS`，严禁解锁篡改）**：
    1. **646 题 `v1` & 2,717 题 `v2` Qwen3.6 黄金轨迹库**：`.../agent_serving/trajectories_v034_qwen36_64k/`、`.../agent_serving/new_trajectories_v034_qwen36_64k/`
    2. **Qwen4 黄金轨迹库**：`.../agent_serving/trajectories_v035_qwen4_64k/`
    3. **官方冻结 `M0–M6` 基准到达流**：`.../agent_serving/frozen_arrivals/v1_m0_m6/`（含 14 套标准流 `arrivals.csv` + 伴生 `_meta.json`）
  - **共享 SGLang A800 (`sm_80`) JIT 预热缓存**：统一位于 `.../agent_serving/packages/warm_jit_cache_a800_sm80.tar.gz`（严禁引用个人 workspace 内副本）。
- **Scheme A 回放数据存储强制规范（`2026-12-16` 固化）**：
  - **唯一规范落盘结构**：所有回放产物必须写入 `.../agent_serving/replays/<model>/<category>/<experiment>/<engine>/[M0..M6/]{runs,_aux}/<run_id>/`：
    - `<model>`：规范别名（`qwen3.6` | `qwen4` | `dsv41` | `glm53` | `dsv4` | `qwen3.8` | `minimax3.1`）
    - `<category>`：严格限定 `baseline` | `stress` | `ablations` | `policies`
    - `<experiment>`：小写 ASCII slug（`^[a-z0-9][a-z0-9_-]{0,63}$`，**严禁中文、逗号、空格、`others`/`misc`/`tmp`**）
    - `<engine>`：严格限定 `vllm` | `sglang` | `lmdeploy` | `trtllm`
    - `<engine>/[M0..M6/]_aux/<bucket>/`：`<bucket>` 严格限定 `warmup` | `calib` | `failed` | `jit_contaminated` | `archived`
  - **优先使用标准 CLI 结构化参数**：调用 `scripts/run_multi_engine_scenario_replay.py` 时优先传入 `--replay-model <m> --replay-category <c> --replay-exp <e> [--replay-scenario-subdir M0] [--aux-bucket <bkt>] --run-id <id>`（自动推导规范路径与 `cli_result.json` 并落盘 `storage_layout` 溯源；可选 `--strict-storage-layout` 强校验）。
  - **实验完毕更新索引**：完成重要回放批次后执行 `benchctl replay-index` 刷新 `replays/INDEX.md` + `index.json`，并运行 `benchctl audit-paths --strict` 校验合规。
- **节点运行目录与引擎按需挂载**：
  - 8 台单卡 A800 节点（`nscc1`/`nscc2`/`nscc3`/`nscc5`/`nscc6`/`nscc7`/`nscc8`/`nscc9`，各 `60 GiB` `/dev/shm`）：常驻 `vLLM`（`thunderagent`）；`sglang` / `lmdeploy` / `trtllm` 按需挂载；另各节点 `/var/tmp` 安装有 `sglang-qwen4`。测试 `vllm-qwen4` / `sglang` / `lmdeploy` / `trtllm` 时用 `bash .../packages/mount_multi_engine.sh {status|vllm-qwen4|sglang|lmdeploy|trtllm|unmount <eng>}` 按需挂载至 `/dev/shm`。
  - `h100`（8 卡 H100，`960 GiB` `/dev/shm`）：`/var/tmp/hitsz_miaozhang_1/agent_serving_rt` 软链指向 `/dev/shm/hitsz_miaozhang_1/agent_serving_rt`，常驻挂载 `vllm`/`sglang`/`trtllm`。
- **三条防覆盖与防破坏强制护栏**：
  1. **严禁使用任何历史野生脚本或旧归档**：严禁解封 `_deprecated_legacy_sealed/` 或绕过 `scripts/env_nscc.sh` 的 `PYTHONPATH` 拦截器；早期过渡运行已归档于只读 `_archive_historical_runs/`。
  2. **严格区分脚本区与数据区**：个人策略/到达流/编排脚本放入 `.../agent_serving/workspaces/<person>/` 或 `<exp>/scripts/`；**严禁向 `workspaces/` 或已弃用的 `campaigns/` 写入新的回放产物**（回放结果统一入 `.../agent_serving/replays/`）。
  3. **严禁误删 `/dev/shm` 持久环境目录**：清理 `/dev/shm` 临时沙箱时，**严禁触碰或删除 `/dev/shm/hitsz_miaozhang_1/`**。
- **真实工具回放硬口径与 `v2` 两级筛选定稿规范（`2026-12-09` 固化红线）**：
  - **严苛回放口径**：不要求每题含工具调用、不要求单题 Pass（Stage 2 在线执行与 Stage 3 离线评分彻底解耦，`Tier F_valid` 平等纳入），严禁外网依赖与环境报错；**凡存在工具调用者，必须在纯 `live` 模式、不脱敏任何 `stdout/stderr`、不改写工具响应、不伪造执行、不启用 `--prompt-replay-mode override` 绕过的前提下，于重跑与并发负载下满足每轮 Prompt Token 数完全一致（`len_delta == 0`）**，仅允许纯运行期确定性加固（固定 PRNG/哈希/时钟、官方客户端 ID、`SWE` 单核 `taskset`），`solo ≤ 200s` 统一归口至 `scenario_v2.py`。
  - **两级筛选与权威总清单**：一级按物理/官方硬边界剔除不可行题（零手工黑名单、零删域/删仓）；二级对 `N ≤ 1,000` 轨道 100% 全留、对 `N > 1,000`（`HotpotQA 7,405` / `BFCL-ST 3,641`）按 `SEED = 20261209` 做精确 `10.0%` 等权比例分层（`HotpotQA 740` / `BFCL-ST 364`）→ 三模型（`Qwen3.6`/`Qwen4`/`DSV4.1`）统一清单 **`2,718` 题**已固化于共享盘 `.../agent_serving/curated_roster_v2/` 及本机 `curated_roster_v2/`（详见 [CODEBASE.md](./CODEBASE.md) 第 2/5 节）。

## 6. 多人协作 L1/L2 彻底解耦与零开销静态锁强制规范（核心防冲突与防失明规范）
- **三层物理边界**：
  - **L1 全量只读基础设施层**（8 台 A800 节点仓库内 `bench/`、`scripts/`、`tests/`、`data/`、`external_glue/` 及根目录契约/配置文件）：权威源为共享裸仓库 `.../agent_serving/git_origin/agent_serving_benchmark.git`（分支 `feat/multi-engine-64k`），平时全部处于 **`chmod -R a-w` 物理只读状态**，禁止顺手修改（`h100` 独立维护 `feat/h100-dsv41`）。
  - **L2 个人脚本与开发层**（`.../agent_serving/workspaces/<person>/`）：日常科研开发（改到达流配方、写 `--policy <mod:Cls>` + `--policy-config` 网关策略、调引擎旋钮、编排脚本）**100% 在个人目录完成，零触碰 L1，严禁落盘回放结果**。
  - **L2 规范回放数据层**（`.../agent_serving/replays/<model>/<category>/<experiment>/`）：所有正式与辅助回放产物、监控与分析报告统一归口于 Scheme A 目录并由 `benchctl replay-index` 维护 `INDEX.md`。
- **跨工具自动注入同步**：`AGENTS.md` 与 `CLAUDE.md` 已同步部署于本机根目录、远端 L1 仓库根目录、共享盘 `.../agent_serving/` 顶层及 `benchctl init-ws` 模板中，确保 Antigravity、Cursor、Claude Code 与 Remote-SSH 新会话均自动加载本规范。
- **所有新对话必须无条件遵守的四把强制锁（运行期 0.00% CPU 开销，除 `monitor/node_guard.sh` 外严禁后台轮询守护进程）**：
  1. **【新对话首轮双源哈希必检锁】**：任何对话开工首轮**必须并行执行以下两步**：
     - ① 调用 `read_file` 阅读本机 [CODEBASE.md](./CODEBASE.md)（并可核对本机 `CODEBASE.md` 的 `sha256` 前 8 位）；
     - ② 执行远端一键巡检：`ssh -o ConnectTimeout=10 -o BatchMode=yes nscc2 "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/bin/benchctl status"`（`<=0.5s` 核验裸仓库 SHA、**远端 `CODEBASE.md sha256`**、全局 `EDIT.lock`、全部 8 台 A800 节点 `NODE_{nscc,nscc2,nscc3,nscc5,nscc6,nscc7,nscc8,nscc9}.lock` 占用与 `READONLY` 状态及 `replays/` 摘要）。
     - *异常处理*：若远端 `CODEBASE.md sha256` 与本机 [CODEBASE.md](./CODEBASE.md) 不一致，**立即从远端拉回最新 `CODEBASE.md` 对齐本机认知**；若某节点已显示 `LOCKED` 或 `gpu > 0`，严禁抢占或同机分卡混跑。
  2. **【日常实验整节点独占运行锁（Shell + Python L1 双重硬校验）】**：在空闲节点启动任何压测或回放时，**必须通过 `benchctl run --by <user> [--desc "..."] -- <cmd...>` 包裹执行**。Python L1 底座 `EngineManager.start_engine()` 内置 `<1ms` 静态锁检验（`bench/harness/lock_guard.py`）：未持有对应节点 `NODE_<node>.lock`、非锁进程后代、或存在他人 `EDIT.lock` 时将直接抛出 `RuntimeError` 拒绝启动引擎，从物理层杜绝绕过。
  3. **【L1 基础设施修改原子发布锁】**：仅当确需修改 L1 目录且 8 台 A800 节点全部无活跃任务时，严格按以下闭环执行（已禁止直接调用 `sync_bench_repo.sh publish` 绕过）：
     - ① 执行 `benchctl edit-lock --by <user> --reason "..."` 获取全局写锁（自动先将当前节点拉齐至裸仓库最新 HEAD，再仅解锁当前节点写权限，拦截他人运行）；
     - ② 修改代码、补齐单测、同步更新仓库内 `CODEBASE.md` 并 `git commit`；
     - ③ 执行 `benchctl edit-publish --by <user>`（自动跑全量 `unittest` -> 推送中央裸仓库 -> 同步全部 8 台 A800 节点 -> 统一恢复全量 L1 `chmod -R a-w` 只读保护 -> 释放 `EDIT.lock`；若影响 `h100` 再按需同步 `feat/h100-dsv41`）；
     - ④ 将最新 `CODEBASE.md` 同步回本机 [CODEBASE.md](./CODEBASE.md) 并执行 `benchctl status` 确认 8 台 A800 节点均为 `ALIGNED` + `L1=READONLY` 且本机与远端 `CODEBASE.md sha256` 一致。
  4. **【L2 重要实验目录与台账回写锁】**：完成重要回放批次（`replays/<model>/<category>/<experiment>/`）后运行 `benchctl replay-index` & `benchctl audit-paths --strict`，并按需更新远端与本机的 [CODEBASE.md](./CODEBASE.md) 第 5 节台账。
