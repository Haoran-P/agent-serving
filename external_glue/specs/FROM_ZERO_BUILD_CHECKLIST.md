# `agent_serving_benchmark` 从 0 构建可运行工程全量清单

本文档基于当前服务器实机代码、环境元数据与文件指纹核查生成，列出在**一台全新空白 Linux GPU 服务器**上从 0 构建并跑通三层并发评测框架（`Layer 1 五家族评测编排 + Layer 2 任务调度网关 + Layer 3 vLLM 步级遥测引擎`）所需的**全部硬件、系统权限、软件版本、纯代码文件、数据集及沙箱种子资产**。

> [!IMPORTANT]
> **体积与构建策略总览**：核心业务代码仅 **`1.7 MB`**，但完整五家族离线评测依赖预置沙箱与模型权重。强烈建议采用 **「软件运行栈与轻量数据集在新机从 0 全新安装 + 自研胶水代码收拢入库 + 重型静态沙箱种子去硬编码打包迁移」** 的组合路径：总有效静态资产约 **`218 GB`**（若暂不跑含 GitLab 虚拟机的少量 TAC 题，仅需 **`94 GB`**）。

---

## 0. 全局依赖拓扑图

```mermaid
flowchart TD
    Host["1. 宿主机底座 (x86_64 Linux + root/chroot + libseccomp2 + >=80GB GPU)"]
    Envs["2. 全新 Python 环境栈 (vLLM 0.34.0 + PyTorch 2.14.0+cu130 / SWE / BFCL / Tau)"]
    Model["3. 模型权重 (Qwen3.6-35B-A3B BF16, 67 GB)"]
    Core["4. 核心框架与收拢胶水代码 (agent_serving_benchmark + 探针/适配器, ~20 MB)"]
    Assets["5. 五家族数据集与静态沙箱种子 (BFCL / Tau / SWE OCI / SAB v3 / TAC 黄金种子)"]
    Config["6. 路径配置解耦 (统一指向 BENCH_ROOT / BENCH_ASSETS_ROOT)"]
    Gate["7. 三级验收闭环 (unittest -> vLLM 编译预热 -> SMOKE5 四路审计 PASS)"]

    Host --> Envs
    Host --> Assets
    Envs --> Core
    Model --> Core
    Assets --> Config
    Core --> Config
    Config --> Gate
```

---

## 1. 宿主机硬件、OS 内核与网络端口清单

### 1.1 硬件与存储要求
- [ ] **CPU 架构**：必须为 **`x86_64`**（SWE OCI 镜像、SAB `runtime-store-v3` 二进制轮子与 TAC chroot/QEMU 工具链均为 `x86_64` ELF）。
- [ ] **GPU 与驱动**：
  - 单卡显存 **`>= 80 GB`**（基准卡为 `NVIDIA A800 80GB PCIe`；`Qwen3.6-35B-A3B` BF16 权重加载占 `64.69 GiB`，`max_model_len=32768` + `max_num_seqs=48` 下 KV 池约 `8.79 GiB`）。
  - NVIDIA 驱动 **`>= 535.x`**（当前机器为 `535.171.04`，系统需存在动态库 `libnvidia-ml.so.1` 供 `sample_gpu.py` 通过 `ctypes` 直采功耗、SM/显存活跃度与 PCIe 吞吐）。
- [ ] **系统内存（RAM）**：建议 **`>= 128 GB`**（跑 M1/M3/M0 并发时，除 vLLM 进程外，TAC 共享 GitLab QEMU 虚拟机占 `14 GiB`、加上最多 12 个并发 Rocket.Chat/MongoDB/Redis/ownCloud 槽位与 Plane 服务）。
- [ ] **磁盘空间与 `/tmp` 挂载（关键）**：
  - 主工作盘建议 **`>= 400 GB` NVMe SSD**。
  - **`/tmp` 分区可用空间必须 `>= 150 GB`**，且**不能是小容量内存 `tmpfs`**（TAC 运行时会在 `/tmp` 动态克隆槽位快照与 GitLab `qcow2` 盘）。
  - **推荐文件系统**：若条件允许，数据盘与 `/tmp` 使用支持 CoW 克隆的文件系统（如 **`XFS (reflink=1)`** 或 **`Btrfs`**），框架内置的 `cp --reflink=auto --sparse=always` 会将数十 GB 沙箱克隆加速至毫秒级且零额外空间开销（标准 `ext4` 亦可正常运行）。

### 1.2 系统软件、内核权限与隔离资源
- [ ] **执行权限（无 Docker 守护进程依赖）**：整套框架**不需要 `dockerd`**，但依赖原生进程/文件系统隔离，运行账号需为 **`root`**（若运行在容器内，必须开启 `--privileged` 或显式授予 `CAP_SYS_CHROOT`、`CAP_CHOWN`、`CAP_SETUID`、`CAP_SETGID`、`CAP_KILL`，且容器 seccomp 未屏蔽嵌套 `seccomp` 系统调用）。
- [ ] **必装系统命令与动态库**（Ubuntu/Debian 示例）：
  - `/usr/sbin/chroot`、`cp` / `tar`（GNU coreutils，支持 `--reflink=auto` 与 `--sparse=always`）、`git`、`nvidia-smi`
  - `/usr/bin/python3`（宿主机系统 Python `>= 3.10`，供 TAC 服务控制脚本调用）
  - **`libseccomp2`**（`apt-get install -y libseccomp2`，`swe_plugin.py` 通过 `ctypes.CDLL("libseccomp.so.2")` 在沙箱内阻断联网系统调用）
- [ ] **保留沙箱 UID 隔离段（确保不与宿主机真实活跃业务用户冲突）**：
  - `SWE` 沙箱池：`[24000, 28999]`
  - `TAC` 沙箱池：`[29000, 29999]`
  - `SAB` 沙箱池：`[30000, 58768]`（每任务步长 32）
- [ ] **保留本地回环（`127.0.0.1`）TCP 端口段**：
  - `18110`（Layer 2 Gateway，占用可自动顺延）、`18120`（Layer 3 vLLM）、`18220`（Stage 3 离线本地视觉裁判 vLLM）
  - `18086–18087`（TAC GitLab HTTP/控制端口）、`15433, 16381, 18880–18882`（TAC Plane PostgreSQL/Valkey/API/Web）
  - `[23000, 28999]`（TAC 并发槽位池，共 1500 个 4 端口组：`owncloud, rocket, mongo, redis`）

---

## 2. Python 运行环境与推理引擎清单（建议在新机从 0 全新安装）

切勿直接拷贝旧机器的 `.conda` 或 `.venv` 目录（含大量硬编码 shebang）。在新服务器用 `conda` 或 `uv` 全新创建以下环境即可（注：`thunderagent`、`swe-eval`、`bfcl-venv` 三者底层均为 `Python 3.11.15`，在新机既可独立建 3 个 venv，也可合并为一个主环境 + 各自轻量包）：

| 环境角色 (`contracts.py` 常量) | Python 版本 | 精确核心包版本要求（实机核对） | 用途说明 |
| :--- | :---: | :--- | :--- |
| **主引擎与网关环境**<br>(`CONDA_ENV_DIR` / `GATEWAY_PYTHON` / `VLLM_BIN`) | **`3.11.15`** | `vllm==0.34.0`<br>`torch==2.14.0+cu130`, `torchvision==0.29.0+cu130`, `torchaudio==2.11.0+cu130`<br>`triton==3.8.0`, `flashinfer-python==0.7.3`<br>`transformers==5.22.2`, `huggingface_hub==2.5.0`, `xgrammar==0.2.8`<br>`fastapi==0.136.3`, `uvicorn==0.52.4`, `httpx==0.28.1`<br>`openai==3.3.1`, `pydantic==2.13.4`, `requests==2.34.2`, `pillow==12.3.0`, `numpy==2.3.5` | 运行 Layer 3 `vllm serve`、Layer 2 `bench.gateway.cli`、Stage 1–4 编排器及离线本地多模态裁判 `TACJudgeServer`。 |
| **SWE 评测环境**<br>(`SWE_PYTHON`) | **`3.11.15`** | **`swebench==4.1.0`** + `requests==2.34.2`（及 `swebench` 官方依赖如 `datasets`, `gitpython`, `unidiff`） | 运行 SWE Stage 1 基线控制校验、Stage 2 `mini-swe-agent` 在线循环与 Stage 3 官方补丁回归测试。 |
| **BFCL V4 评测环境**<br>(`BFCL_PYTHON`) | **`3.11.15`** | **`bfcl_eval==2025.12.17`**（本地 editable 安装官方仓）+ `httpx==0.28.1`, `openai==3.3.1`, `scipy==1.17.1`, `numpy==2.3.5`, `requests==2.34.2` | 运行 BFCL V4 多轮函数调用在线生成与离线 `evaluate --partial-eval` 判分。 |
| **Tau2 评测环境**<br>(`TAU_PYTHON`) | **`3.12.16`** | **`tau2==2.0.0`**（本地安装官方仓）+ `litellm==1.82.6`, `httpx==0.28.1`, `openai==3.55.1`, `fastapi==0.165.0`, `pydantic==2.14.3` | 运行 Tau2 Retail 双角色（Agent + User Simulator）在线仿真与离线 `strict_replay` 判分。 |
| **TAC NPC 环境**<br>(`TAC_NPC_PYTHON`) | `3.12.8` *(已内置于静态包)* | `sotopia==0.1.2`, `redis==5.2.1`, `litellm==1.23.16`, `openai==1.57.4`, `httpx==0.28.1`, `pydantic==2.10.3` | 已随 TAC `chroot/bundle/rootfs/usr/local` 打包，无需单独重装；若重装可按左列版本独立构建 venv。 |

> [!TIP]
> **为什么要升级锁定 `vllm==0.34.0`？**
> `vllm 0.34.0`（`PyTorch 2.14.0+cu130` + `FlashInfer 0.7.3`）完整支持 `Qwen3.6-35B-A3B` 与 `DeepSeek-V4.1` 系列架构，默认启用 **Model Runner V2** 与 **Extensible KV Cache**（编译预热后按实测空闲 HBM 动态提交物理页并约束 PyTorch Allocator 水位，释放单卡 A800 约 `~3 GiB` 额外 KV 显存），外部探针 `BatchTraceWorker` 已面向 V2 `scheduled_new_reqs` 抢占重入语义精确适配。

---

## 3. 模型权重与裁判密钥清单

- [ ] **主被测模型（同时兼任离线本地多模态裁判）**：
  - 模型名称：`Qwen/Qwen3.6-35B-A3B`（架构 `Qwen3_5MoeForConditionalGeneration`，BF16，共 26 个 safetensors 分片，体积 **`67 GB`**）
  - 核对 `generation_config.json`：`"temperature": 1.0, "top_k": 20, "top_p": 0.95, "do_sample": true`
  - 获取方式：新服务器直接从 HuggingFace / ModelScope 下载，或从当前服务器 `/root/phr/thunderagent-env/models/Qwen3.6-35B-A3B` 同步。
- [ ] **（可选）TAC Stage 3 外部 API 裁判密钥**：
  - 路径：`agent_serving_benchmark/.secrets/deepseek_judge.json`（权限必须设为 `chmod 600`）
  - 格式：`{"base_url": "https://api.deepseek.com/v1", "api_key": "<YOUR_KEY>", "model": "openai/deepseek-flash"}`
  - *说明*：若未配置该文件或处于纯离线环境，`TACPlugin` 与 `SABPlugin` 支持自动拉起本地单卡多模态 `TACJudgeServer`（`Qwen3.6-35B-A3B` 开启视觉编码器）完成离线判分。

---

## 4. 核心工程代码与仓外自研胶水脚本清单（必从本机提取，合计约 20 MB）

当前服务器上除了主仓库外，还有 **5 处自研纯代码/模板文件散落在历史目录中**。从 0 搭建干净工程时，必须把这几处轻量代码一并带走（建议直接归拢进主代码仓统一管理）：

### 4.1 主评测仓库与场景归档库
- [ ] **核心三层框架仓库**：`/root/phr/agent_serving_benchmark`（纯代码仅 `1.7 MB`，跳过 `runs/` 调试目录）
  - `bench/contracts.py`、`bench/gateway/`、`bench/harness/`、`bench/plugins/`、`scripts/`、`tests/`、`pyproject.toml`、`SPEC.md`
  - **关键数据文件**：`data/solo_profiles_5family.json`（最新 **277 条**五家族单卡 Solo 分母与可解题清单，含刚完成的 17 道 SAB 可解题）
- [ ] **场景归档与矩阵规范**：
  - `/root/phr/agent_serving_scenarios`（若只拷配置与报告仅数 MB；含完整历史波形 HTML 共 `4.9 GB`）
  - 设计规范文档：`/root/phr/outputs/agent_serving_slo/*.md` 与 `expanded_scenario_matrix_v1.4_clarified.json`

### 4.2 散落在主仓库外的 5 组必带自研脚本/工具
1. **Layer 3 步级探针、NVML 采样与波形底板**（原路径 `/root/phr/outputs/agent_serving_slo/task-waveform/`）：
   - `serving_batch_worker.py`（vLLM `--worker-cls` 步级调度追踪器）
   - `serving_probe.py`（vLLM `--middleware` 请求首包与流式计时器）
   - `sample_gpu.py`（基于 `libnvidia-ml.so.1` 的 GPU 采样器）
   - `render_waveform.py`、`service_metrics.py`、`service_view.py`、`service_view.js`、`viewer.html`（被 `bench/harness/waveform_ext.py` 动态 `import` 用于生成十联交互波形图）
2. **SWE 执行器与 `mini-swe-agent` 源码**：
   - `ThunderAgent` 仓库（上游 `https://github.com/ThunderAgent-org/ThunderAgent` 固定 commit `7ddc8610270e56d3b109eed8796b3a4360fc67c9`）中的 `examples/inference/mini-swe-agent/src`
   - 静态二进制工具：`/root/phr/thunderagent-env/tools/umoci/usr/bin/umoci`（单文件 rootless OCI 解包器）
   - 沙箱网络隔离包装脚本：`/root/phr/outputs/m0-smoke/swe/chroot_exec.py` 与 `/root/phr/thunderagent-env/scripts/swe_chroot_exec.py`
   - （可选）OCI 镜像从 0 拉取脚本：`/root/phr/thunderagent-env/scripts/download_swe_images.py`
3. **BFCL V4 单题在线/离线分阶段适配器**：
   - `/root/phr/outputs/m0-smoke/bfcl/full-v4-qwen36/adapter.py`（及同目录 `telemetry.py`）
4. **SAB 三阶段离线封装层**（上游官方仓库中不存在，由 `sab_plugin.py` 直接 `import`）：
   - `/root/phr/sab/` 下的 `catalog.py`、`runtime.py`、`evaluate_attempt.py`、`public_output_feedback.py`、`verify_runtime.py`
5. **TAC 服务编排模板与任务运行器脚本**：
   - 槽位与 Rocket.Chat 控制器模板：`/root/phr/outputs/agent_serving_slo/tac-four-natural-run/tac/extra/{prepare_services.py, runtime_alternate.py, rocket_supervisor_alt.py}`
   - Stage 1–3 任务驱动与离线工具包（位于 `/root/phr/outputs/m0-smoke/tac/`）：
     - `qwen36-tac-turn30/`（含 `services/{gitlab,plane,owncloud}` 控制脚本、`merged-175-task-results.csv` 及 `.judge-extra`）
     - `qwen36-tac-env-repair/`（worker bundle 源码与 `npc_runtime/seed_redis.py`）
     - `qwen36-rocketchat-all.2QAdU5HB/python-deps/`（供宿主机 `SYSTEM_PYTHON` 加载的离线 `pymongo` 等依赖）
     - `deepseek-v4-flash-npc-judge-validation/{rocket-runtime,redis-runtime}/*.json`（种子 SHA-256 provenance 清单）
     - `qwen36-35b-retry/`、`qwen36-go/go1.17.linux-amd64.tar.gz`、`qwen36-openjdk/openjdk17.tar.gz`（3 道免服务题离线安装包）

---

## 5. 五大 Benchmark 数据集与静态沙箱资产清单（从 0 获取 vs 种子迁移）

| 家族 | 资产内容 | 体积 | 从 0 获取 / 迁移方式与完整性约束 |
| :--- | :--- | :---: | :--- |
| **5.1 BFCL V4** | 官方 `bfcl_eval/data/` 题库与 ground truth JSONL | **`15 MB`** | **可新机从 0 拉取**：安装官方 `gorilla/berkeley-function-calling-leaderboard`（对应 `bfcl_eval==2025.12.17`），或直接同步 `/root/phr/outputs/m0-smoke/bfcl/official`。 |
| **5.2 Tau2 Retail** | 官方 `tau2` 源码与 `data/tau2/domains/retail/tasks.json` | **`958 MB`** | **可新机从 0 拉取**：拉取 `sierra-research/tau2-bench`（`tau2==2.0.0`），或同步 `/root/phr/outputs/m0-smoke/tau/source/upstream`。 |
| **5.3 SWE-bench Lite (48 题)** | 1) `SWE-bench_Lite-48/test.jsonl` + 去重 OCI 层 `images/blobs/sha256`<br>2) `runs/slowdown-48/oci/index.json`<br>3) `runs/slowdown-48/environments/<id>/umoci.json`（仅 48 个小 JSON 描述符） | **`7.1 GB`**<br>*(描述符仅 24 KB)* | **两种方式均可**：<br>• *直接拷贝*：仅拷 `datasets/SWE-bench_Lite-48`（`7.1 GB`）+ `oci/index.json` + 48 个 `umoci.json`（**切勿拷贝 `environments/` 下已解压的上百 GB `rootfs/`！**）。<br>• *新机从 0 下载*：运行 `download_swe_images.py` 免 Docker 直接拉取 48 题去重 OCI 层。 |
| **5.4 SAB Verified** | 1) `/root/phr/sab/catalog-data/`（元数据 SHA256 `64960b6f...`）<br>2) `/root/benchmark_verified.zip`（官方加密验证资产包）<br>3) `/root/phr/sab/runtime-store-v3/`（科学计算离线沙箱根，manifest SHA256 `cabd464e...`） | **`~10 GB`**<br>*(zip `1.7 GB` + v3 store `~8 GB`)* | **必须从本机同步（跳过旧版 `runtime-store` 和 `v2`，立省 10 GB）**：<br>• **关键机制 1**：跨机器后文件 `st_dev/st_ino` 改变，`catalog.py` 会自动从 `benchmark_verified.zip` 重新解压验证数据，**故必须同步该 zip 包**（可通过环境变量 `SAB_VERIFIED_ARCHIVE` 指定新路径）。<br>• **关键机制 2**：`runtime-store-v3` 传输时必须使用 `rsync -aHAX --numeric-ids` 或 `tar --numeric-owner -cpf`，确保文件属主为 `root (uid=0)` 且无 `g/o` 写权限，否则 `runtime.fingerprint()` 拒绝启动。 |
| **5.5 TAC (175 题企业环境)** | 原位于 `/tmp/` 下的 **11 个静态黄金种子目录**（源码仓 + 免服务 rootfs + OwnCloud / Rocket.Chat / Redis / Plane / GitLab 快照） | **共 `140 GB`**<br>*(其中 GitLab 占 `124 GB`，其余 9 项合计仅 `16 GB`)* | **强烈建议从本机打包迁移至新机标准静态目录（如 `$BENCH_ASSETS_ROOT/tac/`）**：上游官方 TAC 为单实例 Docker Compose，不含并发槽位与 `tac-envrepair-clean` QMP/数据库快照。传输时**必须加 `--sparse`（`-S`）**以防 `full.qcow2` 稀疏镜像膨胀。11 个目录明细见下表。 |

### 5.5 附：TAC 11 个静态黄金种子目录精确核对表

| 序号 | 当前源路径 | 建议新机归一化目录名 | 体积 | 用途与校验约束 |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `/tmp/tac-smoke.cLUdTb` | `tac/cache_root` | `2.3 GB` | 官方 `TheAgentCompany-98b68ef8...` 固定版本源码 + `chroot/bundle/rootfs` + Sotopia NPC Python 环境（含文件 SHA256 强校验） |
| 2 | `/tmp/research-tree-tools` | `tac/research_tree_tools` | `1.5 GB` | Plane 评测所需的 `node-v22.20.0-linux-x64` 与 `fonts.conf` |
| 3 | `/tmp/tac-qwen36.PbBj9d` | `tac/rootfs_sql` | `1.6 GB` | `ds-sql-exercise` 离线 chroot 根与 SQLite 种子库（**M3 探针 `U2` 直接依赖！**） |
| 4 | `/tmp/tac-go-plain.eju6ez` | `tac/rootfs_go` | `2.6 GB` | `sde-install-go` 离线 chroot 根 |
| 5 | `/tmp/tac-openjdk.WJAIXj` | `tac/rootfs_openjdk` | `3.1 GB` | `sde-install-openjdk` 离线 chroot 根 |
| 6 | `/tmp/tac-qwen-owncloud.envrepair.58etbw6f` | `tac/seed_owncloud` | `948 MB` | 每槽位独立克隆的 ownCloud 10.0.10 + Apache2 黄金镜像 |
| 7 | `/tmp/tac-rocketchat-five.npc.Oiblzw1N` | `tac/seed_rocketchat` | `1.8 GB` | Rocket.Chat 5.3.0 + MongoDB 二进制及 `db.dump` 初始库（校核 `seed-provenance.json` SHA256） |
| 8 | `/tmp/tac-npc-redis.M19SMjWQ` | `tac/seed_redis` | `191 MB` | Redis Stack（`redisearch.so` + `rejson.so`）及镜像层（校核 SHA256 `683077c6...`） |
| 9 | `/tmp/standalone-plane.tac-five.all.retry70.GZWOPwJq` | `tac/seed_plane` | `2.1 GB` | Plane 共享服务（PostgreSQL + Valkey + API）黄金模板 |
| 10 | `/tmp/tac-gitlab-sweep.OvdbGxbu` | `tac/gitlab_host_and_kernel` | `82 GB` | GitLab QEMU 8 核运行工具链（`host-tools`）、内核 `vmlinuz-virt` 与 `full-initramfs.gz` |
| 11 | `/tmp/tac-gitlab-sweep.envrepair.njd3m013` | `tac/gitlab_qcow2` | `42 GB` | GitLab `full.qcow2` 虚拟磁盘（内含 `tac-envrepair-clean` QMP 快照，**必须保留 sparse 稀疏属性**） |

---

## 6. 新服务器路径解耦改造定位表（供新机 Agent 按图索骥）

若不在新服务器沿用 `/root/phr` 与 `/tmp/tac-*` 旧路径，而是采用干净的统一根目录（如 `BENCH_ROOT=/data/agent_bench`），只需修改以下 **9 处路径常量/指针文件**，业务逻辑零改动：

| 序号 | 文件路径 | 行号 | 当前硬编码常量 / 指针 | 改造方式 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `bench/contracts.py` | `L32–L55` | `PHR_ROOT`, `THUNDER_DIR`, `CONDA_ENV_DIR`, `DEFAULT_MODEL_PATH`, `WAVEFORM_LEGACY_DIR`, `SAB_ROOT`, `SWE_PYTHON`, `BFCL_PYTHON`, `TAU_PYTHON`, `TAC_TURN30_DIR` | 改为读取环境变量 `os.environ.get("BENCH_ROOT", ...)` 派生各子路径 |
| 2 | `bench/plugins/swe_plugin.py` | `L49–L55`, `L199` | `SWE_DATASET_PATH`, `SWE_OCI_DIR`, `SWE_ENV_DESCRIPTORS_DIR`, `UMOCI_BIN`, `MINI_SWE_SRC`, `CHROOT_EXEC_TEMPLATE` 及 fallback 内的 `swe_chroot_exec.py` 路径 | 对齐至新的 `swe/` 静态资产目录与代码内 `chroot_exec.py` |
| 3 | `bench/plugins/bfcl_plugin.py` | `L38–L40` | `BFCL_DIR`, `BFCL_OFFICIAL`, `BFCL_DATA_DIR` | 指向新机安装的官方 BFCL 目录与收拢后的 `adapter.py` |
| 4 | `bench/plugins/tau_plugin.py` | `L41–L43` | `TAU_DIR`, `TAU_DATA_DIR`, `RETAIL_TASKS_PATH` | 指向新机安装的官方 `tau2` 数据目录 |
| 5 | `sab/catalog.py` | `L18`, `L93` | `ARCHIVE = Path("/root/benchmark_verified.zip")` | 设置环境变量 `SAB_VERIFIED_ARCHIVE` 或改默认路径为 `sab/benchmark_verified.zip` |
| 6 | `bench/plugins/_tac_inventory.py` | `L14–L23` | `TAC_CACHE_ROOT = Path("/tmp/tac-smoke.cLUdTb")` 及 `TAC_ENV_REPAIR_ORIG_DIR` 等 | 指向 `$BENCH_ASSETS_ROOT/tac/cache_root` 等新位置 |
| 7 | `bench/plugins/_tac_services.py` | `L65–L72`, `L2013–L2055` | `_PLANE_BROWSER_RUNTIME = Path("/tmp/research-tree-tools")`, `TAC_EXTRA_TEMPLATE_DIR` 及 ownCloud 默认源路径 | 指向 `$BENCH_ASSETS_ROOT/tac/research_tree_tools` 与 `seed_owncloud` |
| 8 | `bench/plugins/_tac_shared.py` | `L375–L377`, `L506` | `golden_sweep = Path("/tmp/tac-gitlab-sweep.OvdbGxbu")` 及 GitLab/Plane 指针文件 | 指向 `$BENCH_ASSETS_ROOT/tac/gitlab_*` 与 `seed_plane` |
| 9 | `tac/` 下各 `*-path.txt` / `*-dir.txt` 指针与 `runtime_alternate.py` | 各 1 行 | 记录旧 `/tmp/tac-*` 路径的 7 个文本指针文件及 `runtime_alternate.py` (`L24–L34`) 中 `HERE`/`CACHE` | 批量更新文本内容为新服务器对应的 `$BENCH_ASSETS_ROOT/tac/seed_*` 绝对路径 |

---

## 7. 从 0 到可运行的标准构建与验收步骤（Execution Gate）

在新服务器上按以下顺序逐项打勾推进，每一步都有明确的通过判据：

- [ ] **Gate 1：宿主机与存储就绪检查**
  - 验证 `nvidia-smi`、`/usr/sbin/chroot`、`ldconfig -p | grep -E 'libseccomp|libnvidia-ml'` 均正常返回；确认 `/tmp` 剩余空间 `>= 150 GB`。
- [ ] **Gate 2：全新构建 Python 环境与安装 `vllm==0.34.0`**
  - 创建主环境（`Python 3.11.15`）及 `swe` / `bfcl` / `tau` 环境，核验 `vllm --version` 输出 `0.34.0`。
- [ ] **Gate 3：落盘核心代码、模型权重与静态资产包，完成路径配置修改**
  - 按第 6 节映射表完成路径对齐；运行 SAB 指纹自检确认权限与哈希无损：
    ```bash
    python3 -c "import sys; sys.path.insert(0, '<SAB_DIR>'); import runtime, catalog; print(runtime.fingerprint(), catalog.assets_fingerprint())"
    ```
- [ ] **Gate 4：零 GPU 全套契约与单元测试验收（30 秒）**
  - 在 `agent_serving_benchmark` 根目录执行：
    ```bash
    PYTHONPATH="$PWD" python -m unittest discover -s tests -v
    ```
  - **通过标准**：全部单测 `OK`（验证三层契约、网关反先知拦截、流式转发、评估器与波形模板均无路径缺失）。
- [ ] **Gate 5：全五家族真机端到端冒烟 `SMOKE5` 与编译缓存预热（约 10 分钟）**
  - 生成并运行覆盖 `SWE + SAB + Tau + BFCL + TAC` 的 5 题双优先级验收流：
    ```bash
    python -m bench.harness.cli build-arrivals \
      --scenario SMOKE5 \
      --solo-profiles data/solo_profiles_5family.json \
      -o runs/smoke5/arrivals.csv

    python -m bench.harness.cli run \
      --arrivals-csv runs/smoke5/arrivals.csv \
      --run-dir runs/smoke5 \
      --gpu 0 \
      --policy noop
    ```
  - **通过标准**：
    1. `runs/smoke5/data-path-audit.json` 中 **`"audit_passed": true`**（Client / Gateway / vLLM HTTP / GPU Worker 四方请求 ID 与 Token 100% 守恒）；
    2. 5 个家族插件全部顺利走完 `Stage 1 prepare -> Stage 2 run_online -> Stage 3a stop SUT -> Stage 3b offline grade`，并产出 `waveform.html`；
    3. 新机 `torch_compile_cache` 完成首次预热（再次启动 vLLM 时 `warmup` 耗时降至 `~3s`，KV 池容量稳定锁定）。
- [ ] **Gate 6：Solo 分母硬件对齐检查（决定是否重刷 `solo_profiles_5family.json`）**
  - 若新服务器同为 **`NVIDIA A800 80GB PCIe`**：抽测 `SMOKE5` 单题耗时偏差在 `±5%` 内即可直接沿用现有 **277 条** `data/solo_profiles_5family.json`。
  - 若新服务器更换了 GPU 型号（如 `H800` / `H100` / `A100-SXM`）：保留现有 `data/solo_profiles_5family.json` 中已筛出的 **277 道可解题 ID 列表**，在新卡上仅对这 277 题重跑一次单并发计时更新 `solo_agent_s`，即可无缝开启 `M0` 及 Layer 2 调度实验。
