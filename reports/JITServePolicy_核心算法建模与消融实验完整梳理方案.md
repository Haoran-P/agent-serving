# `JITServePolicy` 核心算法建模与内核协同调度完整方案（v6 四轮审查全闭环终版）

这份文档汇总了经过四轮深度代码与数学对抗审查加固后的 **`JITServe`（USENIX NSDI, `arXiv:2504.20068`）网关 L2 + `vLLM V1` 引擎内核逐迭代协同调度方案（`jitserve_v2` / `v6`）** 的全部算法建模、内核调度机制与工程防呆设计。

---

## 一、 四轮审查核心问题全闭环清单（`v6` 终版）

1. **严格的训练/测试集 Hold-Out 物理隔离 + 32 树 `Meinshausen QRF`**：
   离线校准脚本 [offline_calibration.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/offline_calibration.py) 自动扫描全部 `15` 张测试发车表，**将 `433` 道测试题目从 `2,712` 条录制轨迹中 `100%` 物理剔除（零样本重叠）**，仅在剩余 `2,279` 条非测试轨迹上拟合 `32` 棵 Bootstrap CART 随机森林分位数回归树与 `144` 个 `K-medoids` 模式图（[priors_qwen36_v2.json](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/priors_qwen36_v2.json)）。
2. **引擎内核 `GMAX` 步级 Token 预算窗口 `b_step` + 同构长度效率 $\eta_{\text{len}}(G)$（第四轮 #1 闭环）**：
   * 在 [vllm_kernel_shim.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/vllm_kernel_shim.py) 中，彻底废弃在线恒满足 `b_avail = 48 - len(running) >= len(waiting)` 的序列槽位上限，改为先精确扣除当步 `self.running` 未避让请求的实际 Token 消耗，用**当步剩余 Token 算力预算 `rem_token_budget`（如 `8192` 扣除在途消耗）与分块阈值 `long_prefill_token_threshold`（`2048`）推导真实步级准入窗口 $b_{\text{step}} < |\text{waiting}|$**；
   * 在 `num_prompt_tokens` 升序候选集上滑动宽度为 $b_{\text{step}}$ 的连续窗口时，引入 `JITServe §4.2.2` 同构长度效率因子 $\eta_{\text{len}}(G) = \frac{\sum_{r \in G} L_i^{\text{uncached}}(r)}{|G| \cdot \max_{r \in G} L_i^{\text{uncached}}(r)}$ 与单步完结奖励，并将被 `GMAX` 排除的 `> 3x` 超长离群请求（如 `28K` 请求相对于 `600`-tok 同构短请求对）在本步暂存挂起（最多连挂 `2` 步防饥饿，`finally` 块无损归还），确保真实 `vLLM` 内核在 `max_num_active_reqs = 48` 下严格跳过 `28K` 离群长请求、只准入同构短请求批次。
3. **Mamba `4 × 1088 = 4352` 块对齐分块阈值 + 仅对真 Type-1（`C1`）流式 Decode 步限流（病灶 ① & ② 闭环）**：
   * **Mamba 块整数倍对齐（病灶 ① 闭环）**：针对 `Qwen3.6-35B-A3B` 的 `mamba_cache_mode="align"`（物理 Mamba 块 `1,088` tokens），在 [run_jitserve_ablation_worker.sh](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/run_jitserve_ablation_worker.sh) 与 [vllm_kernel_shim.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/vllm_kernel_shim.py) 中统一设置 `--long-prefill-token-threshold 4352`（`4 × 1088`，A800 单步耗时 `~75ms < 100ms TBT_SLO`），彻底消除 `2048 -> 1088` 向下取整造成的 `8.8x` 预填充碎片税；
   * **Type-1 与 Type-2/3 双段优先级编码与解码隔离（病灶 ② 闭环）**：在 [policy.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/policy.py) 中将可行紧急请求编码拆分为 **`Type-1 (C1)`: `[1 .. 250_000]`** 与 **`Type-2/3 (C2/C3)`: `[250_001 .. 499_999]`**（内核无损双段还原真实分数）；全周期 `TTFT` Prefill 避让覆盖全部紧急请求，但**流式 Decode 阶段单步最多 `1` 个 `4352`-tok 普通 Prefill 块限制仅在存在真 Type-1（`priority <= 250_000`）流式解码时触发**，无 `TBT_SLO` 的 `C2/C3` 长任务（`150~400s`）解码期间 `100%` 放开普通任务 `8,192` 预填充带宽！
4. **修复网关低 KV 计算拥堵负数 `frac` 死代码 + `eff_kv < 85%` 紧急快速直通槽（病灶 ③ 闭环）**：
   * 在 [policy.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/policy.py) `_current_batch_cap_locked()` 中独立计算 `frac_kv >= 0.0` 与计算等待队列收缩因子 `frac_wait`：空闲（`eff_kv <= 68%` 且 `_obs_vllm_waiting < 2.0`）时全开 `48` 保吞吐；一旦引擎内部出现计算排队（`_obs_vllm_waiting >= 2.0`，如 `M0`），立即按排队深度把网关准入上限平滑收紧回 `24 -> 16`，让网关 `GMAX` 同长组批与 `80ms` 动态重打分真正接管选批；同时在 `eff_kv < 85%` 时向所有可行紧急请求开放 `4` 个零延迟快速直通槽位，并配合 `boot_id` 物理母机硬隔离杜绝 `M5` 同母板宿主 CPU 干扰。
5. **Type-1（`C1`）硬截止期 $D_w$ 死刑止损防倒挂 + 真实流式逐词平滑衰减（第三轮 #1 & 第四轮 #3 闭环）**：
   * 在 [gmax_scheduler.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/gmax_scheduler.py) 中，对 Type-1（`C1`）请求**强制前置整单硬截止期可行性校验 `wf_ok = (t_rem_workflow_cur >= eff_t_gen_med)`**：一旦硬截止期 $D_w$（如短 `bfcl` 的 `6.0s`）已超期或物理不可救，立即置 `is_slo_feasible = False`、`realizable_goodput = 0.0`，将其优先级压回低位衰减保底区间（`~1.5..2.4`，`vLLM` 整数优先级 `[501_000..525_000]`），**绝不允许已死超时请求倒挂插队到刚到达可救活的新 `C1` 请求（`[1..499_999]`）前面**；
   * 在 `wf_ok == True` 的可救区间内，按剩余截止期物理可解码词数上限 `1 + (t_rem_workflow_cur - t_pf) * v_decode` 约束流式词数上界，并逐帧执行 `compute_achievable_type1_tokens()` 平滑衰减。
5. **`M6` 多分支复合阶段分子/分母槽位耗时严格对齐 + 阶段统一时间预算消除 `1.8e-15` IEEE-754 二次减法漂移（第三轮 #2 & 第五轮 Bug A 闭环）**：
   同阶段 $K=3$ 并行分支分子采用阶段总收益 $K \cdot \bar{R}$，分母同步采用阶段总槽位耗时 $K \cdot \bar{t}_{\text{gen}}$（比值精确为 `1.000x`）；且在第一遍聚合时统一提取同阶段共享的 `stage_min_trem_wf[key]` 与 `stage_max_wait_ns[key]`，使兄弟分支优先级实现比特级 `0.00e+00` 零漂移，彻底根除 `1.8e-15` 浮点重排。
6. **超长离群请求豁免状态持久保护 + 跨模型全自动 KV 容量识别 + 对照策略防呆隔离（第四轮 #4 & 第五轮 Bug B/C 闭环）**：
   * **离群暂扣防无限饿死（Bug B 闭环）**：`outlier_streak` 仅在请求真正离开 `self.waiting` 时回收，绝不在暂扣满 `2` 步但当步 Token 预算不足未进 `running` 时提前清零；一旦超长请求豁免期已满且优先级高于 `best_grp`，禁止短请求组继续赋 `-2_000_000` 越过它插队；
   * **开箱即用默认配置与全策略 `/metrics` 轮询（#4a & Fix C 闭环）**：[policy.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/policy.py) 中 `JITServePolicy()` 零参数构造默认开启 `kv_elastic_admission=True, inject_vllm_priority=True`，且只要配置了 `_metrics_url`（含 `EDF/LAS` 等静态基线）即持续轮询引擎队列状态防污染 `SLO Tracker`；
   * **跨模型/跨显卡自动识别 KV 容量（#4b 闭环）**：每 `200ms` 拉取 `/metrics` 时同步解析 `vllm:cache_config_info` 中的 `kv_cache_size_tokens`（以及纯注意力模型的 `block_size × num_gpu_blocks` 兜底），自动适配 `Qwen3.6-35B-A3B`（`501,790`）、`Qwen4-35B-A3B`、`DeepSeek-V4.1`、A800 或 H100；
   * **对照基线零污染隔离（#4c 闭环）**：`EDFPolicy`、`LASPolicy`、`FCFSGatedPolicy` 独立实现各自的截止期/累计服务量/FIFO 整数优先级编码，快速通道与排队通道完全一致且绝不调用 `gmax.score_queue`。

---

## 二、 核心源码与报告产物清单

* **本地核心源码目录**：[jitserve_ext](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/)
  * 离线 Hold-Out QRF 校准：[offline_calibration.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/offline_calibration.py) & [priors_qwen36_v2.json](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/priors_qwen36_v2.json)
  * 在线渐进修正与抗污染 SLO Tracker：[analyzer.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/analyzer.py)
  * `GMAX` 核心打分与硬截止期止损选批：[gmax_scheduler.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/gmax_scheduler.py)
  * 自动 KV 容量识别网关与策略隔离：[policy.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/policy.py)
  * `vLLM V1` 引擎内核逐迭代调度钩子：[vllm_kernel_shim.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/vllm_kernel_shim.py)
  * 14 项零放水严格对抗单测：[test_v3_adversarial.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/test_v3_adversarial.py)
  * 论文 Goodput 与多口径 SLO 评测器：[evaluate_goodput.py](file:///c:/Users/33513/Desktop/agent-serving/jitserve_ext/evaluate_goodput.py)
* **本地对比报告文档**：
  * 主对比报告（基线 vs `JITServe`）：[vLLM基线_vs_JITServe_五场景15场对比报告.md](file:///c:/Users/33513/Desktop/agent-serving/vLLM基线_vs_JITServe_五场景15场对比报告.md)
  * 首轮纯网关静态版 `B=16` 归档报告：[vLLM基线_vs_JITServe网关静态版v1_五场景15场对比报告.md](file:///c:/Users/33513/Desktop/agent-serving/vLLM基线_vs_JITServe网关静态版v1_五场景15场对比报告.md)
